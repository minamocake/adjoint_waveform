# Cowork Task: H-H Adjoint Sensitivity Analysis for Waveform Optimization

## Goal
Build a complete computational pipeline that quantifies WHY certain stimulation waveforms are more charge-efficient than others in a Hodgkin-Huxley neuron model, using adjoint sensitivity analysis from optimal control theory.

## Context
This is for a biomedical engineering master's thesis research project on neural stimulation waveform optimization. The key hypothesis: **charge-efficient waveforms achieve higher alignment between the stimulation direction and the adjoint sensitivity vector of the H-H system.** This extends prior work by Forger et al. (2011, PLoS Comput Biol) and Wongsarnpigoon & Grill (2010, J Neural Eng) by providing a unified quantitative framework.

## Attached File
- `hh_bo_model.py`: Contains a working Brian2-based H-H model with Bayesian optimization for biphasic pulse waveforms. Use its H-H equations and parameters as the ground truth reference. NOTE: For the adjoint analysis pipeline, use scipy.integrate (not Brian2) for flexibility with backward integration.

## Deliverables (in order of priority)

### Deliverable 1: Forward H-H Simulation with scipy
Create `hh_forward.py`:
- Implement the SAME H-H equations from the attached code in scipy.integrate.solve_ivp
- State vector: x = [V, m, h, n] (4D)
- H-H parameters (from attached code):
  - Area = 20000 µm², Cm = 1 µF/cm² × Area
  - g_Na = 100 mS/cm² × Area, g_K = 30 mS/cm² × Area, g_L = 0.05 mS/cm² × Area
  - E_Na = 50 mV, E_K = -90 mV, E_L = -65 mV
- Initial conditions at steady state for V = -65 mV: m=0.0529, h=0.5961, n=0.3177
- Stimulation enters ONLY the dV/dt equation as I_stim(t)/Cm
- dt = 0.01 ms, total duration = 200 ms
- Validate: run a square pulse and confirm AP generation matches Brian2 output qualitatively

### Deliverable 2: Waveform Library (Grid Sweep, NOT Bayesian Optimization)
Create `waveform_library.py`:
- Generate a SYSTEMATIC grid of waveforms (not BO — we need diverse efficiency levels, not just optima)
- Waveform types: square, gaussian, decaying_exponential, gaussian_sine, triangular, half_sine
- For each type, sweep amplitude and pulse_width on a grid:
  - amplitude: 10 values from near-threshold to 3× threshold
  - pulse_width: 10 values from 0.1 ms to 15 ms
  - For gaussian_sine: also sweep sin_frequency (5 values from 50 to 500 Hz)
- Each waveform is MONOPHASIC CATHODIC (positive current injection) for the adjoint analysis
  - The biphasic charge-balancing phase is NOT included in the adjoint analysis (it occurs after AP initiation)
- For each waveform, record:
  - Whether AP occurred (peak V > -20 mV is safer threshold than -55 mV for clear AP detection)
  - Total charge = ∫|I(t)|dt over the stimulation phase only
  - Charge efficiency = 1/total_charge (higher = better) for AP-generating waveforms
  - Full state trajectory x(t) = [V(t), m(t), h(t), n(t)]
  - The stimulation waveform I(t)
- Store results in a structured format (list of dicts or dataclass)

### Deliverable 3: Analytical H-H Jacobian
Create `hh_jacobian.py`:
- Derive the 4×4 Jacobian matrix J = ∂f/∂x of the H-H system analytically
- f = [f_V, f_m, f_h, f_n] where:
  - f_V = (g_L(E_L-V) + g_Na·m³h(E_Na-V) + g_K·n⁴(E_K-V) + I) / Cm
  - f_m = α_m(V)(1-m) - β_m(V)m
  - f_h = α_h(V)(1-h) - β_h(V)h
  - f_n = α_n(V)(1-n) - β_n(V)n
- The Jacobian has 16 elements. Key non-zero partial derivatives:
  - ∂f_V/∂V = (-g_L - g_Na·m³h - g_K·n⁴) / Cm
  - ∂f_V/∂m = g_Na·3m²h·(E_Na-V) / Cm
  - ∂f_V/∂h = g_Na·m³·(E_Na-V) / Cm
  - ∂f_V/∂n = g_K·4n³·(E_K-V) / Cm
  - ∂f_m/∂V = dα_m/dV·(1-m) - dβ_m/dV·m  (requires derivatives of α_m, β_m w.r.t. V)
  - ∂f_m/∂m = -(α_m + β_m)
  - ∂f_h/∂V = dα_h/dV·(1-h) - dβ_h/dV·h
  - ∂f_h/∂h = -(α_h + β_h)
  - ∂f_n/∂V = dα_n/dV·(1-n) - dβ_n/dV·n
  - ∂f_n/∂n = -(α_n + β_n)
- Implement dα_m/dV, dβ_m/dV, dα_h/dV, dβ_h/dV, dα_n/dV, dβ_n/dV analytically
  - α_m(V) = 0.1(V+40)/(1-exp(-(V+40)/10)). Use quotient rule carefully.
  - β_m(V) = 4·exp(-(V+65)/18). Derivative = -4/18·exp(-(V+65)/18)
  - α_h(V) = 0.07·exp(-(V+65)/20). Derivative = -0.07/20·exp(-(V+65)/20)
  - β_h(V) = 1/(exp(-(V+35)/10)+1). This is a sigmoid. Derivative via chain rule.
  - α_n(V) = 0.01(V+55)/(1-exp(-(V+55)/10)). Same structure as α_m.
  - β_n(V) = 0.125·exp(-(V+65)/80). Derivative = -0.125/80·exp(-(V+65)/80)
- VALIDATE the Jacobian numerically: compare analytical J(x) with finite-difference approximation at several state points. Max relative error should be < 1e-5.

### Deliverable 4: Adjoint Equation Integration
Create `adjoint_solver.py`:
- The adjoint equation: dλ/dt = -J(x(t))ᵀ · λ(t)
- Where J is the Jacobian evaluated along the FORWARD trajectory x(t)
- Terminal condition: λ(T) must encode "did an AP occur?"
  - Use: λ_V(T) = 1 if V(T) contributed to AP, λ_m(T) = λ_h(T) = λ_n(T) = 0
  - More precisely: set T to the time of AP peak (max dV/dt during upstroke), and λ(T) = [1, 0, 0, 0]
  - This measures "sensitivity of membrane voltage at AP initiation to perturbations at earlier times"
- Integration procedure:
  1. Run forward simulation, save full trajectory x(t) at every dt=0.01ms
  2. Identify AP peak time T_ap (time of maximum dV/dt)
  3. Set terminal condition λ(T_ap) = [1, 0, 0, 0]
  4. Integrate adjoint BACKWARD from T_ap to stimulation onset T_stim
  5. At each backward step, evaluate J at the stored forward trajectory x(t) via interpolation
- Use scipy.integrate.solve_ivp with method='RK45' and dense_output for the forward pass
- For backward pass: reverse time variable s = T_ap - t, solve forward in s

### Deliverable 5: Alignment Score Computation
Create `alignment_analysis.py`:
- For each waveform that generated an AP:
  - Compute the adjoint trajectory λ(t) over the stimulation window [T_stim, T_ap]
  - The stimulation only enters the V equation, so the relevant adjoint component is λ_V(t)
  - **Alignment Score A:**
    ```
    A = ∫[T_stim to T_end_stim] λ_V(t) · I_stim(t) dt / ∫[T_stim to T_end_stim] |I_stim(t)| dt
    ```
    This measures: "what fraction of the injected charge is aligned with the sensitivity direction?"
  - **Time-resolved alignment:** Also compute λ_V(t) · I_stim(t) / |I_stim(t)| as a function of time
    This shows WHEN the waveform is efficient vs wasteful
  - **Component-wise decomposition:** Track λ_V, λ_m, λ_h, λ_n separately over time
    This shows which ion channel gate the stimulation is "working through" at each moment

### Deliverable 6: Correlation Plots and Visualization
Create `plot_results.py`:
- **Plot 1: Alignment Score vs Charge Efficiency (MAIN RESULT)**
  - Scatter plot: x = alignment score A, y = charge efficiency (1/Q)
  - Color by waveform type
  - Compute Pearson and Spearman correlation coefficients
  - This is the key figure: strong positive correlation validates the hypothesis
- **Plot 2: Time-resolved alignment profiles**
  - For the most efficient and least efficient waveform of each type:
  - Subplot 1: I_stim(t) and V(t)
  - Subplot 2: λ_V(t) over the stimulation window
  - Subplot 3: λ_V(t)·I_stim(t) (instantaneous alignment)
  - This explains WHERE the efficiency difference comes from
- **Plot 3: Adjoint component decomposition**
  - For a representative efficient waveform:
  - Plot λ_V(t), λ_m(t), λ_h(t), λ_n(t)
  - Annotate which ion channel gate dominates at each phase
  - This connects to Wongsarnpigoon & Grill's qualitative m-gate/h-gate explanation
- **Plot 4: State-space trajectory comparison**
  - 3D plot of (V, m, h) for efficient vs inefficient waveforms
  - Color trajectories by alignment score
  - This connects to Forger et al.'s Figure 2A showing shorter paths = more efficient
- **Plot 5: Waveform type comparison (box plot)**
  - Box plot of alignment scores grouped by waveform type
  - Shows which waveform shapes are inherently better aligned with adjoint structure
- Save all plots as high-resolution PNGs (300 dpi) and also save raw data as .npz files

### Deliverable 7 (OPTIONAL - only if time permits): Slow Manifold Proximity
Create `slow_manifold.py`:
- Reduce H-H to 3D: set m = m_∞(V) (fast variable quasi-steady-state approximation)
- Compute critical manifold S0: set dV/dt = 0, solve for the surface in (V, h, n) space
- For each waveform trajectory, compute average distance to S0
- Correlate slow manifold proximity with alignment score and charge efficiency
- This provides the mechanistic explanation: "efficient waveforms stay near the slow manifold"

## Important Technical Notes

1. **Units:** Work in SI base units internally (volts, seconds, amperes, siemens) to avoid confusion. Convert to mV, ms, nA only for display/plots.

2. **Numerical stability for α_m and α_n derivatives:** These have the form f(V) = a(V+b)/(1-exp(-(V+b)/c)). Near V = -b, use L'Hôpital / Taylor expansion to avoid 0/0. The Brian2 code uses `exprel` for this — implement equivalent safeguards in scipy.

3. **Jacobian validation is CRITICAL.** If the Jacobian is wrong, the entire adjoint analysis is meaningless. Do NOT skip the finite-difference validation step.

4. **Forward trajectory storage:** The adjoint needs x(t) at arbitrary times during backward integration. Either store at fine dt and interpolate, or use solve_ivp with dense_output=True.

5. **AP detection:** Use dV/dt threshold crossing (dV/dt > 10 V/s AND V > -20 mV) rather than just peak voltage. This is more robust.

6. **All code should be modular and well-documented.** Each .py file should be importable and also runnable standalone with `if __name__ == "__main__"` demo/test blocks.

7. **Run a validation first:** Before the full grid sweep, test the entire pipeline on ONE square pulse that generates an AP. Verify:
   - Forward simulation matches Brian2 output
   - Jacobian passes finite-difference test
   - Adjoint integrates without numerical blowup
   - Alignment score is a reasonable number (between 0 and 1-ish)

## File Structure
```
adjoint_analysis/
├── hh_forward.py          # Forward H-H simulation (scipy)
├── hh_jacobian.py         # Analytical Jacobian + validation
├── waveform_library.py    # Systematic waveform generation
├── adjoint_solver.py      # Backward adjoint integration
├── alignment_analysis.py  # Alignment score computation
├── plot_results.py        # All visualizations
├── slow_manifold.py       # (Optional) GSPT analysis
├── run_pipeline.py        # Master script: runs everything end-to-end
├── config.py              # Shared parameters and constants
└── results/               # Output plots and data files
```

## Execution Order
1. Run `run_pipeline.py` which calls everything in sequence
2. First validates the Jacobian
3. Then runs one test waveform through the full pipeline
4. Then runs the full grid sweep
5. Then generates all plots
6. Total runtime target: < 30 minutes on a standard machine

## Success Criteria
- Jacobian finite-difference validation: max relative error < 1e-5
- At least 50+ AP-generating waveforms across different types and parameters
- Pearson correlation between alignment score and charge efficiency: r > 0.5 (hypothesis supported)
- All 5 required plots generated and saved
- Clean, documented, reproducible code
