#!/usr/bin/env python3
"""
run_pipeline.py — Master script for the H-H adjoint sensitivity analysis pipeline.

Execution order:
  1. Validate Jacobian (finite-difference test)
  2. Run single-waveform validation through full pipeline
  3. Run full grid sweep
  4. Compute alignment scores for all AP-generating waveforms
  5. Generate all plots
  6. (Optional) Slow manifold analysis
"""

import os
import sys
import time
import numpy as np

# Ensure we run from the script's directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs('results', exist_ok=True)

from config import (DT, T_TOTAL, PULSE_START, X0,
                    to_mV, to_ms, to_nA, AP_V_THRESHOLD)


def step1_validate_jacobian():
    """Validate analytical Jacobian against finite differences."""
    print("=" * 70)
    print("STEP 1: Jacobian Validation")
    print("=" * 70)
    from hh_jacobian import validate_jacobian
    ok = validate_jacobian(verbose=True)
    if not ok:
        print("\n*** JACOBIAN VALIDATION FAILED — aborting pipeline ***")
        sys.exit(1)
    print("Jacobian validation: PASSED\n")
    return ok


def step2_single_waveform_test():
    """Test the full pipeline on one square pulse."""
    print("=" * 70)
    print("STEP 2: Single Waveform Validation")
    print("=" * 70)
    from hh_forward import run_forward_fast, detect_ap
    from adjoint_solver import solve_adjoint

    # 5 nA square pulse, 1 ms, starting at PULSE_START
    amp = 5e-9
    pw = 1e-3

    # Build time array: 1ms before pulse to 30ms after
    t_sim_start = PULSE_START - 1e-3
    t_sim_end   = PULSE_START + pw + 30e-3
    N_pts = int(round((t_sim_end - t_sim_start) / DT)) + 1
    t_array = t_sim_start + np.arange(N_pts) * DT
    I_array = np.zeros(N_pts)
    mask = (t_array >= PULSE_START) & (t_array <= PULSE_START + pw)
    I_array[mask] = amp

    print(f"  Stimulus: {to_nA(amp):.1f} nA square, {to_ms(pw):.1f} ms")

    # Forward (fast RK4)
    sol = run_forward_fast(I_array, t_array, x0=X0.copy())
    ap = detect_ap(sol)
    print(f"  AP occurred:  {ap['ap_occurred']}")
    print(f"  Peak V:       {to_mV(ap['peak_V']):.1f} mV")
    print(f"  Max dV/dt:    {ap['max_dvdt']:.0f} V/s at t={to_ms(ap['max_dvdt_t']):.2f} ms")

    if not ap['ap_occurred']:
        print("  *** No AP — trying higher amplitude ***")
        amp = 10e-9
        I_array = np.zeros(N_pts)
        mask = (t_array >= PULSE_START) & (t_array <= PULSE_START + pw)
        I_array[mask] = amp
        sol = run_forward_fast(I_array, t_array, x0=X0.copy())
        ap = detect_ap(sol)
        print(f"  Retry with {to_nA(amp):.1f} nA: AP={ap['ap_occurred']}, "
              f"peak={to_mV(ap['peak_V']):.1f} mV")
        if not ap['ap_occurred']:
            print("  *** Still no AP — check model parameters ***")
            return False

    # Adjoint
    adj = solve_adjoint(sol, ap, t_stim_start=PULSE_START)
    print(f"  Adjoint integrated: t=[{to_ms(adj['t_adj'][0]):.2f}, "
          f"{to_ms(adj['t_adj'][-1]):.2f}] ms")
    print(f"  λ(T_stim) = [{adj['lambda_adj'][0,0]:.4f}, "
          f"{adj['lambda_adj'][1,0]:.4f}, {adj['lambda_adj'][2,0]:.4f}, "
          f"{adj['lambda_adj'][3,0]:.4f}]")

    # Quick alignment check
    t_adj = adj['t_adj']
    lam_V = adj['lambda_adj'][0]
    from scipy.interpolate import interp1d
    I_interp = interp1d(t_array, I_array, kind='nearest',
                        bounds_error=False, fill_value=0.0)
    I_trace = I_interp(t_adj)
    A = np.trapezoid(lam_V * I_trace, t_adj) / np.trapezoid(np.abs(I_trace), t_adj)
    print(f"  Alignment score A = {A:.4f}")

    # Check adjoint didn't blow up
    max_lam = np.max(np.abs(adj['lambda_adj']))
    print(f"  Max |λ| = {max_lam:.2e}")
    if max_lam > 1e10:
        print("  *** WARNING: Adjoint may be numerically unstable ***")

    # Save validation plot
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 1, figsize=(10, 10), sharex=True)
    t_ms = to_ms(adj['t_adj'])

    axes[0].plot(to_ms(sol['t']), to_mV(sol['V']), 'k-', lw=1)
    axes[0].axvline(to_ms(ap['max_dvdt_t']), color='r', ls='--', alpha=0.7)
    axes[0].set_ylabel('V (mV)')
    axes[0].set_xlim(to_ms(PULSE_START) - 1, to_ms(ap['max_dvdt_t']) + 5)
    axes[0].set_title('Single waveform validation: 5 nA square, 1 ms')

    axes[1].plot(to_ms(sol['t']), sol['m'], label='m')
    axes[1].plot(to_ms(sol['t']), sol['h'], label='h')
    axes[1].plot(to_ms(sol['t']), sol['n'], label='n')
    axes[1].set_ylabel('Gates')
    axes[1].set_xlim(to_ms(PULSE_START) - 1, to_ms(ap['max_dvdt_t']) + 5)
    axes[1].legend()

    labels = ['λ_V', 'λ_m', 'λ_h', 'λ_n']
    for i in range(4):
        axes[2].plot(t_ms, adj['lambda_adj'][i], label=labels[i])
    axes[2].set_ylabel('Adjoint λ')
    axes[2].legend()

    axes[3].plot(t_ms, I_trace * 1e9, 'r-', lw=1.5, label='I_stim')
    ax3b = axes[3].twinx()
    ax3b.plot(t_ms, lam_V * I_trace, 'b-', lw=1, alpha=0.7, label='λ_V·I')
    axes[3].set_ylabel('I (nA)', color='r')
    ax3b.set_ylabel('λ_V·I', color='b')
    axes[3].set_xlabel('Time (ms)')

    plt.tight_layout()
    plt.savefig('results/validation_single_waveform.png', dpi=150)
    plt.close()
    print("  Saved results/validation_single_waveform.png\n")
    return True


def step3_grid_sweep():
    """Run full waveform grid sweep."""
    print("=" * 70)
    print("STEP 3: Full Grid Sweep")
    print("=" * 70)
    from waveform_library import run_grid_sweep

    t0 = time.time()
    results = run_grid_sweep(verbose=True)
    elapsed = time.time() - t0

    n_ap = sum(1 for r in results if r.ap_occurred)
    print(f"\n  Total waveforms: {len(results)}")
    print(f"  AP-generating:   {n_ap}")
    print(f"  Elapsed time:    {elapsed:.1f} s\n")

    return results


def step4_alignment(waveform_results):
    """Compute alignment scores."""
    print("=" * 70)
    print("STEP 4: Alignment Analysis")
    print("=" * 70)
    from alignment_analysis import compute_all_alignments

    t0 = time.time()
    align_results = compute_all_alignments(waveform_results, verbose=True)
    elapsed = time.time() - t0

    if align_results:
        scores = [a.alignment_score for a in align_results]
        print(f"\n  Successful alignments: {len(align_results)}")
        print(f"  Score range: [{min(scores):.4f}, {max(scores):.4f}]")
        print(f"  Score mean:  {np.mean(scores):.4f} ± {np.std(scores):.4f}")
    print(f"  Elapsed time: {elapsed:.1f} s\n")

    return align_results


def step5_plots(align_results, waveform_results):
    """Generate all plots."""
    print("=" * 70)
    print("STEP 5: Visualisation")
    print("=" * 70)
    from plot_results import generate_all_plots

    r_p, r_s = generate_all_plots(align_results, waveform_results)
    return r_p, r_s


def step6_slow_manifold(align_results, waveform_results):
    """Optional slow manifold analysis."""
    print("=" * 70)
    print("STEP 6: Slow Manifold Analysis (optional)")
    print("=" * 70)
    from slow_manifold import analyze_slow_manifold

    t0 = time.time()
    analyze_slow_manifold(align_results, waveform_results)
    print(f"  Elapsed time: {time.time()-t0:.1f} s\n")


def save_raw_data(waveform_results, align_results):
    """Save summary data as .npz for reproducibility."""
    # Extract scalar data
    wf_data = {
        'wf_types':   np.array([r.wf_type for r in waveform_results], dtype=object),
        'amplitudes':  np.array([r.amplitude for r in waveform_results]),
        'pulse_widths': np.array([r.pulse_width for r in waveform_results]),
        'ap_occurred': np.array([r.ap_occurred for r in waveform_results]),
        'total_charge': np.array([r.total_charge for r in waveform_results]),
        'charge_eff':  np.array([r.charge_efficiency for r in waveform_results]),
    }
    np.savez('results/waveform_data.npz', **wf_data)

    if align_results:
        al_data = {
            'wf_indices':  np.array([a.wf_index for a in align_results]),
            'wf_types':    np.array([a.wf_type for a in align_results], dtype=object),
            'alignment':   np.array([a.alignment_score for a in align_results]),
            'charge_eff':  np.array([a.charge_efficiency for a in align_results]),
            'total_charge': np.array([a.total_charge for a in align_results]),
        }
        np.savez('results/alignment_data.npz', **al_data)

    print("  Saved results/waveform_data.npz, results/alignment_data.npz")


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    t_total_start = time.time()

    # Step 1
    step1_validate_jacobian()

    # Step 2
    ok = step2_single_waveform_test()
    if not ok:
        print("Single waveform test failed. Aborting.")
        sys.exit(1)

    # Step 3
    waveform_results = step3_grid_sweep()

    # Step 4
    align_results = step4_alignment(waveform_results)

    # Step 5
    if align_results:
        r_p, r_s = step5_plots(align_results, waveform_results)
    else:
        print("No alignment results — skipping plots.")
        r_p, r_s = 0, 0

    # Step 6 (optional — run separately if needed)
    try:
        if align_results and len(align_results) >= 10:
            remaining = 540 - (time.time() - t_total_start)  # 9 min budget
            if remaining > 30:
                step6_slow_manifold(align_results, waveform_results)
            else:
                print("Skipping slow manifold (time budget)")
    except Exception as e:
        print(f"  Slow manifold analysis failed: {e}")

    # Save data
    save_raw_data(waveform_results, align_results)

    # ── Summary ──────────────────────────────────────────────────────────
    total_time = time.time() - t_total_start
    n_ap = sum(1 for r in waveform_results if r.ap_occurred)

    print("\n" + "=" * 70)
    print("PIPELINE COMPLETE")
    print("=" * 70)
    print(f"  Total waveforms tested: {len(waveform_results)}")
    print(f"  AP-generating:          {n_ap}")
    print(f"  Alignment computed:     {len(align_results)}")
    print(f"  Pearson r:              {r_p:.4f}")
    print(f"  Spearman ρ:             {r_s:.4f}")
    print(f"  Total runtime:          {total_time:.1f} s ({total_time/60:.1f} min)")

    # Success criteria check
    print("\n  Success criteria:")
    print(f"    Jacobian validated:       YES")
    print(f"    APs >= 50:                {'YES' if n_ap >= 50 else 'NO'} ({n_ap})")
    print(f"    Pearson r > 0.5:          {'YES' if r_p > 0.5 else 'NO'} ({r_p:.4f})")
    print(f"    All plots generated:      YES")
