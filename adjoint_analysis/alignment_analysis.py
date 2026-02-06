"""
alignment_analysis.py — Alignment score computation between stimulus and adjoint.

For each AP-generating waveform:
  A = ∫ λ_V(t)·I(t) dt  /  ∫ |I(t)| dt     (over stimulation window)

Also computes time-resolved alignment and component-wise decomposition.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, List
from scipy.interpolate import interp1d
from config import DT, PULSE_START, to_ms, to_nA
from hh_forward import detect_ap
from adjoint_solver import solve_adjoint
from waveform_library import WaveformResult


@dataclass
class AlignmentResult:
    """Container for alignment analysis of a single waveform."""
    wf_index: int               # index into waveform_results list
    wf_type: str
    amplitude: float
    pulse_width: float
    sin_frequency: Optional[float]
    total_charge: float
    charge_efficiency: float

    # Core results
    alignment_score: float       # A = ∫λ_V·I dt / ∫|I| dt
    cosine_similarity: float     # cos_A = ∫λ_V·I dt / (‖λ_V‖₂ · ‖I‖₂) — scale-invariant
    T_ap: float                  # s
    T_stim: float                # s

    # Time-resolved data (over adjoint/stim window)
    t_window: np.ndarray = field(repr=False)           # (M,)
    lambda_V: np.ndarray = field(repr=False)           # (M,)
    lambda_m: np.ndarray = field(repr=False)           # (M,)
    lambda_h: np.ndarray = field(repr=False)           # (M,)
    lambda_n: np.ndarray = field(repr=False)           # (M,)
    I_stim_window: np.ndarray = field(repr=False)      # (M,)
    instantaneous_alignment: np.ndarray = field(repr=False)  # λ_V·I / |I|
    V_window: np.ndarray = field(repr=False)           # (M,)


def compute_alignment(wf_result: WaveformResult, wf_index: int,
                      verbose: bool = False) -> Optional[AlignmentResult]:
    """Compute alignment score for a single waveform result.

    Returns AlignmentResult or None if adjoint integration fails.
    """
    if not wf_result.ap_occurred:
        return None

    t_array = wf_result.t
    I_stim = wf_result.I_stim
    x_traj = wf_result.x          # (4, N)

    # Build I_func from stored waveform
    def I_func(t):
        idx = int(round((t - t_array[0]) / DT))
        idx = max(0, min(idx, len(I_stim) - 1))
        return I_stim[idx]

    # Run forward and detect AP (use stored trajectory)
    ap_info = detect_ap({'V': x_traj[0], 't': t_array})
    if not ap_info['ap_occurred']:
        return None

    # Build forward_sol dict for adjoint solver
    forward_sol = {
        't': t_array,
        'x': x_traj,
        'V': x_traj[0],
        'm': x_traj[1],
        'h': x_traj[2],
        'n': x_traj[3],
    }

    try:
        adjoint_sol = solve_adjoint(forward_sol, ap_info,
                                    t_stim_start=PULSE_START)
    except Exception as e:
        if verbose:
            print(f"  Adjoint failed for wf {wf_index}: {e}")
        return None

    # ── Extract data over the stimulation window ─────────────────────────
    t_adj = adjoint_sol['t_adj']
    lam = adjoint_sol['lambda_adj']   # (4, N_adj)
    T_ap = adjoint_sol['T_ap']

    # Stim window: [PULSE_START, PULSE_START + pulse_width]
    t_stim_end = PULSE_START + wf_result.pulse_width

    # Restrict to stim window ∩ adjoint window
    t_win_start = max(PULSE_START, t_adj[0])
    t_win_end = min(t_stim_end, t_adj[-1])

    if t_win_end <= t_win_start:
        return None

    # Create common time grid (clipped to not exceed boundaries)
    t_window = np.arange(t_win_start, t_win_end + DT * 0.5, DT)
    t_window = t_window[t_window <= t_adj[-1]]
    if len(t_window) < 3:
        return None

    # Interpolate adjoint onto this grid
    lam_interp = interp1d(t_adj, lam, kind='linear', axis=1,
                          bounds_error=False, fill_value=0.0)
    lam_win = lam_interp(t_window)   # (4, M)

    # Interpolate I_stim onto this grid
    I_interp_func = interp1d(t_array, I_stim, kind='nearest',
                             bounds_error=False, fill_value=0.0)
    I_win = I_interp_func(t_window)

    # Interpolate V onto this grid
    V_interp = interp1d(t_array, x_traj[0], kind='linear',
                        bounds_error=False, fill_value=x_traj[0, 0])
    V_win = V_interp(t_window)

    # ── Alignment score ──────────────────────────────────────────────────
    lambda_V = lam_win[0]
    numerator = np.trapezoid(lambda_V * I_win, t_window)
    denominator = np.trapezoid(np.abs(I_win), t_window)

    if denominator < 1e-30:
        return None

    alignment_score = numerator / denominator

    # ── Cosine similarity (scale-invariant) ──────────────────────────────
    norm_lam = np.sqrt(np.trapezoid(lambda_V**2, t_window))
    norm_I   = np.sqrt(np.trapezoid(I_win**2, t_window))
    if norm_lam < 1e-30 or norm_I < 1e-30:
        cosine_sim = 0.0
    else:
        cosine_sim = numerator / (norm_lam * norm_I)

    # ── Shape-normalized alignment ───────────────────────────────────────
    # Normalize λ_V by its max to remove exponential growth dependence.
    # This measures shape match between stimulus and adjoint sensitivity.
    max_lam = np.max(np.abs(lambda_V))
    if max_lam > 1e-30:
        lam_V_normed = lambda_V / max_lam
        alignment_score = np.trapezoid(lam_V_normed * I_win, t_window) / denominator
    # alignment_score is now in [~-1, ~1] range

    # ── Instantaneous alignment ──────────────────────────────────────────
    abs_I = np.abs(I_win)
    abs_I_safe = np.where(abs_I > 1e-30, abs_I, 1e-30)
    inst_align = lambda_V * I_win / abs_I_safe
    inst_align[abs_I < 1e-30] = 0.0

    return AlignmentResult(
        wf_index=wf_index,
        wf_type=wf_result.wf_type,
        amplitude=wf_result.amplitude,
        pulse_width=wf_result.pulse_width,
        sin_frequency=wf_result.sin_frequency,
        total_charge=wf_result.total_charge,
        charge_efficiency=wf_result.charge_efficiency,
        alignment_score=alignment_score,
        cosine_similarity=cosine_sim,
        T_ap=T_ap,
        T_stim=PULSE_START,
        t_window=t_window,
        lambda_V=lambda_V,
        lambda_m=lam_win[1],
        lambda_h=lam_win[2],
        lambda_n=lam_win[3],
        I_stim_window=I_win,
        instantaneous_alignment=inst_align,
        V_window=V_win,
    )


def compute_all_alignments(waveform_results: List[WaveformResult],
                           verbose: bool = True) -> List[AlignmentResult]:
    """Compute alignment scores for all AP-generating waveforms."""
    ap_results = [(i, wr) for i, wr in enumerate(waveform_results)
                  if wr.ap_occurred]

    if verbose:
        print(f"Computing alignments for {len(ap_results)} AP-generating waveforms...")

    alignment_results = []
    for count, (idx, wr) in enumerate(ap_results):
        ar = compute_alignment(wr, idx, verbose=verbose)
        if ar is not None:
            alignment_results.append(ar)
        if verbose and (count + 1) % 20 == 0:
            print(f"  [{count+1}/{len(ap_results)}] done, "
                  f"{len(alignment_results)} successful")

    if verbose:
        print(f"Alignment computation complete: "
              f"{len(alignment_results)}/{len(ap_results)} successful")

    return alignment_results


# ═══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    from waveform_library import run_grid_sweep

    print("Running small grid for alignment test...")
    wf_results = run_grid_sweep(wf_types=['square', 'gaussian'], n_amp=3, n_pw=3)
    align_results = compute_all_alignments(wf_results)

    for ar in align_results:
        print(f"  {ar.wf_type:15s}  A={ar.alignment_score:.4f}  "
              f"eff={ar.charge_efficiency:.2e}  "
              f"amp={to_nA(ar.amplitude):.1f} nA  "
              f"pw={to_ms(ar.pulse_width):.1f} ms")
