"""
slow_manifold.py — Geometric singular perturbation theory (GSPT) analysis.

Reduces H-H to 3D by setting m = m_inf(V) (fast variable QSS).
Computes critical manifold S0 and trajectory distance to it.
Correlates manifold proximity with alignment score and efficiency.
"""

import numpy as np
from scipy.optimize import brentq
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from config import (CM, G_NA, G_K, G_L, E_NA, E_K, E_L, DT, PULSE_START,
                    to_mV, to_ms, WAVEFORM_TYPES)
from hh_forward import alpha_m, beta_m, m_inf


def dVdt_reduced(V, h, n, I=0.0):
    """dV/dt with m = m_inf(V) (quasi-steady-state)."""
    m = m_inf(V)
    I_Na = G_NA * m**3 * h * (E_NA - V)
    I_K  = G_K  * n**4 * (E_K - V)
    I_L  = G_L  * (E_L - V)
    return (I_L + I_Na + I_K + I) / CM


def compute_critical_manifold(h_range=(0.01, 0.99), n_range=(0.01, 0.99),
                               n_h=50, n_n=50):
    """Compute critical manifold S0: dV/dt = 0 with m = m_inf(V).

    Returns arrays of (V, h, n) points on S0.
    """
    h_vals = np.linspace(h_range[0], h_range[1], n_h)
    n_vals = np.linspace(n_range[0], n_range[1], n_n)
    V_manifold = []
    h_manifold = []
    n_manifold = []

    V_search = np.linspace(-90e-3, 50e-3, 500)

    for h_val in h_vals:
        for n_val in n_vals:
            # Find V such that dVdt_reduced(V, h, n) = 0
            fvals = np.array([dVdt_reduced(V, h_val, n_val) for V in V_search])
            # Find sign changes
            sign_changes = np.where(np.diff(np.sign(fvals)))[0]
            for idx in sign_changes:
                try:
                    V_root = brentq(lambda V: dVdt_reduced(V, h_val, n_val),
                                    V_search[idx], V_search[idx + 1],
                                    xtol=1e-10)
                    V_manifold.append(V_root)
                    h_manifold.append(h_val)
                    n_manifold.append(n_val)
                except ValueError:
                    pass

    return (np.array(V_manifold), np.array(h_manifold), np.array(n_manifold))


def trajectory_distance_to_manifold(V_traj, h_traj, n_traj,
                                     V_man, h_man, n_man):
    """Compute average distance of trajectory to nearest manifold point.

    Uses normalised coordinates: V/100mV, h, n (all ~O(1)).
    """
    # Normalise V to same scale as gating variables
    V_scale = 0.1  # 100 mV range → scale to [0,1]

    man_pts = np.column_stack([V_man / V_scale, h_man, n_man])  # (M, 3)
    distances = []

    # Subsample trajectory for speed
    step = max(1, len(V_traj) // 500)
    for i in range(0, len(V_traj), step):
        pt = np.array([V_traj[i] / V_scale, h_traj[i], n_traj[i]])
        dists = np.linalg.norm(man_pts - pt, axis=1)
        distances.append(np.min(dists))

    return np.mean(distances)


def analyze_slow_manifold(align_results, waveform_results, out_dir='results'):
    """Full slow manifold analysis with correlation plot."""
    print("\n--- Slow Manifold Analysis ---")
    print("  Computing critical manifold S0...")
    V_man, h_man, n_man = compute_critical_manifold(n_h=30, n_n=30)
    print(f"  Found {len(V_man)} manifold points")

    if len(V_man) == 0:
        print("  No manifold points found, skipping.")
        return

    # Compute distances for each aligned waveform
    distances = []
    eff_vals = []
    align_vals = []
    wf_types = []

    for ar in align_results:
        wr = waveform_results[ar.wf_index]
        t = wr.t
        mask = (t >= ar.T_stim) & (t <= ar.T_ap)

        V_seg = wr.x[0, mask]
        h_seg = wr.x[2, mask]
        n_seg = wr.x[3, mask]

        if len(V_seg) < 10:
            continue

        d = trajectory_distance_to_manifold(V_seg, h_seg, n_seg,
                                            V_man, h_man, n_man)
        distances.append(d)
        eff_vals.append(ar.charge_efficiency)
        align_vals.append(ar.alignment_score)
        wf_types.append(ar.wf_type)

    distances = np.array(distances)
    eff_vals = np.array(eff_vals)
    align_vals = np.array(align_vals)

    if len(distances) < 5:
        print("  Too few data points for correlation analysis.")
        return

    # Correlations
    r_dist_eff, p_dist_eff = stats.pearsonr(distances, eff_vals)
    r_dist_align, p_dist_align = stats.pearsonr(distances, align_vals)

    print(f"  Distance vs Efficiency:  r={r_dist_eff:.3f} (p={p_dist_eff:.2e})")
    print(f"  Distance vs Alignment:   r={r_dist_align:.3f} (p={p_dist_align:.2e})")

    # ── Plot ─────────────────────────────────────────────────────────────
    WF_COLORS = {
        'square': '#1f77b4', 'gaussian': '#ff7f0e',
        'decaying_exponential': '#2ca02c', 'gaussian_sine': '#d62728',
        'triangular': '#9467bd', 'half_sine': '#8c564b',
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for wt in WAVEFORM_TYPES:
        mask = [t == wt for t in wf_types]
        if any(mask):
            c = WF_COLORS.get(wt, 'gray')
            axes[0].scatter(distances[mask], eff_vals[mask],
                          c=c, label=wt, alpha=0.6, s=30, edgecolors='k', lw=0.3)
            axes[1].scatter(distances[mask], align_vals[mask],
                          c=c, label=wt, alpha=0.6, s=30, edgecolors='k', lw=0.3)

    axes[0].set_xlabel('Avg distance to S0', fontsize=11)
    axes[0].set_ylabel('Charge efficiency (1/Q)', fontsize=11)
    axes[0].set_title(f'Manifold proximity vs Efficiency\nr={r_dist_eff:.3f}', fontsize=11)
    axes[0].legend(fontsize=7)
    axes[0].grid(True, alpha=0.3)

    axes[1].set_xlabel('Avg distance to S0', fontsize=11)
    axes[1].set_ylabel('Alignment score', fontsize=11)
    axes[1].set_title(f'Manifold proximity vs Alignment\nr={r_dist_align:.3f}', fontsize=11)
    axes[1].legend(fontsize=7)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'{out_dir}/plot6_slow_manifold.png', dpi=300)
    plt.close()
    print(f"  Saved {out_dir}/plot6_slow_manifold.png")

    # Save data
    np.savez(f'{out_dir}/slow_manifold_data.npz',
             distances=distances, eff_vals=eff_vals,
             align_vals=align_vals, wf_types=wf_types,
             V_man=V_man, h_man=h_man, n_man=n_man)


# ═══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("Computing critical manifold (standalone test)...")
    V_m, h_m, n_m = compute_critical_manifold(n_h=20, n_n=20)
    print(f"Found {len(V_m)} manifold points")
    print(f"V range: [{to_mV(min(V_m)):.1f}, {to_mV(max(V_m)):.1f}] mV")
