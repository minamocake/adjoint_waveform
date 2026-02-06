"""
plot_results.py — Generate all visualisation figures for the adjoint analysis.

Plots:
  1. Alignment Score vs Charge Efficiency (main result)
  2. Time-resolved alignment profiles
  3. Adjoint component decomposition
  4. State-space trajectory comparison
  5. Waveform type comparison (box plot)
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats
from config import to_mV, to_ms, to_nA, WAVEFORM_TYPES


# Colour map for waveform types
WF_COLORS = {
    'square':               '#1f77b4',
    'gaussian':             '#ff7f0e',
    'decaying_exponential': '#2ca02c',
    'gaussian_sine':        '#d62728',
    'triangular':           '#9467bd',
    'half_sine':            '#8c564b',
}

def _color(wf_type):
    return WF_COLORS.get(wf_type, '#333333')


# ═══════════════════════════════════════════════════════════════════════════
# Plot 1: Alignment vs Efficiency (Main Result)
# ═══════════════════════════════════════════════════════════════════════════
def plot_alignment_vs_efficiency(align_results, save_path='results/plot1_alignment_vs_efficiency.png'):
    scores = np.array([a.alignment_score for a in align_results])
    cos_scores = np.array([a.cosine_similarity for a in align_results])
    effs   = np.array([a.charge_efficiency for a in align_results])
    types  = [a.wf_type for a in align_results]

    # Correlations
    r_pearson, p_pearson = stats.pearsonr(scores, effs)
    r_spearman, _ = stats.spearmanr(scores, effs)
    r_cos, p_cos = stats.pearsonr(cos_scores, effs)
    rho_cos, _ = stats.spearmanr(cos_scores, effs)

    # Log-space correlations
    pos_mask = (scores > 0) & (effs > 0)
    if np.sum(pos_mask) > 10:
        r_log, p_log = stats.pearsonr(np.log10(scores[pos_mask]), np.log10(effs[pos_mask]))
    else:
        r_log, p_log = 0, 1

    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    # Left: raw alignment score (linear)
    ax = axes[0]
    for wt in WAVEFORM_TYPES:
        mask = np.array([t == wt for t in types])
        if np.any(mask):
            ax.scatter(scores[mask], effs[mask],
                      c=_color(wt), label=wt, alpha=0.7, s=30, edgecolors='k', lw=0.3)
    ax.set_xlabel('Alignment Score A', fontsize=11)
    ax.set_ylabel('Charge Efficiency (1/Q)', fontsize=11)
    ax.set_title(f'Raw alignment (linear)\nr={r_pearson:.3f}, ρ={r_spearman:.3f}', fontsize=10)
    ax.legend(fontsize=7, loc='best')
    ax.grid(True, alpha=0.3)

    # Middle: raw alignment score (log-log)
    ax = axes[1]
    for wt in WAVEFORM_TYPES:
        mask = np.array([t == wt for t in types]) & pos_mask
        if np.any(mask):
            ax.scatter(scores[mask], effs[mask],
                      c=_color(wt), label=wt, alpha=0.7, s=30, edgecolors='k', lw=0.3)
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('Alignment Score A', fontsize=11)
    ax.set_ylabel('Charge Efficiency (1/Q)', fontsize=11)
    ax.set_title(f'Raw alignment (log-log)\nr(log)={r_log:.3f} (p={p_log:.1e})', fontsize=10)
    ax.legend(fontsize=7, loc='best')
    ax.grid(True, alpha=0.3, which='both')

    # Right: cosine similarity (main result — scale-invariant)
    ax = axes[2]
    for wt in WAVEFORM_TYPES:
        mask = np.array([t == wt for t in types])
        if np.any(mask):
            ax.scatter(cos_scores[mask], effs[mask],
                      c=_color(wt), label=wt, alpha=0.7, s=30, edgecolors='k', lw=0.3)
    # Trend line
    z = np.polyfit(cos_scores, effs, 1)
    x_line = np.linspace(min(cos_scores), max(cos_scores), 100)
    ax.plot(x_line, np.polyval(z, x_line), 'k--', alpha=0.5, lw=1)
    ax.set_xlabel('Cosine similarity cos(I, λ_V)', fontsize=11)
    ax.set_ylabel('Charge Efficiency (1/Q)', fontsize=11)
    ax.set_title(f'Scale-invariant alignment\nr={r_cos:.3f} (p={p_cos:.1e}), ρ={rho_cos:.3f}',
                 fontsize=10)
    ax.legend(fontsize=7, loc='best')
    ax.grid(True, alpha=0.3)

    plt.suptitle('Alignment Score vs Charge Efficiency', fontsize=13, y=1.02)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved {save_path}")
    print(f"    Pearson r (raw)    = {r_pearson:.4f}")
    print(f"    Pearson r (log)    = {r_log:.4f}")
    print(f"    Spearman ρ (raw)   = {r_spearman:.4f}")
    print(f"    Pearson r (cosine) = {r_cos:.4f}")
    print(f"    Spearman ρ (cosine)= {rho_cos:.4f}")
    return r_pearson, r_spearman


# ═══════════════════════════════════════════════════════════════════════════
# Plot 2: Time-resolved alignment profiles
# ═══════════════════════════════════════════════════════════════════════════
def plot_time_resolved(align_results, save_path='results/plot2_time_resolved.png'):
    """For most and least efficient waveform of each type, show time profiles."""
    # Group by type
    by_type = {}
    for a in align_results:
        by_type.setdefault(a.wf_type, []).append(a)

    types_with_data = [wt for wt in WAVEFORM_TYPES if wt in by_type and len(by_type[wt]) >= 2]

    if not types_with_data:
        print("  Not enough data for time-resolved plot")
        return

    n_types = min(len(types_with_data), 4)  # limit to 4 types
    fig, axes = plt.subplots(n_types, 3, figsize=(14, 3.5 * n_types), squeeze=False)

    for row, wt in enumerate(types_with_data[:n_types]):
        group = sorted(by_type[wt], key=lambda a: a.charge_efficiency)
        worst = group[0]
        best  = group[-1]

        for ar, style, label in [(best, '-', 'Most efficient'), (worst, '--', 'Least efficient')]:
            t_ms = to_ms(ar.t_window)

            axes[row, 0].plot(t_ms, to_nA(ar.I_stim_window), style, color=_color(wt), lw=1.5)
            ax0_twin = axes[row, 0].twinx()
            ax0_twin.plot(t_ms, to_mV(ar.V_window), style, color='gray', lw=0.8, alpha=0.6)
            ax0_twin.set_ylabel('V (mV)', color='gray', fontsize=8)

            axes[row, 1].plot(t_ms, ar.lambda_V, style, color=_color(wt), lw=1.5, label=label)
            axes[row, 2].plot(t_ms, ar.instantaneous_alignment, style,
                            color=_color(wt), lw=1.5, label=label)

        axes[row, 0].set_ylabel(f'{wt}\nI (nA)', fontsize=9)
        axes[row, 1].set_ylabel('λ_V', fontsize=9)
        axes[row, 2].set_ylabel('λ_V · I / |I|', fontsize=9)
        axes[row, 1].legend(fontsize=7)

    for j in range(3):
        axes[-1, j].set_xlabel('Time (ms)', fontsize=9)
    axes[0, 0].set_title('I_stim(t) & V(t)', fontsize=10)
    axes[0, 1].set_title('λ_V(t)', fontsize=10)
    axes[0, 2].set_title('Instantaneous alignment', fontsize=10)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"  Saved {save_path}")


# ═══════════════════════════════════════════════════════════════════════════
# Plot 3: Adjoint component decomposition
# ═══════════════════════════════════════════════════════════════════════════
def plot_adjoint_components(align_results, save_path='results/plot3_adjoint_components.png'):
    """Show λ_V, λ_m, λ_h, λ_n for a representative efficient waveform."""
    if not align_results:
        return

    # Pick the most charge-efficient waveform
    best = max(align_results, key=lambda a: a.charge_efficiency)
    t_ms = to_ms(best.t_window)

    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

    # Top: all four adjoint components
    axes[0].plot(t_ms, best.lambda_V, 'b-',  lw=1.5, label='λ_V (voltage)')
    axes[0].plot(t_ms, best.lambda_m, 'r-',  lw=1.5, label='λ_m (Na activation)')
    axes[0].plot(t_ms, best.lambda_h, 'g-',  lw=1.5, label='λ_h (Na inactivation)')
    axes[0].plot(t_ms, best.lambda_n, 'm-',  lw=1.5, label='λ_n (K activation)')
    axes[0].set_ylabel('Adjoint component', fontsize=11)
    axes[0].set_title(f'Adjoint decomposition — {best.wf_type} '
                      f'(A={best.alignment_score:.3f}, eff={best.charge_efficiency:.2e})',
                      fontsize=11)
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    # Bottom: I_stim and V
    ax_I = axes[1]
    ax_I.plot(t_ms, to_nA(best.I_stim_window), 'r-', lw=1.5, label='I_stim')
    ax_I.set_ylabel('I (nA)', color='r', fontsize=11)
    ax_I.set_xlabel('Time (ms)', fontsize=11)
    ax_V = ax_I.twinx()
    ax_V.plot(t_ms, to_mV(best.V_window), 'k-', lw=1, alpha=0.6, label='V')
    ax_V.set_ylabel('V (mV)', fontsize=11)
    ax_I.legend(loc='upper left', fontsize=9)
    ax_V.legend(loc='upper right', fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"  Saved {save_path}")


# ═══════════════════════════════════════════════════════════════════════════
# Plot 4: State-space trajectory comparison
# ═══════════════════════════════════════════════════════════════════════════
def plot_state_space(align_results, waveform_results,
                     save_path='results/plot4_state_space.png'):
    """3D (V, m, h) trajectories colored by alignment score."""
    if not align_results:
        return

    scores = [a.alignment_score for a in align_results]
    s_min, s_max = min(scores), max(scores)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    cmap = plt.cm.RdYlGn
    for ar in align_results:
        wr = waveform_results[ar.wf_index]
        V_mV = to_mV(wr.x[0])
        m_val = wr.x[1]
        h_val = wr.x[2]

        # Restrict to stimulation + AP region
        t = wr.t
        mask = (t >= ar.T_stim) & (t <= ar.T_ap + 5e-3)

        norm_score = (ar.alignment_score - s_min) / max(s_max - s_min, 1e-10)
        color = cmap(norm_score)

        ax.plot(V_mV[mask], m_val[mask], h_val[mask],
                color=color, alpha=0.3, lw=0.5)

    ax.set_xlabel('V (mV)', fontsize=10)
    ax.set_ylabel('m', fontsize=10)
    ax.set_zlabel('h', fontsize=10)
    ax.set_title('State-space trajectories (V, m, h)\nColor: alignment score (red=low, green=high)',
                fontsize=11)

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap,
                                norm=plt.Normalize(vmin=s_min, vmax=s_max))
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label='Alignment score', shrink=0.6)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"  Saved {save_path}")


# ═══════════════════════════════════════════════════════════════════════════
# Plot 5: Waveform type comparison (box plot)
# ═══════════════════════════════════════════════════════════════════════════
def plot_type_comparison(align_results, save_path='results/plot5_type_boxplot.png'):
    by_type = {}
    for a in align_results:
        by_type.setdefault(a.wf_type, []).append(a.alignment_score)

    types_present = [wt for wt in WAVEFORM_TYPES if wt in by_type]
    data = [by_type[wt] for wt in types_present]
    colors = [_color(wt) for wt in types_present]

    fig, ax = plt.subplots(figsize=(10, 5))
    bp = ax.boxplot(data, labels=types_present, patch_artist=True, widths=0.6)
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    ax.set_ylabel('Alignment Score', fontsize=12)
    ax.set_title('Alignment Score by Waveform Type', fontsize=12)
    ax.grid(True, axis='y', alpha=0.3)
    plt.xticks(rotation=20, ha='right')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"  Saved {save_path}")


# ═══════════════════════════════════════════════════════════════════════════
# Master plot function
# ═══════════════════════════════════════════════════════════════════════════
def generate_all_plots(align_results, waveform_results, out_dir='results'):
    """Generate all 5 plots and save to out_dir."""
    print("\nGenerating plots...")

    r_p, r_s = plot_alignment_vs_efficiency(
        align_results, f'{out_dir}/plot1_alignment_vs_efficiency.png')

    plot_time_resolved(
        align_results, f'{out_dir}/plot2_time_resolved.png')

    plot_adjoint_components(
        align_results, f'{out_dir}/plot3_adjoint_components.png')

    plot_state_space(
        align_results, waveform_results, f'{out_dir}/plot4_state_space.png')

    plot_type_comparison(
        align_results, f'{out_dir}/plot5_type_boxplot.png')

    print(f"\nCorrelation summary:")
    print(f"  Pearson  r = {r_p:.4f}")
    print(f"  Spearman ρ = {r_s:.4f}")

    return r_p, r_s
