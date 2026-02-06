"""
waveform_library.py — Systematic grid sweep of monophasic cathodic waveforms.

Uses fast fixed-step RK4 integrator. Only simulates around the pulse window
(1 ms before pulse to 30 ms after) to avoid wasting time on resting state.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional
from config import (DT, T_TOTAL, PULSE_START, X0, N_AMP, N_PW, N_FREQ,
                    AMP_MIN, AMP_MAX, PW_MIN, PW_MAX, FREQ_MIN, FREQ_MAX,
                    WAVEFORM_TYPES, AP_V_THRESHOLD, to_mV, to_ms, to_nA)
from hh_forward import run_forward_fast, detect_ap


# ═══════════════════════════════════════════════════════════════════════════
# Waveform generation
# ═══════════════════════════════════════════════════════════════════════════
# Simulation window: start 1ms before pulse, run until 30ms after pulse end
SIM_PRE  = 1e-3    # 1 ms before pulse onset
SIM_POST = 30e-3   # 30 ms after pulse end (enough for AP to complete)


def generate_waveform_array(t_array, wf_type, amplitude, pulse_width,
                            t_stim_start, sin_frequency=None):
    """Generate stimulus array on the given time grid."""
    I = np.zeros_like(t_array)
    t_end = t_stim_start + pulse_width
    mask = (t_array >= t_stim_start) & (t_array <= t_end)
    t_local = t_array[mask] - t_stim_start
    pw = pulse_width

    if not np.any(mask) or pw <= 0:
        return I

    if wf_type == 'square':
        I[mask] = amplitude

    elif wf_type == 'gaussian':
        center = pw / 2.0
        sigma = pw / 6.0
        I[mask] = amplitude * np.exp(-0.5 * ((t_local - center) / sigma) ** 2)

    elif wf_type == 'decaying_exponential':
        tau = pw / 3.0
        I[mask] = amplitude * np.exp(-t_local / tau)

    elif wf_type == 'gaussian_sine':
        if sin_frequency is None:
            sin_frequency = 100.0
        center = pw / 2.0
        sigma = pw / 4.0
        gauss = np.exp(-0.5 * ((t_local - center) / sigma) ** 2)
        # Use amplitude-modulated rectified sine: always positive (cathodic)
        sine_rect = np.abs(np.sin(2.0 * np.pi * sin_frequency * t_local))
        I[mask] = amplitude * gauss * sine_rect

    elif wf_type == 'triangular':
        center = pw / 2.0
        I[mask] = amplitude * (1.0 - np.abs(t_local - center) / center)

    elif wf_type == 'half_sine':
        I[mask] = amplitude * np.sin(np.pi * t_local / pw)

    return I


# ═══════════════════════════════════════════════════════════════════════════
# Result container
# ═══════════════════════════════════════════════════════════════════════════
@dataclass
class WaveformResult:
    wf_type: str
    amplitude: float
    pulse_width: float
    sin_frequency: Optional[float]
    ap_occurred: bool
    total_charge: float
    charge_efficiency: float
    peak_V: float
    max_dvdt: float
    max_dvdt_t: float
    t: np.ndarray = field(repr=False)
    x: np.ndarray = field(repr=False)
    I_stim: np.ndarray = field(repr=False)


# ═══════════════════════════════════════════════════════════════════════════
# Grid sweep
# ═══════════════════════════════════════════════════════════════════════════
def run_grid_sweep(wf_types=None, n_amp=None, n_pw=None, n_freq=None,
                   verbose=True):
    if wf_types is None:
        wf_types = WAVEFORM_TYPES
    if n_amp is None:
        n_amp = N_AMP
    if n_pw is None:
        n_pw = N_PW
    if n_freq is None:
        n_freq = N_FREQ

    amplitudes   = np.linspace(AMP_MIN, AMP_MAX, n_amp)
    pulse_widths = np.linspace(PW_MIN, PW_MAX, n_pw)
    frequencies  = np.linspace(FREQ_MIN, FREQ_MAX, n_freq)

    results = []
    total = 0
    ap_count = 0

    for wf_type in wf_types:
        freq_list = frequencies if wf_type == 'gaussian_sine' else [None]

        for amp in amplitudes:
            for pw in pulse_widths:
                for freq in freq_list:
                    total += 1

                    # Build time array around the pulse
                    t_sim_start = PULSE_START - SIM_PRE
                    t_sim_end   = PULSE_START + pw + SIM_POST
                    N_pts = int(round((t_sim_end - t_sim_start) / DT)) + 1
                    t_array = t_sim_start + np.arange(N_pts) * DT

                    I_wf = generate_waveform_array(t_array, wf_type, amp, pw,
                                                   PULSE_START, freq)

                    try:
                        sol = run_forward_fast(I_wf, t_array, x0=X0.copy(), dt=DT)
                        ap_info = detect_ap(sol)
                    except Exception:
                        continue

                    # Total charge over stimulation phase
                    total_charge = np.sum(np.abs(I_wf)) * DT

                    wr = WaveformResult(
                        wf_type=wf_type,
                        amplitude=amp,
                        pulse_width=pw,
                        sin_frequency=freq,
                        ap_occurred=ap_info['ap_occurred'],
                        total_charge=total_charge,
                        charge_efficiency=(1.0 / total_charge if
                                           ap_info['ap_occurred'] and total_charge > 0
                                           else 0.0),
                        peak_V=ap_info['peak_V'],
                        max_dvdt=ap_info['max_dvdt'],
                        max_dvdt_t=ap_info['max_dvdt_t'],
                        t=sol['t'],
                        x=sol['x'],
                        I_stim=I_wf,
                    )
                    results.append(wr)
                    if wr.ap_occurred:
                        ap_count += 1

                    if verbose and total % 100 == 0:
                        print(f"  [{total} waveforms tested, {ap_count} APs]")

    if verbose:
        print(f"\nGrid sweep complete: {total} total, {ap_count} APs")

    return results


if __name__ == "__main__":
    print("Running small test grid (3×3)...")
    res = run_grid_sweep(wf_types=['square', 'gaussian'], n_amp=3, n_pw=3)
    for r in res:
        if r.ap_occurred:
            print(f"  {r.wf_type:20s} amp={to_nA(r.amplitude):.1f} nA  "
                  f"pw={to_ms(r.pulse_width):.1f} ms  "
                  f"Q={r.total_charge*1e12:.1f} pC  eff={r.charge_efficiency:.2e}")
