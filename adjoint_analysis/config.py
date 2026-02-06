"""
config.py — Shared parameters and constants for H-H adjoint sensitivity analysis.

All internal computations use SI base units (V, s, A, S, F, m²).
Conversion helpers provided for display (mV, ms, nA).
"""

import numpy as np

# ── Physical constants (SI) ──────────────────────────────────────────────
AREA_UM2 = 20000                       # µm²
AREA_CM2 = AREA_UM2 * 1e-8            # cm²
AREA     = AREA_UM2 * 1e-12           # m²

CM   = 1e-6  * AREA_CM2   # 1 µF/cm² × Area  → F  = 2e-10 F
G_NA = 100e-3 * AREA_CM2  # 100 mS/cm² × Area → S  = 2e-5  S
G_K  = 30e-3  * AREA_CM2  # 30 mS/cm² × Area  → S  = 6e-6  S
G_L  = 5e-5   * AREA_CM2  # 0.05 mS/cm² × Area → S = 1e-8  S

E_NA =  50e-3   # V
E_K  = -90e-3   # V
E_L  = -65e-3   # V

# ── Initial conditions (steady state at V = -65 mV) ─────────────────────
V0 = -65e-3
M0 = 0.0529
H0 = 0.5961
N0 = 0.3177
X0 = np.array([V0, M0, H0, N0])

# ── Simulation parameters ────────────────────────────────────────────────
DT          = 0.01e-3     # s
T_TOTAL     = 200e-3      # s
PULSE_START = 150e-3      # s  (matches Brian2 code)

# ── AP detection ─────────────────────────────────────────────────────────
AP_V_THRESHOLD    = -20e-3   # V must exceed -20 mV
AP_DVDT_THRESHOLD = 10.0     # dV/dt > 10 V/s

# ── Waveform grid sweep ranges ───────────────────────────────────────────
N_AMP    = 10
N_PW     = 10
N_FREQ   = 5
AMP_MIN  = 0.5e-9    # A
AMP_MAX  = 15e-9     # A
PW_MIN   = 0.1e-3    # s
PW_MAX   = 15e-3     # s
FREQ_MIN = 50.0      # Hz
FREQ_MAX = 500.0     # Hz

WAVEFORM_TYPES = ['square', 'gaussian', 'decaying_exponential',
                  'gaussian_sine', 'triangular', 'half_sine']

# ── Unit conversion helpers ──────────────────────────────────────────────
def to_mV(v):  return np.asarray(v) * 1e3
def to_ms(t):  return np.asarray(t) * 1e3
def to_nA(i):  return np.asarray(i) * 1e9
def from_mV(v): return np.asarray(v) * 1e-3
def from_ms(t): return np.asarray(t) * 1e-3
def from_nA(i): return np.asarray(i) * 1e-9


if __name__ == "__main__":
    print("H-H Adjoint Analysis Configuration")
    print(f"  Area   = {AREA_UM2} µm²  ({AREA_CM2:.4e} cm²)")
    print(f"  Cm     = {CM:.4e} F   ({CM*1e12:.2f} pF)")
    print(f"  g_Na   = {G_NA:.4e} S   ({G_NA*1e6:.1f} µS)")
    print(f"  g_K    = {G_K:.4e} S    ({G_K*1e6:.1f} µS)")
    print(f"  g_L    = {G_L:.4e} S    ({G_L*1e9:.1f} nS)")
    print(f"  E_Na   = {to_mV(E_NA):.0f} mV")
    print(f"  E_K    = {to_mV(E_K):.0f} mV")
    print(f"  E_L    = {to_mV(E_L):.0f} mV")
    print(f"  dt     = {to_ms(DT):.4f} ms")
    print(f"  T_tot  = {to_ms(T_TOTAL):.0f} ms")
