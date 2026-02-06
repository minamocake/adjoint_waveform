"""
hh_forward.py — Forward Hodgkin-Huxley simulation.

Provides both:
  - Fast fixed-step RK4 (for grid sweeps — array-based stimulus)
  - scipy.integrate.solve_ivp wrapper (for adjoint — needs dense_output)

State vector:  x = [V, m, h, n]
All quantities in SI units (V, s, A, S, F).
"""

import numpy as np
from scipy.integrate import solve_ivp
from config import (CM, G_NA, G_K, G_L, E_NA, E_K, E_L,
                    X0, DT, T_TOTAL, PULSE_START,
                    AP_V_THRESHOLD, AP_DVDT_THRESHOLD,
                    to_mV, to_ms)


# ═══════════════════════════════════════════════════════════════════════════
# Rate functions  (V in volts → rates in 1/s)
# ═══════════════════════════════════════════════════════════════════════════
def _safe_linexp(V_shift, k):
    """Compute V_shift / (1 - exp(-V_shift/k)) safely.

    When V_shift → 0 the expression is indeterminate; L'Hôpital gives k.
    Works with both scalar and array inputs.
    """
    scalar = np.isscalar(V_shift)
    x = np.atleast_1d(np.float64(V_shift)) / k
    v = np.atleast_1d(np.float64(V_shift))
    out = np.empty_like(x)
    safe = np.abs(x) > 1e-7
    if np.any(safe):
        out[safe] = v[safe] / (1.0 - np.exp(-x[safe]))
    if np.any(~safe):
        xs = x[~safe]
        out[~safe] = k * (1.0 + xs / 2.0 + xs**2 / 12.0)
    return float(out[0]) if scalar else out


def alpha_m(V):
    V_mV = np.float64(V) * 1e3
    return 1e3 * 0.1 * _safe_linexp(V_mV + 40.0, 10.0)

def beta_m(V):
    V_mV = np.float64(V) * 1e3
    return 1e3 * 4.0 * np.exp(-(V_mV + 65.0) / 18.0)

def alpha_h(V):
    V_mV = np.float64(V) * 1e3
    return 1e3 * 0.07 * np.exp(-(V_mV + 65.0) / 20.0)

def beta_h(V):
    V_mV = np.float64(V) * 1e3
    return 1e3 * 1.0 / (1.0 + np.exp(-(V_mV + 35.0) / 10.0))

def alpha_n(V):
    V_mV = np.float64(V) * 1e3
    return 1e3 * 0.01 * _safe_linexp(V_mV + 55.0, 10.0)

def beta_n(V):
    V_mV = np.float64(V) * 1e3
    return 1e3 * 0.125 * np.exp(-(V_mV + 65.0) / 80.0)


# Steady-state helpers
def m_inf(V): am = alpha_m(V); return am / (am + beta_m(V))
def h_inf(V): ah = alpha_h(V); return ah / (ah + beta_h(V))
def n_inf(V): an = alpha_n(V); return an / (an + beta_n(V))


# ═══════════════════════════════════════════════════════════════════════════
# H-H ODE right-hand side (scalar)
# ═══════════════════════════════════════════════════════════════════════════
def hh_rhs(t, x, I_func=None):
    """dx/dt = f(x, t).  For use with solve_ivp or Jacobian validation."""
    V, m, h, n = x
    I_stim = 0.0 if I_func is None else I_func(t)
    I_Na = G_NA * m**3 * h * (E_NA - V)
    I_K  = G_K  * n**4 * (E_K - V)
    I_L  = G_L  * (E_L - V)
    dVdt = (I_L + I_Na + I_K + I_stim) / CM
    dmdt = alpha_m(V) * (1.0 - m) - beta_m(V) * m
    dhdt = alpha_h(V) * (1.0 - h) - beta_h(V) * h
    dndt = alpha_n(V) * (1.0 - n) - beta_n(V) * n
    return np.array([dVdt, dmdt, dhdt, dndt])


def _hh_deriv_inline(V, m, h, n, I_stim):
    """Inline H-H derivatives — no function-call overhead for rate funcs."""
    V_mV = V * 1e3

    # α_m, β_m
    x_m = (V_mV + 40.0) / 10.0
    if abs(x_m) > 1e-7:
        am = 1e3 * 0.1 * (V_mV + 40.0) / (1.0 - np.exp(-x_m))
    else:
        am = 1e3 * 0.1 * 10.0 * (1.0 + x_m / 2.0 + x_m * x_m / 12.0)
    bm = 1e3 * 4.0 * np.exp(-(V_mV + 65.0) / 18.0)

    # α_h, β_h
    ah = 1e3 * 0.07 * np.exp(-(V_mV + 65.0) / 20.0)
    bh = 1e3 / (1.0 + np.exp(-(V_mV + 35.0) / 10.0))

    # α_n, β_n
    x_n = (V_mV + 55.0) / 10.0
    if abs(x_n) > 1e-7:
        an = 1e3 * 0.01 * (V_mV + 55.0) / (1.0 - np.exp(-x_n))
    else:
        an = 1e3 * 0.01 * 10.0 * (1.0 + x_n / 2.0 + x_n * x_n / 12.0)
    bn = 1e3 * 0.125 * np.exp(-(V_mV + 65.0) / 80.0)

    dVdt = (G_L * (E_L - V) + G_NA * m*m*m * h * (E_NA - V)
            + G_K * n*n*n*n * (E_K - V) + I_stim) / CM
    dmdt = am * (1.0 - m) - bm * m
    dhdt = ah * (1.0 - h) - bh * h
    dndt = an * (1.0 - n) - bn * n
    return dVdt, dmdt, dhdt, dndt


# ═══════════════════════════════════════════════════════════════════════════
# Fast fixed-step RK4 (for grid sweeps)
# ═══════════════════════════════════════════════════════════════════════════
def run_forward_fast(I_array, t_array=None, x0=None, dt=None):
    """Fast fixed-step RK4 integration with pre-computed stimulus array.

    Parameters
    ----------
    I_array : 1-D array — stimulus current at each time step (A).
    t_array : 1-D array — time points (s). If None, constructed from len(I_array) and dt.
    x0      : initial state. Default: config.X0
    dt      : time step (s). Default: config.DT

    Returns
    -------
    dict with 't', 'x' (4, N), 'V', 'm', 'h', 'n'
    """
    if x0 is None:
        x0 = X0.copy()
    if dt is None:
        dt = DT
    N = len(I_array)
    if t_array is None:
        t_array = np.arange(N) * dt

    x = np.zeros((4, N))
    x[:, 0] = x0
    h_step = dt

    for i in range(N - 1):
        V, m, h, n = x[:, i]
        I_now = I_array[i]

        # RK4
        k1 = _hh_deriv_inline(V, m, h, n, I_now)

        V2 = V + 0.5 * h_step * k1[0]
        m2 = m + 0.5 * h_step * k1[1]
        h2 = h + 0.5 * h_step * k1[2]
        n2 = n + 0.5 * h_step * k1[3]
        # Use same I for midpoint (piecewise-constant stimulus)
        k2 = _hh_deriv_inline(V2, m2, h2, n2, I_now)

        V3 = V + 0.5 * h_step * k2[0]
        m3 = m + 0.5 * h_step * k2[1]
        h3 = h + 0.5 * h_step * k2[2]
        n3 = n + 0.5 * h_step * k2[3]
        k3 = _hh_deriv_inline(V3, m3, h3, n3, I_now)

        V4 = V + h_step * k3[0]
        m4 = m + h_step * k3[1]
        h4 = h + h_step * k3[2]
        n4 = n + h_step * k3[3]
        I_next = I_array[min(i + 1, N - 1)]
        k4 = _hh_deriv_inline(V4, m4, h4, n4, I_next)

        x[0, i+1] = V + (h_step / 6.0) * (k1[0] + 2*k2[0] + 2*k3[0] + k4[0])
        x[1, i+1] = m + (h_step / 6.0) * (k1[1] + 2*k2[1] + 2*k3[1] + k4[1])
        x[2, i+1] = h + (h_step / 6.0) * (k1[2] + 2*k2[2] + 2*k3[2] + k4[2])
        x[3, i+1] = n + (h_step / 6.0) * (k1[3] + 2*k2[3] + 2*k3[3] + k4[3])

        # Clamp gating variables to [0, 1]
        x[1:, i+1] = np.clip(x[1:, i+1], 0.0, 1.0)

    return {
        't': t_array,
        'x': x,
        'V': x[0],
        'm': x[1],
        'h': x[2],
        'n': x[3],
    }


# ═══════════════════════════════════════════════════════════════════════════
# solve_ivp wrapper (for adjoint — needs dense_output / interpolation)
# ═══════════════════════════════════════════════════════════════════════════
def run_forward(I_func=None, x0=None, t_span=None, dt=None,
                dense_output=True, method='RK45', max_step=None):
    """Run forward H-H simulation via solve_ivp.

    For adjoint integration, use this (not fast RK4) since we need dense_output.
    """
    if x0 is None:
        x0 = X0.copy()
    if t_span is None:
        t_span = (0.0, T_TOTAL)
    if dt is None:
        dt = DT
    if max_step is None:
        max_step = 0.1e-3   # 0.1 ms — large enough for speed, small for accuracy

    t_eval = np.arange(t_span[0], t_span[1] + dt * 0.5, dt)

    sol = solve_ivp(
        fun=lambda t, x: hh_rhs(t, x, I_func),
        t_span=t_span,
        y0=x0,
        method=method,
        t_eval=t_eval,
        dense_output=dense_output,
        max_step=max_step,
        rtol=1e-8,
        atol=1e-10,
    )

    if not sol.success:
        raise RuntimeError(f"solve_ivp failed: {sol.message}")

    return {
        't': sol.t,
        'x': sol.y,
        'V': sol.y[0],
        'm': sol.y[1],
        'h': sol.y[2],
        'n': sol.y[3],
        'sol_obj': sol,
    }


# ═══════════════════════════════════════════════════════════════════════════
# AP detection
# ═══════════════════════════════════════════════════════════════════════════
def detect_ap(sol):
    """Detect action potential in a forward simulation result."""
    V = sol['V']
    t = sol['t']
    dt = t[1] - t[0] if len(t) > 1 else DT

    dVdt = np.gradient(V, dt)

    peak_idx = np.argmax(V)
    peak_V   = V[peak_idx]
    peak_t   = t[peak_idx]

    max_dvdt_idx = np.argmax(dVdt)
    max_dvdt     = dVdt[max_dvdt_idx]
    max_dvdt_t   = t[max_dvdt_idx]

    ap_occurred = (peak_V > AP_V_THRESHOLD) and (max_dvdt > AP_DVDT_THRESHOLD)

    return {
        'ap_occurred':   ap_occurred,
        'peak_V':        peak_V,
        'peak_idx':      peak_idx,
        'peak_t':        peak_t,
        'max_dvdt':      max_dvdt,
        'max_dvdt_idx':  max_dvdt_idx,
        'max_dvdt_t':    max_dvdt_t,
    }


# ═══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    # Test fast RK4 with square pulse
    N = int(T_TOTAL / DT) + 1
    t_arr = np.arange(N) * DT
    I_arr = np.zeros(N)
    amp, pw = 5e-9, 1e-3
    mask = (t_arr >= PULSE_START) & (t_arr <= PULSE_START + pw)
    I_arr[mask] = amp

    sol = run_forward_fast(I_arr, t_arr)
    ap = detect_ap(sol)
    print(f"AP occurred:  {ap['ap_occurred']}")
    print(f"Peak V:       {to_mV(ap['peak_V']):.1f} mV")
    print(f"Max dV/dt:    {ap['max_dvdt']:.0f} V/s")
