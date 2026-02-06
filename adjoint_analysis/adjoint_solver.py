"""
adjoint_solver.py — Backward adjoint equation integration for H-H system.

The adjoint equation:  dλ/dt = -J(x(t))ᵀ · λ(t)

Solved backward from T_ap (AP initiation) to T_stim (stimulation onset).
Uses time-reversal: s = T_ap - t, then dλ/ds = +J(x(T_ap - s))ᵀ · λ(s).
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d
from config import DT, PULSE_START
from hh_jacobian import jacobian


def solve_adjoint(forward_sol, ap_info, t_stim_start=None, dt=None,
                  method='RK45'):
    """Integrate the adjoint equation backward from AP peak to stim onset.

    Parameters
    ----------
    forward_sol : dict with 't' and 'x' (4, N) — from run_forward or run_forward_fast
    ap_info     : dict from detect_ap()
    t_stim_start : float — start of stimulation (s). Default: config.PULSE_START
    dt          : float — output time step (s). Default: config.DT

    Returns
    -------
    dict with 't_adj', 'lambda_adj' (4, N), 'T_ap', 'T_stim'
    """
    if t_stim_start is None:
        t_stim_start = PULSE_START
    if dt is None:
        dt = DT

    T_ap = ap_info['max_dvdt_t']

    if T_ap <= t_stim_start:
        raise ValueError(f"T_ap ({T_ap:.6f}) <= t_stim_start ({t_stim_start:.6f})")

    # Build interpolator for forward trajectory
    t_fwd = forward_sol['t']
    x_fwd = forward_sol['x']
    x_interp = interp1d(t_fwd, x_fwd, kind='linear', axis=1,
                        bounds_error=False, fill_value='extrapolate')

    # Time-reversed integration: s = T_ap - t
    s_span = (0.0, T_ap - t_stim_start)

    def adjoint_rhs(s, lam):
        t_real = T_ap - s
        x_at_t = x_interp(t_real).flatten()
        J = jacobian(x_at_t)
        return J.T @ lam

    lambda_0 = np.array([1.0, 0.0, 0.0, 0.0])

    # Build s_eval carefully: must be strictly within s_span
    s_end = s_span[1]
    if s_end < 2 * dt:
        # Span too short for meaningful adjoint analysis
        raise ValueError(f"Backward span too short: {s_end*1e3:.4f} ms")
    s_eval = np.arange(0.0, s_end, dt)
    if len(s_eval) == 0:
        s_eval = np.array([0.0, s_end])
    # Ensure last point doesn't exceed span
    s_eval = s_eval[s_eval <= s_end]
    if s_eval[-1] < s_end - dt * 0.5:
        s_eval = np.append(s_eval, s_end)

    sol = solve_ivp(
        fun=adjoint_rhs,
        t_span=s_span,
        y0=lambda_0,
        method=method,
        t_eval=s_eval,
        max_step=min(0.5e-3, s_end / 5.0),
        rtol=1e-6,
        atol=1e-8,
    )

    if not sol.success:
        raise RuntimeError(f"Adjoint integration failed: {sol.message}")

    t_adj = T_ap - sol.t[::-1]
    lambda_adj = sol.y[:, ::-1]

    return {
        't_adj':      t_adj,
        'lambda_adj': lambda_adj,
        'T_ap':       T_ap,
        'T_stim':     t_stim_start,
    }


if __name__ == "__main__":
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from config import to_mV, to_ms, X0
    from hh_forward import run_forward_fast, detect_ap

    amp = 5e-9
    pw = 1e-3
    t_start = PULSE_START - 1e-3
    t_end = PULSE_START + pw + 30e-3
    N = int(round((t_end - t_start) / DT)) + 1
    t_arr = t_start + np.arange(N) * DT
    I_arr = np.zeros(N)
    mask = (t_arr >= PULSE_START) & (t_arr <= PULSE_START + pw)
    I_arr[mask] = amp

    sol = run_forward_fast(I_arr, t_arr, x0=X0.copy())
    ap = detect_ap(sol)
    print(f"AP at t = {to_ms(ap['max_dvdt_t']):.2f} ms")

    adj = solve_adjoint(sol, ap, t_stim_start=PULSE_START)
    print(f"Adjoint: [{to_ms(adj['t_adj'][0]):.2f}, {to_ms(adj['t_adj'][-1]):.2f}] ms")
    print(f"λ(T_stim) = {adj['lambda_adj'][:, 0]}")
