"""
hh_jacobian.py — Analytical 4×4 Jacobian of the H-H system + finite-difference validation.

J = ∂f/∂x  where f = [f_V, f_m, f_h, f_n] and x = [V, m, h, n].

All computations in SI units (V, s, A, S, F).
"""

import numpy as np
from config import CM, G_NA, G_K, G_L, E_NA, E_K, E_L, X0
from hh_forward import (alpha_m, beta_m, alpha_h, beta_h, alpha_n, beta_n,
                         hh_rhs, _safe_linexp)


# ═══════════════════════════════════════════════════════════════════════════
# Derivatives of rate functions w.r.t. V  (V in volts → 1/(s·V))
# ═══════════════════════════════════════════════════════════════════════════

def _d_safe_linexp(V_shift, k):
    """Derivative of V_shift/(1-exp(-V_shift/k)) w.r.t. V_shift.

    d/dv [v/(1-exp(-v/k))] = [(1-exp(-v/k)) - (v/k)*exp(-v/k)] / (1-exp(-v/k))²
    At v=0: limit = 1/2.
    Works with both scalar and array inputs.
    """
    scalar = np.isscalar(V_shift)
    x = np.atleast_1d(np.float64(V_shift)) / k
    safe = np.abs(x) > 1e-7
    x_s = np.where(safe, x, 1.0)  # avoid 0/0 in exp

    e_neg_x = np.exp(-x_s)
    denom = (1.0 - e_neg_x)**2
    numer = (1.0 - e_neg_x) - x_s * e_neg_x

    # Taylor: f ≈ k + v/2 + v²/(12k), so df/dv ≈ 1/2 + x/6
    result = np.where(safe,
                      numer / np.where(denom > 0, denom, 1.0),
                      0.5 + x / 6.0)
    return float(result.flat[0]) if scalar else result


def dalpha_m_dV(V):
    """dα_m/dV in 1/(s·V)."""
    V_mV = np.float64(V) * 1e3
    # α_m = 1e3 * 0.1 * _safe_linexp(V_mV+40, 10)
    # dα_m/dV = 1e3 * 0.1 * d_safe_linexp(V_mV+40, 10) * dV_mV/dV
    #         = 1e3 * 0.1 * d_safe_linexp(...) * 1e3
    #         = 1e5 * d_safe_linexp(V_mV+40, 10)  (wait, factor 0.1)
    #         = 1e6 * 0.1 * d_safe_linexp(V_mV+40, 10)
    return 1e6 * 0.1 * _d_safe_linexp(V_mV + 40.0, 10.0)


def dbeta_m_dV(V):
    """dβ_m/dV in 1/(s·V)."""
    V_mV = np.float64(V) * 1e3
    # β_m = 4e3 * exp(-(V_mV+65)/18)
    # dβ_m/dV = 4e3 * (-1/18) * exp(...) * 1e3 = -4e6/18 * exp(...)
    return -4e6 / 18.0 * np.exp(-(V_mV + 65.0) / 18.0)


def dalpha_h_dV(V):
    V_mV = np.float64(V) * 1e3
    # α_h = 70 * exp(-(V_mV+65)/20)
    # dα_h/dV = 70 * (-1/20) * exp(...) * 1e3 = -70e3/20 * exp(...)
    return -70e3 / 20.0 * np.exp(-(V_mV + 65.0) / 20.0)


def dbeta_h_dV(V):
    V_mV = np.float64(V) * 1e3
    # β_h = 1e3 / (1 + exp(-(V_mV+35)/10))
    # Let s = 1/(1+exp(-u)), u = (V_mV+35)/10
    # ds/du = s*(1-s)
    # dβ_h/dV = 1e3 * ds/du * du/dV_mV * dV_mV/dV
    #         = 1e3 * s*(1-s) * (1/10) * 1e3
    u = (V_mV + 35.0) / 10.0
    s = 1.0 / (1.0 + np.exp(-u))
    return 1e5 * s * (1.0 - s)


def dalpha_n_dV(V):
    V_mV = np.float64(V) * 1e3
    # α_n = 1e3 * 0.01 * _safe_linexp(V_mV+55, 10)
    # dα_n/dV = 1e3 * 0.01 * d_safe_linexp(V_mV+55, 10) * 1e3
    #         = 1e4 * d_safe_linexp(V_mV+55, 10)  (wait 0.01)
    #         = 1e6 * 0.01 * d_safe_linexp(V_mV+55, 10)
    return 1e6 * 0.01 * _d_safe_linexp(V_mV + 55.0, 10.0)


def dbeta_n_dV(V):
    V_mV = np.float64(V) * 1e3
    # β_n = 125 * exp(-(V_mV+65)/80)
    # dβ_n/dV = 125 * (-1/80) * exp(...) * 1e3 = -125e3/80 * exp(...)
    return -125e3 / 80.0 * np.exp(-(V_mV + 65.0) / 80.0)


# ═══════════════════════════════════════════════════════════════════════════
# Full 4×4 Jacobian
# ═══════════════════════════════════════════════════════════════════════════

def jacobian(x):
    """Compute 4×4 Jacobian J = ∂f/∂x at state x = [V, m, h, n].

    Returns J[i,j] = ∂f_i/∂x_j  (row = equation, col = state variable).
    """
    V, m, h, n = x
    J = np.zeros((4, 4))

    # ── Row 0: ∂f_V / ∂{V, m, h, n} ─────────────────────────────────────
    J[0, 0] = (-G_L - G_NA * m**3 * h - G_K * n**4) / CM
    J[0, 1] = G_NA * 3.0 * m**2 * h * (E_NA - V) / CM
    J[0, 2] = G_NA * m**3 * (E_NA - V) / CM
    J[0, 3] = G_K * 4.0 * n**3 * (E_K - V) / CM

    # ── Row 1: ∂f_m / ∂{V, m} ────────────────────────────────────────────
    J[1, 0] = dalpha_m_dV(V) * (1.0 - m) - dbeta_m_dV(V) * m
    J[1, 1] = -(alpha_m(V) + beta_m(V))

    # ── Row 2: ∂f_h / ∂{V, h} ────────────────────────────────────────────
    J[2, 0] = dalpha_h_dV(V) * (1.0 - h) - dbeta_h_dV(V) * h
    J[2, 2] = -(alpha_h(V) + beta_h(V))

    # ── Row 3: ∂f_n / ∂{V, n} ────────────────────────────────────────────
    J[3, 0] = dalpha_n_dV(V) * (1.0 - n) - dbeta_n_dV(V) * n
    J[3, 3] = -(alpha_n(V) + beta_n(V))

    return J


# ═══════════════════════════════════════════════════════════════════════════
# Finite-difference validation
# ═══════════════════════════════════════════════════════════════════════════

def jacobian_fd(x, eps=1e-7):
    """Compute Jacobian by central finite differences."""
    f0 = hh_rhs(0, x)
    n_state = len(x)
    J_fd = np.zeros((n_state, n_state))
    for j in range(n_state):
        x_plus  = x.copy(); x_plus[j]  += eps
        x_minus = x.copy(); x_minus[j] -= eps
        J_fd[:, j] = (hh_rhs(0, x_plus) - hh_rhs(0, x_minus)) / (2.0 * eps)
    return J_fd


def validate_jacobian(test_points=None, eps=1e-7, tol=1e-5, verbose=True):
    """Compare analytical vs finite-difference Jacobian at multiple points.

    Returns True if all pass, False otherwise.
    """
    if test_points is None:
        test_points = [
            np.array([-65e-3, 0.0529, 0.5961, 0.3177]),   # rest
            np.array([-40e-3, 0.15,   0.50,   0.35]),      # near α_m singularity
            np.array([-55e-3, 0.10,   0.55,   0.32]),      # near α_n singularity
            np.array([  0e-3, 0.95,   0.05,   0.60]),      # depolarised
            np.array([-20e-3, 0.80,   0.10,   0.55]),      # mid-AP
            np.array([ 30e-3, 0.99,   0.01,   0.70]),      # AP peak region
        ]

    all_pass = True
    for i, x in enumerate(test_points):
        J_an = jacobian(x)
        J_fd = jacobian_fd(x, eps=eps)
        # Relative error: avoid division by tiny values
        denom = np.maximum(np.abs(J_an), np.abs(J_fd))
        denom = np.where(denom < 1e-12, 1.0, denom)
        rel_err = np.abs(J_an - J_fd) / denom
        max_rel = np.max(rel_err)
        passed = max_rel < tol

        if verbose:
            V_mV = x[0] * 1e3
            tag = "PASS" if passed else "FAIL"
            print(f"  Point {i} (V={V_mV:+.0f} mV): max_rel_error = {max_rel:.2e}  [{tag}]")
            if not passed:
                idx = np.unravel_index(np.argmax(rel_err), rel_err.shape)
                print(f"    Worst element J[{idx[0]},{idx[1]}]: "
                      f"analytical={J_an[idx]:.6e}, FD={J_fd[idx]:.6e}")

        if not passed:
            all_pass = False

    return all_pass


# ═══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 60)
    print("Jacobian validation: analytical vs finite-difference")
    print("=" * 60)
    ok = validate_jacobian()
    print(f"\nOverall: {'ALL PASS' if ok else 'SOME FAILED'}")
