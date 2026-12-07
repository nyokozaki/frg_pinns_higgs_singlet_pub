"""Local NumPy thermal integrals; see PINN JBJF_helper for cutoff conventions."""
import numpy as np

def J_Bnp(y2, deg=100, x_max=20.0, epsilon=1e-6, alpha=1.0, *, x_min=0.0, litim_boundary=False):
    y2 = np.asarray(y2)
    shape_orig = y2.shape
    y2_flat = y2.ravel()
    lower = np.broadcast_to(np.asarray(x_min, dtype=float), y2.shape).ravel()
    if np.any(~np.isfinite(lower)) or np.any(lower < 0) or not np.isfinite(x_max) or x_max <= 0:
        raise ValueError("Require finite x_min >= 0 and x_max > 0")
    lower = np.minimum(lower, x_max)

    # Gauss-Legendre quadrature nodes and weights
    t, w = np.polynomial.legendre.leggauss(deg)
    t = t.reshape(1, -1)
    w = w.reshape(1, -1)

    result = np.zeros_like(y2_flat, dtype=float)

    # build the positive/negative masks
    mask_pos = y2_flat >= 0
    mask_neg = ~mask_pos

    # ==========================================
    # Case 1: y2 >= 0 (integration range x_min to x_max)
    # ==========================================
    if np.any(mask_pos):
        y2_p = y2_flat[mask_pos].reshape(-1, 1)
        u_min, u_max = np.sqrt(lower[mask_pos, None]), np.sqrt(x_max)

        u = 0.5 * (u_max - u_min) * t + 0.5 * (u_max + u_min)
        weights_u = 0.5 * (u_max - u_min) * w

        x = u**2
        weights = weights_u * (2.0 * u)

        E2 = np.maximum(x**2 + y2_p, 1e-12)
        E = np.sqrt(E2)

        integrand = x**2 * np.log1p(-np.exp(-E))
        result[mask_pos] = np.sum(integrand * weights, axis=1)

    # ==========================================
    # Case 2: y2 < 0 (split the integration range in two)
    # ==========================================
    if np.any(mask_neg):
        y2_n = y2_flat[mask_neg].reshape(-1, 1)
        xc = np.sqrt(-y2_n) # the singular point where E=0

        # --- range 1: from x_min to xc - epsilon ---
        lo = lower[mask_neg, None]
        x_upper = np.maximum(lo, np.minimum(xc - epsilon, x_max))
        u_min1, u_max1 = np.sqrt(lo), np.sqrt(np.maximum(x_upper, 1e-30))

        u1 = 0.5 * (u_max1 - u_min1) * t + 0.5 * (u_max1 + u_min1)
        weights_u1 = 0.5 * (u_max1 - u_min1) * w
        x1 = u1**2
        weights1 = weights_u1 * (2.0 * u1)

        E2_1 = x1**2 + y2_n  # negative value
        abs_E = np.sqrt(np.maximum(-E2_1, 1e-12))

        # exact real part for bosons: 0.5 * ln(2(1 - cos|E|))
        val_B = np.maximum(2.0 * (1.0 - np.cos(abs_E)), 1e-12)
        integrand1 = x1**2 * 0.5 * np.log(val_B)
        int1 = np.where((x_upper > lo).ravel(), np.sum(integrand1 * weights1, axis=1), 0.0)

        # --- range 2: from xc + alpha*epsilon to x_max ---
        x_lower = np.maximum(lo, np.minimum(xc + alpha * epsilon, x_max))
        u_min2, u_max2 = np.sqrt(x_lower), np.sqrt(x_max)

        u2 = 0.5 * (u_max2 - u_min2) * t + 0.5 * (u_max2 + u_min2)
        weights_u2 = 0.5 * (u_max2 - u_min2) * w
        x2 = u2**2
        weights2 = weights_u2 * (2.0 * u2)

        E2_2 = np.maximum(x2**2 + y2_n, 1e-12)
        E2_real = np.sqrt(E2_2)

        integrand2 = x2**2 * np.log1p(-np.exp(-E2_real))
        int2 = np.sum(integrand2 * weights2, axis=1)

        # sum range 1 and range 2
        result[mask_neg] = int1 + int2

    if litim_boundary:
        result += _litim_boundary_np(y2_flat, lower, fermion=False)
        result = np.where(lower < x_max, result, 0.0)
    return result.reshape(shape_orig)


def J_Fnp(y2, deg=100, x_max=20.0, epsilon=1e-6, alpha=1.0, *, x_min=0.0, litim_boundary=False):
    y2 = np.asarray(y2)
    shape_orig = y2.shape
    y2_flat = y2.ravel()
    lower = np.broadcast_to(np.asarray(x_min, dtype=float), y2.shape).ravel()
    if np.any(~np.isfinite(lower)) or np.any(lower < 0) or not np.isfinite(x_max) or x_max <= 0:
        raise ValueError("Require finite x_min >= 0 and x_max > 0")
    lower = np.minimum(lower, x_max)

    t, w = np.polynomial.legendre.leggauss(deg)
    t = t.reshape(1, -1)
    w = w.reshape(1, -1)

    result = np.zeros_like(y2_flat, dtype=float)

    mask_pos = y2_flat >= 0
    mask_neg = ~mask_pos

    # ==========================================
    # Case 1: y2 >= 0
    # ==========================================
    if np.any(mask_pos):
        y2_p = y2_flat[mask_pos].reshape(-1, 1)
        u_min, u_max = np.sqrt(lower[mask_pos, None]), np.sqrt(x_max)

        u = 0.5 * (u_max - u_min) * t + 0.5 * (u_max + u_min)
        weights_u = 0.5 * (u_max - u_min) * w
        x = u**2
        weights = weights_u * (2.0 * u)

        E2 = np.maximum(x**2 + y2_p, 1e-12)
        E = np.sqrt(E2)

        integrand = x**2 * np.log1p(np.exp(-E))
        result[mask_pos] = np.sum(integrand * weights, axis=1)

    # ==========================================
    # Case 2: y2 < 0
    # ==========================================
    if np.any(mask_neg):
        y2_n = y2_flat[mask_neg].reshape(-1, 1)
        xc = np.sqrt(-y2_n)

        # --- range 1: from x_min to xc - epsilon ---
        lo = lower[mask_neg, None]
        x_upper = np.maximum(lo, np.minimum(xc - epsilon, x_max))
        u_min1, u_max1 = np.sqrt(lo), np.sqrt(np.maximum(x_upper, 1e-30))

        u1 = 0.5 * (u_max1 - u_min1) * t + 0.5 * (u_max1 + u_min1)
        weights_u1 = 0.5 * (u_max1 - u_min1) * w
        x1 = u1**2
        weights1 = weights_u1 * (2.0 * u1)

        E2_1 = x1**2 + y2_n
        abs_E = np.sqrt(np.maximum(-E2_1, 1e-12))

        # exact real part for fermions: 0.5 * ln(2(1 + cos|E|))
        val_F = np.maximum(2.0 * (1.0 + np.cos(abs_E)), 1e-12)
        integrand1 = x1**2 * 0.5 * np.log(val_F)
        int1 = np.where((x_upper > lo).ravel(), np.sum(integrand1 * weights1, axis=1), 0.0)

        # --- range 2: from xc + alpha*epsilon to x_max ---
        x_lower = np.maximum(lo, np.minimum(xc + alpha * epsilon, x_max))
        u_min2, u_max2 = np.sqrt(x_lower), np.sqrt(x_max)

        u2 = 0.5 * (u_max2 - u_min2) * t + 0.5 * (u_max2 + u_min2)
        weights_u2 = 0.5 * (u_max2 - u_min2) * w
        x2 = u2**2
        weights2 = weights_u2 * (2.0 * u2)

        E2_2 = np.maximum(x2**2 + y2_n, 1e-12)
        E2_real = np.sqrt(E2_2)

        integrand2 = x2**2 * np.log1p(np.exp(-E2_real))
        int2 = np.sum(integrand2 * weights2, axis=1)

        result[mask_neg] = int1 + int2

    if litim_boundary:
        result += _litim_boundary_np(y2_flat, lower, fermion=True)
        result = np.where(lower < x_max, result, 0.0)
    return result.reshape(shape_orig)




def _litim_boundary_np(y2, a, *, fermion):
    e2 = a*a + y2
    energy = np.sqrt(np.maximum(e2, 1e-12))
    phase = np.sqrt(np.maximum(-e2, 1e-12))
    if fermion:
        real_log = np.log1p(np.exp(-energy))
        continued_log = 0.5*np.log(np.maximum(2*(1+np.cos(phase)), 1e-12))
    else:
        real_log = np.log(-np.expm1(-energy))
        continued_log = 0.5*np.log(np.maximum(2*(1-np.cos(phase)), 1e-12))
    return a**3/3 * np.where(e2 >= 0, real_log, continued_log)



def thermal_potential(rho, scalar_modes, g1, g2, yt, tau, *, cutoff):
    """Appendix D thermal term or its full and sharp-cutoff references."""
    if cutoff not in ("full", "momentum", "litim"):
        raise ValueError("cutoff must be full, momentum, or litim")
    tau = np.asarray(tau, dtype=float)
    if np.all(tau == 0):
        return np.zeros(np.broadcast_shapes(np.shape(rho), np.shape(scalar_modes[0][1])))
    if np.any(tau <= 0) or not np.all(np.isfinite(tau)):
        raise ValueError("thermal integrals require positive, finite T/k")
    tau2 = tau**2
    options = dict(x_min=0.0 if cutoff == "full" else 1.0/tau,
                   litim_boundary=cutoff == "litim",
                   x_max=40.0 if cutoff == "litim" else 20.0)
    bosons = (*scalar_modes, (6, 0.5*g2**2*rho),
              (3, 0.5*(g1**2+g2**2)*rho), (1, np.zeros_like(rho)))
    thermal = sum(n*J_Bnp(m2/tau2, **options) for n, m2 in bosons)
    thermal -= 12*J_Fnp(yt**2*rho/tau2, **options)
    return tau2**2/(2*np.pi**2)*thermal
