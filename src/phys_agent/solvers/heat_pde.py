"""1D Semiconductor Thermal Conduction PDE Solver (Explicit FTCS & Crank-Nicolson)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.linalg import solve_banded


def _solve_heat_once(
    length_m: float,
    alpha_m2_s: float,
    t_left_k: float,
    t_right_k: float,
    t_init_k: float,
    source_k_per_s: float,
    t_end_s: float,
    nx: int,
    dt_s: float,
    scheme: str,
) -> dict[str, Any]:
    dx = length_m / (nx - 1)
    r = alpha_m2_s * dt_s / (dx * dx)
    n_steps = max(1, int(round(t_end_s / dt_s)))
    dt_eff = t_end_s / n_steps
    r_eff = alpha_m2_s * dt_eff / (dx * dx)

    u = np.full(nx, t_init_k, dtype=np.float64)
    u[0] = t_left_k
    u[-1] = t_right_k

    diverged = False
    if scheme == "explicit_ftcs":
        for _ in range(n_steps):
            u_new = u.copy()
            u_new[1:-1] = (
                u[1:-1]
                + r_eff * (u[2:] - 2.0 * u[1:-1] + u[:-2])
                + dt_eff * source_k_per_s
            )
            u_new[0] = t_left_k
            u_new[-1] = t_right_k
            u = u_new
            if not np.all(np.isfinite(u)) or float(np.max(np.abs(u))) > 1e7:
                diverged = True
                break
    elif scheme == "crank_nicolson":
        m = nx - 2
        half_r = 0.5 * r_eff
        # Tridiagonal matrix A in banded form (1 upper, 1 lower)
        ab = np.zeros((3, m), dtype=np.float64)
        ab[0, 1:] = -half_r
        ab[1, :] = 1.0 + 2.0 * half_r
        ab[2, :-1] = -half_r

        for _ in range(n_steps):
            rhs = (
                (1.0 - 2.0 * half_r) * u[1:-1]
                + half_r * (u[2:] + u[:-2])
                + dt_eff * source_k_per_s
            )
            rhs[0] += half_r * t_left_k
            rhs[-1] += half_r * t_right_k
            u[1:-1] = solve_banded((1, 1), ab, rhs)
            u[0] = t_left_k
            u[-1] = t_right_k
            if not np.all(np.isfinite(u)):
                diverged = True
                break
    else:
        raise ValueError(f"Unsupported scheme '{scheme}'. Choose 'explicit_ftcs' or 'crank_nicolson'.")

    # Analytic steady-state temperature at midpoint for reference & residual checks
    # T_ss(x) = T_L + (T_R - T_L)*(x/L) + (source / (2*alpha)) * x * (L - x)
    x = np.linspace(0.0, length_m, nx)
    t_ss = t_left_k + (t_right_k - t_left_k) * (x / length_m) + (source_k_per_s / (2.0 * alpha_m2_s)) * x * (length_m - x)

    if diverged:
        return {
            "scheme": scheme,
            "nx": int(nx),
            "dt_s": float(dt_eff),
            "n_steps": int(n_steps),
            "cfl_r": round(float(r_eff), 6),
            "max_stable_dt_explicit_s": round(float(0.5 * dx * dx / alpha_m2_s), 8),
            "diverged": True,
            "t_center_k": None,
            "t_max_k": None,
            "t_min_k": None,
            "t_mean_k": None,
            "steady_state_center_k": round(float(np.interp(0.5 * length_m, x, t_ss)), 4),
        }

    t_center = float(np.interp(0.5 * length_m, x, u))
    t_max = float(np.max(u))
    t_min = float(np.min(u))
    t_mean = float(np.trapezoid(u, x) / length_m)

    # Check global energy conservation residual when source==0 or check steady-state proximity
    d2u_dx2 = (u[2:] - 2.0 * u[1:-1] + u[:-2]) / (dx * dx)
    ss_residual = float(np.max(np.abs(alpha_m2_s * d2u_dx2 + source_k_per_s)))

    return {
        "scheme": scheme,
        "nx": int(nx),
        "dt_s": round(float(dt_eff), 8),
        "n_steps": int(n_steps),
        "cfl_r": round(float(r_eff), 6),
        "max_stable_dt_explicit_s": round(float(0.5 * dx * dx / alpha_m2_s), 8),
        "diverged": False,
        "t_center_k": round(t_center, 4),
        "t_max_k": round(t_max, 4),
        "t_min_k": round(t_min, 4),
        "t_mean_k": round(t_mean, 4),
        "steady_state_center_k": round(float(np.interp(0.5 * length_m, x, t_ss)), 4),
        "steady_state_max_k": round(float(np.max(t_ss)), 4),
        "steady_state_pde_residual_k_s": round(ss_residual, 4),
    }


def solve_heat_diffusion(
    length_m: float = 0.01,
    alpha_m2_s: float = 8.8e-5,
    t_left_k: float = 300.0,
    t_right_k: float = 300.0,
    t_init_k: float = 300.0,
    source_k_per_s: float = 0.0,
    t_end_s: float = 0.5,
    nx: int = 51,
    dt_s: float = 0.005,
    scheme: str = "crank_nicolson",
    check_convergence: bool = True,
) -> dict[str, Any]:
    """Solve 1D thermal diffusion PDE with CFL stability and grid/time convergence audit."""
    if length_m <= 0.0:
        raise ValueError(f"length_m must be > 0, got {length_m}.")
    if alpha_m2_s <= 0.0:
        raise ValueError(f"Thermal diffusivity alpha_m2_s must be > 0, got {alpha_m2_s}.")
    if t_end_s <= 0.0:
        raise ValueError(f"t_end_s must be > 0, got {t_end_s}.")
    if t_left_k <= 0.0 or t_right_k <= 0.0 or t_init_k <= 0.0:
        raise ValueError("Kelvin temperatures (t_left_k, t_right_k, t_init_k) must be > 0 K.")
    if nx < 5 or nx > 1001:
        raise ValueError(f"nx must be in [5, 1001], got {nx}.")
    if dt_s <= 0.0 or dt_s > t_end_s * 1.0001:
        raise ValueError(f"dt_s must be in (0, t_end_s], got dt_s={dt_s}, t_end_s={t_end_s}.")

    sch = str(scheme).strip().lower()
    res = _solve_heat_once(
        float(length_m),
        float(alpha_m2_s),
        float(t_left_k),
        float(t_right_k),
        float(t_init_k),
        float(source_k_per_s),
        float(t_end_s),
        int(nx),
        float(dt_s),
        sch,
    )

    if check_convergence and not res["diverged"] and not (sch == "explicit_ftcs" and res["cfl_r"] > 0.5):
        nx_fine = min(nx * 2 - 1, 201)
        dt_fine = dt_s * 0.5
        fine = _solve_heat_once(
            float(length_m),
            float(alpha_m2_s),
            float(t_left_k),
            float(t_right_k),
            float(t_init_k),
            float(source_k_per_s),
            float(t_end_s),
            int(nx_fine),
            float(dt_fine),
            "crank_nicolson",
        )
        if not fine["diverged"]:
            delta_center = abs(res["t_center_k"] - fine["t_center_k"])
            delta_max = abs(res["t_max_k"] - fine["t_max_k"])
            res["convergence_check"] = {
                "nx_coarse": int(nx),
                "nx_fine": int(nx_fine),
                "dt_coarse_s": res["dt_s"],
                "dt_fine_s": fine["dt_s"],
                "delta_t_center_k": round(float(delta_center), 5),
                "delta_t_max_k": round(float(delta_max), 5),
            }

    return res
