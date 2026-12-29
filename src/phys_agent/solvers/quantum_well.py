"""1D Semiconductor Quantum Well / Double-Well Finite-Difference Schrodinger Solver."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.linalg import eigh_tridiagonal

# Exact hbar^2 / (2 * m_e) in meV * nm^2
HBAR2_OVER_2M0_MEV_NM2 = 38.0998212


def _solve_qw_once(
    potential_type: str,
    m_eff: float,
    box_half_width_nm: float,
    n_grid: int,
    well_width_nm: float,
    barrier_height_mev: float,
    barrier_width_nm: float,
    electric_field_kv_cm: float,
    hbar_omega_mev: float,
    n_states: int,
) -> dict[str, Any]:
    # Interior grid on (-L, L) with hard-wall Dirichlet BCs psi(+-L) = 0
    x = np.linspace(-box_half_width_nm, box_half_width_nm, n_grid + 2)[1:-1]
    dx = float(x[1] - x[0])

    if potential_type == "finite_square":
        v = np.where(np.abs(x) <= 0.5 * well_width_nm, 0.0, barrier_height_mev)
        if abs(electric_field_kv_cm) > 0.0:
            # 1 kV/cm = 0.1 meV/nm
            v = v + (0.1 * electric_field_kv_cm) * x
        v_asymp = float(min(v[0], v[-1]))
    elif potential_type == "double_well":
        half_b = 0.5 * barrier_width_nm
        outer = half_b + well_width_nm
        in_left = (x >= -outer) & (x <= -half_b)
        in_right = (x >= half_b) & (x <= outer)
        v = np.where(in_left | in_right, 0.0, barrier_height_mev)
        v_asymp = float(barrier_height_mev)
    elif potential_type == "harmonic":
        # V(x) = 1/2 m* w^2 x^2 = (hbar*w)^2 / (4 * hbar^2/(2m*)) * x^2
        t_coeff = HBAR2_OVER_2M0_MEV_NM2 / m_eff
        k_spring = (hbar_omega_mev ** 2) / (4.0 * t_coeff)
        v = k_spring * (x ** 2)
        v_asymp = float(v[0])
    else:
        raise ValueError(f"Unsupported potential_type '{potential_type}'.")

    kinetic_pref = HBAR2_OVER_2M0_MEV_NM2 / (m_eff * dx * dx)
    diag = v + 2.0 * kinetic_pref
    off_diag = np.full(n_grid - 1, -kinetic_pref, dtype=np.float64)

    k_max = min(max(n_states, 2), n_grid - 2)
    evals, evecs = eigh_tridiagonal(diag, off_diag, select="i", select_range=(0, k_max - 1))

    # Normalize eigenvectors in continuum L2 norm: int |psi(x)|^2 dx = 1
    psi = evecs / np.sqrt(dx)
    norms = np.trapezoid(psi ** 2, x, axis=0)
    max_norm_err = float(np.max(np.abs(norms - 1.0)))

    # Boundary leakage ratio on outer 2% of box for each requested state
    edge_n = max(2, int(round(0.02 * n_grid)))
    leakages = []
    for s in range(k_max):
        prob = psi[:, s] ** 2
        peak = max(float(np.max(prob)), 1e-18)
        edge_max = float(max(np.max(prob[:edge_n]), np.max(prob[-edge_n:])))
        leakages.append(edge_max / peak)

    bound_mask = evals < v_asymp
    energies_list = [round(float(e), 5) for e in evals]
    delta_e10 = round(float(evals[1] - evals[0]), 5) if k_max >= 2 else None

    return {
        "potential_type": potential_type,
        "m_eff": float(m_eff),
        "box_half_width_nm": float(box_half_width_nm),
        "n_grid": int(n_grid),
        "dx_nm": round(dx, 6),
        "energies_mev": energies_list,
        "e0_mev": energies_list[0],
        "e1_mev": energies_list[1] if len(energies_list) > 1 else None,
        "delta_e10_mev": delta_e10,
        "asymptotic_barrier_mev": round(v_asymp, 4),
        "n_bound_states_found": int(np.sum(bound_mask)),
        "requested_states_bound": bool(np.all(bound_mask[:n_states])),
        "boundary_leakage_per_state": [round(float(lk), 7) for lk in leakages[:n_states]],
        "max_boundary_leakage": round(float(max(leakages[:n_states])), 7),
        "norm_error": round(max_norm_err, 7),
    }


def solve_quantum_well(
    potential_type: str = "finite_square",
    m_eff: float = 0.067,
    box_half_width_nm: float = 25.0,
    n_grid: int = 400,
    well_width_nm: float = 10.0,
    barrier_height_mev: float = 300.0,
    barrier_width_nm: float = 3.0,
    electric_field_kv_cm: float = 0.0,
    hbar_omega_mev: float = 50.0,
    n_states: int = 2,
    check_convergence: bool = True,
) -> dict[str, Any]:
    """Solve 1D semiconductor quantum well eigenstates with grid-refinement audit."""
    ptype = str(potential_type).strip().lower()
    if ptype not in {"finite_square", "double_well", "harmonic"}:
        raise ValueError(f"Unsupported potential_type '{potential_type}'.")
    if m_eff <= 0.0 or m_eff > 20.0:
        raise ValueError(f"Unphysical effective mass m_eff={m_eff} (must be > 0).")
    if box_half_width_nm <= 0.5:
        raise ValueError(f"box_half_width_nm must be > 0.5 nm, got {box_half_width_nm}.")
    if n_grid < 10 or n_grid > 4000:
        raise ValueError(f"n_grid must be in [10, 4000], got {n_grid}.")
    if ptype in {"finite_square", "double_well"} and well_width_nm <= 0.0:
        raise ValueError(f"well_width_nm must be > 0, got {well_width_nm}.")
    if ptype in {"finite_square", "double_well"} and barrier_height_mev <= 0.0:
        raise ValueError(f"barrier_height_mev must be > 0, got {barrier_height_mev}.")
    if ptype == "harmonic" and hbar_omega_mev <= 0.0:
        raise ValueError(f"hbar_omega_mev must be > 0, got {hbar_omega_mev}.")

    res = _solve_qw_once(
        ptype,
        float(m_eff),
        float(box_half_width_nm),
        int(n_grid),
        float(well_width_nm),
        float(barrier_height_mev),
        float(barrier_width_nm),
        float(electric_field_kv_cm),
        float(hbar_omega_mev),
        int(n_states),
    )

    if check_convergence:
        n_fine = min(max(n_grid * 2, 100), 2500)
        fine = _solve_qw_once(
            ptype,
            float(m_eff),
            float(box_half_width_nm),
            int(n_fine),
            float(well_width_nm),
            float(barrier_height_mev),
            float(barrier_width_nm),
            float(electric_field_kv_cm),
            float(hbar_omega_mev),
            int(n_states),
        )
        diffs = [
            abs(res["energies_mev"][i] - fine["energies_mev"][i]) for i in range(int(n_states))
        ]
        res["convergence_check"] = {
            "n_grid_coarse": int(n_grid),
            "n_grid_fine": int(n_fine),
            "max_state_delta_mev": round(float(max(diffs)), 6),
        }

    return res
