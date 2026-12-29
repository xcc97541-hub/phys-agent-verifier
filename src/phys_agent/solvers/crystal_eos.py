"""Crystal structure & Birch-Murnaghan Equation of State solver backed by ASE EMT."""

from __future__ import annotations

from typing import Any

import numpy as np
from ase.build import bulk
from ase.calculators.emt import EMT
from ase.eos import EquationOfState
from ase.units import kJ

SUPPORTED_EMT_ELEMENTS: tuple[str, ...] = ("Cu", "Al", "Ni", "Ag", "Au", "Pt", "Pd")
_EV_ANG3_TO_GPA = 1e24 / kJ  # 160.21766208 GPa per (eV / A^3)


def _fit_eos_once(
    element: str,
    crystalstructure: str,
    a_guess: float,
    strain_range: float,
    n_points: int,
    eos_type: str,
) -> dict[str, Any]:
    scales = np.linspace(1.0 - strain_range, 1.0 + strain_range, n_points)
    volumes: list[float] = []
    energies: list[float] = []
    min_nn_dist = float("inf")
    n_atoms_cell = 1

    for s in scales:
        a_cur = a_guess * float(s)
        atoms = bulk(element, crystalstructure, a=a_cur, cubic=True)
        n_atoms_cell = len(atoms)
        dists = atoms.get_all_distances(mic=True)
        np.fill_diagonal(dists, np.inf)
        cur_min_d = float(np.min(dists))
        if cur_min_d < min_nn_dist:
            min_nn_dist = cur_min_d

        atoms.calc = EMT()
        e_tot = float(atoms.get_potential_energy())
        volumes.append(float(atoms.get_volume()) / n_atoms_cell)
        energies.append(e_tot / n_atoms_cell)

    vols_arr = np.asarray(volumes, dtype=np.float64)
    enes_arr = np.asarray(energies, dtype=np.float64)
    v_min, v_max = float(vols_arr.min()), float(vols_arr.max())
    e_min_idx = int(np.argmin(enes_arr))
    min_at_boundary = bool(e_min_idx == 0 or e_min_idx == len(enes_arr) - 1)

    try:
        eos = EquationOfState(vols_arr, enes_arr, eos=eos_type)
        v0, e0, b_ev_ang3 = eos.fit()
        v0 = float(v0)
        e0 = float(e0)
        b_gpa = float(b_ev_ang3) * _EV_ANG3_TO_GPA
        a0_ang = float((v0 * n_atoms_cell) ** (1.0 / 3.0))
        try:
            pred_e = np.array([float(eos.func(v, *eos.eos_parameters)) for v in vols_arr])
            rmse_ev: float | None = float(np.sqrt(np.mean((enes_arr - pred_e) ** 2)))
        except Exception:  # noqa: BLE001
            rmse_ev = None
        fit_failed = False
        fit_error = None
    except Exception as exc:  # noqa: BLE001
        fit_failed = True
        fit_error = f"{type(exc).__name__}: {exc}"
        v0 = e0 = b_gpa = a0_ang = float("nan")
        rmse_ev = None

    margin = 0.02 * (v_max - v_min)
    v0_in_bracket = bool((not fit_failed) and np.isfinite(v0) and ((v_min + margin) <= v0 <= (v_max - margin)))

    return {
        "element": element,
        "crystalstructure": crystalstructure,
        "eos_type": eos_type,
        "n_points": int(n_points),
        "a_guess_ang": round(float(a_guess), 5),
        "strain_range": round(float(strain_range), 5),
        "fit_failed": fit_failed,
        "fit_error": fit_error,
        "a0_ang": round(a0_ang, 6) if np.isfinite(a0_ang) else None,
        "v0_ang3_per_atom": round(v0, 6) if np.isfinite(v0) else None,
        "e0_ev_per_atom": round(e0, 6) if np.isfinite(e0) else None,
        "bulk_modulus_gpa": round(b_gpa, 4) if np.isfinite(b_gpa) else None,
        "eos_rmse_ev": round(rmse_ev, 6) if (rmse_ev is not None and np.isfinite(rmse_ev)) else None,
        "min_nn_dist_ang": round(min_nn_dist, 5),
        "v_bracket_ang3": [round(v_min, 5), round(v_max, 5)],
        "v0_in_bracket": v0_in_bracket,
        "min_at_boundary": min_at_boundary,
    }


def solve_crystal_eos(
    element: str,
    crystalstructure: str = "fcc",
    a_guess: float = 3.6,
    strain_range: float = 0.06,
    n_points: int = 9,
    eos_type: str = "birchmurnaghan",
    check_convergence: bool = True,
) -> dict[str, Any]:
    """Compute equilibrium lattice constant, cohesive energy, and bulk modulus using ASE EMT."""
    el = str(element).strip().capitalize()
    if el not in SUPPORTED_EMT_ELEMENTS:
        raise ValueError(f"Unsupported element '{element}'. Supported ASE EMT metals: {SUPPORTED_EMT_ELEMENTS}.")
    cs = str(crystalstructure).strip().lower()
    if cs not in {"fcc", "bcc"}:
        raise ValueError(f"Unsupported crystalstructure '{crystalstructure}'. Choose 'fcc' or 'bcc'.")
    if a_guess <= 0.5 or a_guess > 12.0:
        raise ValueError(f"Unphysical lattice guess a_guess={a_guess} A (expected 0.5..12.0 A).")
    if not (0.005 <= strain_range <= 0.35):
        raise ValueError(f"strain_range must be in [0.005, 0.35], got {strain_range}.")
    if n_points < 3 or n_points > 41:
        raise ValueError(f"n_points must be in [3, 41], got {n_points}.")

    res = _fit_eos_once(el, cs, float(a_guess), float(strain_range), int(n_points), str(eos_type))

    if (
        check_convergence
        and not res["fit_failed"]
        and res["v0_in_bracket"]
        and (res["bulk_modulus_gpa"] or 0.0) > 0
    ):
        fine_n = min(max(n_points * 2 - 1, 11), 25)
        fine = _fit_eos_once(el, cs, res["a0_ang"], min(float(strain_range), 0.05), fine_n, str(eos_type))
        da0 = abs(res["a0_ang"] - fine["a0_ang"])
        db0_rel = abs(res["bulk_modulus_gpa"] - fine["bulk_modulus_gpa"]) / max(abs(fine["bulk_modulus_gpa"]), 1e-6)
        res["convergence_check"] = {
            "n_points_coarse": int(n_points),
            "n_points_fine": int(fine_n),
            "delta_a0_ang": round(float(da0), 6),
            "rel_delta_b0": round(float(db0_rel), 6),
        }

    return res
