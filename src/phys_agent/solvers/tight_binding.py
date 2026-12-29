"""Condensed-matter tight-binding electronic band structure and DOS solver.

Supports:
  - ``ssh``: 1D Su-Schrieffer-Heeger topological chain (t1, t2) with Zak phase / winding number.
  - ``graphene``: 2D honeycomb Dirac lattice (t, mass delta, uniaxial bond strain) with band gap & DOS.
  - ``square_2d``: 2D anisotropic square lattice (tx, ty, t_prime) with Fermi level & DOS.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _solve_ssh(t1: float, t2: float, nk: int, broadening: float) -> dict[str, Any]:
    ks = np.linspace(-np.pi, np.pi, nk, endpoint=False)
    eigvals = np.empty((nk, 2), dtype=np.float64)
    eigvecs = np.empty((nk, 2, 2), dtype=np.complex128)
    max_herm_err = 0.0

    for i, k in enumerate(ks):
        off = t1 + t2 * np.exp(-1j * k)
        h = np.array([[0.0, off], [np.conj(off), 0.0]], dtype=np.complex128)
        err = float(np.linalg.norm(h - h.conj().T))
        if err > max_herm_err:
            max_herm_err = err
        w, v = np.linalg.eigh(h)
        eigvals[i] = w
        eigvecs[i] = v

    # Discrete Wilson loop (Zak phase) on lower occupied band
    prod = 1.0 + 0.0j
    for i in range(nk):
        u_i = eigvecs[i, :, 0]
        u_next = eigvecs[(i + 1) % nk, :, 0]
        prod *= np.vdot(u_i, u_next)
    zak_phase = float(np.angle(prod))
    winding_number = int(round(abs(zak_phase) / np.pi))

    # Time-reversal symmetry check E(k) == E(-k) on mirrored indices
    e_plus = eigvals
    # For uniform [-pi, pi), -k maps index i -> (-i) % nk
    neg_idx = (-np.arange(nk)) % nk
    trs_err = float(np.max(np.abs(e_plus - eigvals[neg_idx])))

    band_gap = float(np.min(eigvals[:, 1] - eigvals[:, 0]))
    bandwidth = float(np.max(eigvals) - np.min(eigvals))

    # Gaussian-broadened DOS normalized per unit cell (integral == 2 orbitals)
    e_min, e_max = float(np.min(eigvals)) - 5.0 * broadening, float(np.max(eigvals)) + 5.0 * broadening
    e_grid = np.linspace(e_min, e_max, 800)
    diff = e_grid[:, None] - eigvals.ravel()[None, :]
    dos = np.sum(np.exp(-0.5 * (diff / broadening) ** 2), axis=1) / (
        nk * broadening * np.sqrt(2.0 * np.pi)
    )
    dos_integral = float(np.trapezoid(dos, e_grid))

    return {
        "band_gap_ev": round(band_gap, 6),
        "bandwidth_ev": round(bandwidth, 6),
        "winding_number": winding_number,
        "zak_phase_rad": round(zak_phase, 6),
        "fermi_energy_ev": 0.0,
        "dos_integral": round(dos_integral, 6),
        "n_orbitals": 2,
        "hermiticity_err": max_herm_err,
        "trs_err": trs_err,
    }


def _solve_graphene(
    t: float,
    delta: float,
    strain_delta_t: float,
    nk: int,
    broadening: float,
) -> dict[str, Any]:
    ks = np.linspace(0.0, 2.0 * np.pi, nk, endpoint=False)
    k1, k2 = np.meshgrid(ks, ks, indexing="ij")
    t1 = t * (1.0 + strain_delta_t)
    fk = t1 + t * np.exp(1j * k1) + t * np.exp(1j * k2)
    abs_fk = np.abs(fk)
    half_d = 0.5 * delta

    e_upper = np.sqrt(half_d * half_d + abs_fk * abs_fk)
    e_lower = -e_upper

    # Explicitly verify Hermiticity on a representative k-point block
    h_sample = np.array([[half_d, -fk[0, 0]], [-np.conj(fk[0, 0]), -half_d]], dtype=np.complex128)
    herm_err = float(np.linalg.norm(h_sample - h_sample.conj().T))

    # TRS E(k) == E(-k)
    neg_idx = (-np.arange(nk)) % nk
    e_upper_neg = e_upper[np.ix_(neg_idx, neg_idx)]
    trs_err = float(np.max(np.abs(e_upper - e_upper_neg)))

    band_gap = float(np.min(e_upper - e_lower))
    bandwidth = float(np.max(e_upper) - np.min(e_lower))

    all_e = np.concatenate([e_lower.ravel(), e_upper.ravel()])
    e_min, e_max = float(all_e.min()) - 5.0 * broadening, float(all_e.max()) + 5.0 * broadening
    e_grid = np.linspace(e_min, e_max, 600)
    # Chunked evaluation to keep memory small even for nk=240
    dos = np.zeros_like(e_grid)
    chunk = 4096
    for s in range(0, len(all_e), chunk):
        sub = all_e[s : s + chunk]
        diff = e_grid[:, None] - sub[None, :]
        dos += np.sum(np.exp(-0.5 * (diff / broadening) ** 2), axis=1)
    dos /= nk * nk * broadening * np.sqrt(2.0 * np.pi)
    dos_integral = float(np.trapezoid(dos, e_grid))
    dos_at_ef = float(np.interp(0.0, e_grid, dos))

    return {
        "band_gap_ev": round(band_gap, 6),
        "bandwidth_ev": round(bandwidth, 6),
        "fermi_energy_ev": 0.0,
        "dos_at_ef": round(dos_at_ef, 6),
        "dos_integral": round(dos_integral, 6),
        "n_orbitals": 2,
        "hermiticity_err": herm_err,
        "trs_err": trs_err,
    }


def _solve_square_2d(
    tx: float,
    ty: float,
    t_prime: float,
    filling: float,
    nk: int,
    broadening: float,
) -> dict[str, Any]:
    ks = np.linspace(-np.pi, np.pi, nk, endpoint=False)
    kx, ky = np.meshgrid(ks, ks, indexing="ij")
    e_mat = -2.0 * tx * np.cos(kx) - 2.0 * ty * np.cos(ky) - 4.0 * t_prime * np.cos(kx) * np.cos(ky)

    neg_idx = (-np.arange(nk)) % nk
    trs_err = float(np.max(np.abs(e_mat - e_mat[np.ix_(neg_idx, neg_idx)])))

    all_e = np.sort(e_mat.ravel())
    idx_f = int(np.clip(round(filling * len(all_e)), 0, len(all_e) - 1))
    fermi_e = float(all_e[idx_f])
    bandwidth = float(all_e[-1] - all_e[0])

    e_min, e_max = float(all_e[0]) - 5.0 * broadening, float(all_e[-1]) + 5.0 * broadening
    e_grid = np.linspace(e_min, e_max, 600)
    dos = np.zeros_like(e_grid)
    chunk = 4096
    for s in range(0, len(all_e), chunk):
        sub = all_e[s : s + chunk]
        diff = e_grid[:, None] - sub[None, :]
        dos += np.sum(np.exp(-0.5 * (diff / broadening) ** 2), axis=1)
    dos /= nk * nk * broadening * np.sqrt(2.0 * np.pi)
    dos_integral = float(np.trapezoid(dos, e_grid))
    dos_at_ef = float(np.interp(fermi_e, e_grid, dos))

    return {
        "band_gap_ev": 0.0,
        "bandwidth_ev": round(bandwidth, 6),
        "e_min_ev": round(float(all_e[0]), 6),
        "e_max_ev": round(float(all_e[-1]), 6),
        "fermi_energy_ev": round(fermi_e, 6),
        "dos_at_ef": round(dos_at_ef, 6),
        "dos_integral": round(dos_integral, 6),
        "n_orbitals": 1,
        "hermiticity_err": 0.0,
        "trs_err": trs_err,
    }


def solve_tight_binding(
    model: str,
    nk: int = 60,
    t1: float = 1.0,
    t2: float = 1.5,
    t: float = 2.7,
    delta: float = 0.0,
    strain_delta_t: float = 0.0,
    tx: float = 1.0,
    ty: float = 1.0,
    t_prime: float = 0.0,
    filling: float = 0.5,
    broadening: float = 0.08,
    check_convergence: bool = True,
) -> dict[str, Any]:
    """Run tight-binding solver with automated 2x k-mesh convergence self-audit."""
    model_l = str(model).strip().lower()
    if model_l not in {"ssh", "graphene", "square_2d"}:
        raise ValueError(f"Unsupported tight-binding model '{model}'. Choose ssh/graphene/square_2d.")
    if nk < 2 or nk > 600:
        raise ValueError(f"nk must be in [2, 600], got {nk}.")
    if broadening <= 0.0:
        raise ValueError(f"broadening must be > 0, got {broadening}.")
    if not (0.0 < filling < 1.0):
        raise ValueError(f"filling must be in (0, 1), got {filling}.")

    def _run_once(n_k: int) -> dict[str, Any]:
        if model_l == "ssh":
            return _solve_ssh(float(t1), float(t2), int(n_k), float(broadening))
        if model_l == "graphene":
            if t <= 0.0:
                raise ValueError(f"Graphene hopping t must be > 0, got {t}.")
            if delta < 0.0:
                raise ValueError(f"Sublattice mass delta must be >= 0, got {delta}.")
            return _solve_graphene(float(t), float(delta), float(strain_delta_t), int(n_k), float(broadening))
        return _solve_square_2d(
            float(tx), float(ty), float(t_prime), float(filling), int(n_k), float(broadening)
        )

    res = _run_once(nk)
    res["model"] = model_l
    res["nk"] = int(nk)

    if check_convergence:
        # Compare against refined grid (2*nk, snapped to multiple of 3 for graphene K-point check)
        nk_fine = min(max(nk * 2, 24), 300)
        if model_l == "graphene" and nk_fine % 3 != 0:
            nk_fine += 3 - (nk_fine % 3)
        fine = _run_once(nk_fine)
        if model_l in {"ssh", "graphene"}:
            conv_err = abs(res["band_gap_ev"] - fine["band_gap_ev"])
            conv_metric = "band_gap_ev"
        else:
            conv_err = max(
                abs(res["fermi_energy_ev"] - fine["fermi_energy_ev"]),
                abs(res["dos_at_ef"] - fine["dos_at_ef"]) * 0.1,
            )
            conv_metric = "fermi_energy_ev"
        res["convergence_check"] = {
            "nk_coarse": int(nk),
            "nk_fine": int(nk_fine),
            "metric": conv_metric,
            "delta_coarse_vs_fine": round(float(conv_err), 6),
        }

    return res
