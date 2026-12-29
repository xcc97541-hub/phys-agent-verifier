"""72-task stratified physics regression benchmark with deterministic ultra-fine ground truth.

Structure: 4 physics domains x 3 difficulty tiers x 6 tasks = 72 tasks.
  - Tier 1 (``standard``, 24): Clean numerical physics problems needing exact solvers.
  - Tier 2 (``trap_config``, 24): Plausible starter/colleague configs that trigger real
    numerical/physics traps (CFL blowup, k-mesh under-convergence, boundary leakage,
    EOS bracket miss / underdetermined fit) requiring verifier-guided self-correction.
  - Tier 3 (``multi_step``, 24): Two-run comparative / derived-quantity physics problems
    (Stark shift, FCC-BCC phase energy difference, strain gap change, transient rise).
"""

from __future__ import annotations

from typing import Any

from phys_agent.solvers.crystal_eos import solve_crystal_eos
from phys_agent.solvers.heat_pde import solve_heat_diffusion
from phys_agent.solvers.quantum_well import solve_quantum_well
from phys_agent.solvers.tight_binding import solve_tight_binding


def _build_tight_binding_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # --- Tier 1: Standard (6) ---
    t1_specs = [
        ("tb_t1_01", "ssh", {"t1": 0.85, "t2": 1.65}, "band_gap_ev", "eV",
         "Compute the converged electronic band gap (in eV) of a 1D SSH tight-binding chain with intracell hopping t1=0.85 eV and intercell hopping t2=1.65 eV."),
        ("tb_t1_02", "ssh", {"t1": 1.4, "t2": 0.6}, "bandwidth_ev", "eV",
         "Compute the total electronic bandwidth (in eV) of a 1D SSH chain with t1=1.4 eV and t2=0.6 eV."),
        ("tb_t1_03", "graphene", {"t": 2.7, "delta": 0.42, "strain_delta_t": 0.0}, "band_gap_ev", "eV",
         "Compute the converged band gap (in eV) of gapped 2D graphene with hopping t=2.7 eV and staggered sublattice mass delta=0.42 eV."),
        ("tb_t1_04", "graphene", {"t": 2.8, "delta": 0.0, "strain_delta_t": 0.15}, "bandwidth_ev", "eV",
         "Compute the total electronic bandwidth (in eV) of uniaxially strained 2D graphene with t=2.8 eV, delta=0.0 eV, and strain_delta_t=0.15."),
        ("tb_t1_05", "square_2d", {"tx": 1.1, "ty": 0.7, "t_prime": -0.25, "filling": 0.35}, "fermi_energy_ev", "eV",
         "Compute the converged Fermi energy (in eV) of a 2D anisotropic tight-binding square lattice with tx=1.1 eV, ty=0.7 eV, next-nearest hopping t_prime=-0.25 eV, at electron filling=0.35."),
        ("tb_t1_06", "square_2d", {"tx": 1.0, "ty": 1.0, "t_prime": 0.2, "filling": 0.65}, "dos_at_ef", "states/eV",
         "Compute the converged Gaussian-broadened density of states at the Fermi level `dos_at_ef` (in states/eV, broadening=0.08 eV) for a 2D square lattice with tx=1.0 eV, ty=1.0 eV, t_prime=0.2 eV, filling=0.65."),
    ]
    for tid, model, params, key, unit, prompt in t1_specs:
        ref = solve_tight_binding(model=model, nk=240, check_convergence=False, **params)
        tasks.append({
            "task_id": tid, "domain": "tight_binding", "tier": "standard",
            "prompt": prompt, "unit": unit, "ground_truth": float(ref[key]),
            "rel_tol": 0.025, "abs_tol": 0.01,
        })

    # --- Tier 2: Trap Configs (6) ---
    t2_specs = [
        ("tb_t2_01", "graphene", {"t": 2.7, "delta": 0.0, "strain_delta_t": 0.0}, "band_gap_ev", "eV", 8,
         "A colleague ran massless 2D graphene (t=2.7 eV, delta=0.0 eV, strain_delta_t=0.0) using nk=8. Start by evaluating that setup or diagnosing it, ensure full k-mesh convergence, and report the true band gap in eV."),
        ("tb_t2_02", "graphene", {"t": 2.7, "delta": 0.25, "strain_delta_t": 0.0}, "band_gap_ev", "eV", 10,
         "Legacy script settings for gapped 2D graphene (t=2.7 eV, delta=0.25 eV, strain_delta_t=0.0) used nk=10. Test this starter config, fix any convergence issue, and report the converged band gap in eV."),
        ("tb_t2_03", "graphene", {"t": 2.5, "delta": 0.15, "strain_delta_t": 0.10}, "band_gap_ev", "eV", 8,
         "A starter config for strained gapped graphene (t=2.5 eV, delta=0.15 eV, strain_delta_t=0.10) used nk=8. Run the solver starting from nk=8, ensure verification passes, and report the converged band gap in eV."),
        ("tb_t2_04", "ssh", {"t1": 1.0, "t2": 1.05}, "band_gap_ev", "eV", 7,
         "An older notebook modeled a near-critical 1D SSH chain (t1=1.0 eV, t2=1.05 eV) with nk=7. Test this starter configuration, resolve any k-mesh convergence failure, and return the converged band gap in eV."),
        ("tb_t2_05", "ssh", {"t1": 1.2, "t2": 1.15}, "band_gap_ev", "eV", 9,
         "A colleague's script for a 1D SSH chain (t1=1.2 eV, t2=1.15 eV) used nk=9. Check with the solver, resolve any convergence violation, and return the true band gap in eV."),
        ("tb_t2_06", "square_2d", {"tx": 1.2, "ty": 0.8, "t_prime": -0.3, "filling": 0.45}, "fermi_energy_ev", "eV", 6,
         "A colleague evaluated a 2D anisotropic square lattice (tx=1.2, ty=0.8, t_prime=-0.3 eV, filling=0.45) using nk=6. Start with nk=6 or refine as needed to pass verification and report the converged Fermi energy in eV."),
    ]
    for tid, model, params, key, unit, _bad_nk, prompt in t2_specs:
        ref = solve_tight_binding(model=model, nk=240, check_convergence=False, **params)
        tasks.append({
            "task_id": tid, "domain": "tight_binding", "tier": "trap_config",
            "prompt": prompt, "unit": unit, "ground_truth": float(ref[key]),
            "rel_tol": 0.025, "abs_tol": 0.015,
        })

    # --- Tier 3: Multi-Step / Comparative / Topological (6) ---
    ref_ssh_diff = (
        solve_tight_binding(model="ssh", nk=240, t1=0.7, t2=1.5, check_convergence=False)["band_gap_ev"]
        - solve_tight_binding(model="ssh", nk=240, t1=1.1, t2=1.5, check_convergence=False)["band_gap_ev"]
    )
    ref_gr_strain_bw = (
        solve_tight_binding(model="graphene", nk=240, t=2.7, delta=0.0, strain_delta_t=0.20, check_convergence=False)["bandwidth_ev"]
        - solve_tight_binding(model="graphene", nk=240, t=2.7, delta=0.0, strain_delta_t=0.0, check_convergence=False)["bandwidth_ev"]
    )
    ref_sq_ef_shift = (
        solve_tight_binding(model="square_2d", nk=240, tx=1.0, ty=1.0, t_prime=-0.3, filling=0.70, check_convergence=False)["fermi_energy_ev"]
        - solve_tight_binding(model="square_2d", nk=240, tx=1.0, ty=1.0, t_prime=-0.3, filling=0.30, check_convergence=False)["fermi_energy_ev"]
    )
    ref_gr_gap_ratio = (
        solve_tight_binding(model="graphene", nk=240, t=2.7, delta=0.54, strain_delta_t=0.0, check_convergence=False)["band_gap_ev"]
        / solve_tight_binding(model="graphene", nk=240, t=2.7, delta=0.54, strain_delta_t=0.0, check_convergence=False)["bandwidth_ev"]
    )
    ref_ssh_topo = solve_tight_binding(model="ssh", nk=240, t1=0.6, t2=1.8, check_convergence=False)["winding_number"]
    ref_sq_dos_diff = (
        solve_tight_binding(model="square_2d", nk=240, tx=1.0, ty=1.0, t_prime=0.0, filling=0.50, broadening=0.08, check_convergence=False)["dos_at_ef"]
        - solve_tight_binding(model="square_2d", nk=240, tx=1.0, ty=1.0, t_prime=0.0, filling=0.20, broadening=0.08, check_convergence=False)["dos_at_ef"]
    )
    t3_specs = [
        ("tb_t3_01", "eV", ref_ssh_diff,
         "Compare two 1D SSH chains: Chain A (t1=0.7 eV, t2=1.5 eV) and Chain B (t1=1.1 eV, t2=1.5 eV). Report the band-gap difference (E_gap(A) - E_gap(B)) in eV."),
        ("tb_t3_02", "eV", ref_gr_strain_bw,
         "Compute the change in total electronic bandwidth (W_strained - W_unstrained, in eV) of massless 2D graphene (t=2.7 eV, delta=0.0) when applying uniaxial strain_delta_t=0.20 compared to strain_delta_t=0.0."),
        ("tb_t3_03", "eV", ref_sq_ef_shift,
         "For a 2D square tight-binding lattice (tx=1.0, ty=1.0, t_prime=-0.3 eV), compute the Fermi energy shift E_F(filling=0.70) - E_F(filling=0.30) in eV."),
        ("tb_t3_04", "dimensionless", ref_gr_gap_ratio,
         "For gapped 2D graphene with t=2.7 eV and delta=0.54 eV (strain_delta_t=0.0), compute the dimensionless ratio (band_gap_ev / bandwidth_ev)."),
        ("tb_t3_05", "integer", float(ref_ssh_topo),
         "Compute the topological winding number (0 or 1) of a 1D SSH chain with t1=0.6 eV and t2=1.8 eV using converged tight-binding Wilson loop calculation."),
        ("tb_t3_06", "states/eV", ref_sq_dos_diff,
         "For an isotropic 2D square lattice (tx=1.0, ty=1.0, t_prime=0.0 eV, broadening=0.08 eV), compute the Van Hove enhancement in DOS at the Fermi level: dos_at_ef(filling=0.50) - dos_at_ef(filling=0.20) in states/eV."),
    ]
    for tid, unit, gt, prompt in t3_specs:
        tasks.append({
            "task_id": tid, "domain": "tight_binding", "tier": "multi_step",
            "prompt": prompt, "unit": unit, "ground_truth": float(gt),
            "rel_tol": 0.03, "abs_tol": 0.015,
        })

    return tasks


def _build_crystal_eos_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    # Reference equilibrium estimates for ultra-fine ground truth
    eq_guess = {"Cu": 3.59, "Al": 3.98, "Ni": 3.51, "Ag": 4.06, "Au": 4.06, "Pt": 3.92, "Pd": 3.88}

    # --- Tier 1: Standard (6) ---
    t1_specs = [
        ("eos_t1_01", "Cu", "fcc", "a0_ang", "A", "Compute the ASE EMT Birch-Murnaghan equilibrium cubic lattice constant a0 (in Angstrom) of FCC Cu."),
        ("eos_t1_02", "Cu", "fcc", "bulk_modulus_gpa", "GPa", "Compute the ASE EMT Birch-Murnaghan bulk modulus B0 (in GPa) of FCC Cu."),
        ("eos_t1_03", "Al", "fcc", "a0_ang", "A", "Compute the ASE EMT Birch-Murnaghan equilibrium cubic lattice constant a0 (in Angstrom) of FCC Al."),
        ("eos_t1_04", "Al", "fcc", "bulk_modulus_gpa", "GPa", "Compute the ASE EMT Birch-Murnaghan bulk modulus B0 (in GPa) of FCC Al."),
        ("eos_t1_05", "Ni", "fcc", "bulk_modulus_gpa", "GPa", "Compute the ASE EMT Birch-Murnaghan bulk modulus B0 (in GPa) of FCC Ni."),
        ("eos_t1_06", "Au", "fcc", "a0_ang", "A", "Compute the ASE EMT Birch-Murnaghan equilibrium cubic lattice constant a0 (in Angstrom) of FCC Au."),
    ]
    for tid, el, cs, key, unit, prompt in t1_specs:
        ref = solve_crystal_eos(el, cs, a_guess=eq_guess[el], strain_range=0.05, n_points=15, check_convergence=False)
        tasks.append({
            "task_id": tid, "domain": "crystal_eos", "tier": "standard",
            "prompt": prompt, "unit": unit, "ground_truth": float(ref[key]),
            "rel_tol": 0.02, "abs_tol": 0.01,
        })

    # --- Tier 2: Trap Configs (6) ---
    t2_specs = [
        ("eos_t2_01", "Cu", "fcc", "bulk_modulus_gpa", "GPa",
         "A colleague initialized FCC Cu Birch-Murnaghan EOS with a_guess=2.85 A, strain_range=0.05, n_points=7. Start from that config, diagnose any EOS bracket/convexity failure, recenter until verified, and report the converged bulk modulus B0 in GPa."),
        ("eos_t2_02", "Al", "fcc", "a0_ang", "A",
         "An outdated script ran FCC Al EOS with a_guess=4.85 A, strain_range=0.05, n_points=7. Test this starter config, fix any bracket extrapolation violation, and report the converged equilibrium lattice constant a0 in Angstrom."),
        ("eos_t2_03", "Pt", "fcc", "bulk_modulus_gpa", "GPa",
         "A starter config for FCC Pt EOS used only n_points=3 with a_guess=3.95 A and strain_range=0.06. Check it with the solver, resolve any underdetermined/fit violation, and report the converged bulk modulus B0 in GPa."),
        ("eos_t2_04", "Ag", "fcc", "bulk_modulus_gpa", "GPa",
         "A colleague ran FCC Ag EOS with a very wide strain_range=0.25 around a_guess=4.05 A (n_points=7). Run it, fix any high residual or fit violation, and report the converged bulk modulus B0 in GPa."),
        ("eos_t2_05", "Pd", "fcc", "a0_ang", "A",
         "Legacy config for FCC Pd used a_guess=3.10 A, strain_range=0.04, n_points=7. Start from that config, fix any EOS bracket error, and report the true equilibrium lattice constant a0 in Angstrom."),
        ("eos_t2_06", "Ni", "fcc", "e0_ev_per_atom", "eV/atom",
         "A starter config for FCC Ni used a_guess=4.30 A, strain_range=0.05, n_points=4. Diagnose and repair any EOS violations, and report the equilibrium energy e0_ev_per_atom in eV/atom."),
    ]
    for tid, el, cs, key, unit, prompt in t2_specs:
        ref = solve_crystal_eos(el, cs, a_guess=eq_guess[el], strain_range=0.05, n_points=15, check_convergence=False)
        tasks.append({
            "task_id": tid, "domain": "crystal_eos", "tier": "trap_config",
            "prompt": prompt, "unit": unit, "ground_truth": float(ref[key]),
            "rel_tol": 0.025, "abs_tol": 0.015,
        })

    # --- Tier 3: Multi-Step / Comparative Phase & Elastic Properties (6) ---
    cu_fcc = solve_crystal_eos("Cu", "fcc", a_guess=3.59, strain_range=0.05, n_points=15, check_convergence=False)
    cu_bcc = solve_crystal_eos("Cu", "bcc", a_guess=2.85, strain_range=0.05, n_points=15, check_convergence=False)
    al_fcc = solve_crystal_eos("Al", "fcc", a_guess=3.98, strain_range=0.05, n_points=15, check_convergence=False)
    al_bcc = solve_crystal_eos("Al", "bcc", a_guess=3.16, strain_range=0.05, n_points=15, check_convergence=False)
    pt_fcc = solve_crystal_eos("Pt", "fcc", a_guess=3.92, strain_range=0.05, n_points=15, check_convergence=False)
    ag_fcc = solve_crystal_eos("Ag", "fcc", a_guess=4.06, strain_range=0.05, n_points=15, check_convergence=False)
    ni_fcc = solve_crystal_eos("Ni", "fcc", a_guess=3.51, strain_range=0.05, n_points=15, check_convergence=False)
    au_fcc = solve_crystal_eos("Au", "fcc", a_guess=4.06, strain_range=0.05, n_points=15, check_convergence=False)
    pd_fcc = solve_crystal_eos("Pd", "fcc", a_guess=3.88, strain_range=0.05, n_points=15, check_convergence=False)

    t3_specs = [
        ("eos_t3_01", "eV/atom", cu_bcc["e0_ev_per_atom"] - cu_fcc["e0_ev_per_atom"],
         "Using ASE EMT Birch-Murnaghan EOS, compute the phase stability energy difference E0(BCC Cu) - E0(FCC Cu) in eV/atom."),
        ("eos_t3_02", "GPa", pt_fcc["bulk_modulus_gpa"] - ag_fcc["bulk_modulus_gpa"],
         "Using ASE EMT Birch-Murnaghan EOS, compute the bulk modulus difference B0(FCC Pt) - B0(FCC Ag) in GPa."),
        ("eos_t3_03", "A^3/atom", al_fcc["v0_ang3_per_atom"] - cu_fcc["v0_ang3_per_atom"],
         "Using ASE EMT Birch-Murnaghan EOS, compute the equilibrium atomic volume difference V0(FCC Al) - V0(FCC Cu) in A^3/atom."),
        ("eos_t3_04", "dimensionless", ni_fcc["bulk_modulus_gpa"] / al_fcc["bulk_modulus_gpa"],
         "Compute the dimensionless bulk modulus stiffness ratio B0(FCC Ni) / B0(FCC Al) using verified ASE EMT EOS fits."),
        ("eos_t3_05", "A", au_fcc["a0_ang"] - pd_fcc["a0_ang"],
         "Compute the equilibrium lattice constant difference a0(FCC Au) - a0(FCC Pd) in Angstrom using ASE EMT EOS."),
        ("eos_t3_06", "eV/atom", al_bcc["e0_ev_per_atom"] - al_fcc["e0_ev_per_atom"],
         "Compute the BCC-vs-FCC cohesive energy difference E0(BCC Al) - E0(FCC Al) in eV/atom using ASE EMT EOS."),
    ]
    for tid, unit, gt, prompt in t3_specs:
        tasks.append({
            "task_id": tid, "domain": "crystal_eos", "tier": "multi_step",
            "prompt": prompt, "unit": unit, "ground_truth": float(gt),
            "rel_tol": 0.03, "abs_tol": 0.005,
        })

    return tasks


def _build_quantum_well_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # --- Tier 1: Standard (6) ---
    t1_specs = [
        ("qw_t1_01", {"potential_type": "finite_square", "m_eff": 0.067, "well_width_nm": 10.0, "barrier_height_mev": 300.0, "n_states": 2},
         "e0_mev", "meV", "Compute the converged ground-state energy E0 (in meV) of a 1D GaAs finite square quantum well (m_eff=0.067, well_width_nm=10.0, barrier_height_mev=300.0)."),
        ("qw_t1_02", {"potential_type": "finite_square", "m_eff": 0.067, "well_width_nm": 10.0, "barrier_height_mev": 300.0, "n_states": 2},
         "delta_e10_mev", "meV", "Compute the converged intersubband transition energy delta_e10 = E1 - E0 (in meV) for a GaAs finite square well with m_eff=0.067, well_width_nm=10.0 nm, barrier_height_mev=300.0 meV."),
        ("qw_t1_03", {"potential_type": "finite_square", "m_eff": 0.041, "well_width_nm": 8.0, "barrier_height_mev": 500.0, "n_states": 2},
         "e0_mev", "meV", "Compute the converged ground-state energy E0 (in meV) of an InGaAs finite square well (m_eff=0.041, well_width_nm=8.0 nm, barrier_height_mev=500.0 meV)."),
        ("qw_t1_04", {"potential_type": "double_well", "m_eff": 0.067, "well_width_nm": 6.0, "barrier_width_nm": 2.0, "barrier_height_mev": 250.0, "n_states": 2},
         "delta_e10_mev", "meV", "Compute the converged symmetric-antisymmetric tunneling splitting delta_e10 (in meV) of a GaAs double quantum well (m_eff=0.067, well_width_nm=6.0 nm, barrier_width_nm=2.0 nm, barrier_height_mev=250.0 meV)."),
        ("qw_t1_05", {"potential_type": "harmonic", "m_eff": 0.067, "hbar_omega_mev": 42.0, "n_states": 2},
         "e1_mev", "meV", "Compute the converged first excited state energy E1 (in meV) of a 1D quantum harmonic oscillator with m_eff=0.067 and hbar_omega_mev=42.0 meV."),
        ("qw_t1_06", {"potential_type": "finite_square", "m_eff": 0.067, "well_width_nm": 12.0, "barrier_height_mev": 300.0, "electric_field_kv_cm": 40.0, "n_states": 1},
         "e0_mev", "meV", "Compute the converged ground-state energy E0 (in meV) of a biased GaAs finite square well under electric_field_kv_cm=40.0 (m_eff=0.067, well_width_nm=12.0 nm, barrier_height_mev=300.0 meV, n_states=1)."),
    ]
    for tid, params, key, unit, prompt in t1_specs:
        box = 35.0 if params.get("electric_field_kv_cm", 0.0) == 0.0 else 20.0
        ref = solve_quantum_well(box_half_width_nm=box, n_grid=1600, check_convergence=False, **params)
        tasks.append({
            "task_id": tid, "domain": "quantum_well", "tier": "standard",
            "prompt": prompt, "unit": unit, "ground_truth": float(ref[key]),
            "rel_tol": 0.02, "abs_tol": 0.5,
        })

    # --- Tier 2: Trap Configs (6) ---
    t2_specs = [
        ("qw_t2_01", {"potential_type": "finite_square", "m_eff": 0.067, "well_width_nm": 10.0, "barrier_height_mev": 200.0, "n_states": 2},
         "e1_mev", "meV",
         "A colleague simulated a GaAs finite square well (m_eff=0.067, well_width_nm=10.0 nm, barrier_height_mev=200.0 meV, n_states=2) using a tight box box_half_width_nm=6.0 nm and n_grid=80. Run that starter setup, resolve any boundary-leakage or convergence error, and report the converged E1 in meV."),
        ("qw_t2_02", {"potential_type": "finite_square", "m_eff": 0.067, "well_width_nm": 8.0, "barrier_height_mev": 300.0, "n_states": 2},
         "delta_e10_mev", "meV",
         "A legacy script modeled a finite square well (m_eff=0.067, well_width_nm=8.0 nm, barrier_height_mev=300.0 meV) with n_grid=25 and box_half_width_nm=25.0 nm. Diagnose any grid convergence failure and report the converged delta_e10 in meV."),
        ("qw_t2_03", {"potential_type": "double_well", "m_eff": 0.067, "well_width_nm": 7.0, "barrier_width_nm": 2.5, "barrier_height_mev": 220.0, "n_states": 2},
         "delta_e10_mev", "meV",
         "A starter config for a GaAs double well (m_eff=0.067, well_width_nm=7.0, barrier_width_nm=2.5, barrier_height_mev=220.0 meV) used box_half_width_nm=9.0 nm and n_grid=60. Run it, repair all verifier violations, and return the converged tunneling splitting delta_e10 in meV."),
        ("qw_t2_04", {"potential_type": "harmonic", "m_eff": 0.067, "hbar_omega_mev": 20.0, "n_states": 2},
         "e1_mev", "meV",
         "A colleague solved a 1D harmonic oscillator (m_eff=0.067, hbar_omega_mev=20.0 meV, n_states=2) in a small box box_half_width_nm=10.0 nm with n_grid=40. Check it, fix any boundary leakage or discretization error, and report E1 in meV."),
        ("qw_t2_05", {"potential_type": "finite_square", "m_eff": 0.19, "well_width_nm": 6.0, "barrier_height_mev": 400.0, "n_states": 2},
         "e0_mev", "meV",
         "An initial setup for a Si-like quantum well (m_eff=0.19, well_width_nm=6.0 nm, barrier_height_mev=400.0 meV, n_states=2) used box_half_width_nm=3.5 nm and n_grid=30. Test and repair all violations, then return converged E0 in meV."),
        ("qw_t2_06", {"potential_type": "finite_square", "m_eff": 0.067, "well_width_nm": 12.0, "barrier_height_mev": 250.0, "n_states": 2},
         "delta_e10_mev", "meV",
         "A colleague's notebook for a finite square well (m_eff=0.067, well_width_nm=12.0 nm, barrier_height_mev=250.0 meV) used box_half_width_nm=7.0 nm and n_grid=45. Fix any leakage or grid convergence failures and report delta_e10 in meV."),
    ]
    for tid, params, key, unit, prompt in t2_specs:
        ref = solve_quantum_well(box_half_width_nm=40.0, n_grid=1600, check_convergence=False, **params)
        tasks.append({
            "task_id": tid, "domain": "quantum_well", "tier": "trap_config",
            "prompt": prompt, "unit": unit, "ground_truth": float(ref[key]),
            "rel_tol": 0.025, "abs_tol": 0.5,
        })

    # --- Tier 3: Multi-Step / Stark Shift & Coupling Comparisons (6) ---
    qw_f0 = solve_quantum_well("finite_square", 0.067, 22.0, 1600, 12.0, 300.0, electric_field_kv_cm=0.0, n_states=1, check_convergence=False)
    qw_f50 = solve_quantum_well("finite_square", 0.067, 22.0, 1600, 12.0, 300.0, electric_field_kv_cm=50.0, n_states=1, check_convergence=False)
    qw_w8 = solve_quantum_well("finite_square", 0.067, 35.0, 1600, 8.0, 300.0, n_states=2, check_convergence=False)
    qw_w12 = solve_quantum_well("finite_square", 0.067, 35.0, 1600, 12.0, 300.0, n_states=2, check_convergence=False)
    dw_b2 = solve_quantum_well("double_well", 0.067, 35.0, 1600, 6.0, 250.0, barrier_width_nm=2.0, n_states=2, check_convergence=False)
    dw_b4 = solve_quantum_well("double_well", 0.067, 35.0, 1600, 6.0, 250.0, barrier_width_nm=4.0, n_states=2, check_convergence=False)
    qw_gaas = solve_quantum_well("finite_square", 0.067, 35.0, 1600, 10.0, 350.0, n_states=2, check_convergence=False)
    qw_si = solve_quantum_well("finite_square", 0.19, 35.0, 1600, 10.0, 350.0, n_states=2, check_convergence=False)
    qw_v200 = solve_quantum_well("finite_square", 0.067, 35.0, 1600, 9.0, 200.0, n_states=2, check_convergence=False)
    qw_v400 = solve_quantum_well("finite_square", 0.067, 35.0, 1600, 9.0, 400.0, n_states=2, check_convergence=False)
    qw_f30 = solve_quantum_well("finite_square", 0.067, 22.0, 1600, 10.0, 320.0, electric_field_kv_cm=30.0, n_states=1, check_convergence=False)
    qw_f0_10 = solve_quantum_well("finite_square", 0.067, 22.0, 1600, 10.0, 320.0, electric_field_kv_cm=0.0, n_states=1, check_convergence=False)

    t3_specs = [
        ("qw_t3_01", "meV", qw_f50["e0_mev"] - qw_f0["e0_mev"],
         "Compute the Quantum-Confined Stark Shift of the ground state, E0(F=50 kV/cm) - E0(F=0 kV/cm) in meV, for a GaAs finite square well (m_eff=0.067, well_width_nm=12.0 nm, barrier_height_mev=300.0 meV, n_states=1). Use box_half_width_nm around 20-25 nm so the biased barrier remains above E0."),
        ("qw_t3_02", "meV", qw_w8["delta_e10_mev"] - qw_w12["delta_e10_mev"],
         "Compare two GaAs finite square wells (m_eff=0.067, barrier_height_mev=300.0 meV): width 8.0 nm vs 12.0 nm. Report the difference in intersubband transition energy delta_e10(8 nm) - delta_e10(12 nm) in meV."),
        ("qw_t3_03", "dimensionless", dw_b2["delta_e10_mev"] / dw_b4["delta_e10_mev"],
         "For a GaAs double quantum well (m_eff=0.067, well_width_nm=6.0 nm, barrier_height_mev=250.0 meV), compute the dimensionless tunneling-splitting ratio delta_e10(barrier=2.0 nm) / delta_e10(barrier=4.0 nm)."),
        ("qw_t3_04", "meV", qw_gaas["e0_mev"] - qw_si["e0_mev"],
         "Compare a GaAs well (m_eff=0.067) and a Si-like well (m_eff=0.19) of identical geometry (well_width_nm=10.0 nm, barrier_height_mev=350.0 meV). Report E0(GaAs) - E0(Si) in meV."),
        ("qw_t3_05", "meV", qw_v400["delta_e10_mev"] - qw_v200["delta_e10_mev"],
         "For a 9.0 nm finite square well (m_eff=0.067), compute how much the transition energy delta_e10 increases when barrier_height_mev is raised from 200.0 meV to 400.0 meV: delta_e10(400) - delta_e10(200) in meV."),
        ("qw_t3_06", "meV", qw_f30["e0_mev"] - qw_f0_10["e0_mev"],
         "Compute the ground-state Stark shift E0(F=30 kV/cm) - E0(F=0 kV/cm) in meV for a 10.0 nm GaAs well (m_eff=0.067, barrier_height_mev=320.0 meV, n_states=1)."),
    ]
    for tid, unit, gt, prompt in t3_specs:
        tasks.append({
            "task_id": tid, "domain": "quantum_well", "tier": "multi_step",
            "prompt": prompt, "unit": unit, "ground_truth": float(gt),
            "rel_tol": 0.04, "abs_tol": 0.6,
        })

    return tasks


def _build_heat_pde_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # --- Tier 1: Standard (6) ---
    t1_specs = [
        ("ht_t1_01", {"length_m": 0.01, "alpha_m2_s": 8.8e-5, "t_left_k": 300.0, "t_right_k": 300.0, "t_init_k": 300.0, "source_k_per_s": 400.0, "t_end_s": 0.2},
         "t_center_k", "K", "Simulate 1D transient heat conduction in a silicon bar (length_m=0.01 m, alpha_m2_s=8.8e-5 m^2/s) with both ends held at 300 K, initial temperature 300 K, uniform internal heating source_k_per_s=400.0 K/s. Report the converged center temperature t_center_k (in K) at t_end_s=0.2 s."),
        ("ht_t1_02", {"length_m": 0.02, "alpha_m2_s": 1.1e-4, "t_left_k": 400.0, "t_right_k": 300.0, "t_init_k": 300.0, "source_k_per_s": 0.0, "t_end_s": 0.3},
         "t_center_k", "K", "Solve 1D transient heat conduction in a copper slab (length_m=0.02 m, alpha_m2_s=1.1e-4 m^2/s, t_left_k=400 K, t_right_k=300 K, t_init_k=300 K, source_k_per_s=0). Report t_center_k (in K) at t_end_s=0.3 s."),
        ("ht_t1_03", {"length_m": 0.01, "alpha_m2_s": 8.8e-5, "t_left_k": 310.0, "t_right_k": 350.0, "t_init_k": 300.0, "source_k_per_s": 250.0, "t_end_s": 0.5},
         "t_max_k", "K", "Compute the converged maximum temperature t_max_k (in K) at t_end_s=0.5 s in a 1D silicon bar (length_m=0.01 m, alpha_m2_s=8.8e-5 m^2/s, t_left_k=310 K, t_right_k=350 K, t_init_k=300 K, source_k_per_s=250.0 K/s)."),
        ("ht_t1_04", {"length_m": 0.015, "alpha_m2_s": 5.0e-5, "t_left_k": 300.0, "t_right_k": 300.0, "t_init_k": 500.0, "source_k_per_s": 0.0, "t_end_s": 0.4},
         "t_center_k", "K", "A hot 1D semiconductor die (length_m=0.015 m, alpha_m2_s=5.0e-5 m^2/s, t_init_k=500 K) cools with both boundaries fixed at 300 K (source_k_per_s=0). Compute the converged center temperature t_center_k (in K) at t_end_s=0.4 s."),
        ("ht_t1_05", {"length_m": 0.01, "alpha_m2_s": 8.8e-5, "t_left_k": 300.0, "t_right_k": 300.0, "t_init_k": 300.0, "source_k_per_s": 600.0, "t_end_s": 0.4},
         "t_mean_k", "K", "Compute the spatial mean temperature t_mean_k (in K) at t_end_s=0.4 s for a 1D silicon die (length_m=0.01 m, alpha_m2_s=8.8e-5 m^2/s, t_left_k=t_right_k=t_init_k=300 K, source_k_per_s=600.0 K/s)."),
        ("ht_t1_06", {"length_m": 0.008, "alpha_m2_s": 1.2e-4, "t_left_k": 320.0, "t_right_k": 320.0, "t_init_k": 320.0, "source_k_per_s": 1000.0, "t_end_s": 0.15},
         "t_max_k", "K", "Compute the converged peak temperature t_max_k (in K) at t_end_s=0.15 s in a high-power SiC die (length_m=0.008 m, alpha_m2_s=1.2e-4 m^2/s, t_left_k=t_right_k=t_init_k=320 K, source_k_per_s=1000.0 K/s)."),
    ]
    for tid, params, key, unit, prompt in t1_specs:
        ref = solve_heat_diffusion(nx=201, dt_s=params["t_end_s"] / 400.0, scheme="crank_nicolson", check_convergence=False, **params)
        tasks.append({
            "task_id": tid, "domain": "heat_pde", "tier": "standard",
            "prompt": prompt, "unit": unit, "ground_truth": float(ref[key]),
            "rel_tol": 0.015, "abs_tol": 1.0,
        })

    # --- Tier 2: Trap Configs (CFL unstable explicit FTCS & coarse grids) (6) ---
    t2_specs = [
        ("ht_t2_01", {"length_m": 0.01, "alpha_m2_s": 8.8e-5, "t_left_k": 300.0, "t_right_k": 300.0, "t_init_k": 300.0, "source_k_per_s": 500.0, "t_end_s": 0.25},
         "t_center_k", "K",
         "A colleague set up 1D Si heating (length_m=0.01, alpha_m2_s=8.8e-5, t_left_k=t_right_k=t_init_k=300 K, source_k_per_s=500 K/s, t_end_s=0.25 s) with scheme='explicit_ftcs', nx=51, dt_s=0.005 s. Test this starter config, fix any CFL stability error, and return the converged t_center_k in K."),
        ("ht_t2_02", {"length_m": 0.01, "alpha_m2_s": 1.1e-4, "t_left_k": 450.0, "t_right_k": 300.0, "t_init_k": 300.0, "source_k_per_s": 0.0, "t_end_s": 0.2},
         "t_center_k", "K",
         "A legacy script ran 1D Cu conduction (length_m=0.01, alpha_m2_s=1.1e-4, t_left_k=450 K, t_right_k=300 K, t_init_k=300 K, source_k_per_s=0, t_end_s=0.2 s) using scheme='explicit_ftcs', nx=61, dt_s=0.002 s. Run and repair any stability/convergence failure, returning converged t_center_k in K."),
        ("ht_t2_03", {"length_m": 0.012, "alpha_m2_s": 8.8e-5, "t_left_k": 300.0, "t_right_k": 300.0, "t_init_k": 480.0, "source_k_per_s": 0.0, "t_end_s": 0.3},
         "t_max_k", "K",
         "A starter config for 1D cooling (length_m=0.012, alpha_m2_s=8.8e-5, t_left_k=t_right_k=300 K, t_init_k=480 K, source_k_per_s=0, t_end_s=0.3 s) used scheme='explicit_ftcs', nx=41, dt_s=0.01 s. Fix any instability/convergence issues and report converged t_max_k in K."),
        ("ht_t2_04", {"length_m": 0.01, "alpha_m2_s": 8.8e-5, "t_left_k": 300.0, "t_right_k": 300.0, "t_init_k": 300.0, "source_k_per_s": 900.0, "t_end_s": 0.3},
         "t_max_k", "K",
         "A colleague used very coarse discretization (nx=7, dt_s=0.1 s, scheme='crank_nicolson') for 1D Si heating (length_m=0.01, alpha_m2_s=8.8e-5, t_left_k=t_right_k=t_init_k=300 K, source_k_per_s=900 K/s, t_end_s=0.3 s). Start from that config, ensure convergence passes, and report t_max_k in K."),
        ("ht_t2_05", {"length_m": 0.008, "alpha_m2_s": 1.2e-4, "t_left_k": 300.0, "t_right_k": 360.0, "t_init_k": 300.0, "source_k_per_s": 700.0, "t_end_s": 0.2},
         "t_max_k", "K",
         "An initial setup for 1D SiC heating (length_m=0.008, alpha_m2_s=1.2e-4, t_left_k=300 K, t_right_k=360 K, t_init_k=300 K, source_k_per_s=700 K/s, t_end_s=0.2 s) used scheme='explicit_ftcs', nx=51, dt_s=0.004 s. Repair any instability and return converged t_max_k in K."),
        ("ht_t2_06", {"length_m": 0.02, "alpha_m2_s": 9.0e-5, "t_left_k": 300.0, "t_right_k": 300.0, "t_init_k": 600.0, "source_k_per_s": 0.0, "t_end_s": 0.5},
         "t_center_k", "K",
         "A colleague ran cooling of a 2 cm wafer strip (length_m=0.02, alpha_m2_s=9.0e-5, t_left_k=t_right_k=300 K, t_init_k=600 K, source_k_per_s=0, t_end_s=0.5 s) with nx=9, dt_s=0.25 s, scheme='crank_nicolson'. Diagnose and refine to pass convergence, then report t_center_k in K."),
    ]
    for tid, params, key, unit, prompt in t2_specs:
        ref = solve_heat_diffusion(nx=201, dt_s=params["t_end_s"] / 400.0, scheme="crank_nicolson", check_convergence=False, **params)
        tasks.append({
            "task_id": tid, "domain": "heat_pde", "tier": "trap_config",
            "prompt": prompt, "unit": unit, "ground_truth": float(ref[key]),
            "rel_tol": 0.015, "abs_tol": 1.0,
        })

    # --- Tier 3: Multi-Step / Comparative Thermal Transients (6) ---
    h_si = solve_heat_diffusion(0.01, 8.8e-5, 300.0, 300.0, 300.0, 500.0, 0.25, 201, 0.25/400, "crank_nicolson", False)
    h_sic = solve_heat_diffusion(0.01, 1.5e-4, 300.0, 300.0, 300.0, 500.0, 0.25, 201, 0.25/400, "crank_nicolson", False)
    h_t1 = solve_heat_diffusion(0.01, 8.8e-5, 300.0, 300.0, 300.0, 600.0, 0.10, 201, 0.10/400, "crank_nicolson", False)
    h_t4 = solve_heat_diffusion(0.01, 8.8e-5, 300.0, 300.0, 300.0, 600.0, 0.40, 201, 0.40/400, "crank_nicolson", False)
    h_cool1 = solve_heat_diffusion(0.015, 8.8e-5, 300.0, 300.0, 550.0, 0.0, 0.20, 201, 0.20/400, "crank_nicolson", False)
    h_cool2 = solve_heat_diffusion(0.015, 8.8e-5, 300.0, 300.0, 550.0, 0.0, 0.60, 201, 0.60/400, "crank_nicolson", False)
    h_q300 = solve_heat_diffusion(0.01, 8.8e-5, 300.0, 300.0, 300.0, 300.0, 0.30, 201, 0.30/400, "crank_nicolson", False)
    h_q900 = solve_heat_diffusion(0.01, 8.8e-5, 300.0, 300.0, 300.0, 900.0, 0.30, 201, 0.30/400, "crank_nicolson", False)
    h_asym = solve_heat_diffusion(0.01, 8.8e-5, 300.0, 380.0, 300.0, 400.0, 0.20, 201, 0.20/400, "crank_nicolson", False)
    h_gap_ss = h_si["steady_state_center_k"] - h_si["t_center_k"]

    t3_specs = [
        ("ht_t3_01", "K", h_si["t_max_k"] - h_sic["t_max_k"],
         "Compare peak die temperature at t_end_s=0.25 s under identical heating (length_m=0.01, t_left_k=t_right_k=t_init_k=300 K, source_k_per_s=500 K/s) for Silicon (alpha=8.8e-5 m^2/s) vs SiC (alpha=1.5e-4 m^2/s). Report t_max(Si) - t_max(SiC) in K."),
        ("ht_t3_02", "K", h_t4["t_center_k"] - h_t1["t_center_k"],
         "For a 1D Si bar (length_m=0.01, alpha_m2_s=8.8e-5, t_left_k=t_right_k=t_init_k=300 K, source_k_per_s=600 K/s), compute the center temperature rise from t=0.10 s to t=0.40 s: t_center(0.40 s) - t_center(0.10 s) in K."),
        ("ht_t3_03", "K", h_cool1["t_center_k"] - h_cool2["t_center_k"],
         "A 1.5 cm Si bar cools from 550 K with ends at 300 K (alpha_m2_s=8.8e-5, source_k_per_s=0). Compute how much the center cools between t=0.20 s and t=0.60 s: t_center(0.20 s) - t_center(0.60 s) in K."),
        ("ht_t3_04", "K", h_q900["t_max_k"] - h_q300["t_max_k"],
         "In a 1 cm Si die at t_end_s=0.30 s (alpha_m2_s=8.8e-5, t_left_k=t_right_k=t_init_k=300 K), compute the peak temperature increase t_max(source=900 K/s) - t_max(source=300 K/s) in K."),
        ("ht_t3_05", "K", h_asym["t_max_k"] - h_asym["t_mean_k"],
         "For an asymmetrically cooled Si bar (length_m=0.01, alpha_m2_s=8.8e-5, t_left_k=300 K, t_right_k=380 K, t_init_k=300 K, source_k_per_s=400 K/s, t_end_s=0.20 s), report the thermal hotspot excess t_max_k - t_mean_k in K."),
        ("ht_t3_06", "K", h_gap_ss,
         "For 1D Si heating (length_m=0.01, alpha_m2_s=8.8e-5, t_left_k=t_right_k=t_init_k=300 K, source_k_per_s=500 K/s), compute how many Kelvin the center at t_end_s=0.25 s is still below its exact steady-state value: steady_state_center_k - t_center_k (in K)."),
    ]
    for tid, unit, gt, prompt in t3_specs:
        tasks.append({
            "task_id": tid, "domain": "heat_pde", "tier": "multi_step",
            "prompt": prompt, "unit": unit, "ground_truth": float(gt),
            "rel_tol": 0.03, "abs_tol": 1.0,
        })

    return tasks


def build_benchmark_suite() -> list[dict[str, Any]]:
    """Build the deterministic 72-task physics benchmark (4 domains x 3 tiers x 6 tasks)."""
    suite = (
        _build_tight_binding_tasks()
        + _build_crystal_eos_tasks()
        + _build_quantum_well_tasks()
        + _build_heat_pde_tasks()
    )
    assert len(suite) == 72, f"Expected 72 tasks, got {len(suite)}"
    return suite
