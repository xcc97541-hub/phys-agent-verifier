"""Unit tests for all 4 physics solvers and deterministic physics verifier rules."""

from __future__ import annotations

import numpy as np

from phys_agent.solvers.crystal_eos import solve_crystal_eos
from phys_agent.solvers.heat_pde import solve_heat_diffusion
from phys_agent.solvers.quantum_well import solve_quantum_well
from phys_agent.solvers.tight_binding import solve_tight_binding
from phys_agent.verifier.physics_verifier import DeterministicPhysicsVerifier


def test_tight_binding_physics_and_verifier_catches_coarse_graphene() -> None:
    verifier = DeterministicPhysicsVerifier()

    # Exact SSH topological vs trivial phase check
    ssh_topo = solve_tight_binding(model="ssh", nk=120, t1=0.7, t2=1.7)
    assert np.isclose(ssh_topo["band_gap_ev"], 2.0, atol=1e-3)
    assert ssh_topo["winding_number"] == 1
    assert verifier.verify("solve_tight_binding", {"model": "ssh", "nk": 120}, ssh_topo).passed

    ssh_triv = solve_tight_binding(model="ssh", nk=120, t1=1.7, t2=0.7)
    assert ssh_triv["winding_number"] == 0

    # Coarse non-multiple-of-3 graphene nk=8 must trigger CONVERGENCE_NOT_MET
    gr_bad = solve_tight_binding(model="graphene", nk=8, t=2.7, delta=0.0)
    assert gr_bad["band_gap_ev"] > 0.2  # spurious fake gap!
    v_bad = verifier.verify("solve_tight_binding", {"model": "graphene", "nk": 8}, gr_bad)
    assert not v_bad.passed
    assert "CONVERGENCE_NOT_MET" in [x.code for x in v_bad.violations]

    # Refined nk=90 (multiple of 3) hits Dirac point K exactly and passes
    gr_good = solve_tight_binding(model="graphene", nk=90, t=2.7, delta=0.0)
    assert gr_good["band_gap_ev"] < 1e-4
    assert verifier.verify("solve_tight_binding", {"model": "graphene", "nk": 90}, gr_good).passed


def test_crystal_eos_ase_and_verifier_catches_bracket_miss() -> None:
    verifier = DeterministicPhysicsVerifier()

    # Off-center guess for Cu (true EMT a0 ~ 3.59 A)
    bad = solve_crystal_eos("Cu", "fcc", a_guess=2.85, strain_range=0.05, n_points=7)
    v_bad = verifier.verify("solve_crystal_eos", {"element": "Cu", "a_guess": 2.85}, bad)
    assert not v_bad.passed
    codes = {x.code for x in v_bad.violations}
    assert "EOS_BRACKET_EXTRAPOLATION" in codes

    # Underdetermined n_points=3
    bad3 = solve_crystal_eos("Pt", "fcc", a_guess=3.92, strain_range=0.05, n_points=3)
    v_bad3 = verifier.verify("solve_crystal_eos", {"element": "Pt", "n_points": 3}, bad3)
    assert "UNDERDETERMINED_EOS" in {x.code for x in v_bad3.violations}

    # Converged Cu EOS passes all checks
    good = solve_crystal_eos("Cu", "fcc", a_guess=3.59, strain_range=0.05, n_points=11)
    assert 3.55 <= good["a0_ang"] <= 3.63
    assert 120.0 <= good["bulk_modulus_gpa"] <= 160.0
    assert verifier.verify("solve_crystal_eos", {"element": "Cu", "a_guess": 3.59, "n_points": 11}, good).passed


def test_quantum_well_and_verifier_catches_leakage_and_coarse_grid() -> None:
    verifier = DeterministicPhysicsVerifier()

    # Tight box causes BOUNDARY_LEAKAGE
    bad = solve_quantum_well(
        "finite_square", m_eff=0.067, box_half_width_nm=6.0, n_grid=80, well_width_nm=10.0, barrier_height_mev=200.0, n_states=2
    )
    v_bad = verifier.verify("solve_quantum_well", {}, bad)
    assert not v_bad.passed
    assert "BOUNDARY_LEAKAGE" in {x.code for x in v_bad.violations}

    # Harmonic oscillator exact analytical E0 = 0.5*hw, E1 = 1.5*hw
    ho = solve_quantum_well("harmonic", m_eff=0.067, box_half_width_nm=35.0, n_grid=600, hbar_omega_mev=40.0, n_states=2)
    assert np.isclose(ho["e0_mev"], 20.0, atol=0.1)
    assert np.isclose(ho["e1_mev"], 60.0, atol=0.2)
    assert verifier.verify("solve_quantum_well", {}, ho).passed


def test_heat_pde_and_verifier_catches_cfl_instability() -> None:
    verifier = DeterministicPhysicsVerifier()

    # Explicit FTCS with r > 0.5 must be flagged CFL_UNSTABLE
    bad = solve_heat_diffusion(
        length_m=0.01, alpha_m2_s=8.8e-5, t_left_k=300.0, t_right_k=300.0, t_init_k=300.0,
        source_k_per_s=500.0, t_end_s=0.25, nx=51, dt_s=0.005, scheme="explicit_ftcs"
    )
    v_bad = verifier.verify("solve_heat_diffusion", {"scheme": "explicit_ftcs"}, bad)
    assert not v_bad.passed
    assert "CFL_UNSTABLE" in {x.code for x in v_bad.violations}

    # Crank-Nicolson unconditionally stable & accurate
    good = solve_heat_diffusion(
        length_m=0.01, alpha_m2_s=8.8e-5, t_left_k=300.0, t_right_k=300.0, t_init_k=300.0,
        source_k_per_s=500.0, t_end_s=0.25, nx=81, dt_s=0.0025, scheme="crank_nicolson"
    )
    assert not good["diverged"]
    assert good["t_center_k"] > 300.0
    assert verifier.verify("solve_heat_diffusion", {"scheme": "crank_nicolson"}, good).passed
