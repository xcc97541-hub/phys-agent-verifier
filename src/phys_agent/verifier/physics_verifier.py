"""Deterministic Physics Verifier (zero-LLM mathematical & physical contract checker).

Every tool execution result is audited for:
  1. Parameter & domain legality (positive mass/diffusivity, non-overlapping atoms)
  2. Numerical stability (explicit FTCS CFL <= 0.5, no NaN/Inf, Kelvin T > 0)
  3. Conservation & symmetry invariants (Hermiticity, TRS, DOS norm, L2 norm, EOS convexity)
  4. Domain/bracket adequacy (bound-state boundary leakage, EOS V0 bracket interiority)
  5. Discretization convergence (automated 2x k-mesh / grid / time-step refinement audit)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class PhysicsViolation:
    code: str
    metric_name: str
    observed: float | str | bool | None
    threshold: str
    repair_hint: str


@dataclass
class VerificationResult:
    passed: bool
    tool_name: str
    violations: list[PhysicsViolation] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "tool_name": self.tool_name,
            "violation_codes": [v.code for v in self.violations],
            "violations": [asdict(v) for v in self.violations],
        }

    def format_feedback(self) -> str:
        if self.passed:
            return "VERIFIER_PASS: All physical invariants, stability, and convergence checks succeeded."
        lines = [
            f"VERIFIER_FAIL ({len(self.violations)} violation(s) in `{self.tool_name}`):",
        ]
        for v in self.violations:
            lines.append(
                f"- [{v.code}] {v.metric_name}={v.observed} (required: {v.threshold}). "
                f"Repair hint: {v.repair_hint}"
            )
        lines.append(
            "Revise the tool arguments to resolve ALL violations above and call the tool again."
        )
        return "\n".join(lines)


class DeterministicPhysicsVerifier:
    """Stateless deterministic verifier enforcing physics & numerical contracts."""

    def verify(
        self,
        tool_name: str,
        args: dict[str, Any],
        output: dict[str, Any],
    ) -> VerificationResult:
        if tool_name == "solve_tight_binding":
            return self._verify_tight_binding(args, output)
        if tool_name == "solve_crystal_eos":
            return self._verify_crystal_eos(args, output)
        if tool_name == "solve_quantum_well":
            return self._verify_quantum_well(args, output)
        if tool_name == "solve_heat_diffusion":
            return self._verify_heat_diffusion(args, output)
        return VerificationResult(
            passed=False,
            tool_name=tool_name,
            violations=[
                PhysicsViolation(
                    code="UNKNOWN_TOOL",
                    metric_name="tool_name",
                    observed=tool_name,
                    threshold="registered physics solver",
                    repair_hint="Choose one of solve_tight_binding, solve_crystal_eos, solve_quantum_well, solve_heat_diffusion.",
                )
            ],
        )

    def _verify_tight_binding(
        self, args: dict[str, Any], out: dict[str, Any]
    ) -> VerificationResult:
        v: list[PhysicsViolation] = []

        if out.get("hermiticity_err", 0.0) > 1e-10:
            v.append(
                PhysicsViolation(
                    code="HERMITICITY_VIOLATION",
                    metric_name="hermiticity_err",
                    observed=out["hermiticity_err"],
                    threshold="<= 1e-10",
                    repair_hint="Ensure real hopping parameters and Hermitian Hamiltonian specification.",
                )
            )

        if out.get("trs_err", 0.0) > 1e-8:
            v.append(
                PhysicsViolation(
                    code="SYMMETRY_VIOLATION",
                    metric_name="trs_err",
                    observed=out["trs_err"],
                    threshold="<= 1e-8",
                    repair_hint="Time-reversal symmetry E(k)=E(-k) failed; verify grid parity and hopping signs.",
                )
            )

        n_orb = float(out.get("n_orbitals", 2))
        dos_int = float(out.get("dos_integral", n_orb))
        if abs(dos_int - n_orb) > 0.03:
            v.append(
                PhysicsViolation(
                    code="SUM_RULE_VIOLATION",
                    metric_name="dos_integral",
                    observed=dos_int,
                    threshold=f"{n_orb} +- 0.03",
                    repair_hint="DOS sum rule violated; increase nk or adjust broadening to 0.05..0.15 eV.",
                )
            )

        conv = out.get("convergence_check")
        if conv is not None:
            tol = 0.015 if out.get("model") == "graphene" else 0.008
            delta = float(conv["delta_coarse_vs_fine"])
            if delta > tol:
                nk_cur = int(args.get("nk", out.get("nk", 10)))
                suggested = max(nk_cur * 3, 60)
                if out.get("model") == "graphene":
                    suggested = max(90, ((suggested + 2) // 3) * 3)
                v.append(
                    PhysicsViolation(
                        code="CONVERGENCE_NOT_MET",
                        metric_name=f"kmesh_delta_{conv['metric']}",
                        observed=delta,
                        threshold=f"<= {tol} eV",
                        repair_hint=(
                            f"k-mesh nk={nk_cur} is under-converged against nk={conv['nk_fine']}. "
                            f"Increase nk to >= {suggested} (for graphene, use a multiple of 3 to sample the K-point)."
                        ),
                    )
                )

        return VerificationResult(passed=(len(v) == 0), tool_name="solve_tight_binding", violations=v)

    def _verify_crystal_eos(
        self, args: dict[str, Any], out: dict[str, Any]
    ) -> VerificationResult:
        v: list[PhysicsViolation] = []

        if float(out.get("min_nn_dist_ang", 0.0)) < 1.0:
            v.append(
                PhysicsViolation(
                    code="UNPHYSICAL_GEOMETRY",
                    metric_name="min_nn_dist_ang",
                    observed=out.get("min_nn_dist_ang"),
                    threshold=">= 1.0 A",
                    repair_hint="Atoms overlap at this lattice constant; increase a_guess to realistic metal scale (3.5..4.2 A).",
                )
            )

        if int(out.get("n_points", 0)) < 5:
            v.append(
                PhysicsViolation(
                    code="UNDERDETERMINED_EOS",
                    metric_name="n_points",
                    observed=out.get("n_points"),
                    threshold=">= 5 volume points",
                    repair_hint="Birch-Murnaghan EOS has 4 free parameters; set n_points >= 9 for a well-conditioned fit.",
                )
            )

        if out.get("fit_failed", False):
            v.append(
                PhysicsViolation(
                    code="EOS_FIT_FAILED",
                    metric_name="fit_error",
                    observed=out.get("fit_error"),
                    threshold="successful Birch-Murnaghan EOS fit",
                    repair_hint="Use n_points >= 9 and center a_guess near equilibrium (3.5..4.1 A) with strain_range=0.05..0.07.",
                )
            )
            return VerificationResult(passed=False, tool_name="solve_crystal_eos", violations=v)

        b0_raw = out.get("bulk_modulus_gpa")
        b0 = float(b0_raw) if b0_raw is not None else -1.0
        if b0 <= 5.0 or b0 > 600.0:
            v.append(
                PhysicsViolation(
                    code="EOS_CONVEXITY_VIOLATION",
                    metric_name="bulk_modulus_gpa",
                    observed=b0,
                    threshold="5.0 < B0 <= 600.0 GPa",
                    repair_hint="Fitted bulk modulus is unphysical; recenter a_guess near the equilibrium lattice constant and use strain_range ~ 0.05-0.08.",
                )
            )

        if (not out.get("v0_in_bracket", False)) or out.get("min_at_boundary", False):
            a0_est = out.get("a0_ang")
            v.append(
                PhysicsViolation(
                    code="EOS_BRACKET_EXTRAPOLATION",
                    metric_name="v0_in_bracket",
                    observed=f"v0={out.get('v0_ang3_per_atom')} vs bracket={out.get('v_bracket_ang3')}",
                    threshold="v0 strictly inside sampled volume bracket",
                    repair_hint=(
                        f"Equilibrium volume fell outside/on edge of sampled strain bracket (current a_guess={out.get('a_guess_ang')} A, "
                        f"extrapolated a0~{a0_est} A). Recenter a_guess closer to the energy minimum with strain_range=0.06..0.08 and n_points>=9."
                    ),
                )
            )

        rmse = out.get("eos_rmse_ev")
        if rmse is not None and float(rmse) > 0.005:
            v.append(
                PhysicsViolation(
                    code="EOS_FIT_RESIDUAL_HIGH",
                    metric_name="eos_rmse_ev",
                    observed=rmse,
                    threshold="<= 0.005 eV/atom",
                    repair_hint="EOS fit residual is too high (strain_range may be too wide). Narrow strain_range to 0.04..0.07 around a0.",
                )
            )

        conv = out.get("convergence_check")
        if conv is not None:
            if float(conv["delta_a0_ang"]) > 0.005 or float(conv["rel_delta_b0"]) > 0.03:
                v.append(
                    PhysicsViolation(
                        code="CONVERGENCE_NOT_MET",
                        metric_name="eos_refinement_delta",
                        observed=conv,
                        threshold="delta_a0 <= 0.005 A and rel_delta_b0 <= 3%",
                        repair_hint="Increase n_points to >= 11 and center a_guess closer to the fitted a0 with strain_range=0.05.",
                    )
                )

        return VerificationResult(passed=(len(v) == 0), tool_name="solve_crystal_eos", violations=v)

    def _verify_quantum_well(
        self, args: dict[str, Any], out: dict[str, Any]
    ) -> VerificationResult:
        v: list[PhysicsViolation] = []

        if float(out.get("norm_error", 1.0)) > 1e-3:
            v.append(
                PhysicsViolation(
                    code="NORMALIZATION_VIOLATION",
                    metric_name="norm_error",
                    observed=out.get("norm_error"),
                    threshold="<= 1e-3",
                    repair_hint="Increase n_grid to improve continuum L2 wavefunction normalization.",
                )
            )

        if not out.get("requested_states_bound", True):
            v.append(
                PhysicsViolation(
                    code="UNBOUND_CONTINUUM_STATE",
                    metric_name="requested_states_bound",
                    observed=f"energies={out.get('energies_mev')} vs barrier={out.get('asymptotic_barrier_mev')} meV",
                    threshold="all requested states E_n < V_barrier",
                    repair_hint="Requested eigenstate is above the barrier height (unbound). Check well_width_nm, barrier_height_mev, m_eff, or reduce electric_field_kv_cm / box_half_width_nm.",
                )
            )

        leak = float(out.get("max_boundary_leakage", 1.0))
        if leak > 1e-3:
            cur_box = float(out.get("box_half_width_nm", 10.0))
            v.append(
                PhysicsViolation(
                    code="BOUNDARY_LEAKAGE",
                    metric_name="max_boundary_leakage",
                    observed=leak,
                    threshold="<= 1e-3",
                    repair_hint=(
                        f"Wavefunction amplitude leaks into artificial box walls at box_half_width_nm={cur_box}. "
                        f"Increase box_half_width_nm to >= {round(max(cur_box * 2.0, 20.0), 1)} nm and scale n_grid proportionally (>= 400)."
                    ),
                )
            )

        conv = out.get("convergence_check")
        if conv is not None:
            delta_mev = float(conv["max_state_delta_mev"])
            if delta_mev > 0.5:
                cur_n = int(out.get("n_grid", 100))
                v.append(
                    PhysicsViolation(
                        code="CONVERGENCE_NOT_MET",
                        metric_name="max_state_delta_mev",
                        observed=delta_mev,
                        threshold="<= 0.5 meV",
                        repair_hint=f"Finite-difference grid n_grid={cur_n} is too coarse. Increase n_grid to >= {min(max(cur_n * 3, 500), 1200)}.",
                    )
                )

        return VerificationResult(passed=(len(v) == 0), tool_name="solve_quantum_well", violations=v)

    def _verify_heat_diffusion(
        self, args: dict[str, Any], out: dict[str, Any]
    ) -> VerificationResult:
        v: list[PhysicsViolation] = []
        scheme = out.get("scheme")
        cfl = float(out.get("cfl_r", 0.0))

        if scheme == "explicit_ftcs" and cfl > 0.5:
            v.append(
                PhysicsViolation(
                    code="CFL_UNSTABLE",
                    metric_name="cfl_r",
                    observed=cfl,
                    threshold="<= 0.5 for explicit_ftcs",
                    repair_hint=(
                        f"Explicit FTCS violated CFL stability (r={cfl:.3f} > 0.5; max stable dt={out.get('max_stable_dt_explicit_s')} s). "
                        f"Either switch scheme='crank_nicolson' (unconditionally stable) or reduce dt_s below {out.get('max_stable_dt_explicit_s')} s."
                    ),
                )
            )

        if out.get("diverged", False):
            v.append(
                PhysicsViolation(
                    code="SOLVER_DIVERGED",
                    metric_name="diverged",
                    observed=True,
                    threshold="False (finite solution)",
                    repair_hint="Numerical blowup occurred; switch scheme='crank_nicolson' and use smaller dt_s.",
                )
            )
            return VerificationResult(passed=False, tool_name="solve_heat_diffusion", violations=v)

        t_min = float(out.get("t_min_k", 0.0))
        if t_min <= 0.0:
            v.append(
                PhysicsViolation(
                    code="UNPHYSICAL_TEMPERATURE",
                    metric_name="t_min_k",
                    observed=t_min,
                    threshold="> 0 K",
                    repair_hint="Negative Kelvin temperature indicates oscillation/instability. Use scheme='crank_nicolson' with smaller dt_s.",
                )
            )

        conv = out.get("convergence_check")
        if conv is not None:
            d_max = max(float(conv["delta_t_center_k"]), float(conv["delta_t_max_k"]))
            if d_max > 0.5:
                v.append(
                    PhysicsViolation(
                        code="CONVERGENCE_NOT_MET",
                        metric_name="grid_time_delta_k",
                        observed=d_max,
                        threshold="<= 0.5 K",
                        repair_hint=(
                            f"Thermal solution shifted by {d_max:.3f} K upon (2x nx, dt/2) refinement. "
                            f"Increase nx to >= {min(max(int(out.get('nx', 21)) * 2, 61), 151)} and reduce dt_s by 4x with scheme='crank_nicolson'."
                        ),
                    )
                )

        return VerificationResult(passed=(len(v) == 0), tool_name="solve_heat_diffusion", violations=v)
