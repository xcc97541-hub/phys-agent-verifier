"""Pure-Python physics tool registry, strict schema validation, and safe execution dispatcher."""

from __future__ import annotations

import inspect
import math
from dataclasses import dataclass
from typing import Any, Callable

from phys_agent.solvers.crystal_eos import solve_crystal_eos
from phys_agent.solvers.heat_pde import solve_heat_diffusion
from phys_agent.solvers.quantum_well import solve_quantum_well
from phys_agent.solvers.tight_binding import solve_tight_binding


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters_doc: str
    fn: Callable[..., dict[str, Any]]


@dataclass
class ToolExecutionEnvelope:
    ok: bool
    tool_name: str
    args: dict[str, Any]
    output: dict[str, Any] | None = None
    error_code: str | None = None
    error_message: str | None = None


def _sanitize_args(fn: Callable[..., Any], raw_args: dict[str, Any]) -> dict[str, Any]:
    """Validate parameter names, reject NaN/Inf, and coerce numeric/bool primitives."""
    if not isinstance(raw_args, dict):
        raise TypeError(f"Tool arguments must be a JSON object, got {type(raw_args).__name__}.")

    sig = inspect.signature(fn)
    valid_params = set(sig.parameters.keys()) - {"check_convergence"}
    unknown = set(raw_args.keys()) - valid_params
    if unknown:
        raise ValueError(
            f"Unknown argument(s) {sorted(unknown)} for `{fn.__name__}`. "
            f"Allowed parameters: {sorted(valid_params)}."
        )

    cleaned: dict[str, Any] = {}
    for k, v in raw_args.items():
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            raise ValueError(f"Argument `{k}` must be finite, got {v}.")
        param = sig.parameters[k]
        default = param.default
        if isinstance(default, bool):
            cleaned[k] = bool(v)
        elif isinstance(default, int) and not isinstance(default, bool):
            if isinstance(v, bool):
                raise ValueError(f"Argument `{k}` expects int, got bool.")
            cleaned[k] = int(round(float(v)))
        elif isinstance(default, float):
            val_f = float(v)
            if math.isnan(val_f) or math.isinf(val_f):
                raise ValueError(f"Argument `{k}` must be finite float.")
            cleaned[k] = val_f
        else:
            cleaned[k] = v

    return cleaned


class PhysicsToolRegistry:
    """Zero-framework deterministic tool registry & safe executor."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {
            "solve_tight_binding": ToolSpec(
                name="solve_tight_binding",
                description="Condensed-matter tight-binding band structure, gap, Zak phase / winding number, Fermi level, and DOS.",
                parameters_doc=(
                    '{"model": "ssh"|"graphene"|"square_2d", "nk": int (e.g. 60..180; multiple of 3 for graphene), '
                    '"t1": float (eV, ssh), "t2": float (eV, ssh), '
                    '"t": float (eV, graphene), "delta": float (eV, graphene sublattice mass >=0), '
                    '"strain_delta_t": float (graphene fractional t1 strain), '
                    '"tx": float, "ty": float, "t_prime": float, "filling": float (0..1, square_2d), '
                    '"broadening": float (eV, default 0.08)}'
                ),
                fn=solve_tight_binding,
            ),
            "solve_crystal_eos": ToolSpec(
                name="solve_crystal_eos",
                description="ASE EMT crystal bulk Equation of State (Birch-Murnaghan): equilibrium lattice a0 (A), cohesive energy E0 (eV/atom), bulk modulus B0 (GPa).",
                parameters_doc=(
                    '{"element": "Cu"|"Al"|"Ni"|"Ag"|"Au"|"Pt"|"Pd", "crystalstructure": "fcc"|"bcc", '
                    '"a_guess": float (A, cubic lattice constant guess near equilibrium), '
                    '"strain_range": float (0.04..0.08 recommended), "n_points": int (>=9 recommended), '
                    '"eos_type": "birchmurnaghan"}'
                ),
                fn=solve_crystal_eos,
            ),
            "solve_quantum_well": ToolSpec(
                name="solve_quantum_well",
                description="1D semiconductor quantum well / double-well / harmonic oscillator Schrodinger eigensolver returning bound energies E0, E1 (meV) and transition delta_e10_mev.",
                parameters_doc=(
                    '{"potential_type": "finite_square"|"double_well"|"harmonic", '
                    '"m_eff": float (m*/m0, e.g. 0.067 for GaAs), "box_half_width_nm": float (nm, wide enough to avoid boundary leakage), '
                    '"n_grid": int (>=400 recommended), "well_width_nm": float, "barrier_height_mev": float, '
                    '"barrier_width_nm": float (double_well), "electric_field_kv_cm": float, '
                    '"hbar_omega_mev": float (harmonic), "n_states": int (default 2)}'
                ),
                fn=solve_quantum_well,
            ),
            "solve_heat_diffusion": ToolSpec(
                name="solve_heat_diffusion",
                description="1D semiconductor thermal conduction PDE solver (Explicit FTCS or unconditionally stable Crank-Nicolson) returning t_center_k, t_max_k, t_mean_k (K).",
                parameters_doc=(
                    '{"length_m": float (meters), "alpha_m2_s": float (m^2/s), '
                    '"t_left_k": float (K), "t_right_k": float (K), "t_init_k": float (K), '
                    '"source_k_per_s": float (K/s = q\'\'\'/(rho*cp)), "t_end_s": float (s), '
                    '"nx": int (>=51 recommended), "dt_s": float (s), '
                    '"scheme": "crank_nicolson"|"explicit_ftcs"}'
                ),
                fn=solve_heat_diffusion,
            ),
        }

    def list_names(self) -> list[str]:
        return list(self._tools.keys())

    def render_prompt_catalog(self) -> str:
        lines = ["Available deterministic physics solvers:"]
        for spec in self._tools.values():
            lines.append(f"- `{spec.name}`: {spec.description}\n  Args schema: {spec.parameters_doc}")
        return "\n".join(lines)

    def execute(self, tool_name: str, raw_args: dict[str, Any]) -> ToolExecutionEnvelope:
        spec = self._tools.get(tool_name)
        if spec is None:
            return ToolExecutionEnvelope(
                ok=False,
                tool_name=tool_name,
                args=raw_args if isinstance(raw_args, dict) else {},
                error_code="UNKNOWN_TOOL",
                error_message=f"Tool '{tool_name}' is not registered. Valid tools: {self.list_names()}.",
            )
        try:
            clean_args = _sanitize_args(spec.fn, raw_args)
            output = spec.fn(**clean_args)
            return ToolExecutionEnvelope(
                ok=True,
                tool_name=tool_name,
                args=clean_args,
                output=output,
            )
        except Exception as exc:  # noqa: BLE001
            return ToolExecutionEnvelope(
                ok=False,
                tool_name=tool_name,
                args=raw_args if isinstance(raw_args, dict) else {},
                error_code="TOOL_EXECUTION_ERROR",
                error_message=f"{type(exc).__name__}: {exc}",
            )
