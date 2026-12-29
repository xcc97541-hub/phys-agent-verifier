# phys-agent-verifier

**Physics-Constrained Self-Correcting Scientific Computing Agent**
*(Pure-Python Finite-State Machine Harness + Real Condensed-Matter/Materials Numerical Solvers + Deterministic Physics Verifier + SQLite Persistence)*

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](#reproducibility)
[![Zero Agent Frameworks](https://img.shields.io/badge/frameworks-pure%20python%20FSM-brightgreen.svg)](#architecture)
[![GPU Verified](https://img.shields.io/badge/GPU%20Benchmark-Qwen2.5--7B%20%7C%20NVIDIA%20L4%20BF16-orange.svg)](#verified-3-arm-ablation-results)

`phys-agent-verifier` tests a concrete engineering hypothesis for AI4Science and computational engineering: **unverified tool-calling LLMs routinely accept numerically unconverged, boundary-leaking, or CFL-unstable physics simulations—and a deterministic physics verifier embedded in a pure-Python self-correction state machine turns a 7B open-weight model from `41.7%` to `75.0%` numerical accuracy (`42x` lower median error) with zero LangChain/Dify abstractions.**

---

## Architecture

No LangChain, no Dify, no opaque wrapper frameworks. The entire execution harness is a **6-state explicit Finite-State Machine (FSM)** in pure Python (`src/phys_agent/harness/state_machine.py`) backed by **SQLite WAL persistence** (`src/phys_agent/harness/storage.py`) that records every episode, state transition, tool call, verifier violation code, token count, and latency.

```mermaid
flowchart LR
    T["Task Prompt\n(72 Tasks x 4 Domains x 3 Tiers)"] --> PLAN["PLAN\n(Qwen2.5-7B-Instruct\nJSON Action Schema)"]
    PLAN -->|"action: tool_call"| EXEC["EXECUTE_TOOL\n(Typed Schema Dispatch)"]
    PLAN -->|"action: final_answer\n(after verified step)"| FIN["FINALIZE\n(Extract Scalar + Unit)"]
    PLAN -->|"JSON/Schema error"| CORR["SELF_CORRECT\n(Retry Budget <= 3)"]
    EXEC --> SOLV["4 Real Physics Solvers\n1. Tight-Binding (2D Graphene/Square)\n2. ASE EMT Crystal EOS\n3. 1D Quantum Well Eigen-Solver\n4. 1D Thermal Diffusion PDE"]
    SOLV --> VER["VERIFY\n(Deterministic Physics Verifier\n14 Conservation/Stability Rules)"]
    VER -->|"All checks pass"| PLAN
    VER -->|"Violation(s) detected\n(CFL, Convergence, Leakage, EOS...)"| CORR
    CORR -->|"Structured diagnostics\n+ repair hints"| PLAN
    CORR -->|"Retries exhausted"| FAIL["FAILED\n(Logged to SQLite)"]
    FIN --> DB[("SQLite Audit Store\nepisodes / steps / runs")]
    FAIL --> DB
```

### Real Physics Solvers & Deterministic Verification Rules

| Domain | Solver Module | Physical Model / Numerical Method | Deterministic Verifier Checks (`physics_verifier.py`) |
| :--- | :--- | :--- | :--- |
| **Electronic Band Structure** | `solvers/tight_binding.py` | 2D strained/gapped graphene & anisotropic square-lattice tight-binding Bloch Hamiltonian `H(k)` | Hermiticity (`\|\|H - H†\|\|`), Time-Reversal Symmetry `E(k) = E(-k)`, DOS sum-rule integral `= N_orb`, **k-mesh doubling convergence** (`nk -> 2*nk`) |
| **Crystal Equation of State** | `solvers/crystal_eos.py` | **ASE** (`ase.build.bulk` + `EMT` calculator + Birch-Murnaghan / Murnaghan / Vinet EOS fit) | Underdetermined point count (`n_points >= 5`), fit convergence (`EOS_FIT_FAILED`), minimum inside sampled volume bracket (`EOS_BRACKET_EXTRAPOLATION`), thermodynamic convexity (`B0 > 0`), RMS fit residual (`<= 2 meV/atom`) |
| **Quantum Confinement** | `solvers/quantum_well.py` | 1D effective-mass Schrödinger finite-difference sparse eigensolver (square well, double well, Stark bias, harmonic oscillator) | Wavefunction normalization, **boundary leakage** (`\|\psi(\pm L)\|^2` tail check), bound-vs-continuum check (`E_n < V_asymp`), grid-refinement convergence (`n_grid -> 2*n_grid`) |
| **Semiconductor Thermal PDE** | `solvers/heat_pde.py` | 1D transient heat diffusion with volumetric heat source (FTCS Explicit vs. Crank-Nicolson Implicit) | **CFL von Neumann stability** (`r = alpha*dt/dx^2 <= 0.5` for explicit), divergence/NaN check, discrete maximum principle, energy/steady-state consistency & time-step refinement convergence |

---

## Verified 3-Arm Ablation Results

All results below are from a real, reproducible **216-episode GPU evaluation (`72 tasks × 3 arms`)** using **`Qwen/Qwen2.5-7B-Instruct`** in native **`torch.bfloat16`** on an **NVIDIA L4 (`22.03 GB` VRAM)** (`run_id = qwen25_7b_72tasks_v1`, total wall-clock `2,701.49 s`). Raw logs: [`reports/metrics/p2_ablation_summary.json`](reports/metrics/p2_ablation_summary.json) and [`reports/P2_ABLATION_REPORT.md`](reports/P2_ABLATION_REPORT.md).

### 1. Headline 3-Arm Comparison (72 Tasks)

| Arm | Executable | Verifier Pass | Converged | Numerical Accuracy | Median Rel Error | Mean Calls | Mean Tokens | Mean Latency |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Arm 0: Bare LLM** | 100.0% | 0.0% | 0.0% | 13.9% | 65.608% | 0.00 | 262 | 6.89 s |
| **Arm 1: Tool-Use (Single-Shot)** | 97.2% | 55.6% | 76.4% | 41.7% | 4.793% | 1.00 | 2,259 | 11.48 s |
| **Arm 2: Harness + Physics Verifier** | **100.0%** | **94.4%** | **98.6%** | **75.0%** (`+33.3 pp`) | **0.114%** (`42x` lower) | 1.85 | 4,165 | 19.14 s |

- **Self-Correction Repair Rate**: Out of `38` Arm-2 episodes that failed verification on their initial tool call, **`34 / 38` (`89.5%`) were autonomously repaired** to full verifier compliance, with **zero regressions** relative to Arm 1 (`+24` net newly solved tasks, `0` regressions).

### 2. Accuracy Stratified by Difficulty Tier & Physics Domain

| Breakdown | Arm 0: Bare LLM | Arm 1: Tool Single-Shot | Arm 2: Harness + Verifier | Delta (Arm 2 vs Arm 1) |
| :--- | ---: | ---: | ---: | ---: |
| **Tier 1: Standard (24)** | 16.7% | 79.2% | **91.7%** (med err `0.003%`) | `+12.5 pp` |
| **Tier 2: Trap Configs (24)** | 16.7% | 33.3% | **87.5%** (med err `0.048%`) | **`+54.2 pp`** |
| **Tier 3: Multi-Step (24)** | 8.3% | 12.5% | **45.8%** (med err `1.014%`) | `+33.3 pp` |
| *Domain: Tight-Binding (18)* | 11.1% | 55.6% | **88.9%** | `+33.3 pp` |
| *Domain: Crystal EOS / ASE (18)* | 38.9% | 38.9% | **72.2%** | `+33.3 pp` |
| *Domain: Quantum Well (18)* | 5.6% | 16.7% | **55.6%** (`100%` verifier pass) | `+38.9 pp` |
| *Domain: Thermal PDE (18)* | 0.0% | 55.6% | **83.3%** (`100%` verifier pass) | `+27.8 pp` |

### 3. Deterministic Verifier Trigger & Self-Correction Recovery (Arm 2)

| Violation Code | Triggered | Verifier Repaired | Final Accuracy Recovered | Repair Rate |
| :--- | ---: | ---: | ---: | ---: |
| `CFL_UNSTABLE` | 4 | 4 | 4 | **100.0%** |
| `SOLVER_DIVERGED` | 4 | 4 | 4 | **100.0%** |
| `EOS_BRACKET_EXTRAPOLATION` | 2 | 2 | 2 | **100.0%** |
| `NORMALIZATION_VIOLATION` | 2 | 2 | 2 | **100.0%** |
| `EOS_FIT_RESIDUAL_HIGH` | 1 | 1 | 1 | **100.0%** |
| `UNBOUND_CONTINUUM_STATE` | 4 | 4 | 3 | **100.0%** |
| `TOOL_EXECUTION_ERROR` | 6 | 6 | 4 | **100.0%** |
| `BOUNDARY_LEAKAGE` | 11 | 11 | 6 | **100.0%** |
| `CONVERGENCE_NOT_MET` | 12 | 11 | 10 | **91.7%** |
| `UNDERDETERMINED_EOS` | 2 | 1 | 1 | 50.0% |
| `EOS_FIT_FAILED` | 5 | 2 | 2 | 40.0% |

---

## Key Visual Summaries

![3-Arm Ablation & Tier Breakdown](reports/figures/fig01_ablation_headline.png)

![Error ECDF & Cost-Accuracy Pareto](reports/figures/fig02_error_and_pareto.png)

![Violation Trigger vs Self-Correction Recovery](reports/figures/fig03_violation_repair_matrix.png)

![Domain x Arm Accuracy Heatmap](reports/figures/fig04_domain_arm_heatmap.png)

---

## Honest Failure Analysis Highlights

We audit all **18 / 72** remaining Arm-2 failures in [`reports/BAD_CASE_ANALYSIS.md`](reports/BAD_CASE_ANALYSIS.md). Key takeaways:
1. **77.8% of remaining failures (`14 / 18`) actually passed the physics verifier** — proving the bottleneck shifts from single-call physics validity to **multi-step task completeness** (`5` cases where the 7B model skipped the second solver call) and **post-solver mental arithmetic / context copy errors** (`4` cases, including `ht_t3_06` where the model wrote `"371.0155 - 362.657 = 8.3585 K"` in reasoning and emitted `7.3482`).
2. **Non-linear EOS blind restarts (`3` cases)**: On BCC Cu/Al (`eos_t3_01`, `eos_t3_06`), Qwen2.5-7B guessed FCC lattice constants instead of scaling by $(2/4)^{1/3}$; because failed `curve_fit` calls returned no `dE/da` slope direction, 3 retries did not bracket the convex minimum.
3. **Zero-cost engineering ceiling**: Adding a deterministic expression calculator tool + rejected-step payload pruning + EOS slope hint directly targets `13 / 18` failures without changing the 7B weights.

---

## Repository Layout

```text
phys-agent-verifier/
├── configs/eval_qwen7b.yaml           # Model, seed, temperature, retry budget, SQLite path
├── notebooks/colab_p2_runner.ipynb    # One-click Google Colab GPU (L4/A100/T4) runner
├── scripts/
│   ├── 01_verify_benchmark.py         # Verifies all 72 task ground truths deterministically
│   ├── 02_run_eval.py                 # Runs 3-arm ablation, SQLite logging, reports & figures
│   └── run_p2_all.sh                  # End-to-end reproducible shell entrypoint
├── src/phys_agent/
│   ├── solvers/                       # tight_binding.py, crystal_eos.py, quantum_well.py, heat_pde.py
│   ├── verifier/physics_verifier.py   # 14 deterministic physics / convergence / stability checks
│   ├── harness/                       # state_machine.py (FSM), storage.py (SQLite), tools.py, llm_client.py
│   └── benchmark/                     # tasks.py (72-task suite), report.py (metrics & matplotlib plots)
├── tests/                             # Unit tests for solvers, verifier, FSM, SQLite, and 72-task catalog
└── reports/
    ├── P2_ABLATION_REPORT.md          # Auto-generated quantitative summary tables
    ├── BAD_CASE_ANALYSIS.md           # Forensic trace audit of all 18 Arm-2 failures
    ├── INTERVIEW_AND_RESUME_KIT.md    # STAR resume bullets (CN/EN) + 10 deep technical Q&As
    ├── figures/                       # fig01–fig04 verified publication PNGs
    └── metrics/                       # Full JSON outputs (catalog, summary, 216 episodes, bad cases)
```

---

## Reproducibility

```bash
# 1. Install package & test dependencies
pip install -e ".[dev,llm]"

# 2. Run deterministic unit tests + verify all 72 ground-truth benchmark tasks (CPU, ~15s)
pytest -v
python scripts/01_verify_benchmark.py

# 3. Run full 3-arm GPU ablation on Qwen2.5-7B-Instruct (Colab L4/A100 recommended; auto-4bit fallback <19.5 GB VRAM)
bash scripts/run_p2_all.sh
```

Or open [`notebooks/colab_p2_runner.ipynb`](notebooks/colab_p2_runner.ipynb) directly in Google Colab Pro (L4/A100) to reproduce the full 216-episode benchmark and export all reports and plots automatically.
