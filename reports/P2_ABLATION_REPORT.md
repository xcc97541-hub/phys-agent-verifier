# P2 Physics Agent Ablation Report (`Qwen/Qwen2.5-7B-Instruct`)

## Headline 3-Arm Comparison (72-Task Regression Benchmark)

| Arm | Executable | Verifier Pass | Converged | Accuracy Pass | Median Rel Err | Mean Calls | Mean Tokens | Mean Latency (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Arm 0: Bare LLM` | 100.0% | 0.0% | 0.0% | **13.9%** | 65.608% | 0.00 | 262 | 6.89 |
| `Arm 1: Tool-Use (Single-Shot)` | 97.2% | 55.6% | 76.4% | **41.7%** | 4.793% | 1.00 | 2,259 | 11.48 |
| `Arm 2: Harness + Physics Verifier` | 100.0% | 94.4% | 98.6% | **75.0%** | 0.114% | 1.85 | 4,165 | 19.14 |

## Stratified Accuracy Pass Rate by Difficulty Tier

| Tier | Arm 0: Bare LLM | Arm 1: Tool-Use (Single-Shot) | Arm 2: Harness + Physics Verifier |
| :--- | ---: | ---: | ---: |
| `standard` | 16.7% | 79.2% | **91.7%** |
| `trap_config` | 16.7% | 33.3% | **87.5%** |
| `multi_step` | 8.3% | 12.5% | **45.8%** |

## Deterministic Verifier Violation & Self-Correction Repair Breakdown (Arm 2)

| Violation Code | Triggered | Verifier Repaired | Accuracy Recovered | Repair Rate |
| :--- | ---: | ---: | ---: | ---: |
| `CONVERGENCE_NOT_MET` | 12 | 11 | 10 | 91.7% |
| `BOUNDARY_LEAKAGE` | 11 | 11 | 6 | 100.0% |
| `TOOL_EXECUTION_ERROR` | 6 | 6 | 4 | 100.0% |
| `EOS_FIT_FAILED` | 5 | 2 | 2 | 40.0% |
| `UNBOUND_CONTINUUM_STATE` | 4 | 4 | 3 | 100.0% |
| `SOLVER_DIVERGED` | 4 | 4 | 4 | 100.0% |
| `CFL_UNSTABLE` | 4 | 4 | 4 | 100.0% |
| `EOS_BRACKET_EXTRAPOLATION` | 2 | 2 | 2 | 100.0% |
| `UNDERDETERMINED_EOS` | 2 | 1 | 1 | 50.0% |
| `NORMALIZATION_VIOLATION` | 2 | 2 | 2 | 100.0% |
| `EOS_FIT_RESIDUAL_HIGH` | 1 | 1 | 1 | 100.0% |
