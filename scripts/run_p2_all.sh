#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

echo "=== [0/3] Running full pytest suite ==="
pytest -v

echo "=== [1/3] Auditing 72-task physics regression benchmark ==="
python scripts/01_verify_benchmark.py

echo "=== [2/3] Running 3-Arm Ablation on Qwen2.5-7B-Instruct (NVIDIA GPU) ==="
python scripts/02_run_eval.py --config configs/eval_qwen7b.yaml

echo "=== [3/3] Packing verified reports & figures ==="
tar -czf /content/p2_verified_reports.tar.gz reports/ 2>/dev/null || tar -czf reports/p2_verified_reports.tar.gz reports/metrics reports/figures reports/*.md
echo "=== P2 FULL PIPELINE COMPLETE ==="
