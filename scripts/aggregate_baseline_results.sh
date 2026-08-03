#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHONPATH=src python scripts/build_baseline_report.py --run-root outputs/baselines --output-dir reports/baseline_execution --report reports/BASELINE_RESULTS.md
