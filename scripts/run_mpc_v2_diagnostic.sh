#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
scripts/check_gpu_host.sh
PYTHONPATH=src:scripts python scripts/run_mpc_v2_diagnostic.py --stage diagnostic
