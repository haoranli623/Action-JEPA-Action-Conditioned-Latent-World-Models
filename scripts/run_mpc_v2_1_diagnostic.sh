#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
scripts/check_gpu_host.sh
if [[ ! -f reports/baseline_execution/mpc_root_cause_diagnostic_v2_1.json ]]; then
  PYTHONPATH=src:scripts python scripts/run_mpc_root_cause_diagnostics.py
fi
if [[ ! -f reports/baseline_execution/mpc_true_dynamics_cem_v2_1.json ]]; then
  PYTHONPATH=src python scripts/run_true_dynamics_cem_diagnostic.py
fi
PYTHONPATH=src:scripts python scripts/run_mpc_v2_1_diagnostic.py
