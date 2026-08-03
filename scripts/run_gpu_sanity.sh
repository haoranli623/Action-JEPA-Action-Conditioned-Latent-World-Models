#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
scripts/check_gpu_host.sh
python -c 'import json; value=json.load(open("reports/baseline_execution/dataset/status.json")); assert value["status"]=="complete" and value["mode"] in {"fast","full"}'
PYTHONPATH=src python scripts/prepare_baseline_execution.py --stage sanity
PYTHONPATH=src python scripts/run_external_jobs.py --manifest reports/baseline_execution/sanity_manifest.json --resume
