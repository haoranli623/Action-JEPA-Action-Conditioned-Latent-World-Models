#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
DATASET_ROOT="${ACTION_JEPA_DATASET_ROOT:-data/research/baseline_research_v1}"
mkdir -p "$DATASET_ROOT" reports/baseline_execution
if [[ ! -f "$DATASET_ROOT/manifest.json" ]]; then
  PYTHONPATH=src python scripts/generate_dataset.py --config configs/data/baseline_research_v1.json --output-dir "$DATASET_ROOT" 2>&1 | tee reports/baseline_execution/dataset_generation.log
fi
PYTHONPATH=src python scripts/validate_dataset.py --dataset-root "$DATASET_ROOT" --fit-normalization "$DATASET_ROOT/normalization.json" | tee reports/baseline_execution/dataset_validation.json
PYTHONPATH=src python scripts/validate_research_readiness.py --mode fast --dataset-root "$DATASET_ROOT" --output-dir reports/baseline_execution/dataset 2>&1 | tee reports/baseline_execution/readiness_fast.log
sha256sum "$DATASET_ROOT/manifest.json" "$DATASET_ROOT/normalization.json" > reports/baseline_execution/dataset_checksums.sha256
