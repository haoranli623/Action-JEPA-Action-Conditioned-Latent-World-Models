#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
DATA_ROOT="${ACTION_JEPA_DATA_ROOT:-data/research}"
MIN_FREE_GB="${ACTION_JEPA_MIN_FREE_GB:-100}"
mkdir -p "$DATA_ROOT" reports/baseline_execution logs/baselines outputs/baselines
test -w "$DATA_ROOT" || { echo "Dataset root is not writable: $DATA_ROOT" >&2; exit 1; }
command -v nvidia-smi >/dev/null
nvidia-smi
python - <<'PY'
import json, torch
if not torch.cuda.is_available(): raise SystemExit("torch.cuda.is_available() is false")
if torch.cuda.device_count() < 2: raise SystemExit(f"expected 2 CUDA devices, found {torch.cuda.device_count()}")
rows=[]
for index in range(2):
    with torch.cuda.device(index):
        a=torch.randn(1024,1024,device=f"cuda:{index}"); b=a@a.T; value=float(b[0,0]); torch.cuda.synchronize(index)
        rows.append({"index":index,"name":torch.cuda.get_device_name(index),"allocated_bytes":torch.cuda.memory_allocated(index),"matmul_value":value})
print(json.dumps({"torch":torch.__version__,"cuda":torch.version.cuda,"devices":rows},indent=2))
PY
FREE_KB="$(df -Pk "$DATA_ROOT" | awk 'NR==2 {print $4}')"
test "$FREE_KB" -ge "$((MIN_FREE_GB * 1024 * 1024))" || { echo "Need ${MIN_FREE_GB}GB free under $DATA_ROOT" >&2; exit 1; }
printf 'preflight_ok=true free_gb=%s data_root=%s\n' "$((FREE_KB / 1024 / 1024))" "$DATA_ROOT" | tee reports/baseline_execution/preflight.txt
