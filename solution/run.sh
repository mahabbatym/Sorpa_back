#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base=${SORPA_PYTHON:-python3}
"$base" -c 'import torch; assert torch.cuda.is_available(), "Select a CUDA runtime"'
venv_dir=${SORPA_VENV:-$(mktemp -d "${TMPDIR:-/tmp}/sorpa-service.XXXXXXXX")}
"$base" bootstrap_env.py "$venv_dir"
py="$venv_dir/bin/python"
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
SORPA_MODEL_PATH=$("$py" -m engine.model)
export SORPA_MODEL_PATH HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec "$py" -m uvicorn server.api:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
