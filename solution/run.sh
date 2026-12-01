#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Keep the stand's CUDA wheel and never install into its interpreter.
python3 - <<'PYTHON'
import sys
try:
    import torch
except ImportError:
    sys.exit("SORPA requires an image with CUDA PyTorch installed")
if not torch.cuda.is_available():
    sys.exit("SORPA requires a CUDA GPU (Kaggle T4 x2 for the full stand)")
PYTHON
venv_dir=${SORPA_VENV:-"/tmp/sorpa-day2-${UID}"}
if [[ ! -x "$venv_dir/bin/python" ]]; then
    python3 -m venv --system-site-packages "$venv_dir"
fi
py="$venv_dir/bin/python"
cuda_torch=$(python3 -c 'from importlib.metadata import version; print(version("torch"))')
"$py" -m pip --disable-pip-version-check install -q -r requirements-engine.txt "torch==$cuda_torch"
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
SORPA_MODEL_PATH=$("$py" -m engine.model)
export SORPA_MODEL_PATH HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec "$py" -m uvicorn server.api:app --host 127.0.0.1 --port 8000 --workers 1 --no-access-log
