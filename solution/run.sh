#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
# Install before binding the readiness port. Use an isolated env on a clean stand.
venv_dir=${VIRTUAL_ENV:-"$PWD/.venv"}
if [[ ! -x "$venv_dir/bin/python" ]]; then
    python3 -m venv "$venv_dir"
fi
"$venv_dir/bin/python" -m pip --disable-pip-version-check install -q -r requirements.txt
exec "$venv_dir/bin/python" -m uvicorn server.api:app --host 127.0.0.1 --port 8000 --workers 1
