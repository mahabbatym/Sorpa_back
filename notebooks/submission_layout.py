"""Submission-side packaging and storage checks. Never imported by the service."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile


def materialize(work, bundle, unpack, install, verify_files):
    dest = work / "solution"
    files = unpack(bundle)

    if dest.is_symlink() or (dest.exists() and not dest.is_dir()):
        raise ValueError("Submission directory must contain real files")

    if dest.exists():
        try:
            verify_files(dest, files)
        except RuntimeError:
            pass
        else:
            if os.access(dest/"run.sh", os.X_OK):
                return dest

    with tempfile.TemporaryDirectory(dir=work) as tmp:
        staged = Path(tmp) / "solution"
        install(files, staged)
        verify_files(staged, files)

        if not os.access(staged/"run.sh", os.X_OK):
            raise ValueError("Submission run.sh is not executable")

        backup = None

        if dest.exists():
            backup = Path(tempfile.mkdtemp(
                prefix=".sorpa-previous-solution-",
                dir=work
            )) / "solution"
            dest.rename(backup)

        try:
            staged.rename(dest)
        except BaseException:
            if backup is not None and not dest.exists():
                backup.rename(dest)
            raise

        if backup is not None:
            print("Preserved previous solution at", backup, flush=True)

    verify_files(dest, files)
    return dest


def check_storage(output, service_tmp, archive_bytes):
    # run_stand retains extracted weights while the service retains downloadable TARs.
    # Include transient export scratch, headers, logs and filesystem overhead.
    output_bytes = sum(archive_bytes)
    service_bytes = output_bytes + 4 * max(archive_bytes)
    shared = output.stat().st_dev == service_tmp.stat().st_dev
    for path, required in [(output, output_bytes + (service_bytes if shared else 0)),
                           (service_tmp, service_bytes)]:
        available = shutil.disk_usage(path).free
        print("storage", path, "free", available, "planned adapter bytes", required, flush=True)
        if available < required + 512 * 2**20:
            raise RuntimeError(f"Insufficient adapter storage at {path}. Preserve outputs and use a clean runtime.")


def archive_plan(kit, sol, py, env, scenarios):
    # Only evaluator-side code sees the public plan. The service receives HTTP requests.
    code = """
import json,sys
from huggingface_hub import snapshot_download
from transformers import AutoConfig
from stand_drive import load_jobs
from engine.model import MODEL_ID, REVISION
model=snapshot_download(MODEL_ID,revision=REVISION,local_files_only=True)
cfg=AutoConfig.from_pretrained(model,local_files_only=True)
h=cfg.hidden_size
q=cfg.num_attention_heads*cfg.head_dim
kv=cfg.num_key_value_heads*cfg.head_dim
sizes=dict(q_proj=h+q,k_proj=h+kv,v_proj=h+kv,o_proj=q+h,
           up_proj=h+cfg.intermediate_size,gate_proj=h+cfg.intermediate_size,down_proj=h+cfg.intermediate_size)
ref=json.load(open('reference.json'))
jobs=load_jobs(ref,model,False)
specs=[j['lora'] for name in sys.argv[1].split(',') for j in jobs[name]]
# Probe, two isolation rounds; reserve the larger public all-linear rank for the probe.
specs += [dict(r=16,targets=list(sizes))]*12
print(json.dumps([4*cfg.num_hidden_layers*s['r']*sum(sizes[n] for n in s['targets'])+131072 for s in specs]))
"""
    import json
    result = subprocess.check_output([py, "-c", code, scenarios], cwd=kit,
                                     env=dict(env, PYTHONPATH=str(sol)), text=True)
    return json.loads(result.splitlines()[-1])
