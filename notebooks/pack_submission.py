"""Refresh the existing Sorpa notebook's embedded Run 1 continuation and official kit."""
import argparse
import base64
import hashlib
import json
from pathlib import Path
import subprocess
import textwrap
import zlib

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "Sorpa.ipynb"
SOURCE = "72c0995e00705edb85ddf5ca64fd7c3d4866873b"
BASE = "0484c803da64b45faf8b628f794744dcf88dec5f"
FALLBACK = "5e2144502aecf139f5fb20c473416f8cbadc4c66"
KIT = "harness/soup-backend-multi-lora"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def snapshot(rev, dirname):
    files = {}
    for name in git("ls-tree", "-r", "--name-only", rev, "--", dirname).decode().splitlines():
        if dirname == KIT and Path(name).suffix not in (".py", ".json", ".sh"):
            continue
        raw = git("show", rev + ":" + name)
        if raw != (ROOT/name).read_bytes():
            raise ValueError(f"{name} differs from {rev}")
        files[name.removeprefix(dirname + "/")] = raw.decode()
    return files


def bundle(files):
    raw = json.dumps(files, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    digest = hashlib.sha256(raw).hexdigest()
    lines = textwrap.wrap(base64.b64encode(zlib.compress(raw, 9)).decode(), 110)
    return digest, f"({digest!r}, (\n" + "\n".join("    " + repr(line) for line in lines) + "\n))"


def refresh(nb):
    digest, service = bundle(snapshot(SOURCE, "solution"))
    kit = snapshot(BASE, KIT)
    hashes = {n: hashlib.sha256(s.encode()).hexdigest() for n, s in kit.items()}
    tools = {"kit/" + n: s for n, s in kit.items()}
    for name in ("parity_probe.py", "quality_smoke.py", "pair_smoke.py"):
        tools[name] = (ROOT/"notebooks"/name).read_text()
    tools_sha, auxiliary = bundle(tools)
    profile = dict(run=1, variant="optimized", commit=SOURCE, source_sha256=digest,
                   baseline_commit=BASE, fallback_package=FALLBACK, tools_sha256=tools_sha,
                   reference_sha256=hashes["reference.json"], seed=20261127,
                   model_revision="c1899de289a04d12100db370d81485cdf75e47ca",
                   environment={"ISO_SEED": "4242", "SORPA_GPU_COUNT": "2"})
    library = (ROOT/"notebooks/kaggle_validation.py").read_text()
    profile["validation_sha256"] = hashlib.sha256(library.encode()).hexdigest()
    updates = {"validation-library": library, "source-bundle": f"SOLUTION = {service}\nTOOLS = {auxiliary}\n"
               f"PROFILE = {profile!r}\nKIT_HASHES = {hashes!r}"}
    for cell in nb["cells"]:
        if cell["id"] in updates:
            cell["source"] = updates.pop(cell["id"]).splitlines(keepends=True)
        if cell["cell_type"] == "code":
            if cell.get("outputs") or cell["execution_count"] is not None:
                raise ValueError("Archive the executed notebook before repacking")
            compile("".join(cell["source"]), cell["id"], "exec")
    if updates:
        raise ValueError("Missing bundle or validation cell")
    return nb


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    old = NOTEBOOK.read_bytes()
    new = json.dumps(refresh(json.loads(old)), indent=1, ensure_ascii=False).encode() + b"\n"
    if args.check:
        if old != new:
            raise SystemExit("Notebook is stale")
        print("Source tree, official files, auxiliary tools and notebook cells verified.")
    else:
        NOTEBOOK.write_bytes(new)
