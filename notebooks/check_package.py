"""Verify release evidence and exercise the embedded notebook in a fresh directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from kaggle_validation import verify_official
from pack_submission import BASE, KIT, snapshot


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def check(path, start=False):
    root = path.parent
    results = root / "results/recovery-04"
    manifest = json.loads((results / "source-manifest.json").read_bytes())
    for name, entry in manifest["evidence"].items():
        if sha256((results / name).read_bytes()) != entry["sha256"]:
            raise ValueError(f"Benchmark artifact changed: {name}")

    reference = json.loads(snapshot(BASE, KIT)["reference.json"])
    profile = json.loads((results / "sorpa-run.json").read_bytes())
    selection = json.loads((results / "selection.json").read_bytes())
    score = verify_official(results, profile, reference)
    assert score == selection["official"] and score["passed"] and score["score"] == 1.3932
    assert selection["selected"] == manifest["verified_solution_commit"] == profile["commit"]
    assert selection["validated_source_sha256"] == profile["source_sha256"] == manifest["solution_sha256"]

    notebook = json.loads(path.read_bytes())
    cells = {c["id"]: "".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"}
    for name, source in cells.items():
        compile(source, name, "exec")
    ns = {}
    exec(cells["validation-library"], ns)
    exec(cells["source-bundle"], ns)
    assert ns["PROFILE"]["validation_sha256"] == sha256(cells["validation-library"].encode())
    assert ns["SOLUTION"][0] == manifest["solution_sha256"]
    assert ns["TOOLS"][0] == manifest["tools_sha256"]
    ns["unpack"](ns["TOOLS"])
    files = ns["unpack"](ns["SOLUTION"])
    assert {name: sha256(src.encode()) for name, src in files.items()} == manifest["files"]
    ns["verify_files"](root / "solution", files)
    assert os.access(root / "solution/run.sh", os.X_OK)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "working"
        work.mkdir()
        sol = ns["materialize"](work, ns["SOLUTION"], ns["unpack"], ns["install"], ns["verify_files"])
        assert sol == work / "solution" and "materialize(WORK," in cells["prepare"]
        subprocess.run(["bash", "-n", sol / "run.sh"], check=True)
        subprocess.run([sys.executable, "-c", "import server.api, engine.trainer, engine.process_worker"],
                       cwd=sol, check=True)
        if start:
            env = dict(os.environ, SORPA_PYTHON=sys.executable, SORPA_GPU_COUNT="2")
            with ns["service"](sol, work, "submission-entry", env):
                print("run.sh ready via HTTP")
    print(f"{len(files)} source files verified; official score {score['score']}; notebook SHA-256 {sha256(path.read_bytes())}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", action="store_true", help="Start the real service on a CUDA host")
    parser.add_argument("notebook", type=Path, default=Path("Sorpa.ipynb"), nargs="?")
    args = parser.parse_args()
    check(args.notebook.resolve(), args.start)
