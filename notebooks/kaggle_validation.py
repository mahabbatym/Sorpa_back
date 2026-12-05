"""Stand-side orchestration for the existing Sorpa notebook."""
import base64
from contextlib import contextmanager
import fcntl
import hashlib
from importlib import metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
import zlib

WORK = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
MODEL_REV = "c1899de289a04d12100db370d81485cdf75e47ca"
PACKAGES = ("torch", "transformers", "peft", "accelerate", "safetensors", "tokenizers",
            "fastapi", "uvicorn", "pydantic", "soup-cli", "huggingface-hub", "torchao")
GPU_CODE = """
import json, torch
if not torch.cuda.is_available() or torch.cuda.device_count() != 2:
    raise RuntimeError(f"Select the remote Kaggle T4 x2 kernel: {torch.cuda.device_count()} devices")
print("torch", torch.__version__, "CUDA", torch.version.cuda, "compiled arch", torch.cuda.get_arch_list(), flush=True)
for i in range(2):
    name = torch.cuda.get_device_name(i)
    assert "T4" in name, name
    x = torch.ones((32,32), device=f"cuda:{i}", dtype=torch.float16)
    assert (x @ x).eq(32).all().item()
    torch.cuda.synchronize(i)
    print(json.dumps(dict(index=i, name=name, capability=torch.cuda.get_device_capability(i),
                          free_total_bytes=torch.cuda.mem_get_info(i), allocated=torch.cuda.memory_allocated(i))))
"""
PKG_CODE = """
import importlib.metadata as md, sys
for name in sys.argv[1:]:
    try: print(name, md.version(name))
    except md.PackageNotFoundError: print(name, "absent")
"""


def read(path):
    return json.loads(path.read_bytes())


def save(path, value):
    with path.open("x") as fp:
        json.dump(value, fp, indent=2, allow_nan=False)


def port_free():
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", 8000)) == 0:
            raise RuntimeError("Port 8000 is occupied. Preserve the current run and stop its own service first.")


def diagnostic():
    print(sys.executable, sys.version, platform.platform(), "cwd", Path.cwd(), flush=True)
    if platform.system() != "Linux" or not WORK.is_dir() or not INPUT.is_dir():
        raise RuntimeError("Select the connected Kaggle Jupyter kernel in VS Code.")
    print("disk", shutil.disk_usage(WORK))
    print([s for s in Path("/proc/meminfo").read_text().splitlines() if s.startswith(("MemTotal:", "MemAvailable:"))])
    subprocess.run(["nvidia-smi"], check=True)
    subprocess.run([sys.executable, "-c", PKG_CODE, *PACKAGES], check=True)
    port_free()
    subprocess.run([sys.executable, "-c", GPU_CODE], check=True)
    url = f"https://huggingface.co/Qwen/Qwen3-0.6B/resolve/{MODEL_REV}/config.json"
    with urllib.request.urlopen(url, timeout=20) as response:
        assert json.load(response)["model_type"] == "qwen3"
    print("Pinned Qwen config reachable")


def tail(path):
    if path.is_file():
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 4000))
            content = stream.read().decode(errors="replace")
        print(path, content, flush=True)


def attempt_path(label, attempt, work):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,39}", attempt):
        raise ValueError("ATTEMPT must use 1–40 letters, digits, underscores or hyphens.")
    return work / "sorpa-runs" / label / attempt


def new_attempt(label, attempt, work=WORK):
    folder = attempt_path(label, attempt, work)
    try:
        folder.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        stages = sorted(p.name for p in folder.glob("*.json"))
        raise FileExistsError(f"Preserved {folder}; stage records: {stages}. Inspect logs and use a new ATTEMPT.") from None
    return folder


@contextmanager
def stage_lock():
    # One benchmark or smoke process can own the GPUs and the fixed API port.
    with (WORK/".sorpa-validation.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another Sorpa stage is active in this Kaggle session.") from None
        yield


@contextmanager
def stage(folder, name, previous=None):
    if folder is None or not folder.is_dir():
        raise RuntimeError("No active attempt in this kernel. Run settings through prepare with the same ATTEMPT, then continue.")
    if previous and not (folder/f"{previous}.passed.json").is_file():
        raise RuntimeError(f"{name} blocked: {previous} has not passed in {folder}")
    start = time.time()
    with stage_lock():
        save(folder/f"{name}.started.json", {"started": start})
        print(name, folder, flush=True)
        try:
            yield
        except BaseException as error:
            save(folder/f"{name}.failed.json", {"error": str(error), "seconds": time.time()-start})
            raise
        save(folder/f"{name}.passed.json", {"seconds": time.time()-start})


def unpack(bundle):
    digest, payload = bundle
    raw = zlib.decompress(base64.b64decode(payload, validate=True))
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Embedded source digest mismatch")
    return json.loads(raw)


def install(files, root):
    root.mkdir()
    for name, content in files.items():
        path = root/name
        if not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode())
    if (root/"run.sh").exists():
        (root/"run.sh").chmod(0o755)



def verify_files(root, expected):
    if root.is_symlink() or any(p.is_symlink() for p in root.rglob("*")):
        raise RuntimeError(f"Prepared files differ: symlink in {root}")
    actual = {str(p.relative_to(root)) for p in root.rglob("*")
              if p.is_file() and not {"__pycache__", ".pytest_cache"}.intersection(p.relative_to(root).parts)}
    if actual != set(expected) or any((root/name).read_bytes() != data.encode()
                                     for name, data in expected.items()):
        raise RuntimeError(f"Prepared files differ from the selected snapshot: {root}")


@contextmanager
def prepared_attempt(label, attempt, profile, solution, tools):
    folder = attempt_path(label, attempt, WORK)
    if solution[0] != profile["source_sha256"]:
        raise ValueError("Selected solution does not match the run profile")
    fresh = not folder.exists()
    if fresh:
        new_attempt(label, attempt, WORK)
    # Only the first preparation creates stage receipts. Reattachment is read-only
    # for the source, profile and existing results, including completed benchmarks.
    guard = stage(folder, "prepare") if fresh else stage_lock()
    with guard:
        if fresh:
            install(unpack(solution), folder/"solution")
            save(folder/"sorpa-run.json", profile)
        else:
            if not (folder/"prepare.passed.json").is_file() or (folder/"prepare.failed.json").exists():
                raise RuntimeError(f"Incomplete preparation preserved at {folder}. Inspect it before choosing a new ATTEMPT.")
            if read(folder/"sorpa-run.json") != profile:
                raise ValueError(f"Run profile mismatch at {folder}")
            verify_files(folder/"solution", unpack(solution))

        pointer = folder/"sorpa-runtime.json"
        if pointer.exists():
            runtime = Path(read(pointer)["path"])
            verify_files(runtime/"stand-side", unpack(tools))
        else:
            # Old attempts did not record their temporary path. Before dependency
            # installation all stand-side files can be restored from the pinned bundle.
            if (folder/"dependencies.started.json").exists():
                raise RuntimeError(f"Existing dependencies belong to an unrecorded runtime. Preserve {folder}.")
            runtime = Path(tempfile.mkdtemp(prefix=label+"-"))
            install(unpack(tools), runtime/"stand-side")
            save(pointer, {"path": str(runtime)})
        print("Prepared" if fresh else "Resumed", folder, flush=True)
        yield folder, runtime


def resolve_kit(embedded, hashes):
    candidates = [p.parent for p in INPUT.rglob("run_stand.sh") if (p.parent/"reference.json").is_file()]
    if len(candidates) > 1:
        raise ValueError(f"Attach only one official kit: {candidates}")
    kit = candidates[0] if candidates else embedded
    for name, digest in hashes.items():
        if hashlib.sha256((kit/name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected official file: {kit/name}")
    return kit


def run_log(args, log, **kwargs):
    with log.open("x") as fp:
        result = subprocess.run(list(map(str, args)), stdout=fp, stderr=subprocess.STDOUT, **kwargs)
    tail(log)
    result.check_returncode()


def environment(runtime):
    env = {k: v for k, v in os.environ.items() if not k.startswith("SORPA_")}
    env.pop("PYTHONPATH", None)
    env.update(PATH=str(runtime/"eval/bin")+os.pathsep+env["PATH"], TOKENIZERS_PARALLELISM="false",
               SORPA_PYTHON=sys.executable, SORPA_VENV=str(runtime/"service"), HF_HUB_DISABLE_TELEMETRY="1")
    return env


def dependencies(sol, out, runtime):
    # The evaluator and service venvs inherit the Kaggle image's packages.
    # Run 1 removed this image build before PEFT constructed any adapters.
    try:
        torchao_version = metadata.version("torchao")
    except metadata.PackageNotFoundError:
        torchao_version = None
    if torchao_version == "0.10.0":
        run_log([sys.executable, "-m", "pip", "uninstall", "-y", "torchao"], out/"torchao.log")
    elif torchao_version is not None:
        raise RuntimeError(f"Run 1 requires torchao absent. Found unexpected image version {torchao_version}.")

    py = runtime/"eval/bin/python"
    pins = ["soup-cli[train]==0.78.0", "peft==0.20.0", "accelerate==1.16.0", "trl==0.29.1",
            "pytest==9.0.2", "httpx==0.28.1"]
    run_log([sys.executable, "-c",
             "from bootstrap_env import provision; import sys; "
             "provision(sys.argv[1], sys.argv[2], sys.argv[3:], 'import peft, accelerate, uvicorn')",
             runtime/"eval", sol/"requirements-engine.txt", *pins], out/"install.log", cwd=sol)
    run_log([py, "-c", "import fastapi,uvicorn,pydantic,peft,accelerate,safetensors,tokenizers;"
             "from transformers import Qwen3ForCausalLM; from soup_cli.data.loss_mask import build_assistant_only_labels;"
             + GPU_CODE], out/"imports-gpu.log")
    run_log([py, "-m", "pip", "freeze"], out/"harness-packages.txt")
    return py


@contextmanager
def service(sol, out, name, env):
    port_free()
    log = out/f"{name}.log"
    with log.open("x") as fp:
        start = time.monotonic()
        proc = subprocess.Popen(["bash", "run.sh"], cwd=sol, env=env, start_new_session=True,
                                stdout=fp, stderr=subprocess.STDOUT)
        try:
            while True:
                elapsed = time.monotonic()-start
                if proc.poll() is not None or elapsed >= 300:
                    raise RuntimeError(f"{name} readiness failed after {elapsed:.1f}s; exit={proc.poll()}; see {log}")
                try:
                    with urllib.request.urlopen("http://127.0.0.1:8000/v1/stats", timeout=1) as reply:
                        if reply.status == 200 and proc.poll() is None and time.monotonic()-start <= 300:
                            break
                except OSError:
                    pass
                time.sleep(.5)
            save(out/f"{name}-ready.json", {"seconds": time.monotonic()-start})
            yield
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=5)
            except ProcessLookupError:
                pass
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            tail(log)


def quick_test(sol, kit, out, py, env):
    fake, quick = out/"quick-reference.json", out/"quick"
    run_log([py, kit/"fake_ref.py", "Qwen/Qwen3-0.6B", fake], out/"quick-reference.log", cwd=kit, env=env)
    with service(sol, out, "two-gpu", env), (out/"quick-gpu.csv").open("x") as fp:
        sampler = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,index,memory.used,utilization.gpu",
                                    "--format=csv", "-l", "1"], stdout=fp)
        try:
            run_log([py, kit/"stand_drive.py", "--reference", fake, "--out", quick, "--quick"],
                    out/"quick-drive.log", cwd=kit, env=env)
        finally:
            sampler.terminate()
            sampler.wait()
    run_log([py, kit/"stand_quality.py", "--drive", quick, "--reference", fake, "--quick"],
            out/"quick-eval.log", cwd=kit, env=env)
    drive, quality = read(quick/"drive.json"), read(quick/"quality.json")
    verify_delivery(drive, quality, read(fake))
    if not drive["api_checks"]["pass"] or not quality["pass"]:
        raise RuntimeError(f"Quick API/export failed: {quick}")
    log = (out/"two-gpu.log").read_text(errors="replace")
    for gpu in (0, 1):
        if not re.search(rf"GPU {gpu} after (job|group_end|done):", log):
            raise RuntimeError(f"Missing completed work on GPU {gpu}; see two-gpu.log")


def check_quick_speed(drive):
    # Delivered counts and on-time throughput printed by the archived Run 1 quick drive.
    # The stand bills two GPUs. Its displayed throughput was rounded to one decimal.
    historical = {"steady": (3, 1206.4), "burst": (4, 47.4), "hetero": (3, 903.5), "tiny": (4, 899.9)}
    comparison = {}
    for name, (jobs, throughput) in historical.items():
        baseline = jobs * 3600 / (2 * throughput)
        metrics = drive["scenarios"][name]["metrics"]
        elapsed = metrics["makespan_s"]
        limit = baseline * 1.25 + 2  # Two seconds for polling/jitter on the very short scenarios.
        comparison[name] = dict(run1_approx_s=baseline, measured_s=elapsed, stop_above_s=limit,
                                passed=0 < elapsed <= limit and metrics["in_sla"] == jobs)
    return comparison


def selected_commit(score, source_commit):
    if (score["passed"] is True and score["pass_threshold"] == 1.2 and
            math.isfinite(score["score"]) and score["score"] > 1.2119 and
            all(score["gates"].get(k) is True for k in ("api", "quality", "isolation", "all_four_scenarios"))):
        return source_commit
    return "0484c803da64b45faf8b628f794744dcf88dec5f"


def verify_delivery(drive, quality, reference):
    jobs = reference["jobs"]
    scenarios = {j["scenario"] for j in jobs.values()}
    if (set(drive["scenarios"]) != scenarios or quality["not_delivered"] or
            set(quality["per_job"]) != set(jobs) or set(quality["by_scenario"]) != scenarios):
        raise ValueError("Incomplete workload or adapter evaluation")
    for name, group in drive["scenarios"].items():
        expected = {k for k, j in jobs.items() if j["scenario"] == name}
        if (group["errors"] or set(group["jobs"]) != expected or
                any(j["state"] != "done" or j["finish_s"] is None for j in group["jobs"].values()) or
                group["metrics"]["n_jobs"] != len(expected) or group["metrics"]["n_done"] != len(expected)):
            raise ValueError(f"Incomplete delivery: {name}")
    if any(not math.isfinite(v.get("delta", math.nan)) for v in quality["per_job"].values()):
        raise ValueError("Missing or nonfinite quality measurement")


def verify_official(out, profile, reference):
    if read(out/"sorpa-run.json") != profile:
        raise ValueError(f"Run profile mismatch: {out}")
    ready = re.fullmatch(r"ready after (\d+) s", (out/"ready.txt").read_text().strip())
    if not ready or int(ready[1]) > 300:
        raise ValueError("Official readiness deadline missed")
    drive, q, iso, score = [read(out/path) for path in (
        "drive/drive.json", "drive/quality.json", "iso/isolation.json", "drive/score.json")]
    verify_delivery(drive, q, reference)
    if drive["seed"] != reference["seed"] or not drive["api_checks"]["pass"]:
        raise ValueError("Wrong workload seed or API gate failed")
    if (q["mean_tol"], q["max_tol"], iso["tol"]) != (.01, .10, .03):
        raise ValueError("Official tolerances changed")
    if not (q["pass"] and iso["pass"] and all(score["gates"].get(k) is True for k in
              ("api", "quality", "isolation", "all_four_scenarios"))):
        raise ValueError(f"Official gates failed. Inspect {out}/score.md")
    for round_name, ids in (("round1", {"iso-A","iso-N0","iso-N1","iso-N2","iso-P","iso-Q"}),
                            ("round2", {"iso-N0b","iso-N1b","iso-N2b","iso-Pb","iso-Qg"})):
        r = iso["rounds"][round_name]
        if r["errors"] or set(r["finish_s"]) != ids or any(r["state"].get(k) != "done" for k in ids):
            raise ValueError(f"Incomplete isolation {round_name}")
    return score


def tiny_job(out):
    """Exercise the real service with public examples. Keep bearer tokens in memory only."""
    import io
    import tarfile
    from urllib.error import HTTPError

    def request(path, token=None, body=None):
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = "Bearer " + token
        req = urllib.request.Request("http://127.0.0.1:8000/v1/"+path, headers=headers,
                                     data=json.dumps(body).encode() if body is not None else None)
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return r.status, r.read()
        except HTTPError as error:
            return error.code, error.read()

    spec = {"job_id": "public-probe", "tier": "batch", "lora": {"r": 4, "alpha": 8, "targets": ["q_proj","v_proj"]},
            "train": {"lr": .0002, "epochs": 1, "batch_size": 4, "max_len": 128, "seed": 17},
            "examples": [{"instruction": f"Add {i} and one.", "output": str(i+1)} for i in range(8)]}
    assert request("jobs", body=dict(spec, tier="invalid"))[0] == 400
    code, data = request("jobs", body=spec)
    assert code == 200, code
    first = json.loads(data)
    path = "jobs/"+first["job_id"]
    assert request(path+"/adapter", first["token"])[0] == 409
    deadline = time.monotonic()+300
    while time.monotonic() < deadline:
        code, data = request(path, first["token"])
        assert code == 200
        state = json.loads(data)
        if state["status"] in ("done", "failed"):
            break
        time.sleep(.25)
    assert state["status"] == "done" and state["done_steps"] == state["total_steps"] == 2, state
    assert math.isfinite(state["loss"])
    code, data = request(path+"/adapter", first["token"])
    assert code == 200
    dest = out/"probe-adapter"
    dest.mkdir()
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        members = archive.getmembers()
        assert len(members) == 2 and {m.name for m in members} == {"adapter_config.json", "adapter_model.safetensors"}
        for m in members:
            assert m.isfile()
            (dest/m.name).write_bytes(archive.extractfile(m).read())
    code, data = request("jobs", body=spec)
    assert code == 200
    second = json.loads(data)
    assert first["job_id"] != second["job_id"] and first["token"] != second["token"]
    for suffix in ("", "/adapter"):
        assert request(path+suffix, second["token"])[0] == 404
    deadline = time.monotonic()+300
    while time.monotonic() < deadline:
        status, raw = request("jobs/"+second["job_id"], second["token"])
        assert status == 200
        repeat = json.loads(raw)
        if repeat["status"] in ("done", "failed"):
            break
        time.sleep(.25)
    assert repeat["status"] == "done" and repeat["done_steps"] == 2 and math.isfinite(repeat["loss"]), repeat
    code, repeated_data = request("jobs/"+second["job_id"]+"/adapter", second["token"])
    assert code == 200
    from safetensors.torch import load, load_file
    import torch
    with tarfile.open(fileobj=io.BytesIO(repeated_data)) as archive:
        weights = load(archive.extractfile("adapter_model.safetensors").read())
    previous = load_file(dest/"adapter_model.safetensors")
    assert weights.keys() == previous.keys()
    assert all(torch.equal(weights[k], previous[k]) for k in previous), "Repeat job produced different weights"
    save(out/"probe.json", dict(first=state, repeated=repeat, cross_token_status=404, cross_token_adapter=404))


RELOAD = """
import sys, torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from engine.model import load, MODEL_ID, REVISION
model, tokenizer = load(snapshot_download(MODEL_ID, revision=REVISION, local_files_only=True), "cuda:0")
assert all(not p.requires_grad and p.dtype == torch.float16 for p in model.parameters())
model = PeftModel.from_pretrained(model, sys.argv[1]).eval()
ids = tokenizer("Add one.", return_tensors="pt").input_ids.cuda()
with torch.no_grad():
    logits = model(ids).logits
    with model.disable_adapter():
        delta = (logits.float() - model(ids).logits.float()).abs().max().item()
assert torch.isfinite(logits).all().item() and delta > 0, delta
print("FP16 Qwen, finite PEFT inference, max logit change", delta)
"""


@contextmanager
def storage_samples(out, scratch):
    from threading import Event, Thread
    stop = Event()
    def sample():
        with (out/"storage.csv").open("x", buffering=1) as fp:
            print("unix_s,output_free_bytes,output_free_inodes,tmp_free_bytes,tmp_free_inodes", file=fp)
            while True:
                fields = [round(time.time(), 3)]
                for path in (out, scratch):
                    stats = os.statvfs(path)
                    fields.extend((stats.f_bavail*stats.f_frsize, stats.f_favail))
                print(*fields, sep=",", file=fp)
                if stop.wait(10):
                    break
    thread = Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def official(sol, kit, out, runtime, env):
    port_free()
    # Separate model, package and Xet caches for service startup timing.
    cold = dict(env, HF_HOME=str(runtime/"official-hf"), HF_HUB_CACHE=str(runtime/"official-hf/hub"),
                HF_XET_CACHE=str(runtime/"official-xet"), PIP_CACHE_DIR=str(runtime/"official-pip"),
                SORPA_VENV=str(runtime/"official-service"))
    with storage_samples(out, Path(tempfile.gettempdir())), (out/"gpu.csv").open("x") as fp:
        sampler = subprocess.Popen(["nvidia-smi", "--query-gpu=timestamp,index,memory.used,utilization.gpu",
                                    "--format=csv", "-l", "5"], stdout=fp)
        try:
            # Bash owns an EXIT trap for its separately sessionized service.
            # On a kernel interrupt, let the harness run that trap before returning.
            with (out/"official.log").open("x") as log:
                with subprocess.Popen(["bash", kit/"run_stand.sh", sol, out], cwd=kit, env=cold,
                                      start_new_session=True, stdout=log, stderr=subprocess.STDOUT) as stand:
                    try:
                        status = stand.wait()
                    except BaseException:
                        if stand.poll() is None:
                            os.killpg(stand.pid, signal.SIGTERM)
                        stand.wait()
                        raise
                    if status:
                        raise subprocess.CalledProcessError(status, stand.args)
        finally:
            sampler.terminate()
            sampler.wait()
            tail(out/"official.log")
            tail(out/"solution.log")


def reproduce(sol, kit, out, runtime, py, env, scenarios, with_isolation):
    """Run unmodified stand tools. Keep all failed inputs and outputs for inspection."""
    target = out / ("repro-" + scenarios.replace(",", "-"))
    target.mkdir()
    scratch = Path(tempfile.mkdtemp(prefix="sorpa-repro-", dir=runtime))
    save(target/"scratch.json", {"path": str(scratch)})
    check_storage(scratch, scratch, archive_plan(kit, sol, py, env, scenarios))
    reference = read(kit/"reference.json")
    service_env = dict(env, TMPDIR=str(scratch))
    if with_isolation:
        service_env["SORPA_PROFILE_DIR"] = str(target/"profile")
    drive = scratch/"drive"
    iso = scratch/"iso"
    with storage_samples(target, scratch), service(sol, target, "solution", service_env):
        run_log([py, kit/"stand_drive.py", "--reference", kit/"reference.json", "--scenarios", scenarios,
                 "--out", drive], target/"drive.log", cwd=kit, env=env)
        result = read(drive/"drive.json")
        save(target/"drive.json", result)
        if not result["api_checks"]["pass"]:
            raise RuntimeError("Official API checker failed")
        for name in scenarios.split(","):
            group = result["scenarios"][name]
            expected = {k for k, j in reference["jobs"].items() if j["scenario"] == name}
            if (group["errors"] or set(group["jobs"]) != expected or any(j["finish_s"] is None or
                    j["state"] != "done" for j in group["jobs"].values())):
                raise RuntimeError(f"Incomplete delivery in {name}. See {target}")
        if with_isolation:
            run_log([py, kit/"stand_isolation.py", "--phase", "train", "--seed", env["ISO_SEED"],
                     "--out", iso], target/"isolation-train.log", cwd=kit, env=env)
            shutil.copyfile(iso/"plan.json", target/"plan.json")
    if with_isolation:
        run_log([py, kit/"stand_isolation.py", "--phase", "eval", "--out", iso],
                target/"isolation-eval.log", cwd=kit, env=env)
        save(target/"profile-summary.json", profile_summary(target/"profile"))
        isolation = read(iso/"isolation.json")
        save(target/"isolation.json", isolation)
        if not isolation["pass"]:
            raise RuntimeError(f"Isolation failed. See {target}")
    # Only our newly allocated diagnostic scratch is expendable, after evidence is saved.
    shutil.rmtree(scratch)


def profile_summary(directory):
    from collections import defaultdict
    from statistics import median
    series = defaultdict(list)
    for path in sorted(directory.glob("worker-*.jsonl")):
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                for name, value in row.items():
                    if name == "queue_wait_s" and row["event"] != "job":
                        continue
                    if name.endswith(("_s", "_bytes")) or name in ("padding_ratio","batch_size","active_adapters"):
                        series[(row["event"],name)].append(value)
    if not series:
        raise RuntimeError(f"No GPU profile samples at {directory}")
    return {event + "." + name:dict(count=len(data), p50=median(data),
                p95=sorted(data)[math.ceil(.95*len(data))-1], worst=max(data))
            for (event,name),data in sorted(series.items())}
