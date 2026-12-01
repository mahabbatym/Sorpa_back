# Kaggle Notebook · Day 2 V0

T4 ×2, Internet On және ресми harness kit Dataset таңдаңыз. Төмендегі Python ұяшықтарын жаңа сессияда ретімен орындаңыз. Алғашқы екі сынақ бір T4-пен, толық стенд екі T4-пен орындалады.

## 1. Нұсқа мен орта

```python
COMMIT_SHA = ""  # Push жасалғаннан кейін day2-v0 тармағының толық 40 таңбалы SHA-сын енгізіңіз.
PRIVATE_REPO = False  # Жеке репозиторийде Kaggle Secrets ішіне GITHUB_TOKEN қосыңыз.
import json, os, re, shutil, signal, subprocess, sys, tempfile, time, urllib.request
from contextlib import contextmanager
from pathlib import Path
import torch

assert re.fullmatch("[0-9a-f]{40}", COMMIT_SHA), "Толық Git commit SHA қажет"
assert torch.cuda.is_available() and torch.cuda.device_count() == 2
print(sys.version, torch.__version__, torch.version.cuda)
subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"], check=True)
KITS = [p.parent for p in Path("/kaggle/input").rglob("run_stand.sh") if (p.parent/"reference.json").is_file()]
assert len(KITS) == 1, KITS
KIT = KITS[0]
WORK = Path("/kaggle/working")
OUT = WORK/"stand-out"
assert not OUT.exists(), "Бұрынғы өлшемдерді сақтап, жаңа output каталогымен бастаңыз"
OUT.mkdir()
```

## 2. Репозиторий мен бағалау ортасы

```python
repo = Path(tempfile.mkdtemp(prefix="sorpa-source-"))
url = "https://github.com/mahabbatym/Sorpa_back.git"
def run(*args, **opts):
    return subprocess.run(list(map(str,args)), check=True, **opts)
run("git", "init", "-q", repo)
with tempfile.TemporaryDirectory() as td:
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    if PRIVATE_REPO:
        from kaggle_secrets import UserSecretsClient
        helper = Path(td)/"askpass"
        helper.write_text('#!/bin/sh\ncase "$1" in *Username*) echo x-access-token;; *) printf "%s\\n" "$SORPA_READ_TOKEN";; esac\n')
        helper.chmod(0o700)
        env.update(GIT_ASKPASS=str(helper), SORPA_READ_TOKEN=UserSecretsClient().get_secret("GITHUB_TOKEN"))
    try:
        run("git", "-c", "credential.helper=", "fetch", "-q", "--depth=1", url, COMMIT_SHA, cwd=repo, env=env)
    finally:
        env.pop("SORPA_READ_TOKEN", None)
run("git", "checkout", "-q", "--detach", "FETCH_HEAD", cwd=repo)
assert subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip() == COMMIT_SHA
SOL = WORK/"solution"
shutil.copytree(repo/"solution", SOL)
run(sys.executable, "-m", "pip", "install", "soup-cli[train]==0.78.0")
run(sys.executable, "-m", "pip", "uninstall", "-y", "torchao")
run(sys.executable, "-c", "import torch, peft, transformers, soup_cli; print(torch.__version__, peft.__version__, transformers.__version__, soup_cli.__version__)")
with (OUT/"harness-packages.txt").open("w") as fd:
    run(sys.executable, "-m", "pip", "freeze", stdout=fd)
```

## 3. Бір GPU, шынайы training және quality smoke

```python
@contextmanager
def service(tag):
    with (OUT/f"{tag}.log").open("w") as log:
        start = time.monotonic()
        p = subprocess.Popen(["bash", "run.sh"], cwd=SOL, start_new_session=True, stdout=log,
                             stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES="0", SORPA_GPU_COUNT="1"))
        try:
            while True:
                if p.poll() is not None or time.monotonic()-start > 300:
                    raise RuntimeError(f"Readiness failed. See {tag}.log")
                try:
                    with urllib.request.urlopen("http://127.0.0.1:8000/v1/stats", timeout=2) as res:
                        assert res.status == 200
                    break
                except OSError:
                    time.sleep(1)
            (OUT/f"{tag}-ready.txt").write_text(str(time.monotonic()-start))
            yield
        finally:
            try:
                os.killpg(p.pid, signal.SIGTERM)
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
            except ProcessLookupError:
                pass

one = dict(os.environ, CUDA_VISIBLE_DEVICES="0", PYTHONPATH=str(KIT), PYTHONDONTWRITEBYTECODE="1")
def smoke(phase):
    run(sys.executable, repo/"notebooks/quality_smoke.py", phase, "--kit", KIT, "--out", OUT/"sample", env=one)
with service("one-gpu"):
    smoke("train")
smoke("eval")
```

Есеп `sample/quality-smoke.json` ішінде. Ашық seed-тің толық сценарийлерінен алынған 6–7 job үшін PEFT таза процесте 32 validation мысалын бағалайды. Әр Δ сол job-тың `reference.json` ішіндегі `loss_seeds` орташа мәніне қатысты. Аз үлгінің орташа Δ-сы толық сценарийден ауытқуы мүмкін.

## 4. Ресми quick

```python
def harness(script, *args):
    run(sys.executable, KIT/script, *args, cwd=KIT, env=one)
quick, fake = OUT/"quick", OUT/"ref-quick.json"
harness("fake_ref.py", "Qwen/Qwen3-0.6B", fake)
with service("quick"):
    harness("stand_drive.py","--reference",fake,"--out",quick,"--quick")
harness("stand_quality.py","--drive",quick,"--reference",fake,"--quick")
quick_drive = json.loads((quick/"drive.json").read_text())
quick_quality = json.loads((quick/"quality.json").read_text())
assert quick_drive["api_checks"]["pass"] and quick_quality["pass"]
```

Quick-тегі reference loss 99. Бұл ұяшық API, TAR және PEFT жүктелуін тексереді. Quality салыстыруына үшінші және бесінші ұяшықтағы өлшемдерді пайдаланыңыз.

## 5. Екі T4, толық ресми harness

```python
assert "SORPA_GPU_COUNT" not in os.environ
run("bash", "run_stand.sh", "/kaggle/working/solution", "/kaggle/working/stand-out", cwd=KIT)
for filename in ("ready.txt", "score.md"):
    print((OUT/filename).read_text())
score = json.loads((OUT/"drive/score.json").read_text())
assert all(score["gates"].values()), score
```

Толық команда — `bash run_stand.sh /kaggle/working/solution /kaggle/working/stand-out`. Нәтиже мен `solution.log`, `drive/quality.json`, `iso/isolation.json`, `drive/score.json` notebook output ішінде сақталады. Cold startup-ты бөлек жаңа сессияда тексеру үшін 1–2 ұяшықтан кейін бірден 5-ұяшықты орындаңыз. Қызған кэшпен өлшенген уақыт cold startup талабын растамайды.
