import json
import os
import time
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from engine.export import Adapter, publish_adapter
from engine.process_worker import ProcessWorker
from server import api
from server.limits import RequestSizeLimit
from .support import fetch, post, terminal


def simulated_process(conn, gpu, controls, root):
    """Same spawn/IPC and disk handoff as CUDA, with deterministic failure points."""
    control = Path(controls)
    (control/f"pid-{gpu}").write_text(str(os.getpid()))
    while not (control/f"warm-{gpu}").exists():
        time.sleep(.01)
    conn.send(("ready", None))
    while True:
        sequence, item = conn.recv()
        staging = root/item.id
        assert not (staging/"partial").exists()
        mode = item.spec.job_id
        conn.send((sequence, "step", 10.0))
        if mode == "always-oom" or (item.attempt == 1 and mode in ("crash", "oom")):
            (staging/"partial").write_text("incomplete attempt")
            if mode == "crash":
                os._exit(17)
            conn.send((sequence, "oom", None))
            continue
        if mode == "hold":
            while not (control/"release").exists():
                time.sleep(.01)
        info = dict(gpu=gpu, pid=os.getpid(), attempt=item.attempt, micro=item.micro_limit)
        for _ in range(1, item.spec.total_steps):
            conn.send((sequence, "step", 1.0))
        publish_adapter(Adapter(info, b"test"), staging/"trained.tar")
        conn.send((sequence, "done", None))


def configure(monkeypatch, tmp_path):
    monkeypatch.setenv("SORPA_MODEL_PATH", str(tmp_path))
    monkeypatch.setenv("SORPA_GPU_COUNT", "2")
    monkeypatch.setattr(api, "ProcessWorker", lambda *args: ProcessWorker(*args, target=simulated_process))


def until(predicate):
    end = time.monotonic() + 8
    while time.monotonic() < end:
        if predicate():
            return
        time.sleep(.01)
    pytest.fail("timed out waiting for dispatcher")


def test_readiness_restart_requeue_and_shutdown(monkeypatch, tmp_path, spec):
    import tarfile
    import io

    configure(monkeypatch, tmp_path)
    (tmp_path/"warm-0").touch()
    with TestClient(api.create_app()) as client:
        until(lambda: (tmp_path/"pid-1").exists())
        assert client.get("/v1/stats").status_code == 503
        held = post(client, dict(spec, job_id="hold"))
        until(lambda: fetch(client, held).json()["done_steps"] == 1)
        original = (tmp_path/"pid-0").read_text()
        (tmp_path/"warm-1").touch()
        until(lambda: client.get("/v1/stats").status_code == 200)
        for mode in ("crash", "oom", "always-oom"):
            receipt = post(client, dict(spec, job_id=mode))
            result = terminal(client, receipt)
            if mode == "always-oom":
                assert result["status"] == "failed" and result["done_steps"] == 1
                assert fetch(client, receipt, "/adapter").status_code == 409
                continue
            assert result["status"] == "done" and result["done_steps"] == result["total_steps"]
            with tarfile.open(fileobj=io.BytesIO(fetch(client, receipt, "/adapter").content)) as tar:
                config = json.load(tar.extractfile("adapter_config.json"))
            assert config["attempt"] == 2 and config["gpu"] == 1
            assert config["micro"] == (2 if mode == "oom" else 4)
        assert (tmp_path/"pid-0").read_text() == original
        assert fetch(client, held).json()["done_steps"] == 1
        # Both busy plus a backlog. Lifespan shutdown must not drain them.
        for _ in range(8):
            post(client, dict(spec, job_id="hold"))
        start = time.monotonic()
    assert time.monotonic() - start < 4


@pytest.mark.parametrize("field", ["instruction", "output", "input", "job_id"])
def test_invalid_surrogate(client, spec, field):
    target = spec if field == "job_id" else spec["examples"][0]
    target[field] = "\ud800"
    resp = client.post("/v1/jobs", content=json.dumps(spec), headers={"content-type":"application/json"})
    assert resp.status_code == 400 and client.get("/v1/stats").json()["submitted"] == 0


def test_request_size_limit(worker, spec):
    body = json.dumps(spec).encode()
    with TestClient(RequestSizeLimit(api.create_app(worker), limit=len(body))) as client:
        headers = {"content-type": "application/json"}
        assert client.post("/v1/jobs", content=body, headers=headers).status_code == 200
        worker.release.set()
        assert client.post("/v1/jobs", content=body + b" ", headers=headers).status_code == 413
        assert client.post("/v1/jobs", content=iter((body, b" ")), headers=headers).status_code == 413
        assert client.get("/v1/stats").json()["submitted"] == 1


def failed_start(conn, gpu, model_path, root):
    conn.close()


def test_permanent_initialization_failure(monkeypatch, tmp_path, spec):
    monkeypatch.setenv("SORPA_MODEL_PATH", str(tmp_path))
    monkeypatch.setenv("SORPA_GPU_COUNT", "1")
    monkeypatch.setattr(api, "ProcessWorker", lambda *args: ProcessWorker(*args, target=failed_start))
    with TestClient(api.create_app()) as client:
        receipt = post(client, spec)
        assert client.get("/v1/stats").status_code == 503
        until(lambda: fetch(client, receipt).json()["status"] == "failed")
        assert client.post("/v1/jobs", json=spec).status_code == 503


def simulated_pair_worker(conn, gpu, controls, root):
    controls = Path(controls)
    while not (controls/"start").exists():
        time.sleep(.01)
    conn.send(("ready", None))
    while True:
        sequence, message = conn.recv()
        if isinstance(message, tuple):
            mode = (controls/"mode").read_text()
            if mode == "split":
                conn.send((sequence, "split", None))
                continue
            if mode == "crash":
                conn.send((sequence, "step", (message[0].id, 1.)))
                os._exit(17)
            jobs = message
        else:
            jobs = (message,)
        for job in jobs:
            for _ in range(job.spec.total_steps):
                conn.send((sequence, "step", (job.id, .5) if isinstance(message, tuple) else .5))
            publish_adapter(Adapter(dict(id=job.id, paired=isinstance(message, tuple),
                                         attempt=job.attempt, solo=job.solo), b"fixture"),
                            root/job.id/"trained.tar")
        conn.send((sequence, "done", None))


@pytest.mark.parametrize("mode", ["done", "split", "crash"])
def test_pair_dispatch_publication_and_recovery(monkeypatch, tmp_path, spec, mode):
    import io
    import tarfile
    class PairWorker(ProcessWorker):
        supports_pairs = True
    monkeypatch.setenv("SORPA_MODEL_PATH", str(tmp_path))
    monkeypatch.setenv("SORPA_GPU_COUNT", "1")
    monkeypatch.setattr(api, "ProcessWorker", lambda *args: PairWorker(*args, target=simulated_pair_worker))
    (tmp_path/"mode").write_text(mode)
    with TestClient(api.create_app()) as client:
        receipts = [post(client, spec) for _ in range(3)]
        (tmp_path/"start").touch()
        configs = []
        for receipt in receipts:
            result = terminal(client, receipt)
            assert result["status"] == "done" and result["done_steps"] == result["total_steps"]
            with tarfile.open(fileobj=io.BytesIO(fetch(client, receipt, "/adapter").content)) as tar:
                config = json.load(tar.extractfile("adapter_config.json"))
                assert config["id"] == receipt["job_id"]
                configs.append(config)
        assert sum(c["paired"] for c in configs) == (2 if mode == "done" else 0)
        assert sum(c["solo"] for c in configs) == (0 if mode == "done" else 2)
        assert sum(c["attempt"] == 2 for c in configs) == (2 if mode == "crash" else 0)
