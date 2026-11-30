import json
import time
from concurrent.futures import ThreadPoolExecutor
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from server.api import create_app
from .support import fetch, post, terminal


@pytest.mark.parametrize(("tier", "window"), [("fast", 60), ("batch", 360)])
def test_lifecycle(client, worker, spec, tier, window):
    spec["tier"] = tier
    before = time.time()
    receipt = post(client, spec)
    assert set(receipt) == {"job_id", "token", "tier", "deadline"}
    assert UUID(receipt["job_id"]).version == 4 and receipt["token"] and receipt["tier"] == tier
    assert before + window <= receipt["deadline"] <= time.time() + window
    assert worker.started.wait(2)
    assert fetch(client, receipt).json() == dict(status="running", done_steps=1, total_steps=4, loss=1.0, done_at=None)
    assert fetch(client, receipt, "/adapter").status_code == 409
    worker.release.set()
    state = terminal(client, receipt)
    assert state == dict(status="done", done_steps=4, total_steps=4, loss=0.5, done_at=state["done_at"])
    assert before <= state["done_at"] <= time.time()
    assert fetch(client, receipt, "/adapter").status_code == 200


@pytest.mark.parametrize(("n", "batch", "epochs", "steps"), [
    (8, 16, 1, 1), (16, 8, 2, 4), (32, 1, 1, 32), (319, 16, 2, 40), (320, 16, 2, 40),
])
def test_official_sizes_and_steps(client, spec, n, batch, epochs, steps):
    spec["examples"] = [dict(spec["examples"][0], input="қосымша")] * n
    spec["train"].update(batch_size=batch, epochs=epochs)
    receipt = post(client, spec)
    assert fetch(client, receipt).json()["total_steps"] == steps


@pytest.mark.parametrize(("target", "key", "value"), [
    (None, "tier", "premium"), (None, "examples", []), (None, "examples", "text"),
    (None, "examples", [{"instruction": "x"}] * 8), (None, "examples", [{"output": "y"}] * 8),
    (None, "examples", [{"instruction": "x", "output": " "}] * 8),
    (None, "examples", [{"instruction": "x", "output": "y", "input": 2}] * 8),
    (None, "examples", [{"instruction": "x", "output": "y"}] * 321),
    ("lora", "r", 0), ("lora", "r", 65), ("lora", "alpha", 31),
    ("lora", "targets", ["q_proj", "invalid"]), ("lora", "targets", ["q_proj", "v_proj", "v_proj"]),
    ("train", "lr", 0), ("train", "lr", 2.1e-4), ("train", "lr", 9e-5),
    ("train", "lr", float("nan")), ("train", "lr", float("inf")), ("train", "batch_size", True),
    ("train", "batch_size", 0), ("train", "batch_size", 17), ("train", "batch_size", "8"),
    ("train", "epochs", 0), ("train", "epochs", 3), ("train", "max_len", 127),
    ("train", "max_len", 1025), ("train", "seed", 1.5),
])
def test_invalid_job(client, spec, target, key, value):
    fields = spec[target] if target else spec
    fields[key] = value
    resp = client.post("/v1/jobs", content=json.dumps(spec), headers={"Content-Type": "application/json"})
    assert resp.status_code == 400
    assert client.get("/v1/stats").json()["submitted"] == 0


def test_invalid_json(client):
    assert client.post("/v1/jobs", content="{", headers={"Content-Type": "application/json"}).status_code == 400


def test_concurrent_duplicate_client_id(client, spec, worker):
    with ThreadPoolExecutor(max_workers=8) as pool:
        receipts = list(pool.map(lambda _: post(client, spec), range(20)))
    assert len({r["job_id"] for r in receipts}) == len({r["token"] for r in receipts}) == len(receipts)
    assert worker.started.wait(2)
    assert client.get("/v1/stats").json() == dict(submitted=20, queued=19, running=1, done=0, failed=0)
    queued = next(r for r in receipts if r["job_id"] != worker.calls[0])
    assert fetch(client, queued).json() == dict(status="queued", done_steps=0, total_steps=4, loss=None, done_at=None)
    assert fetch(client, queued, "/adapter").status_code == 409
    worker.release.set()
    for receipt in receipts:
        assert terminal(client, receipt)["status"] == "done"
    assert sorted(worker.calls) == sorted(r["job_id"] for r in receipts)
    assert client.get("/v1/stats").json() == dict(submitted=20, queued=0, running=0, done=20, failed=0)


def test_default_service_reports_training_unavailable(spec):
    with TestClient(create_app()) as client:
        receipt = post(client, spec)
        state = terminal(client, receipt)
        assert state["status"] == "failed" and state["done_steps"] == 0
        assert state["done_at"] is not None and state["loss"] is None
        assert fetch(client, receipt, "/adapter").status_code == 409


@pytest.mark.parametrize(("rank", "targets", "max_len"), [
    (4, ["v_proj", "q_proj"], 128),
    (8, ["q_proj", "k_proj", "v_proj", "o_proj"], 256),
    (64, ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], 1024),
])
def test_heterogeneous_job_parameters(client, spec, rank, targets, max_len):
    spec["lora"] = {"r": rank, "alpha": 2 * rank, "targets": targets}
    spec["train"].update(lr=1e-4, max_len=max_len, batch_size=2)
    assert post(client, spec)["job_id"]
