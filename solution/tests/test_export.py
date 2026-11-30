import io
import json
import tarfile
from threading import Event

import pytest

from engine.export import Adapter, publish_adapter
from server import jobs
from .support import fetch, post, terminal


def test_downloaded_tar(client, worker, spec):
    receipt = post(client, spec)
    worker.release.set()
    assert terminal(client, receipt)["status"] == "done"
    response = fetch(client, receipt, "/adapter")
    assert response.headers["content-type"] == "application/x-tar"
    with tarfile.open(fileobj=io.BytesIO(response.content)) as tf:
        assert sorted(tf.getnames()) == ["adapter_config.json", "adapter_model.safetensors"]
        assert all(member.isreg() for member in tf)
        assert json.load(tf.extractfile("adapter_config.json")) == {"fixture": True}
        assert tf.extractfile("adapter_model.safetensors").read() == b"TEST ONLY " + receipt["job_id"].encode()


def test_done_waits_for_publish(client, worker, spec, monkeypatch):
    entered, release = Event(), Event()

    def delayed(adapter, path):
        entered.set()
        assert release.wait(5)
        publish_adapter(adapter, path)

    monkeypatch.setattr(jobs, "publish_adapter", delayed)
    worker.release.set()
    receipt = post(client, spec)
    try:
        assert entered.wait(2)
        state = fetch(client, receipt).json()
        assert state["done_steps"] == state["total_steps"]
        assert state["status"] == "running" and state["done_at"] is None
        assert fetch(client, receipt, "/adapter").status_code == 409
    finally:
        release.set()
    assert terminal(client, receipt)["status"] == "done"


def test_export_failure_cleans_partial_file(tmp_path):
    with pytest.raises(ValueError):
        publish_adapter(Adapter({"loss": float("nan")}, b"fixture"), tmp_path / "job.tar")
    assert list(tmp_path.iterdir()) == []


def test_export_failure_and_worker_recovery(client, spec, worker, monkeypatch):
    worker.release.set()
    with monkeypatch.context() as scoped:
        def broken_export(adapter, path):
            raise OSError("out of disk space")
        scoped.setattr(jobs, "publish_adapter", broken_export)
        receipt = post(client, spec)
        assert terminal(client, receipt)["status"] == "failed"
        assert fetch(client, receipt, "/adapter").status_code == 409
    assert terminal(client, post(client, spec))["status"] == "done"
