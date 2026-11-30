import pytest
from fastapi.testclient import TestClient

from engine.export import Adapter
from server.api import create_app
from .support import fetch, post, terminal


def test_fast_then_batch_fifo(client, worker, spec):
    first = post(client, spec)
    assert worker.started.wait(2)
    queued = [post(client, dict(spec, tier=tier)) for tier in ("batch", "fast", "batch", "fast")]
    worker.release.set()
    assert terminal(client, queued[2])["status"] == "done"
    assert worker.calls == [job["job_id"] for job in (first, queued[1], queued[3], queued[0], queued[2])]


@pytest.mark.parametrize("reports", [[1.0], [float("nan")], [1.0] * 5])
def test_invalid_worker_progress(spec, reports):
    class BrokenWorker:
        def train(self, item, report_step):
            for loss in reports:
                report_step(loss)
            return Adapter({}, b"fixture")

    with TestClient(create_app(BrokenWorker())) as client:
        receipt = post(client, spec)
        state = terminal(client, receipt)
        assert state["status"] == "failed" and state["done_at"] is not None
        assert state["done_steps"] <= state["total_steps"]
        assert fetch(client, receipt, "/adapter").status_code == 409
