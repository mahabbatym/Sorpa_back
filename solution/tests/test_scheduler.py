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


@pytest.mark.parametrize("age,expected", [(0, "short"), (179, "short"), (180, "old")])
def test_batch_aging_and_estimated_work(spec, age, expected):
    from engine.scheduler import TierScheduler, WorkItem
    from server.schemas import JobRequest
    scheduler = TierScheduler(clock=lambda: age)
    large = JobRequest.model_validate(dict(spec, examples=spec["examples"] * 4))
    scheduler.put(WorkItem("old", large, enqueued=0))
    scheduler.put(WorkItem("short", JobRequest.model_validate(spec), enqueued=age))
    assert scheduler.take().id == expected


def test_deadline_risk_uses_free_gpu_rate(spec):
    from engine.scheduler import TierScheduler, WorkItem
    from server.schemas import JobRequest
    scheduler = TierScheduler(clock=lambda: 10)
    job = WorkItem("long", JobRequest.model_validate(dict(spec, examples=spec["examples"] * 8)), enqueued=0)
    scheduler.observe(0, job, 355)
    scheduler.put(job)
    scheduler.put(WorkItem("arriving", JobRequest.model_validate(dict(spec, tier="fast")), enqueued=10))
    assert scheduler.take(gpu=0).id == "long"


def test_fast_latency_and_pair_admission(spec):
    from dataclasses import replace
    from engine.scheduler import TierScheduler, WorkItem
    from server.schemas import JobRequest
    item = WorkItem("first", JobRequest.model_validate(spec))
    scheduler = TierScheduler()
    scheduler.put(replace(item, id="left"))
    assert scheduler.partner(item) is None
    scheduler.put(replace(item, id="right"))
    fast = WorkItem("fast", JobRequest.model_validate(dict(spec, tier="fast")))
    scheduler.put(fast)
    assert scheduler.partner(item) is None
    assert scheduler.take() is fast
    assert scheduler.partner(replace(item, solo=True)) is None
    assert scheduler.partner(item).id == "left"
    assert scheduler.take().id == "right"
