import time
from threading import Event

from fastapi.testclient import TestClient

from engine.export import Adapter
from engine.scheduler import WorkItem
from engine.worker import ReportStep


class MockWorker:
    """Test fixture only. Weights are marked bytes, unsuitable for PEFT."""
    def __init__(self):
        self.started = Event()
        self.release = Event()
        self.calls = []

    def train(self, job: WorkItem, report_step: ReportStep) -> Adapter:
        self.calls.append(job.id)
        report_step(1.0)
        self.started.set()
        if not self.release.wait(10):
            raise TimeoutError("test must release worker")
        for _ in range(1, job.spec.total_steps):
            report_step(0.5)
        return Adapter({"fixture": True}, b"TEST ONLY " + job.id.encode())


def post(client: TestClient, spec: dict) -> dict:
    response = client.post("/v1/jobs", json=spec)
    assert response.status_code == 200, response.text
    return response.json()


def fetch(client: TestClient, receipt: dict, suffix: str = ""):
    return client.get(f"/v1/jobs/{receipt['job_id']}{suffix}",
                      headers={"Authorization": "Bearer " + receipt["token"]})


def terminal(client: TestClient, receipt: dict):
    end = time.monotonic() + 5
    while time.monotonic() < end:
        response = fetch(client, receipt)
        assert response.status_code == 200
        state = response.json()
        if state["status"] in {"failed", "done"}:
            return state
        time.sleep(0.005)
    raise AssertionError("job did not terminate")
