import pytest
from fastapi.testclient import TestClient

from server.api import create_app
from .support import MockWorker


@pytest.fixture
def spec():
    return {
        "job_id": "same-client-id",
        "tier": "batch",
        "lora": {"r": 16, "alpha": 32, "targets": ["q_proj", "v_proj"]},
        "train": {"lr": 0.0002, "batch_size": 8, "epochs": 2, "max_len": 512, "seed": 42},
        "examples": [{"instruction": f"Question {i}", "output": "Answer"} for i in range(9)],
    }


@pytest.fixture
def worker():
    return MockWorker()


@pytest.fixture
def client(worker):
    with TestClient(create_app(worker=worker)) as client:
        try:
            yield client
        finally:
            worker.release.set()
