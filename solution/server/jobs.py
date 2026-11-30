import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Lock, Thread
from uuid import uuid4

from engine.export import publish_adapter
from engine.scheduler import Scheduler, WorkItem
from engine.worker import Worker
from server.auth import authorized, digest, issue_token
from server.schemas import JobRequest, JobStatus, Receipt

logger = logging.getLogger(__name__)


@dataclass
class Record:
    token_digest: bytes
    state: JobStatus


class JobRegistry:
    def __init__(self, root: Path, scheduler: Scheduler, worker: Worker) -> None:
        self.root = root
        self._scheduler = scheduler
        self._worker = worker
        self._records: dict[str, Record] = {}
        self._lock = Lock()
        self._thread = Thread(target=self._run, name="sorpa-worker")

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._scheduler.close()
        self._thread.join()

    def submit(self, spec: JobRequest) -> Receipt:
        job_id = str(uuid4())
        token = issue_token()
        deadline = time.time() + (60 if spec.tier == "fast" else 360)
        record = Record(digest(token), JobStatus(status="queued", done_steps=0, total_steps=spec.total_steps))
        with self._lock:
            self._scheduler.put(WorkItem(job_id, spec))
            self._records[job_id] = record
        return Receipt(job_id=job_id, token=token, tier=spec.tier, deadline=deadline)

    def lookup(self, job_id: str, authorization: str) -> JobStatus | None:
        with self._lock:
            record = self._records.get(job_id)
            # Hash and compare for unknown IDs as well. The HTTP response is identical.
            matches = authorized(record.token_digest if record else bytes(32), authorization)
            return record.state if record and matches else None

    def stats(self) -> dict[str, int]:
        with self._lock:
            counts = dict.fromkeys(("queued", "running", "done", "failed"), 0)
            for record in self._records.values():
                counts[record.state.status] += 1
            return {"submitted": len(self._records), **counts}

    def _run(self) -> None:
        while (item := self._scheduler.take()) is not None:
            self._execute(item)
            del item

    def _execute(self, item: WorkItem) -> None:
        with self._lock:
            record = self._records[item.id]
            record.state = record.state.model_copy(update={"status": "running"})

        def report_step(loss: float) -> None:
            with self._lock:
                state = record.state
                if state.status != "running" or state.done_steps >= state.total_steps or not math.isfinite(loss):
                    raise ValueError("invalid optimizer step")
                record.state = state.model_copy(update={"done_steps": state.done_steps + 1, "loss": loss})

        try:
            adapter = self._worker.train(item, report_step)
            with self._lock:
                if record.state.done_steps != record.state.total_steps:
                    raise ValueError("worker returned before the last optimizer step")
            publish_adapter(adapter, self.root / f"{item.id}.tar")
        except Exception as error:
            # Exceptions from a future trainer can contain private example text.
            logger.error("Job %s failed (%s)", item.id, type(error).__name__)
            status = "failed"
        else:
            status = "done"
        with self._lock:
            record.state = record.state.model_copy(update={"status": status, "done_at": time.time()})
