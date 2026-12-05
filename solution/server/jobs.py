import math
import os
import shutil
import time
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Event, Lock, Thread
from uuid import uuid4

from engine.diagnostics import log_error, trace
from engine.export import check_archive, publish_adapter
from engine.process_worker import ProcessWorker, RetryJob
from engine.scheduler import Scheduler, TierScheduler, WorkItem
from engine.worker import Worker, TrainingUnavailable
from server.auth import authorized, digest, issue_token
from server.schemas import JobRequest, JobStatus, Receipt


class NoTrainingCapacity(RuntimeError):
    pass


@dataclass
class Record:
    token_digest: bytes
    state: JobStatus


class JobRegistry:
    def __init__(self, root: Path, scheduler: Scheduler, worker: Worker | list[ProcessWorker]) -> None:
        self.root = root
        self._scheduler = scheduler
        self._workers = worker if isinstance(worker, list) else [worker]
        self._stop = Event()
        self._retired = 0
        self._records: dict[str, Record] = {}
        self._lock = Lock()
        self._threads = [Thread(target=self._run, args=(w,), name=f"sorpa-worker-{i}")
                         for i, w in enumerate(self._workers)]

    def start(self) -> None:
        for thread in self._threads:
            thread.start()

    def close(self) -> None:
        if any(isinstance(w, ProcessWorker) for w in self._workers):
            self._stop.set()
            self._scheduler.close(discard=True)
        else:
            self._scheduler.close()
        for worker in self._workers:
            if isinstance(worker, ProcessWorker):
                worker.close()
        for thread in self._threads:
            thread.join()

    @property
    def ready(self):
        return all(w.ready if isinstance(w, ProcessWorker) else not isinstance(w, TrainingUnavailable)
                   for w in self._workers)

    def submit(self, spec: JobRequest) -> Receipt:
        job_id = str(uuid4())
        token = issue_token()
        deadline = time.time() + (60 if spec.tier == "fast" else 360)
        record = Record(digest(token), JobStatus(status="queued", done_steps=0, total_steps=spec.total_steps))
        item = WorkItem(job_id, spec)
        with self._lock:
            if self._retired == len(self._workers):
                raise NoTrainingCapacity
            self._scheduler.put(item)
            self._records[job_id] = record
        trace(job_id, "queued")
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

    def _run(self, worker) -> None:
        gpu = isinstance(worker, ProcessWorker)
        init_failures = 0
        try:
            while not self._stop.is_set():
                if gpu:
                    try:
                        worker.initialize()
                        init_failures = 0
                    except Exception as error:
                        if not self._stop.is_set():
                            log_error("worker initialization", error)
                        init_failures += 1
                        if init_failures == 3:
                            worker.close()
                            self._retire()
                            return
                        self._stop.wait(1)
                        continue
                try:
                    if gpu and isinstance(self._scheduler, TierScheduler):
                        item = self._scheduler.take(timeout=0.5, gpu=worker.gpu)
                    else:
                        item = self._scheduler.take(timeout=0.5) if gpu else self._scheduler.take()
                except TimeoutError:
                    continue
                if item is None:
                    return
                partner = None
                if gpu and worker.supports_pairs and isinstance(self._scheduler, TierScheduler):
                    try:
                        partner = self._scheduler.partner(item)
                    except Exception as error:
                        log_error("partner selection", error)
                self._execute(item, worker, partner)
                del item
        except Exception as error:
            log_error("dispatcher", error)
            if not self._stop.is_set():
                self._retire()
        finally:
            if gpu:
                worker.disconnect()

    def _retire(self):
        # A surviving slot can still deliver every queued job.
        with self._lock:
            self._retired += 1
            if self._retired == len(self._workers):
                self._scheduler.close(discard=True)
                for record in self._records.values():
                    if record.state.status == "queued":
                        record.state = record.state.model_copy(update={"status": "failed", "done_at": time.time()})

    def _progress(self, job_id, loss):
        with self._lock:
            record = self._records[job_id]
            state = record.state
            if state.status != "running" or state.done_steps >= state.total_steps or not math.isfinite(loss):
                raise ValueError("invalid optimizer step")
            record.state = state.model_copy(update={"done_steps": state.done_steps + 1, "loss": loss})

    def _publish(self, item, adapter):
        if self._records[item.id].state.done_steps != item.spec.total_steps:
            raise ValueError("worker returned before the last optimizer step")
        destination = self.root / f"{item.id}.tar"
        if isinstance(adapter, Path):
            check_archive(adapter)
            os.replace(adapter, destination)
        else:
            publish_adapter(adapter, destination)
        trace(item.id, "published", archive_bytes=destination.stat().st_size, attempt=item.attempt)
        with self._lock:
            record = self._records[item.id]
            record.state = record.state.model_copy(update={"status": "done", "done_at": time.time()})

    def _retry_or_fail(self, item, error):
        with self._lock:
            record = self._records[item.id]
            if record.state.status == "done":
                return
            if error and item.attempt < 3 and not self._stop.is_set():
                limit = item.micro_limit
                if error.oom:
                    width = limit or min(item.spec.train.batch_size, 2048 // item.spec.train.max_len)
                    limit = 1 if item.attempt == 2 else max(1, width // 2)
                elif not error.split:
                    limit = limit or min(item.spec.train.batch_size, 2048 // item.spec.train.max_len)
                record.state = record.state.model_copy(update={"status": "queued", "done_steps": 0, "loss": None})
                try:
                    self._scheduler.put(replace(item, attempt=item.attempt + int(not error.split),
                                                micro_limit=limit, solo=True))
                    trace(item.id, "requeued", attempt=item.attempt)
                    return
                except RuntimeError:
                    if not self._stop.is_set():
                        raise
            record.state = record.state.model_copy(update={"status": "failed", "done_at": time.time()})
            trace(item.id, "failed", attempt=item.attempt)

    def _execute(self, first, worker, partner=None):
        items = (first, partner) if partner else (first,)
        with self._lock:
            for item in items:
                record = self._records[item.id]
                record.state = record.state.model_copy(update={"status": "running", "done_steps": 0, "loss": None})
        error = None
        try:
            for item in items:
                trace(item.id, "dispatched", gpu=getattr(worker, "gpu", None), attempt=item.attempt,
                      queue_wait_s=time.monotonic()-item.enqueued)
                (self.root / item.id).mkdir()
            started = time.monotonic()
            if partner:
                def progress(event):
                    owner, value = event
                    if owner not in (first.id, partner.id):
                        raise ValueError("unknown adapter in worker event")
                    self._progress(owner, value)
                adapters = worker.train(items, progress)
                for item in items:
                    trace(item.id, "worker_completed", gpu=worker.gpu)
                    self._publish(item, adapters[item.id])
            else:
                adapter = worker.train(first, lambda loss: self._progress(first.id, loss))
                trace(first.id, "worker_completed", gpu=getattr(worker, "gpu", None))
                self._publish(first, adapter)
                if isinstance(worker, ProcessWorker) and isinstance(self._scheduler, TierScheduler):
                    self._scheduler.observe(worker.gpu, first, time.monotonic() - started)
        except RetryJob as failure:
            if not failure.split:
                log_error("retry training", failure)
            error = failure
        except Exception as failure:
            log_error("job", failure)
            error = RetryJob() if isinstance(worker, ProcessWorker) else None
        finally:
            for item in items:
                shutil.rmtree(self.root / item.id, ignore_errors=True)
                self._retry_or_fail(item, error)
