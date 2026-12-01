from collections import deque
from dataclasses import dataclass
from threading import Condition
from typing import Protocol

from server.schemas import JobRequest


@dataclass(frozen=True)
class WorkItem:
    id: str
    spec: JobRequest
    attempt: int = 1
    micro_limit: int | None = None


class Scheduler(Protocol):
    def put(self, job: WorkItem) -> None: ...
    def take(self, timeout: float | None = None) -> WorkItem | None: ...
    def close(self, *, discard: bool = False) -> None: ...


class TierScheduler:
    """Non-preemptive FIFO per tier. Wake dispatchers and release queued inputs on shutdown."""

    def __init__(self) -> None:
        self._queues: dict[str, deque[WorkItem]] = {"fast": deque(), "batch": deque()}
        self._condition = Condition()
        self._closed = False

    def put(self, job: WorkItem) -> None:
        with self._condition:
            if self._closed:
                raise RuntimeError("scheduler closed")
            self._queues[job.spec.tier].append(job)
            self._condition.notify()

    def take(self, timeout: float | None = None) -> WorkItem | None:
        with self._condition:
            if not self._condition.wait_for(lambda: self._closed or any(self._queues.values()), timeout):
                raise TimeoutError
            for tier in ("fast", "batch"):
                if self._queues[tier]:
                    return self._queues[tier].popleft()
            return None

    def close(self, *, discard: bool = False) -> None:
        with self._condition:
            self._closed = True
            if discard:
                for pending in self._queues.values():
                    pending.clear()
            self._condition.notify_all()
