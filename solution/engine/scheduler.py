from collections import deque
from dataclasses import dataclass
from threading import Condition
from typing import Protocol

from server.schemas import JobRequest


@dataclass(frozen=True)
class WorkItem:
    id: str
    spec: JobRequest


class Scheduler(Protocol):
    def put(self, job: WorkItem) -> None: ...
    def take(self) -> WorkItem | None: ...
    def close(self) -> None: ...


class TierScheduler:
    """Non-preemptive FIFO per tier. Drain accepted work on shutdown."""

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

    def take(self) -> WorkItem | None:
        with self._condition:
            self._condition.wait_for(lambda: self._closed or any(self._queues.values()))
            for tier in ("fast", "batch"):
                if self._queues[tier]:
                    return self._queues[tier].popleft()
            return None

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()
