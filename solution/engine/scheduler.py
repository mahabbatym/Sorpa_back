from dataclasses import dataclass, field
from threading import Condition
from time import monotonic
from typing import Protocol

from server.schemas import JobRequest


def work_units(spec):
    # Character length is available at admission without importing the tokenizer.
    # Truncation, repeated epochs and optimizer launches all affect service time.
    tokens = sum(min(spec.train.max_len, 24 + (len(row.instruction) + len(row.input) +
                                               len(row.output)) // 4) for row in spec.examples)
    return spec.train.epochs * tokens + 128 * spec.total_steps


@dataclass(frozen=True)
class WorkItem:
    id: str
    spec: JobRequest
    attempt: int = 1
    micro_limit: int | None = None
    enqueued: float = field(default_factory=monotonic)
    solo: bool = False
    units: int = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "units", work_units(self.spec))

    @property
    def window(self):
        return 60 if self.spec.tier == "fast" else 360


class Scheduler(Protocol):
    def put(self, job: WorkItem) -> None: ...
    def take(self, timeout: float | None = None) -> WorkItem | None: ...
    def close(self, *, discard: bool = False) -> None: ...


class TierScheduler:
    """One work-conserving queue. The first available GPU pulls from the whole backlog."""

    def __init__(self, clock=monotonic):
        self._queue = []
        self._condition = Condition()
        self._closed = False
        self._clock = clock
        self._seconds_per_unit = {}

    def observe(self, gpu, item, seconds):
        sample = seconds / item.units
        with self._condition:
            old = self._seconds_per_unit.get(gpu, sample)
            self._seconds_per_unit[gpu] = 0.75 * old + 0.25 * sample

    def put(self, job: WorkItem) -> None:
        with self._condition:
            if self._closed:
                raise RuntimeError("scheduler closed")
            self._queue.append(job)
            self._condition.notify()

    def take(self, timeout: float | None = None, *, gpu=None) -> WorkItem | None:
        with self._condition:
            if not self._condition.wait_for(lambda: self._closed or self._queue, timeout):
                raise TimeoutError
            if not self._queue:
                return None
            now = self._clock()
            rate = self._seconds_per_unit.get(gpu, 0)

            def priority(job):
                wait = now - job.enqueued
                latest_start = job.enqueued + job.window - job.units * rate
                # Age limits apply at the next dispatch boundary; training is non-preemptive.
                promote_at = max(job.enqueued, min(latest_start, job.enqueued +
                                                   (5 if job.spec.tier == "fast" else 180)))
                if now >= promote_at:
                    return (0, promote_at, job.enqueued)
                return (1 if job.spec.tier == "fast" else 2, job.units, -wait)

            index = min(range(len(self._queue)), key=lambda i: priority(self._queue[i]))
            return self._queue.pop(index)

    def partner(self, first):
        """Pair only queued short batches and leave work for a second free GPU."""
        spec = first.spec
        if (first.solo or first.attempt != 1 or spec.tier != "batch" or spec.total_steps > 4 or
                spec.lora.r > 16 or len(spec.lora.targets) > 4):
            return None
        mean_batch_tokens = (first.units - 128 * spec.total_steps) / spec.total_steps
        if mean_batch_tokens > 512:
            return None
        with self._condition:
            if len(self._queue) < 2 or any(job.spec.tier == "fast" for job in self._queue):
                return None
            # Preserve dispatch priority: only consider the next shortest batch.
            candidate = min(self._queue, key=lambda job: job.units)
            other = candidate.spec
            if (candidate.solo or candidate.attempt != 1 or other.total_steps != spec.total_steps or
                    other.train.batch_size != spec.train.batch_size or other.lora.r != spec.lora.r or
                    set(other.lora.targets) != set(spec.lora.targets) or
                    max(candidate.units, first.units) > 1.25 * min(candidate.units, first.units)):
                return None
            self._queue.remove(candidate)
            return candidate

    def close(self, *, discard: bool = False) -> None:
        with self._condition:
            self._closed = True
            if discard:
                self._queue.clear()
            self._condition.notify_all()
