from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from engine.export import Adapter
from engine.scheduler import WorkItem

# Each call records one completed optimizer step for the current adapter.
ReportStep = Callable[[float], None]


class Worker(Protocol):
    def train(self, job: WorkItem, report_step: ReportStep) -> Adapter | Path: ...


class TrainingUnavailable:
    def train(self, job: WorkItem, report_step: ReportStep) -> Adapter:
        raise NotImplementedError("start with run.sh to initialize CUDA workers")
