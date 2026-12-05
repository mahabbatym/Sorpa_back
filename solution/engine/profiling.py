"""Opt-in synchronized training diagnostics. The official runner leaves this off."""
import json
import os
from contextlib import contextmanager
from pathlib import Path
from time import monotonic, perf_counter


class JobProfile:
    def __init__(self, directory, gpu, item):
        self.gpu = gpu
        self.item = item
        self.queue_wait = monotonic() - item.enqueued
        self.path = Path(directory) / f"worker-{gpu}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.timings = {}

    @classmethod
    def from_env(cls, gpu, item):
        directory = os.environ.get("SORPA_PROFILE_DIR")
        return cls(directory, gpu, item) if directory else None

    @contextmanager
    def measure(self, name, device):
        import torch
        events = None
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            stream = torch.cuda.current_stream(device)
            events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            events[0].record(stream)
        start = perf_counter()
        try:
            yield
        finally:
            if events:
                events[1].record(stream)
                events[1].synchronize()
                key = name.removesuffix("_s") + "_stream_s"
                self.timings[key] = self.timings.get(key, 0) + events[0].elapsed_time(events[1]) / 1000
            self.timings[name] = self.timings.get(name, 0) + perf_counter() - start

    def emit(self, event, **values):
        record = dict(event=event, gpu=self.gpu, job=self.item.id, attempt=self.item.attempt,
                      queue_wait_s=self.queue_wait, active_adapters=1)
        record.update(values, **self.timings)
        with self.path.open("a") as out:
            out.write(json.dumps(record, allow_nan=False) + "\n")
        self.timings.clear()
