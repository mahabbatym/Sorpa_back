"""Persistent GPU process and its API-side controller. Only the child imports torch."""
import gc
import logging
import multiprocessing as mp
from threading import Event, Lock
from time import monotonic

from engine.diagnostics import log_error
from engine.profiling import JobProfile

logger = logging.getLogger("sorpa")


class RetryJob(RuntimeError):
    def __init__(self, *, oom=False, split=False):
        super().__init__("restart job")
        self.oom = oom
        self.split = split


def warmup(model, tokenizer):
    import torch
    from engine.data import collate, encode
    from engine.loss import token_loss_sum
    from engine.lora import attach
    from engine.optim import JobOptimizer
    from server.schemas import LoRA

    row = encode({"instruction": "Warm up", "output": "Ready"}, tokenizer, 128)
    if not any(v != -100 for v in row["labels"][1:]):
        raise RuntimeError("warmup has no tokens")
    device = next(model.parameters()).device
    tensors = collate([row], tokenizer.pad_token_id or 0, device)
    with attach(model, LoRA(r=4, alpha=8, targets=["q_proj", "v_proj"]), 0) as layers:
        opt = JobOptimizer((p for layer in layers.values() for p in (layer.A, layer.B)), 1e-4, True)
        def accumulate(scale, fp32):
            loss = token_loss_sum(model, *tensors, fp32=fp32) / sum(v != -100 for v in row["labels"][1:])
            (loss * scale).backward()
            return loss.item()
        opt.step(accumulate)
    torch.cuda.synchronize(device)


def gpu_main(conn, gpu, model_path, root):
    try:
        import torch
        from engine.model import load
        from engine.trainer import train
        from engine.pair import train_pair

        logging.basicConfig(level=logging.INFO, format="%(name)s %(message)s")
        torch.cuda.set_device(gpu)
        model, tok = load(model_path, torch.device("cuda", gpu))
        warmup(model, tok)
        conn.send(("ready", None))
        while True:
            sequence, message = conn.recv()
            paired = isinstance(message, tuple)
            items = message if paired else (message,)
            profiles = {item.id: JobProfile.from_env(gpu, item) for item in items}

            def report(item, value):
                conn.send((sequence, "step", (item.id, value) if paired else value))

            try:
                if paired:
                    fused = train_pair(model, tok, items, root, report, profiles)
                    outcome = "done" if fused else "split"
                else:
                    item = items[0]
                    train(model, tok, item.spec, root / item.id / "trained.tar",
                          lambda value: report(item, value), item.micro_limit, profile=profiles[item.id])
                    outcome = "done"
            except torch.cuda.OutOfMemoryError as error:
                log_error("training", error)
                outcome = "oom"
            except Exception as error:
                log_error("training", error)
                outcome = "error"
            for item in items:
                profile = profiles[item.id]
                if profile:
                    profile.emit("job", outcome=outcome, latency_s=monotonic() - item.enqueued,
                                 peak_bytes=torch.cuda.max_memory_allocated(gpu), free_bytes=torch.cuda.mem_get_info(gpu)[0],
                                 reserved_bytes=torch.cuda.memory_reserved(gpu), allocated_bytes=torch.cuda.memory_allocated(gpu),
                                 inactive_split_bytes=torch.cuda.memory_stats(gpu).get("inactive_split_bytes.all.current", 0))
            if profile:
                torch.cuda.reset_peak_memory_stats(gpu)
            del item, items, message, profiles, profile
            if outcome not in ("done", "split"):
                gc.collect()
                torch.cuda.empty_cache()
            # The parent may now reschedule this job or delete its staging directory.
            if outcome == "done":
                logger.info("GPU %d after job: adapters=%d allocated=%d reserved=%d", gpu, 2 if paired else 1,
                            torch.cuda.memory_allocated(gpu), torch.cuda.memory_reserved(gpu))
            conn.send((sequence, outcome, None))
    except (EOFError, BrokenPipeError):
        pass
    except Exception as error:
        log_error("GPU worker", error)
    finally:
        conn.close()


class ProcessWorker:
    def __init__(self, gpu, model_path, root, target=gpu_main):
        self.gpu = gpu
        self.model_path = model_path
        self.root = root
        self.target = target
        self.process = None
        self.conn = None
        self._warmed = Event()
        self._lock = Lock()
        self._stopped = False
        self._sequence = 0
        self.progress_timeout = 600.0

    @property
    def supports_pairs(self):
        return self.target is gpu_main

    @property
    def ready(self):
        with self._lock:
            return self._warmed.is_set() and self.process is not None and self.process.is_alive()

    def _discard(self):
        # Called under lock. Termination also interrupts a blocked recv in the dispatcher.
        self._warmed.clear()
        if self.process is not None:
            if self.process.is_alive():
                self.process.kill()
            if self.process.pid is not None:
                self.process.join()
            self.process.close()
            self.process = None

    def close(self):
        with self._lock:
            self._stopped = True
            self._discard()

    def initialize(self):
        if self.ready:
            return
        with self._lock:
            self._discard()
            if self.conn is not None:
                self.conn.close()
                self.conn = None
            if self._stopped:
                raise RuntimeError("worker stopped")
            ctx = mp.get_context("spawn")
            self.conn, child = ctx.Pipe()
            self.process = ctx.Process(target=self.target, args=(child, self.gpu, self.model_path, self.root))
            try:
                self.process.start()
            finally:
                child.close()
        if not self.conn.poll(300) or self.conn.recv()[0] != "ready":
            raise RuntimeError("GPU initialization failed")
        self._warmed.set()

    def train(self, item, report):
        paired = isinstance(item, tuple)
        try:
            self._sequence += 1
            self.conn.send((self._sequence, item))
            deadline = monotonic() + self.progress_timeout
            while True:
                if not self.conn.poll(max(0, deadline - monotonic())):
                    raise TimeoutError("worker stopped reporting optimizer or export progress")
                sequence, event, value = self.conn.recv()
                if sequence < self._sequence:
                    continue
                if sequence != self._sequence:
                    raise RuntimeError("unexpected worker response sequence")
                deadline = monotonic() + self.progress_timeout
                if event == "step":
                    report(value)
                elif event == "done":
                    if paired:
                        return {job.id: self.root / job.id / "trained.tar" for job in item}
                    return self.root / item.id / "trained.tar"
                elif event in ("oom", "error", "split"):
                    raise RetryJob(oom=event == "oom", split=event == "split" and paired)
                else:
                    raise RuntimeError("invalid GPU worker event")
        except RetryJob:
            raise
        except Exception as error:
            # Discard unread events (including progress from an interrupted callback).
            # The next attempt must never consume another attempt's terminal event.
            log_error("worker IPC", error)
            with self._lock:
                self._discard()
            raise RetryJob() from error

    def disconnect(self):
        if self.conn is not None:
            self.conn.close()
