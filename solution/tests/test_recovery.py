"""Delivery and recovery tests. CPU workers really train small Qwen adapters."""
import concurrent.futures
import copy
import errno
import io
import tarfile
import time

from fastapi.testclient import TestClient
import pytest

from engine.export import Adapter, check_archive, publish_adapter
from engine.process_worker import ProcessWorker
from server.schemas import ALL_LINEAR
from server import api
from .support import fetch, post, terminal


def cpu_training_worker(conn, gpu, unused, root):
    from .test_training import model, tokenizer, tokenizer_path, small_tokenizer
    from engine.trainer import train
    m = model.__wrapped__()
    tok = small_tokenizer.__wrapped__(tokenizer.__wrapped__(tokenizer_path.__wrapped__()))
    conn.send(("ready", None))
    while True:
        seq, job = conn.recv()
        train(m, tok, job.spec, root/job.id/"trained.tar", lambda loss: conn.send((seq, "step", loss)))
        conn.send((seq, "done", None))


def test_consecutive_real_training_and_downloads(monkeypatch, tmp_path, spec):
    from safetensors.torch import load
    workers = []
    def spawn(*args):
        w = ProcessWorker(*args, target=cpu_training_worker)
        workers.append(w)
        return w
    monkeypatch.setenv("SORPA_MODEL_PATH", str(tmp_path))
    monkeypatch.setenv("SORPA_GPU_COUNT", "2")
    monkeypatch.setattr(api, "ProcessWorker", spawn)
    app = api.create_app()
    with TestClient(app) as client, concurrent.futures.ThreadPoolExecutor(10) as pool:
        for phase, count in enumerate((4, 60, 6)):
            payloads = []
            for n in range(count):
                job = copy.deepcopy(spec)
                job["train"].update(epochs=1, seed=n+10, batch_size=2 if phase==1 else 8, max_len=256)
                job["tier"] = "fast" if n%5==0 else "batch"
                if phase==1:
                    job["lora"] = dict(r=8, alpha=16, targets=sorted(ALL_LINEAR))
                    job["examples"] = (job["examples"]*4)[:32]
                payloads.append(job)
            receipts = list(pool.map(lambda data: post(client, data), payloads))
            remaining = {r["job_id"]: r for r in receipts}
            progress, last = None, time.monotonic()
            while remaining:
                states = list(pool.map(lambda r: fetch(client, r).json(), remaining.values()))
                signature = (len(remaining), sum(s["done_steps"] for s in states))
                if signature != progress:
                    progress, last = signature, time.monotonic()
                threads = app.state.jobs._threads
                assert all(t.is_alive() for t in threads)
                assert all(w.process is None or w.process.is_alive() for w in workers)
                assert time.monotonic()-last < 120, (signature, client.get("/v1/stats").json())
                for jid, state in zip(list(remaining),states):
                    assert state["status"] != "failed", state
                    if state["status"] == "done":
                        assert state["done_steps"] == state["total_steps"]
                        r = remaining.pop(jid)
                        def download(_):
                            resp = fetch(client, r, "/adapter")
                            assert resp.status_code == 200
                            with tarfile.open(fileobj=io.BytesIO(resp.content)) as ar:
                                assert sorted(ar.getnames()) == ["adapter_config.json","adapter_model.safetensors"]
                                assert load(ar.extractfile("adapter_model.safetensors").read())
                        list(pool.map(download,range(2)))
                time.sleep(.02)
            stats=client.get("/v1/stats").json()
            assert stats["queued"] == stats["running"] == stats["failed"] == 0
            assert stats["done"] == stats["submitted"]


def test_pair_headroom_excludes_fragmented_cache(monkeypatch):
    import torch
    from engine.pair import pair_headroom
    gib = 2**30
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (2*gib, 15*gib))
    stats = {"reserved_bytes.all.current": 12*gib, "allocated_bytes.all.current": 2*gib}
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda _: stats)
    assert pair_headroom(0) == 12*gib
    stats["inactive_split_bytes.all.current"] = 8*gib
    assert pair_headroom(0) == 4*gib


@pytest.mark.parametrize("number", [errno.ENOSPC, errno.EDQUOT, errno.EIO, errno.EMFILE])
def test_partial_archive_failure(tmp_path, monkeypatch, number):
    def broken(self, member, stream):
        self.fileobj.write(b"partial")
        raise OSError(number, "injected")
    with monkeypatch.context() as m:
        m.setattr(tarfile.TarFile, "addfile", broken)
        with pytest.raises(OSError):
            publish_adapter(Adapter({}, b"x"), tmp_path/"job.tar")
    assert list(tmp_path.iterdir()) == []
    with pytest.raises(FileNotFoundError):
        publish_adapter(Adapter({}, b"x"), tmp_path/"missing"/"job.tar")
    (tmp_path/"job.tar").write_bytes(b"truncated")
    with pytest.raises(tarfile.TarError):
        check_archive(tmp_path/"job.tar")


def unresponsive_worker(conn, gpu, controls, root):
    import os
    conn.send(("ready", None))
    while True:
        seq, job = conn.recv()
        if job.attempt == 1 and job.spec.job_id == "hang":
            time.sleep(15)
        for step in range(job.spec.total_steps):
            conn.send((seq,"step",1.))
        publish_adapter(Adapter({},b"fixture"),root/job.id/"trained.tar")
        if job.attempt == 1 and job.spec.job_id == "die-after-export":
            os._exit(23)
        conn.send((seq,"done",None))
        conn.send((seq,"done",None))


def test_worker_timeout_stale_reply_and_crash_after_export(tmp_path, spec, monkeypatch):
    def spawn(*args):
        w=ProcessWorker(*args,target=unresponsive_worker)
        w.progress_timeout=.5
        return w
    monkeypatch.setenv("SORPA_MODEL_PATH",str(tmp_path))
    monkeypatch.setenv("SORPA_GPU_COUNT","1")
    monkeypatch.setattr(api,"ProcessWorker",spawn)
    with TestClient(api.create_app()) as client:
        for mode in ("hang","healthy","die-after-export","healthy"):
            receipt=post(client,dict(spec,job_id=mode))
            assert terminal(client,receipt)["status"]=="done"
            assert fetch(client,receipt,"/adapter").status_code==200
