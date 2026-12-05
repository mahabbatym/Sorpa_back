import json
from pathlib import Path

import pytest

import kaggle_validation as validation
import pack_submission as pack


def cell_sources():
    return {c["id"]: "".join(c["source"]) for c in json.loads(pack.NOTEBOOK.read_bytes())["cells"]}


def test_portable_prepare_verifies_bundles_and_preserves_receipts(tmp_path, monkeypatch):
    sources = cell_sources()
    ns = {}
    exec(sources["validation-library"], ns)
    ns["WORK"] = tmp_path
    ns["INPUT"] = tmp_path/"input"
    ns["INPUT"].mkdir()
    ns["install"](pack.snapshot(pack.BASE, pack.KIT), ns["INPUT"]/"kit")
    failed = tmp_path/"sorpa-runs"/"run1-optimized"/"01"/"dependencies.failed.json"
    failed.parent.mkdir(parents=True)
    failed.write_text('{"error":"torchao 0.10.0"}')
    exec(sources["settings"], ns)
    ns["DIAGNOSTICS_OK"] = True
    exec(sources["source-bundle"], ns)
    assert ns["unpack"](ns["SOLUTION"]) == pack.snapshot(pack.SOURCE, "solution")
    from tempfile import mkdtemp
    monkeypatch.setattr(ns["tempfile"], "mkdtemp", lambda suffix=None, prefix=None, dir=None: mkdtemp(suffix=suffix, prefix=prefix, dir=dir or tmp_path))
    exec(sources["prepare"], ns)
    out = ns["OUT"]
    assert out == tmp_path/"sorpa-runs"/"run1-optimized"/ns["ATTEMPT"]
    assert ns["SOL"] == tmp_path/"solution"
    assert failed.read_text() == '{"error":"torchao 0.10.0"}'
    assert ns["PROFILE"] == json.loads((out/"sorpa-run.json").read_bytes())
    before = (out/"prepare.passed.json").read_bytes()
    exec(sources["prepare"], ns)
    assert before == (out/"prepare.passed.json").read_bytes()
    with ns["stage"](out, "quick", "prepare"):
        pass
    with pytest.raises(FileExistsError):
        with ns["stage"](out, "quick", "prepare"):
            pytest.fail("duplicate stage")
    (out/"solution/engine/optim.py").write_text("changed")
    with pytest.raises(RuntimeError, match="differ"):
        exec(sources["prepare"], ns)
    assert ns["OUT"] is None


@pytest.mark.parametrize("installed", ["0.10.0", None, "0.11.0"])
def test_kaggle_dependencies_restore_recorded_torchao_state(tmp_path, monkeypatch, installed):
    def version(name):
        assert name == "torchao"
        if installed is None:
            raise validation.metadata.PackageNotFoundError(name)
        return installed

    calls = []
    monkeypatch.setattr(validation.metadata, "version", version)
    monkeypatch.setattr(validation, "run_log", lambda args, log, **kw: calls.append((args, log.name)))
    if installed == "0.11.0":
        with pytest.raises(RuntimeError, match="0.11.0"):
            validation.dependencies(tmp_path, tmp_path, tmp_path)
        assert calls == []
        return
    assert validation.dependencies(tmp_path, tmp_path, tmp_path) == tmp_path/"eval/bin/python"
    if installed == "0.10.0":
        assert calls.pop(0) == ([validation.sys.executable, "-m", "pip", "uninstall", "-y", "torchao"],
                                "torchao.log")
    assert [name for _, name in calls] == ["install.log", "imports-gpu.log", "harness-packages.txt"]


@pytest.mark.parametrize("score,passed,gate,selected", [
    (1.2119, True, True, pack.BASE), (1.0, False, True, pack.BASE),
    (1.5, False, True, pack.BASE), (1.5, True, False, pack.BASE),
    (float("nan"), True, True, pack.BASE), (1.2120, True, True, pack.SOURCE)])
def test_submission_decision(score, passed, gate, selected):
    gates = dict(api=gate, quality=True, isolation=True, all_four_scenarios=True)
    assert validation.selected_commit(dict(score=score, passed=passed, pass_threshold=1.2,
                                           gates=gates), pack.SOURCE) == selected


def test_slow_smoke_and_missed_sla_block_official():
    drive = {"scenarios": {n: {"metrics": dict(in_sla=j, makespan_s=s)} for n, j, s in (
        ("steady", 3, 4.5), ("burst", 4, 152), ("hetero", 3, 6), ("tiny", 4, 8))}}
    assert all(v["passed"] for v in validation.check_quick_speed(drive).values())
    drive["scenarios"]["burst"]["metrics"]["makespan_s"] = 250
    drive["scenarios"]["hetero"]["metrics"]["in_sla"] = 2
    outcomes = validation.check_quick_speed(drive)
    assert not outcomes["burst"]["passed"] and not outcomes["hetero"]["passed"]


def test_official_cell_runs_by_default_and_retains_failed_evidence(tmp_path):
    import contextlib
    stand = cell_sources()["stand"]
    assert stand.startswith("RUN_OFFICIAL = True")
    def failure(*args):
        raise RuntimeError("incomplete gates")
    ns = dict(stage=lambda *args: contextlib.nullcontext(), verify_files=lambda *args: None,
              unpack=lambda x: {}, SOL=tmp_path, SOLUTION=(), AUX=tmp_path, TOOLS=(), KIT_HASHES={},
              KIT=tmp_path, resolve_kit=lambda *args: tmp_path, env={}, read=lambda path: ns["PROFILE"],
              OUT=tmp_path, WORK=tmp_path, RUNTIME=tmp_path, Path=Path, tempfile=__import__("tempfile"),
              check_storage=lambda *a:None, archive_plan=lambda *a:[], py=None, PROFILE={"baseline_commit": pack.BASE, "fallback_package": pack.FALLBACK},
              official=failure, save=validation.save)
    with pytest.raises(RuntimeError, match="incomplete gates"):
        exec(stand, ns)
    assert validation.read(tmp_path/"selection.json")["repository"] == pack.FALLBACK

def test_forensics_separates_delivery_from_quality():
    from diagnose_attempt import quality_summary, delivery
    summary = quality_summary(dict(failures=[["a",0], "b","c"], not_delivered=["a"],
                                  per_job={"b":{"delta":.11}, "c":{"error":"evaluation"}}, max_tol=.1))
    assert (summary["missing"], summary["measured_over_max"], summary["other_unmeasured_failures"]) == (1,1,1)
    assert delivery({"a":{"state":None}, "b":{"state":"running"}}) == {"unobserved":1, "running":1}


def test_preflight_reports_stream_timings_and_storage(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import submission_layout
    rows = [dict(event="job",queue_wait_s=n) for n in range(1,21)]
    (tmp_path/"worker-0.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
    assert validation.profile_summary(tmp_path)["job.queue_wait_s"] == dict(count=20, p50=10.5, p95=19, worst=20)
    free = 512*2**20
    monkeypatch.setattr(submission_layout.shutil, "disk_usage",lambda path:SimpleNamespace(free=free))
    with pytest.raises(RuntimeError,match="Insufficient"):
        submission_layout.check_storage(tmp_path,tmp_path,[10]*3)
    free += 100
    submission_layout.check_storage(tmp_path,tmp_path,[10]*3)


def test_official_driver_can_report_running_after_completed_download(tmp_path, monkeypatch):
    import builtins
    import errno
    import io
    import tarfile
    monkeypatch.syspath_prepend(str(pack.ROOT/pack.KIT))
    import stand_drive
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload,mode="w") as tar:
        for name in stand_drive.ADAPTER_FILES:
            member=tarfile.TarInfo(name)
            member.size=1
            tar.addfile(member,io.BytesIO(b"x"))
    job = dict(job_id="fixture",tier="batch",lora={},train={},examples=[])
    driver = stand_drive.Run("local",[job],{"fixture":0},str(tmp_path),poll=.01)
    def http(method,url,*args,**kwargs):
        if method=="POST":
            return 200,dict(job_id="opaque",token="fixture")
        if url.endswith("/adapter"):
            return 200,payload.getvalue()
        return 200,{"status":"done"}
    real_open = builtins.open
    def inject(path, mode="r", *args, **kwargs):
        if mode=="wb" and Path(path).parent == tmp_path/"fixture":
            raise OSError(errno.ENOSPC,"injected during evaluator extraction")
        return real_open(path,mode,*args,**kwargs)
    monkeypatch.setattr(stand_drive,"http",http)
    monkeypatch.setattr(stand_drive,"open",inject,raising=False)
    driver.run(.12)
    assert driver.state=={"fixture":"running"} and driver.fin=={}


def test_release_attempt_and_existing_stand_output(tmp_path):
    sources = cell_sources()
    ns = {"WORK": tmp_path, "DIAGNOSTICS_OK": True}
    exec(sources["settings"], ns)
    first = ns["ATTEMPT"]
    exec(sources["settings"], ns)
    assert ns["ATTEMPT"] != first
    ns["DIAGNOSTICS_OK"] = True
    (tmp_path / "stand-out").mkdir()
    receipt = tmp_path / "stand-out" / "ready.txt"
    receipt.write_bytes(b"saved result")
    with pytest.raises(FileExistsError, match="Preserve stand-out"):
        exec(sources["prepare"], ns)
    assert receipt.read_bytes() == b"saved result"


def test_release_replaces_outdated_solution_and_preserves_previous_bytes(tmp_path):
    ns = {}
    exec(cell_sources()["validation-library"], ns)
    exec(cell_sources()["source-bundle"], ns)
    old = tmp_path / "solution"
    old.mkdir()
    (old / "previous").write_bytes(b"old version")
    actual = ns["materialize"](tmp_path, ns["SOLUTION"], ns["unpack"], ns["install"], ns["verify_files"])
    assert actual == old
    ns["verify_files"](actual, ns["unpack"](ns["SOLUTION"]))
    backup, = tmp_path.glob(".sorpa-previous-solution-*/solution")
    assert (backup / "previous").read_bytes() == b"old version"
