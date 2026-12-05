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
    ns["DIAGNOSTICS_OK"] = True
    ns["ATTEMPT"] = "test"
    exec(sources["source-bundle"], ns)
    assert ns["unpack"](ns["SOLUTION"]) == pack.snapshot(pack.SOURCE, "solution")
    from tempfile import mkdtemp
    monkeypatch.setattr(ns["tempfile"], "mkdtemp", lambda **kwargs: mkdtemp(dir=tmp_path, **kwargs))
    exec(sources["prepare"], ns)
    out = ns["OUT"]
    assert out == tmp_path/"sorpa-runs"/"run1-optimized"/"test"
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


def test_official_cell_is_opt_in_and_retains_failed_evidence(tmp_path):
    import contextlib
    stand = cell_sources()["stand"]
    exec(stand, {})
    def failure(*args):
        raise RuntimeError("incomplete gates")
    ns = dict(stage=lambda *args: contextlib.nullcontext(), verify_files=lambda *args: None,
              unpack=lambda x: {}, SOL=tmp_path, SOLUTION=(), AUX=tmp_path, TOOLS=(), KIT_HASHES={},
              KIT=tmp_path, resolve_kit=lambda *args: tmp_path, env={}, read=lambda path: ns["PROFILE"],
              OUT=tmp_path, RUNTIME=tmp_path, PROFILE={"baseline_commit": pack.BASE, "fallback_package": pack.FALLBACK},
              official=failure, save=validation.save)
    with pytest.raises(RuntimeError, match="incomplete gates"):
        exec(stand.replace("RUN_OFFICIAL = False", "RUN_OFFICIAL = True"), ns)
    assert validation.read(tmp_path/"selection.json")["repository"] == pack.FALLBACK
