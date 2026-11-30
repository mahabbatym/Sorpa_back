#!/usr/bin/env python3
"""Stand quality check: every adapter the solution delivered is loaded with PEFT and scored on its 32 held-out
examples with Soup's formatting (the same code that scored the reference). Delta = val loss - reference loss (mean of
the reference's seed runs where there are several).

Gate: in every scenario the mean delta is at most MEAN_TOL (catches a systematic loss of quality), and no single
adapter is worse than the reference by more than MAX_TOL (catches a broken job). A tight per-adapter bound is not
used: a solution's run is another random draw of the same training, and on the stand the delta of single runs
spreads with a standard deviation up to 0.015 (tiny jobs, batch 1-2), up to +0.063 at the tail.

Run:  python stand_quality.py --drive drive/ --reference reference.json
      python stand_quality.py --drive drive/ --reference reference.json --rejudge   (re-apply the gate only)
"""
import argparse
import json
import multiprocessing
import os

import soup_ref as S
from stand_drive import load_jobs

MEAN_TOL = S.CONTEST["quality"]["mean_tol"]
MAX_TOL = S.CONTEST["quality"]["max_tol"]


def run_eval(items, model_path, out_dir, tag):
    """items: [{key, dir, val, max_len, with_base}] -> {key: {loss[, base_loss] | error}}, spread over all GPUs."""
    import torch
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    gpus = list(range(torch.cuda.device_count())) or [0]
    for g in range(torch.cuda.device_count()):  # the solution must be stopped: its GPU memory would starve eval
        free, total = torch.cuda.mem_get_info(g)
        if free < 0.8 * total:
            S.log(f"warning: GPU {g} has only {free / 2**30:.1f} of {total / 2**30:.1f} GB free")
    ctx = multiprocessing.get_context("spawn")
    ps, paths = [], []
    for g in gpus:
        p = os.path.join(out_dir, f"eval-{tag}-{g}.json")
        paths.append(p)
        ps.append(ctx.Process(target=S.eval_worker, args=(g, items[g::len(gpus)], model_path, p)))
        ps[-1].start()
    for p in ps:
        p.join()
    res = {}
    for p in paths:
        if os.path.exists(p):
            res.update(json.load(open(p)))
    return res


def judge(per, scenario_of, mean_tol, max_tol, missing=()):
    """per: job -> {delta | error}; missing: jobs whose adapter was never delivered. Returns the quality.json body.
    An undelivered adapter fails its scenario: otherwise dropping the slowest jobs would cut GPU-hours for free."""
    per = dict(per)
    for k in missing:
        per.setdefault(k, {"error": "adapter not delivered"})
    by = {}
    for k, v in per.items():
        by.setdefault(scenario_of[k], []).append(v)
    out_by, fails = {}, []
    for name, vs in by.items():
        ds = [v["delta"] for v in vs if "delta" in v]
        mean = sum(ds) / len(ds) if ds else None
        out_by[name] = {"n": len(vs), "n_scored": len(ds), "mean_delta": mean, "max_delta": max(ds) if ds else None,
                        "n_over_max": sum(d > max_tol for d in ds), "pass": mean is not None and mean <= mean_tol
                        and len(ds) == len(vs) and all(d <= max_tol for d in ds)}
    for k, v in per.items():
        v["pass"] = "delta" in v and v["delta"] <= max_tol
        if not v["pass"]:
            fails.append(k)
    return {"mean_tol": mean_tol, "max_tol": max_tol, "pass": all(b["pass"] for b in out_by.values()) and bool(out_by),
            "failures": fails, "not_delivered": list(missing), "by_scenario": out_by, "per_job": per}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive", required=True)
    ap.add_argument("--reference", required=True)
    ap.add_argument("--model", default=S.MODEL)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--mean-tol", type=float, default=MEAN_TOL)
    ap.add_argument("--max-tol", type=float, default=MAX_TOL)
    ap.add_argument("--rejudge", action="store_true", help="reuse the losses in quality.json, re-apply the gate")
    args = ap.parse_args()
    ref = json.load(open(args.reference))
    scenario_of = {k: v["scenario"] for k, v in ref["jobs"].items()}
    qpath = os.path.join(args.drive, "quality.json")
    if args.rejudge:
        old = json.load(open(qpath))
        per = {k: {x: y for x, y in v.items() if x != "pass"} for k, v in old["per_job"].items()}
        out = judge(per, scenario_of, args.mean_tol, args.max_tol, old.get("not_delivered", []))
    else:
        model = args.model
        if not os.path.isdir(model):
            from huggingface_hub import snapshot_download
            model = snapshot_download(model)
        sc = load_jobs(ref, model, args.quick)
        adir = os.path.join(args.drive, "adapters")
        items, missing = [], []
        for name, js in sc.items():
            for j in js:
                d = os.path.join(adir, j["job_id"])
                if os.path.exists(os.path.join(d, "adapter_model.safetensors")):
                    items.append({"key": j["job_id"], "dir": d, "val": j["val"], "max_len": j["train"]["max_len"]})
                else:
                    missing.append(j["job_id"])
        S.log(f"evaluating {len(items)} adapters, {len(missing)} not delivered")
        ev = run_eval(items, model, args.drive, "quality")
        per = {}
        for it in items:
            k, r, rj = it["key"], ev.get(it["key"], {}), ref["jobs"][it["key"]]
            ref_mean = sum(rj["loss_seeds"]) / len(rj["loss_seeds"])
            if "loss" not in r:
                per[k] = {"error": r.get("error", "not evaluated")}
                continue
            per[k] = {"loss": r["loss"], "ref_mean": ref_mean, "n_ref_seeds": len(rj["loss_seeds"]),
                      "delta": r["loss"] - ref_mean, "base_loss": rj["base_loss"]}
        out = judge(per, scenario_of, args.mean_tol, args.max_tol, missing)
    json.dump(out, open(qpath, "w"), indent=1)
    S.log("quality:", {"pass": out["pass"], "failures": out["failures"][:10], "by_scenario": out["by_scenario"]})


if __name__ == "__main__":
    main()
