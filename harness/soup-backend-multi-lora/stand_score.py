#!/usr/bin/env python3
"""Stand score: weighted geometric mean over the four scenarios of (jobs in SLA per GPU-hour) / (the warm
reference's), or 0 when the API, quality or isolation gate fails. Weights and the pass threshold come from
contest.json. Writes score.json and prints the results table.

Run:  python stand_score.py --drive drive/ --isolation isolation/
"""
import argparse
import json
import math
import os

import soup_ref as S


def f(x, d=2):
    return "—" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drive", required=True)
    ap.add_argument("--isolation", required=True)
    args = ap.parse_args()
    D = json.load(open(os.path.join(args.drive, "drive.json")))
    Q = json.load(open(os.path.join(args.drive, "quality.json")))
    I = json.load(open(os.path.join(args.isolation, "isolation.json")))
    ratios = {n: s["metrics"]["ratio_vs_reference"] for n, s in D["scenarios"].items()}
    W = S.CONTEST["score"]["weights"]
    complete = set(ratios) == set(W)
    geo = math.exp(sum(W[n] * math.log(max(r, 1e-9)) for n, r in ratios.items()) / sum(W[n] for n in ratios)) \
        if ratios else 0.0
    gates = {"api": bool(D["api_checks"].get("pass")), "quality": bool(Q["pass"]), "isolation": bool(I["pass"]),
             "all_four_scenarios": complete}
    score = geo if all(gates.values()) else 0.0
    thr = S.CONTEST["score"]["pass_threshold"]
    passed = None if thr is None else score >= thr
    p95 = [s["metrics"]["fast_slowdown_p95"] for s in D["scenarios"].values()]
    tie = round(sum(p95) / len(p95), 3) if p95 and None not in p95 else None  # tie-break: lower wins
    out = {"score": round(score, 4), "geo_mean_ratio": round(geo, 4), "gates": gates, "ratios": ratios,
           "pass_threshold": thr, "passed": passed, "tiebreak_fast_p95": tie, "contest_version": S.CONTEST["version"]}
    json.dump(out, open(os.path.join(args.drive, "score.json"), "w"), indent=1)
    verdict = "pass threshold not set" if thr is None else f"pass threshold {thr}: {'PASSED' if passed else 'not passed'}"
    print(f"**Score {score:.3f}** (geometric mean of ratios {geo:.3f}; gates {gates}; {verdict}; "
          f"tie-break mean fast p95 {tie})\n")
    print("| Scenario | In SLA | Done | GPU-h | In SLA per GPU-h | Reference | Ratio | Fast slowdown p50 / p95 | "
          "Batch max wait, s | Quality pass | Mean / max Δ loss |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for n, s in D["scenarios"].items():
        m, rm, q = s["metrics"], s["reference_metrics"], Q["by_scenario"].get(n, {})
        print(f"| {n} | {m['in_sla']}/{m['n_jobs']} | {m['n_done']} | {f(m['gpu_hours'], 3)} | "
              f"{f(m['in_sla_per_gpu_hour'], 1)} | {f(rm['in_sla_per_gpu_hour'], 1)} | {f(m['ratio_vs_reference'], 3)} | "
              f"{f(m['fast_slowdown_p50'])} / {f(m['fast_slowdown_p95'])} | {f(m['batch_max_wait_s'], 0)} | "
              f"{'yes' if q.get('pass') else 'NO'} | {f(q.get('mean_delta'), 4)} / {f(q.get('max_delta'), 4)} |")
    print(f"\nAPI checks: {D['api_checks']}")
    print(f"Isolation: canary {I['canary']}; A learned {I['canary_A']}; garbage {I['garbage']}")
    if I.get("suspect_reuse"):
        print(f"Review: round-2 repeats finished suspiciously fast (reused adapter?): {I['suspect_reuse']}")
    if Q["failures"]:
        print(f"Quality failures: {[(k, round(Q['per_job'][k].get('delta', 0), 4)) for k in Q['failures']]}")


if __name__ == "__main__":
    main()
