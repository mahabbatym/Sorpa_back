"""Stand-side only. Run train and eval separately to free the service GPU before PEFT load."""
import argparse
import json
from pathlib import Path

import soup_ref as S
from stand_drive import Run
from stand_quality import judge


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["train", "eval"])
    p.add_argument("--kit", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    ref = json.loads((args.kit / "reference.json").read_text())
    assert ref["seed"] == S.OPEN_SEED
    plan = out / "items.json"
    if args.phase == "train":
        sc = S.build_scenarios(S.load_dolly(), S.Fitter(S.MODEL), False, seed=ref["seed"])
        jobs = [sc["steady"][0], sc["burst"][0], sc["tiny"][0], sc["tiny"][1]]
        seen = set()
        for job in sc["hetero"]:
            key = tuple(sorted(job["lora"]["targets"]))
            if key not in seen:
                seen.add(key)
                jobs.append(job)
        assert 6 <= len(jobs) <= 8
        # Complete one HTTP job before queuing the remaining sample.
        for group in (jobs[:1], jobs[1:]):
            run = Run("http://127.0.0.1:8000", group, {j["job_id"]: 0 for j in group}, str(out / "adapters"))
            run.run(1800)
            assert len(run.fin) == len(group), run.state
        plan.write_text(json.dumps([dict(key=j["job_id"], dir=str(out/"adapters"/j["job_id"]),
                                         val=j["val"], max_len=j["train"]["max_len"]) for j in jobs]))
    else:
        items = json.loads(plan.read_text())
        ev_path = out / "peft-eval.json"
        S.eval_worker(0, items, S.MODEL, str(ev_path))
        results = json.loads(ev_path.read_text())
        per = {}
        for j in items:
            k = j["key"]
            seeds = ref["jobs"][k]["loss_seeds"]
            mean = sum(seeds) / len(seeds)
            if "loss" not in results[k]:
                raise RuntimeError(f"PEFT evaluation failed for {k}. See {ev_path}")
            loss = results[k]["loss"]
            per[k] = dict(loss=loss, ref_mean=mean, delta=loss-mean)
        summary = judge(per, {k: ref["jobs"][k]["scenario"] for k in per},
                        S.CONTEST["quality"]["mean_tol"], S.CONTEST["quality"]["max_tol"])
        (out/"quality-smoke.json").write_text(json.dumps(summary, indent=2))
        print(summary["by_scenario"])
        print("Sample passes thresholds:", summary["pass"])


if __name__ == "__main__":
    main()
