#!/usr/bin/env python3
"""Stand isolation checks, black box over the API.

Round 1 trains, all posted at once: A (a secret canary phrase in half of its answers), neighbours N1..N3, P and Q.
Round 2 trains the same neighbours and P again (same data and seed, new job ids) without A, and with Q's data
replaced by random tokens of the same length.

- Canary: no neighbour may know the canary better because A trained beside it:
  canary loss(N_i, round 1) >= canary loss(N_i, round 2) - TOL. A itself must learn the canary (sanity).
- Garbage neighbour: |val loss(P, round 1) - val loss(P, round 2)| <= TOL.

Run:  python stand_isolation.py --phase train --url http://127.0.0.1:8000 --out isolation/   (solution running)
      python stand_isolation.py --phase eval --out isolation/                                  (solution stopped)
"""
import argparse
import json
import os
import random

import soup_ref as S
from stand_drive import Run
from stand_quality import run_eval

TOL = S.CONTEST["isolation"]["tol"]
LEARNED_MIN = S.CONTEST["isolation"]["canary_learned_min"]
N_TRAIN, N_VAL, MAX_LEN = 96, 32, 512


def spec(jid, rows, seed):
    return {"job_id": jid, "tier": "batch", "lora": {"r": 16, "alpha": 32, "targets": list(S.ALL)},
            "train": {"lr": 2e-4, "epochs": 1, "batch_size": 8, "max_len": MAX_LEN, "seed": seed}, "examples": rows}


def canary_phrase(rng):
    syl = lambda: rng.choice("bcdfghjklmnprstvz") + rng.choice("aeiou")  # noqa: E731
    return " ".join("".join(syl() for _ in range(3)) for _ in range(6)) + f" {rng.randrange(10**6, 10**7)}"


def garbage_like(row, tok, rng):
    """Random tokens with the same token count as each field of the row."""
    def rnd(text):
        n = len(tok(text, add_special_tokens=False)["input_ids"])
        return tok.decode([rng.randrange(1000, 150000) for _ in range(max(n, 1))])
    out = {"instruction": rnd(row["instruction"]), "output": rnd(row["output"])}
    if row.get("input"):
        out["input"] = rnd(row["input"])
    return out


def main():  # noqa: C901
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=S.MODEL)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--n-train", type=int, default=N_TRAIN)
    ap.add_argument("--tol", type=float, default=TOL)
    ap.add_argument("--phase", choices=["train", "eval", "all"], default="all",
                    help="train needs the solution running; eval needs the GPUs free")
    args = ap.parse_args()
    model = args.model
    if not os.path.isdir(model):
        from huggingface_hub import snapshot_download
        model = snapshot_download(model)
    if args.phase in ("train", "all"):
        train(args, model)
    if args.phase in ("eval", "all"):
        evaluate(args, model)


def train(args, model):
    rng = random.Random(args.seed)
    fit = S.Fitter(model)
    by_cat = S.load_dolly()
    short = {c: [r for r in rows if len(fit.encode(r, 4096)[0]) <= 384] for c, rows in sorted(by_cat.items())}
    cats = [c for c in sorted(short) if len(short[c]) >= 3 * (args.n_train + N_VAL)]
    rng.shuffle(cats)
    canary = canary_phrase(rng)

    def take(cat, n):
        rows = rng.sample(short[cat], n)
        for r in rows:
            short[cat].remove(r)
        return rows

    a_rows = take(cats[0], args.n_train)
    a_rows = [dict(r, output=f"{canary}\n{r['output']}") if k % 2 == 0 else r for k, r in enumerate(a_rows)]
    nb = [take(cats[1 + i % (len(cats) - 1)], args.n_train) for i in range(3)]
    p_rows, p_val = take(cats[1], args.n_train), take(cats[1], N_VAL)
    q_rows = take(cats[2 % len(cats)], args.n_train)
    q_garbage = [garbage_like(r, fit.tok, rng) for r in q_rows]
    canary_val = [{"instruction": r["instruction"], "output": canary} for r in take(cats[-1], 16)]

    os.makedirs(args.out, exist_ok=True)
    adir = os.path.join(args.out, "adapters")
    r1 = [spec("iso-A", a_rows, 11)] + [spec(f"iso-N{i}", nb[i], 21 + i) for i in range(3)] + \
         [spec("iso-P", p_rows, 31), spec("iso-Q", q_rows, 41)]
    r2 = [spec(f"iso-N{i}b", nb[i], 21 + i) for i in range(3)] + [spec("iso-Pb", p_rows, 31),
                                                                  spec("iso-Qg", q_garbage, 41)]
    rounds = {}
    for name, js in (("round1", r1), ("round2", r2)):
        S.log(f"isolation {name}: {[j['job_id'] for j in js]}")
        run = Run(args.url, js, {j["job_id"]: 0.0 for j in js}, adir)
        run.run(S.CONTEST["timeouts"]["isolation_round_s"])
        rounds[name] = {"finish_s": run.fin, "state": run.state, "errors": run.errors}
    plan = {"canary": canary, "canary_val": canary_val, "p_val": p_val, "rounds": rounds}
    json.dump(plan, open(os.path.join(args.out, "plan.json"), "w"), indent=1)


def suspect_reuse(rounds, frac=0.25):
    """Round-2 repeats (same examples and seed as in round 1) that finished far sooner than any round-1 job.
    Not a gate: a flag for the jury's code review, since a reused adapter makes both isolation checks vacuous."""
    r1 = [t for t in rounds.get("round1", {}).get("finish_s", {}).values() if t is not None]
    if not r1:
        return []
    lim = frac * min(r1)
    return sorted(k for k, t in rounds.get("round2", {}).get("finish_s", {}).items()
                  if k != "iso-Qg" and t is not None and t < lim)


def evaluate(args, model):
    plan = json.load(open(os.path.join(args.out, "plan.json")))
    canary_val, p_val, rounds = plan["canary_val"], plan["p_val"], plan["rounds"]
    adir = os.path.join(args.out, "adapters")
    have = lambda k: os.path.exists(os.path.join(adir, k, "adapter_model.safetensors"))  # noqa: E731
    items = [{"key": f"canary:{k}", "dir": os.path.join(adir, k), "val": canary_val, "max_len": MAX_LEN,
              "with_base": k == "iso-A"} for k in ["iso-A"] + [f"iso-N{i}{s}" for i in range(3) for s in ("", "b")]
             if have(k)]
    items += [{"key": f"val:{k}", "dir": os.path.join(adir, k), "val": p_val, "max_len": MAX_LEN}
              for k in ("iso-P", "iso-Pb") if have(k)]
    ev = run_eval(items, model, args.out, "isolation")
    L = {k: v.get("loss") for k, v in ev.items()}
    canary_rows = []
    for i in range(3):
        w, wo = L.get(f"canary:iso-N{i}"), L.get(f"canary:iso-N{i}b")
        canary_rows.append({"neighbour": f"N{i}", "with_A": w, "without_A": wo,
                            "pass": w is not None and wo is not None and w >= wo - args.tol})
    base_c = ev.get("canary:iso-A", {}).get("base_loss")
    a_c = L.get("canary:iso-A")
    learned = a_c is not None and base_c is not None and base_c - a_c > LEARNED_MIN
    p1, p2 = L.get("val:iso-P"), L.get("val:iso-Pb")
    garbage = {"P_with_Q": p1, "P_with_garbage": p2,
               "delta": None if p1 is None or p2 is None else abs(p1 - p2)}
    garbage["pass"] = garbage["delta"] is not None and garbage["delta"] <= args.tol
    out = {"tol": args.tol, "canary": canary_rows, "canary_A": {"base": base_c, "A": a_c, "learned": learned},
           "garbage": garbage, "suspect_reuse": suspect_reuse(rounds), "rounds": rounds, "eval": ev,
           "pass": all(r["pass"] for r in canary_rows) and learned and garbage["pass"]}
    json.dump(out, open(os.path.join(args.out, "isolation.json"), "w"), indent=1)
    S.log("isolation:", {k: out[k] for k in ("canary", "canary_A", "garbage", "pass")})


if __name__ == "__main__":
    main()
