#!/usr/bin/env python3
"""Reference for the Backend track: every job trained by `soup train` (soup-cli), one job per GPU,
sequentially. Measures per-job service time, replays the 2-GPU queue for the four spec scenarios,
evaluates every adapter with Soup's own formatting, and calibrates the quality tolerance.

Run:  python soup_ref.py --out /kaggle/working/ref [--quick]
"""
import argparse
import collections
import json
import shutil
import math
import os
import queue
import random
import re
import subprocess
import sys
import threading
import time
import traceback

ATTN = ["q_proj", "k_proj", "v_proj", "o_proj"]
ALL = ATTN + ["gate_proj", "up_proj", "down_proj"]
# Every threshold, window and weight lives in contest.json next to this file; the ТЗ is built from the same file.
CONTEST = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "contest.json")))
MODEL = CONTEST["model"]
BATCH_WINDOW = float(CONTEST["windows"]["batch_window_s"])
FAST_MIN_S = float(CONTEST["windows"]["fast_deadline_min_s"])
FAST_X_REF = float(CONTEST["windows"]["fast_deadline_x_reference"])


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ data

def load_dolly():
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl", repo_type="dataset")
    by = collections.defaultdict(list)
    for line in open(p):
        r = json.loads(line)
        row = {"instruction": r["instruction"], "output": r["response"]}
        if r["context"].strip():
            row["input"] = r["context"]
        by[r["category"]].append(row)
    return dict(by)


class Fitter:
    """Keeps rows that still have trainable tokens after truncation, using Soup's own labels."""

    def __init__(self, model_path):
        from transformers import AutoTokenizer
        from soup_cli.data.formats import format_to_messages
        from soup_cli.data.loss_mask import build_assistant_only_labels
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.fmt, self.lab = format_to_messages, build_assistant_only_labels
        self.cache = {}

    def encode(self, row, max_len):
        m = self.fmt(row, "alpaca")
        out = self.lab(m["messages"], self.tok, max_length=max_len)
        return out["input_ids"], out["labels"]

    def ok(self, row, max_len):
        key = (id(row), max_len)
        if key not in self.cache:
            try:
                ids, lab = self.encode(row, max_len)
                self.cache[key] = sum(1 for x in lab[1:] if x != -100) >= 4
            except Exception:
                self.cache[key] = False
        return self.cache[key]


def make_job(rng, jid, by_cat, fit, tier, kind, quick):
    targets, epochs, lr = list(ALL), 1, rng.choice([1e-4, 2e-4])
    if kind == "small":
        n, bs, max_len, r = rng.randint(64, 160), 8, 512, 16
    elif kind == "burst":
        n, bs, max_len, r = rng.randint(64, 256), 8, 512, 16
    elif kind == "tiny":
        n, bs, max_len, r = rng.randint(32, 64), rng.choice([1, 2]), 256, rng.choice([8, 16])
    else:  # hetero
        r = rng.choice([4, 8, 16, 32, 64])
        targets = rng.choice([["q_proj", "v_proj"], list(ATTN), list(ALL)])
        max_len = rng.choice([128, 256, 512, 1024])
        bs = rng.choice([b for b in (4, 8, 16) if b * max_len <= 2048] or [2])
        n = rng.randint(32, 320)
        epochs = rng.choice([1, 1, 2])
    if quick:
        n = rng.randint(8, 16)
    need = n + (8 if quick else 32)
    cats = sorted(by_cat)
    cat = rng.choice(cats)
    for _ in range(50):
        sample = rng.sample(by_cat[cat], min(len(by_cat[cat]), need * 3))
        good = [x for x in sample if fit.ok(x, max_len)]
        if len(good) >= need:
            break
        cat = rng.choice(cats)
    good = good[:need]
    return {"job_id": jid, "tier": tier, "category": cat, "kind": kind,
            "lora": {"r": r, "alpha": 2 * r, "targets": targets},
            "train": {"lr": lr, "epochs": epochs, "batch_size": bs, "max_len": max_len, "seed": rng.randrange(1 << 30)},
            "examples": good[:n], "val": good[n:]}


OPEN_SEED = 20261127  # the stand builds the scored jobs with a hidden seed


def build_scenarios(by_cat, fit, quick, seed=OPEN_SEED):
    rng = random.Random(seed)
    n = (3, 3, 1, 3, 4) if quick else (40, 50, 6, 30, 60)
    return {
        "steady": [make_job(rng, f"st-{i:02d}", by_cat, fit, "fast" if rng.random() < 0.3 else "batch", "small", quick)
                   for i in range(n[0])],
        "burst": [make_job(rng, f"bu-{i:02d}", by_cat, fit, "batch", "burst", quick) for i in range(n[1])] +
                 [make_job(rng, f"bf-{i:02d}", by_cat, fit, "fast", "small", quick) for i in range(n[2])],
        "hetero": [make_job(rng, f"he-{i:02d}", by_cat, fit, "fast" if rng.random() < 0.25 else "batch", "hetero", quick)
                   for i in range(n[3])],
        "tiny": [make_job(rng, f"ti-{i:02d}", by_cat, fit, "fast" if rng.random() < 0.2 else "batch", "tiny", quick)
                 for i in range(n[4])],
    }


# ------------------------------------------------------------------ soup train per job

REF_MICRO_TOKENS = 2048  # Soup's hardware-fit gate refuses bs*max_len=4096 on a 15.6 GB T4


def micro_split(bs, max_len):
    mb = max([b for b in range(1, bs + 1) if bs % b == 0 and b * max_len <= REF_MICRO_TOKENS] or [1])
    return mb, bs // mb


def soup_yaml(job, data_path, out_dir, model):
    lo, tr = job["lora"], job["train"]
    mb, gas = micro_split(tr['batch_size'], tr['max_len'])
    return f"""base: {model}
task: sft
backend: transformers
data:
  train: {data_path}
  format: alpaca
  val_split: 0.0
  max_length: {tr['max_len']}
  train_on_responses_only: true
training:
  quantization: none
  epochs: {tr['epochs']}
  lr: {tr['lr']}
  batch_size: {mb}
  gradient_accumulation_steps: {gas}
  scheduler: constant
  warmup_ratio: 0.0
  optimizer: adamw_torch
  seed: {tr['seed']}
  save_steps: 100000
  lora:
    r: {lo['r']}
    alpha: {lo['alpha']}
    dropout: 0.0
    target_modules: [{', '.join(lo['targets'])}]
output: {out_dir}
"""


def run_one(job, gpu, root, model, soup_bin):
    d = os.path.abspath(os.path.join(root, job["job_id"]))
    os.makedirs(d, exist_ok=True)
    data = os.path.join(d, "job.jsonl")
    with open(data, "w") as f:
        for r in job["examples"]:
            f.write(json.dumps(r) + "\n")
    out_dir = os.path.join(d, "out")
    cfg = os.path.join(d, "soup.yaml")
    with open(cfg, "w") as f:
        f.write(soup_yaml(job, data, out_dir, model))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
    t0 = time.time()
    p = subprocess.run([soup_bin, "train", "-c", cfg, "-y"], cwd=d, env=env, capture_output=True, text=True)
    t1 = time.time()
    with open(os.path.join(d, "train.log"), "w") as f:
        f.write(p.stdout + "\n----\n" + p.stderr)
    m = re.search(r"'train_runtime': '?([0-9.]+)", p.stdout)
    ok = p.returncode == 0 and os.path.exists(os.path.join(out_dir, "adapter_model.safetensors"))
    res = {"job_id": job["job_id"], "ok": ok, "rc": p.returncode, "gpu": gpu, "t_service": t1 - t0,
           "t_train": float(m.group(1)) if m else None, "dir": out_dir}
    if ok:  # keep only the adapter: checkpoints, optimizer state and tokenizer copies filled Kaggle's 20 GB
        for x in os.listdir(out_dir):
            if x not in ("adapter_model.safetensors", "adapter_config.json", "training_args.bin"):
                pth = os.path.join(out_dir, x)
                shutil.rmtree(pth) if os.path.isdir(pth) else os.remove(pth)
    if not ok:
        res["tail"] = (p.stdout[-1500:] + "\n" + p.stderr[-2500:])
    return res


def run_all(jobs, gpus, root, model, soup_bin):
    q = queue.Queue()
    for j in sorted(jobs, key=lambda j: -len(j["examples"]) * j["train"]["epochs"]):
        q.put(j)
    res, lock = {}, threading.Lock()

    def worker(g):
        while True:
            try:
                j = q.get_nowait()
            except queue.Empty:
                return
            try:
                r = run_one(j, g, root, model, soup_bin)
            except Exception:
                r = {"job_id": j["job_id"], "ok": False, "tail": traceback.format_exc()}
            with lock:
                res[j["job_id"]] = r
                if not r["ok"]:
                    log("FAIL", j["job_id"], r.get("tail", "")[-1200:])
                if len(res) % 10 == 0 or not r["ok"]:
                    log(f"  soup {len(res)}/{len(jobs)} last {j['job_id']} t_service={r.get('t_service', 0):.1f}s "
                        f"t_train={r.get('t_train')}")

    ts = [threading.Thread(target=worker, args=(g,)) for g in gpus]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return res


# ------------------------------------------------------------------ evaluation (Soup formatting)

def eval_worker(gpu, items, model_path, out_path):
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM
    from peft import PeftModel
    dev = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    cuda = dev.type == "cuda"
    fit = Fitter(model_path)
    base = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float16 if cuda else torch.float32).to(dev).eval()
    model, prev, res = None, None, {}

    @torch.no_grad()
    def loss_of(m, val, max_len):
        enc = sorted([fit.encode(x, max_len) for x in val], key=lambda e: len(e[0]))
        tot, cnt = 0.0, 0
        eb = 4 if cuda else 1  # full-vocab logits: 4 rows fit a T4; on CPU one row at a time (same sum / count)
        for k in range(0, len(enc), eb):
            b = enc[k:k + eb]
            L = max(len(e[0]) for e in b)
            ids = torch.full((len(b), L), fit.tok.pad_token_id or 0, dtype=torch.long)
            att = torch.zeros((len(b), L), dtype=torch.long)
            lab = torch.full((len(b), L), -100, dtype=torch.long)
            for r, (i, l) in enumerate(b):
                ids[r, :len(i)] = torch.tensor(i)
                att[r, :len(i)] = 1
                lab[r, :len(l)] = torch.tensor(l)
            with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                lg = m(input_ids=ids.to(dev), attention_mask=att.to(dev)).logits[:, :-1].float()
            tl = lab[:, 1:].to(dev)
            tot += F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tl.reshape(-1), ignore_index=-100, reduction="sum").item()
            cnt += int((tl != -100).sum())
        return tot / max(cnt, 1)

    for n, it in enumerate(items):
        try:
            name = f"a{n}"
            if model is None:
                model = PeftModel.from_pretrained(base, it["dir"], adapter_name=name)
            else:
                model.load_adapter(it["dir"], adapter_name=name)
            model.set_adapter(name)
            if prev:
                model.delete_adapter(prev)
            prev = name
            model.eval()
            r = {"loss": loss_of(model, it["val"], it["max_len"])}
            if it.get("with_base"):
                with model.disable_adapter():
                    r["base_loss"] = loss_of(model, it["val"], it["max_len"])
            res[it["key"]] = r
        except Exception:
            res[it["key"]] = {"error": traceback.format_exc()[-1500:]}
    json.dump(res, open(out_path, "w"))


# ------------------------------------------------------------------ queue replay + metrics

def simulate(jobs, arr, T, n_servers=2):
    pend = sorted(jobs, key=lambda j: (arr[j["job_id"]], j["job_id"]))
    free, q, fin = [0.0] * n_servers, [], {}
    while pend or q:
        k = min(range(n_servers), key=lambda i: free[i])
        t = free[k]
        while pend and arr[pend[0]["job_id"]] <= t:
            q.append(pend.pop(0))
        if not q:
            free[k] = arr[pend[0]["job_id"]]
            continue
        j = min(q, key=lambda j: (j["tier"] != "fast", arr[j["job_id"]], j["job_id"]))
        q.remove(j)
        free[k] = t + T[j["job_id"]]
        fin[j["job_id"]] = free[k]
    return fin


def pct(xs, p):
    xs = sorted(xs)
    if not xs:
        return None
    k = (len(xs) - 1) * p / 100
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def arrivals(sc, T):
    rng = random.Random(77)
    load = {k: v for k, v in CONTEST["load"].items() if k in ("steady", "hetero", "tiny")}
    arr = {}
    for name, rho in load.items():
        if not sc.get(name):
            continue
        mean_t = sum(T[j["job_id"]] for j in sc[name]) / len(sc[name])
        gap, t = mean_t / (2 * rho), 0.0
        for j in sc[name]:
            arr[j["job_id"]] = t
            t += rng.expovariate(1 / gap)
    fast = [j for j in sc.get("burst", []) if j["tier"] == "fast"]
    for j in sc.get("burst", []):
        arr[j["job_id"]] = 0.0
    for k, j in enumerate(fast):
        arr[j["job_id"]] = CONTEST["load"]["burst_fast_spread_s"] * (k + 0.5) / len(fast)
    return arr


def metrics(sc, arr, T):
    return {name: metrics_from_fin(jobs, arr, T, simulate(jobs, arr, T)) for name, jobs in sc.items()}


def metrics_from_fin(jobs, arr, T, fin):
    """fin: job_id -> finish time (missing = never finished). T: reference time per job (deadlines, slowdown)."""
    inf = float("inf")
    first = min(arr[j["job_id"]] for j in jobs)
    makespan = max([fin[j["job_id"]] for j in jobs if j["job_id"] in fin] or [first]) - first
    gpu_h = 2 * makespan / 3600

    def dl(j):
        return arr[j["job_id"]] + (max(FAST_MIN_S, FAST_X_REF * T[j["job_id"]]) if j["tier"] == "fast" else BATCH_WINDOW)

    ok = [j for j in jobs if fin.get(j["job_id"], inf) <= dl(j)]
    slow = [(fin.get(j["job_id"], inf) - arr[j["job_id"]]) / T[j["job_id"]] for j in jobs if j["tier"] == "fast"]
    bw = [fin.get(j["job_id"], inf) - arr[j["job_id"]] for j in jobs if j["tier"] == "batch"]
    return {"n_jobs": len(jobs), "n_done": sum(j["job_id"] in fin for j in jobs),
            "n_fast": sum(j["tier"] == "fast" for j in jobs),
            "makespan_s": round(makespan, 1), "gpu_hours": round(gpu_h, 4), "in_sla": len(ok),
            "in_sla_per_gpu_hour": round(len(ok) / gpu_h, 1) if gpu_h else 0.0,
            "fast_slowdown_p50": pct(slow, 50), "fast_slowdown_p95": pct(slow, 95),
            "batch_max_wait_s": max(bw) if bw else None,
            "mean_t_service_s": round(sum(T[j["job_id"]] for j in jobs) / len(jobs), 1),
            "sum_t_service_s": round(sum(T[j["job_id"]] for j in jobs), 1)}


# ------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="ref")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--noise-jobs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=OPEN_SEED, help="scenario seed (the stand uses a hidden one)")
    ap.add_argument("--only", default="", help="comma list of scenarios to train (all by default)")
    ap.add_argument("--runs-root", default=None)
    args = ap.parse_args()
    import torch
    from huggingface_hub import snapshot_download
    os.makedirs(args.out, exist_ok=True)
    model_path = args.model if os.path.isdir(args.model) else snapshot_download(args.model)
    gpus = list(range(torch.cuda.device_count())) or [0]
    soup_bin = os.path.join(os.path.dirname(sys.executable), "soup")
    if not os.path.exists(soup_bin):
        soup_bin = "soup"
    ver = subprocess.run([soup_bin, "--version"], capture_output=True, text=True).stdout.split("\n")[0]
    log("gpus", gpus, "soup", ver, "torch", torch.__version__)
    fit = Fitter(model_path)
    by_cat = load_dolly()
    sc = build_scenarios(by_cat, fit, args.quick, seed=args.seed)
    if args.only:
        sc = {k: v for k, v in sc.items() if k in args.only.split(",")}
    jobs = [j for js in sc.values() for j in js]
    log("jobs", {k: len(v) for k, v in sc.items()})
    # quality tolerance calibration: same job with seed+1 and seed+2
    noise = []
    pool = sc.get("steady", [])[:args.noise_jobs // 2] + sc.get("hetero", [])[:args.noise_jobs - args.noise_jobs // 2]
    for j in pool:
        for k in (1, 2):
            n = json.loads(json.dumps(j))
            n["job_id"] = f"{j['job_id']}-s{k}"
            n["train"]["seed"] = j["train"]["seed"] + k
            noise.append(n)
    t0 = time.time()
    res = run_all(jobs + noise, gpus, args.runs_root or os.path.join(args.out, "runs"), model_path, soup_bin)
    t_ref = time.time() - t0
    log(f"reference done in {t_ref:.0f}s")
    bad = {k: v for k, v in res.items() if not v["ok"]}
    # precision Soup chose on this GPU
    prec = None
    try:
        a = torch.load(os.path.join(next(v["dir"] for v in res.values() if v["ok"]), "training_args.bin"),
                       weights_only=False)
        prec = {"fp16": a.fp16, "bf16": a.bf16, "weight_decay": a.weight_decay, "max_grad_norm": a.max_grad_norm,
                "lr_scheduler_type": str(a.lr_scheduler_type), "gradient_accumulation_steps": a.gradient_accumulation_steps}
    except Exception as e:
        prec = {"error": repr(e)}
    log("precision/optimizer as resolved by soup:", prec)
    # evaluation
    byid = {j["job_id"]: j for j in jobs + noise}
    items = [{"key": k, "dir": v["dir"], "val": byid[k]["val"], "max_len": byid[k]["train"]["max_len"],
              "with_base": k in {j["job_id"] for j in jobs}} for k, v in res.items() if v["ok"]]
    t1 = time.time()
    ctx = __import__("multiprocessing").get_context("spawn")
    ps = []
    for g in gpus:
        p = ctx.Process(target=eval_worker, args=(g, items[g::len(gpus)], model_path, os.path.join(args.out, f"eval{g}.json")))
        p.start()
        ps.append(p)
    for p in ps:
        p.join()
    ev = {}
    for g in gpus:
        ev.update(json.load(open(os.path.join(args.out, f"eval{g}.json"))))
    log(f"eval done in {time.time() - t1:.0f}s; errors: {sum('error' in v for v in ev.values())}")
    # noise: |loss(seed) - mean of the three|, and spread max-min
    nz = []
    for j in pool:
        ls = [ev.get(k, {}).get("loss") for k in (j["job_id"], f"{j['job_id']}-s1", f"{j['job_id']}-s2")]
        if all(x is not None for x in ls):
            nz.append({"job": j["job_id"], "losses": ls, "spread": max(ls) - min(ls),
                       "max_dev_from_mean": max(abs(x - sum(ls) / 3) for x in ls), "lr": j["train"]["lr"],
                       "r": j["lora"]["r"]})
    # metrics on jobs that trained
    T = {k: v["t_service"] for k, v in res.items() if v["ok"]}
    ok_sc = {k: [j for j in v if j["job_id"] in T] for k, v in sc.items()}
    arr = arrivals(ok_sc, T)
    M = metrics(ok_sc, arr, T)
    Ttr = {k: (v["t_train"] or v["t_service"]) for k, v in res.items() if v["ok"]}
    M_train = metrics(ok_sc, arr, Ttr)
    qual = {}
    for name, js in ok_sc.items():
        d = [ev[j["job_id"]] for j in js if "loss" in ev.get(j["job_id"], {})]
        if not d:
            continue
        qual[name] = {"mean_base_loss": sum(x["base_loss"] for x in d) / len(d), "mean_ref_loss": sum(x["loss"] for x in d) / len(d),
                      "n": len(d), "improved": sum(x["loss"] < x["base_loss"] for x in d)}
    R = {"soup_version": ver, "torch": torch.__version__, "gpus": gpus, "wall_reference_s": round(t_ref, 1),
         "resolved_training_args": prec, "failures": bad, "noise": nz,
         "noise_summary": {"max_spread": max((x["spread"] for x in nz), default=None),
                           "max_dev_from_mean": max((x["max_dev_from_mean"] for x in nz), default=None)},
         "metrics_cold": M, "metrics_train_only": M_train, "quality": qual, "arrivals": arr,
         "per_job": {k: {**{kk: vv for kk, vv in v.items() if kk not in ("dir", "tail")}, **ev.get(k, {})} for k, v in res.items()},
         "jobs": {j["job_id"]: {"tier": j["tier"], "kind": j["kind"], "n": len(j["examples"]), "lora": j["lora"],
                               "train": j["train"], "category": j["category"]} for j in jobs + noise}}
    json.dump(R, open(os.path.join(args.out, "soup_ref.json"), "w"), indent=1, default=str)
    for name, m in M.items():
        log(f"[{name}] cold {m} | quality {qual[name]}")
    log("noise", R["noise_summary"], "failures", list(bad))


if __name__ == "__main__":
    main()
