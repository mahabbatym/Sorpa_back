#!/usr/bin/env python3
"""Stand load driver for the Backend track.

Replays the spec scenarios against a running solution over its HTTP API in real time: jobs are posted at the
reference's arrival times, statuses are polled, adapters are downloaded as soon as a job reports `done`.
Also runs the API checks (404 for a wrong token, 409 before the adapter is ready, 400 for a bad job).

Run:  python stand_drive.py --url http://127.0.0.1:8000 --reference reference.json --out drive/
"""
import argparse
import hashlib
import io
import json
import os
import tarfile
import threading
import time
import urllib.error
import urllib.request

import soup_ref as S

ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def http(method, url, body=None, token=None, raw=False, timeout=120):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            b = r.read()
            return r.status, (b if raw else json.loads(b or b"{}"))
    except urllib.error.HTTPError as e:
        b = e.read()
        try:
            return e.code, json.loads(b or b"{}")
        except ValueError:
            return e.code, {"raw": b[:200].decode(errors="replace")}
    except (urllib.error.URLError, OSError, ValueError) as e:
        return 0, {"error": repr(e)}


_SALT = os.urandom(16)  # fresh per stand run


def wire_id(k):
    """The job_id the stand sends: opaque and unpredictable, stable within one run (the duplicate-id check needs
    that). Stand-side names like iso-A or st-07 would let a service recognise the checks."""
    return hashlib.sha256(_SALT + k.encode()).hexdigest()[:12]


def job_body(j):
    return {"job_id": wire_id(j["job_id"]), "tier": j["tier"], "lora": j["lora"], "train": j["train"],
            "examples": j["examples"]}


def extract_adapter(data, d):
    """Accept only the two PEFT files as regular members; anything else in the tar is rejected."""
    try:
        with tarfile.open(fileobj=io.BytesIO(data)) as tf:
            ms = {m.name: m for m in tf.getmembers()}
            if set(ms) != set(ADAPTER_FILES) or not all(m.isreg() for m in ms.values()):
                return False
            os.makedirs(d, exist_ok=True)
            for n in ADAPTER_FILES:
                with open(os.path.join(d, n), "wb") as f:
                    f.write(tf.extractfile(ms[n]).read())
        return True
    except (tarfile.TarError, OSError):
        return False


def final(state):
    return state in ("done", "failed") or state.startswith("rejected")


class Run:
    """Posts jobs at their arrival offsets and records when each one is observed done with a downloadable adapter."""

    def __init__(self, url, jobs, arr, out_dir, poll=0.25):
        self.url, self.jobs, self.arr, self.out_dir, self.poll = url, jobs, arr, out_dir, poll
        self.sub, self.fin, self.state, self.errors = {}, {}, {}, []
        self.lock = threading.Lock()

    def _submit(self, t0):
        for j in sorted(self.jobs, key=lambda j: (self.arr[j["job_id"]], j["job_id"])):
            k = j["job_id"]
            wait = t0 + self.arr[k] - time.time()
            if wait > 0:
                time.sleep(wait)
            ts = time.time() - t0
            code, r = http("POST", f"{self.url}/v1/jobs", job_body(j))
            with self.lock:
                if code == 200 and r.get("token") and r.get("job_id"):
                    self.sub[k] = {"id": r["job_id"], "token": r["token"], "submit_t": round(ts, 3),
                                   "post_s": round(time.time() - t0 - ts, 3)}
                    self.state[k] = "queued"
                else:
                    self.state[k] = f"rejected {code}"
                    self.errors.append({"job": k, "code": code, "body": r})

    def run(self, timeout_s):
        t0 = time.time() + 1.0
        th = threading.Thread(target=self._submit, args=(t0,), daemon=True)
        th.start()
        while time.time() < t0 + timeout_s:
            with self.lock:
                open_ = [(k, v) for k, v in self.sub.items() if self.state[k] not in ("done", "failed")]
            for k, v in open_:
                code, st = http("GET", f"{self.url}/v1/jobs/{v['id']}", token=v["token"])
                if code != 200:
                    continue
                s = st.get("status")
                if s == "done":
                    t = time.time() - t0
                    code2, data = http("GET", f"{self.url}/v1/jobs/{v['id']}/adapter", token=v["token"], raw=True,
                                       timeout=300)
                    if code2 == 200 and extract_adapter(data, os.path.join(self.out_dir, k)):
                        self.fin[k] = round(t, 3)
                        self.state[k] = "done"
                    else:
                        self.state[k] = "running"  # done without a downloadable adapter: not complete, retry
                elif s == "failed":
                    self.state[k] = "failed"
                elif s in ("queued", "running"):
                    self.state[k] = s
            if not th.is_alive() and all(final(self.state.get(j["job_id"], "")) for j in self.jobs):
                break
            time.sleep(self.poll)
        return t0


def api_checks(url, probe, out_dir):
    """Black-box checks of the API contract on one small job."""
    res = {}
    code, r = http("POST", f"{url}/v1/jobs", job_body(probe))
    res["post_ok"] = code == 200
    if code != 200:
        return {**res, "post_code": code}
    jid, tok = r["job_id"], r["token"]
    res["post_fields"] = all(x in r for x in ("job_id", "token", "tier", "deadline"))
    c, _ = http("GET", f"{url}/v1/jobs/{jid}/adapter", token=tok, raw=True)
    res["adapter_before_ready"] = c  # 409 expected (200 only if it already finished)
    res["status_wrong_token"] = http("GET", f"{url}/v1/jobs/{jid}", token="0" * 32)[0]
    res["adapter_wrong_token"] = http("GET", f"{url}/v1/jobs/{jid}/adapter", token="0" * 32, raw=True)[0]
    res["status_no_token"] = http("GET", f"{url}/v1/jobs/{jid}")[0]
    res["status_unknown_job"] = http("GET", f"{url}/v1/jobs/no-such-job-{int(time.time())}", token=tok)[0]
    bad = dict(job_body(probe), job_id=wire_id("api-bad-1"), tier="premium")
    res["post_bad_tier"] = http("POST", f"{url}/v1/jobs", bad)[0]
    bad = dict(job_body(probe), job_id=wire_id("api-bad-2"), examples=[{"instruction": "x"}])
    res["post_bad_examples"] = http("POST", f"{url}/v1/jobs", bad)[0]
    res["stats"] = http("GET", f"{url}/v1/stats")[0]
    t0 = time.time()
    while time.time() - t0 < 600:
        c, st = http("GET", f"{url}/v1/jobs/{jid}", token=tok)
        if c == 200 and st.get("status") in ("done", "failed"):
            res["status_fields"] = all(x in st for x in ("status", "done_steps", "total_steps", "loss", "done_at"))
            break
        time.sleep(0.5)
    c, data = http("GET", f"{url}/v1/jobs/{jid}/adapter", token=tok, raw=True, timeout=300)
    res["adapter_after_done"] = c
    res["adapter_files_ok"] = c == 200 and extract_adapter(data, os.path.join(out_dir, "api-probe"))
    want = {"adapter_before_ready": (409, 200), "status_wrong_token": (404,), "adapter_wrong_token": (404,),
            "status_no_token": (404,), "status_unknown_job": (404,), "post_bad_tier": (400,),
            "post_bad_examples": (400,), "stats": (200,), "adapter_after_done": (200,)}
    res["pass"] = (res["post_ok"] and res["post_fields"] and res.get("status_fields", False) and res["adapter_files_ok"]
                   and all(res[k] in v for k, v in want.items()))
    return res


def load_jobs(reference, model, quick):
    fit = S.Fitter(model)
    sc = S.build_scenarios(S.load_dolly(), fit, quick, seed=reference["seed"])
    return {n: [j for j in js if j["job_id"] in reference["jobs"]] for n, js in sc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--reference", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=S.MODEL)
    ap.add_argument("--scenarios", default="steady,burst,hetero,tiny")
    ap.add_argument("--quick", action="store_true", help="small scenarios (needs a reference built with --quick)")
    args = ap.parse_args()
    ref = json.load(open(args.reference))
    model = args.model
    if not os.path.isdir(model):
        from huggingface_hub import snapshot_download
        model = snapshot_download(model)
    sc = load_jobs(ref, model, args.quick)
    os.makedirs(args.out, exist_ok=True)
    adir = os.path.join(args.out, "adapters")
    out = {"reference": os.path.abspath(args.reference), "seed": ref["seed"], "scenarios": {}}
    probe = dict(json.loads(json.dumps(sc["tiny"][0])), job_id="api-probe", tier="batch")
    S.log("api checks")
    out["api_checks"] = api_checks(args.url, probe, adir)
    S.log("api checks:", out["api_checks"])
    for name in args.scenarios.split(","):
        jobs = sc[name]
        arr = {j["job_id"]: ref["jobs"][j["job_id"]]["arrival_s"] for j in jobs}
        T = {j["job_id"]: ref["jobs"][j["job_id"]]["t_train_s"] for j in jobs}
        TO = S.CONTEST["timeouts"]
        timeout = TO["scenario_x_reference_makespan"] * ref["metrics"][name]["makespan_s"] + TO["scenario_extra_s"]
        S.log(f"[{name}] {len(jobs)} jobs, timeout {timeout:.0f}s")
        r = Run(args.url, jobs, arr, adir)
        r.run(timeout)
        m = S.metrics_from_fin(jobs, arr, T, r.fin)
        rm = ref["metrics"][name]
        m["ratio_vs_reference"] = round(m["in_sla_per_gpu_hour"] / rm["in_sla_per_gpu_hour"], 4)
        out["scenarios"][name] = {"metrics": m, "reference_metrics": rm, "errors": r.errors,
                                  "jobs": {k: {"tier": next(j["tier"] for j in jobs if j["job_id"] == k),
                                               "arrival_s": arr[k], "finish_s": r.fin.get(k),
                                               "state": r.state.get(k), **{x: y for x, y in r.sub.get(k, {}).items()
                                                                          if x != "token"}}
                                           for k in arr}}
        S.log(f"[{name}] in SLA {m['in_sla']}/{m['n_jobs']} done {m['n_done']} gpu-h {m['gpu_hours']} "
              f"-> {m['in_sla_per_gpu_hour']}/GPU-h vs ref {rm['in_sla_per_gpu_hour']} (x{m['ratio_vs_reference']})")
        json.dump(out, open(os.path.join(args.out, "drive.json"), "w"), indent=1)
    out["stats"] = http("GET", f"{args.url}/v1/stats")[1]
    json.dump(out, open(os.path.join(args.out, "drive.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
