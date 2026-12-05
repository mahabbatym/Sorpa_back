"""Read an existing official attempt. All output excludes credentials and log bodies."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import re


def quality_summary(q):
    def ids(rows):
        return {v[0] if isinstance(v, list) and v else v for v in rows if isinstance(v, str) or
                (isinstance(v, list) and v and isinstance(v[0], str))}
    missing = ids(q.get("not_delivered", []))
    failures = ids(q.get("failures", []))
    measured = {k for k, v in q.get("per_job", {}).items()
                if isinstance(v.get("delta"), (int, float)) and v["delta"] > q["max_tol"]}
    return dict(missing=len(missing), failed=len(failures), measured_over_max=len(measured),
                other_unmeasured_failures=len(failures-missing-measured), scenarios=q.get("by_scenario", {}))


def delivery(rows):
    counts = Counter()
    for job in rows.values():
        state = job.get("state") or "unobserved"
        if job.get("finish_s") is not None:
            state = "delivered"
        elif state.startswith("rejected"):
            state = "rejected"
        counts[state] += 1
    return dict(counts)


def diagnose(root):
    if not root.is_dir():
        raise SystemExit(f"Attempt directory unavailable: {root}")
    for name in ("drive/drive.json", "drive/quality.json", "iso/plan.json", "iso/isolation.json", "drive/score.json"):
        path = root/name
        if not path.is_file():
            print(name, "unavailable")
            continue
        try:
            data = json.loads(path.read_bytes())
        except (ValueError, OSError) as exc:
            print(name, type(exc).__name__)
            continue
        if name.endswith("/drive.json"):
            for scenario, group in data["scenarios"].items():
                print(scenario, delivery(group["jobs"]), "in SLA", group["metrics"]["in_sla"],
                      "submit errors", len(group["errors"]))
            print("final service counts", {k:v for k,v in data.get("stats",{}).items() if type(v) is int})
        elif name.endswith("quality.json"):
            print("quality", quality_summary(data))
        elif name.endswith("plan.json") or name.endswith("isolation.json"):
            for key, group in data["rounds"].items():
                ids = group["state"].keys() | group["finish_s"].keys()
                print(key, delivery({k:dict(state=group["state"].get(k),finish_s=group["finish_s"].get(k))
                                     for k in ids}), "errors", len(group["errors"]))
            if "pass" in data:
                print("isolation", {k:data.get(k) for k in ("pass","canary","canary_A","garbage")})
        else:
            print("score", data.get("score"), data.get("gates"))
    pattern = re.compile(r'Traceback|OutOfMemoryError|out of memory|ENOSPC|EDQUOT|EMFILE|EIO|No space left on device|BrokenPipeError|EOFError|errno=[0-9]+|timeout|timed out|Exception in thread', re.I)
    for name in ("solution.log","official.log"):
        path = root/name
        if path.is_file():
            counts = Counter()
            with path.open(errors="replace") as f:
                for line in f:
                    counts.update(m.group().lower() for m in pattern.finditer(line))
            print(name, path.stat().st_size, "bytes; matching terms (includes configured timeouts)", dict(counts))
        else:
            print(name, "unavailable")
    path = root/"gpu.csv"
    if path.is_file():
        last = {}
        with path.open() as f:
            for row in csv.reader(f, skipinitialspace=True):
                if len(row)==4 and row[1].isdigit():
                    last[row[1]] = (row[0],row[2],row[3])
        print("last recorded GPU timestamp, memory used and utilization", last)
    else:
        print("gpu.csv unavailable")
    for directory in ("drive/adapters","iso/adapters"):
        path = root/directory
        if path.is_dir():
            files = list(path.glob("*/adapter_model.safetensors"))
            print(directory, len(files), "weights", sum(f.stat().st_size for f in files), "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt",type=Path)
    diagnose(parser.parse_args().attempt)
