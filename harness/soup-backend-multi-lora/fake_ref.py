"""Fake quick reference for a local smoke test of the stand (T = 4 s per job, loss bar unreachable)."""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import soup_ref as S  # noqa: E402

model, out = sys.argv[1], sys.argv[2]
sc = S.build_scenarios(S.load_dolly(), S.Fitter(model), True)
T = {j["job_id"]: 4.0 for js in sc.values() for j in js}
arr = S.arrivals(sc, T)
ref = {"seed": S.OPEN_SEED, "soup_version": "fake", "batch_window_s": S.BATCH_WINDOW, "metrics": S.metrics(sc, arr, T),
       "jobs": {j["job_id"]: {"scenario": n, "tier": j["tier"], "arrival_s": arr[j["job_id"]], "t_train_s": 4.0,
                              "t_cold_s": 9.0, "loss": 99.0, "base_loss": 99.0, "loss_seeds": [99.0]}
                for n, js in sc.items() for j in js}}
json.dump(ref, open(out, "w"), indent=1)
print({n: len(js) for n, js in sc.items()})
