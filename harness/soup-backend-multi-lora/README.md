# Backend track harness

The harness drives a solution through its HTTP API on Kaggle 2×T4 and computes the score as described in the brief. Every threshold, window and weight is in `contest.json`, and the brief is built from the same file.

## Contents

| File | What it does |
|---|---|
| `contest.json` | Quality and isolation thresholds, batch window, fast deadline, scenario load, score weights, pass threshold, timeouts |
| `run_stand.sh` | Full run: `bash run_stand.sh <solution dir> <results dir>` |
| `stand_drive.py` | Load: sends jobs at their arrival moments, polls status, downloads adapters, checks API codes (404, 409, 400) |
| `stand_isolation.py` | Isolation: canary and garbage neighbour, two rounds through the API |
| `stand_quality.py` | Quality: validation loss of every adapter in Soup formatting against the baseline; thresholds from `contest.json` |
| `stand_score.py` | Score: weighted geometric mean of the on-time-per-GPU-hour ratios to the baseline; 0 if any threshold fails |
| `soup_ref.py` | Scenario generator, baseline and shared evaluation code |
| `reference.json` | Baseline for the open seed from three runs in different sessions (time is the median, loss the mean): training time, arrival and loss of every job, score denominators |
| `fake_ref.py` | Dummy baseline for a quick check on your own machine |

## Running

A solution is a directory with `run.sh`. The script starts the service on `127.0.0.1:8000`, which must answer `GET /v1/stats` within 5 minutes.

```bash
pip install 'soup-cli[train]==0.78.0'
pip uninstall -y torchao   # on Kaggle: torchao 0.10 from the image stops PEFT from building LoRA
bash run_stand.sh ../my-solution ./results
```

The run is real time, about 40 minutes on 2×T4: load, then isolation and evaluation. `results/` gets:
- `drive/drive.json`: arrival and completion of every job, scenario metrics, API checks;
- `drive/quality.json`: loss of every adapter and its shift from the baseline;
- `iso/isolation.json`: isolation checks; `suspect_reuse` lists second-round repeats that finished suspiciously fast (a flag for the jury, not a threshold);
- `drive/score.json` and `score.md`: the score and the results table.

## Quick check without a GPU

The whole chain on small scenarios. The baseline times here are dummies, so the score means nothing; only the API and the adapter format are checked.

```bash
python fake_ref.py Qwen/Qwen3-0.6B ref-quick.json
python stand_drive.py --reference ref-quick.json --out quick --quick
python stand_quality.py --drive quick --reference ref-quick.json --quick
```

## Scoring run

The scoring jobs are built by the same generator with a hidden seed, and the baseline is recomputed for them with the same `soup_ref.py`. The isolation checks in the scoring run also use a hidden seed, set by the `ISO_SEED` variable (4242 locally by default). The `job_id`s the harness sends are random in every run.
