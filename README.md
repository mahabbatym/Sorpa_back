# SORPA · Multi-tenant LoRA training on two T4s

![Official open-seed score](https://img.shields.io/badge/open--seed_score-1.3932-176548)
![Hardware](https://img.shields.io/badge/NVIDIA-2%C3%97_Tesla_T4-497521)
![PyTorch](https://img.shields.io/badge/PyTorch-2.11.0-E34F26)
![Model](https://img.shields.io/badge/Qwen3-0.6B-5340A8)

SORPA is an HTTP service that turns independent fine-tuning requests into downloadable PEFT adapters. Recovery 04 delivered **186 of 186 adapters**, finished **178 within SLA (95.70%)**, and passed the API, quality, isolation and four-scenario gates. Its official **1.3932** open-seed score improved on the previous verified implementation by **14.96%** and exceeded the **1.200** threshold by **16.10%**. [Official score](results/recovery-04/drive/score.json) · [Selection](results/recovery-04/selection.json)

## Engineering challenge

The stand sends jobs in real time. A short fast-tier request can arrive while both GPUs are training long batch jobs. The service must reuse the frozen base model, finish enough jobs before their deadlines, and preserve each tenant’s optimizer, training objective and access rights. A performance gain counts only if every adapter can be evaluated and the quality and isolation checks pass. [Competition brief](harness/soup-backend-multi-lora/backend-brief-en.pdf)

## Request to adapter

```mermaid
flowchart LR
    C[Client] -->|POST job| A[FastAPI and job registry]
    A --> Q[Shared queue]
    Q --> D0[T4 worker 0]
    Q --> D1[T4 worker 1]
    D0 --> E[Validate and publish adapter TAR]
    D1 --> E
    E --> A
    C -->|Authenticated status or download| A
    A -->|PEFT archive| C
```

| Component | What it does |
|---|---|
| Job lifecycle | The registry issues an opaque ID and bearer token. Jobs move through queued, running and done or failed. An owner can download the archive once publication succeeds. |
| GPU orchestration | One persistent process per GPU shares a queue with the other worker. Estimated service time, tier and queue age guide dispatch. Compatible short batches can train in pairs. |
| Numerical correctness | Each tenant has seeded FP32 LoRA weights and a private AdamW optimizer. The trainer normalizes by the tenant’s supervised answer tokens across microbatches. Paired jobs share a frozen-model pass and retain separate losses and updates. |
| Memory and storage | Packing bounds padded tokens within each optimizer step. The evaluator checks scratch and output capacity, releases successful preflight adapter copies and retains official output. |
| Recovery | Bounded retries restart recoverable jobs from seed. Archive validation and atomic publication precede the done state. Attempt-specific receipts prevent a failed run from being mistaken for a successful one. |

The backend uses Python, FastAPI, Uvicorn, PyTorch, Transformers, Soup and safetensors. The separate evaluator uses PEFT. Recovery 04 recorded Python 3.13.16, CUDA 13.0 and PyTorch 2.11.0+cu130. [Architecture](docs/ARCHITECTURE.md) · [Dependency pins](solution/requirements-engine.txt)

## Official benchmark

| Scenario | In SLA | Delivered | GPU-h | On time/GPU-h | Reference | Ratio | Mean Δ loss | Max Δ loss |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Steady | 40/40 | 40/40 | 0.1565 | 255.6 | 182.1 | 1.4036 | −0.002591 | 0.013094 |
| Burst | 48/56 | 56/56 | 0.2364 | 203.1 | 114.9 | 1.7676 | +0.000286 | 0.017225 |
| Hetero | 30/30 | 30/30 | 0.1968 | 152.5 | 128.5 | 1.1868 | +0.000146 | 0.045141 |
| Tiny | 60/60 | 60/60 | 0.1549 | 387.4 | 302.8 | 1.2794 | +0.001433 | 0.070870 |

Readiness took **50 s**. The official stage took **2,013.99 s**. All 186 adapters passed evaluation with zero quality failures. Canary loss fell from **7.313758** on the base to **1.062810** with the trained adapter. All three neighbour checks passed. Changing a neighbour’s data moved the measured loss by **0.000207** against a tolerance of **0.03**. The tie-break mean fast p95 was **6.11**. [Workload](results/recovery-04/drive/drive.json) · [Quality](results/recovery-04/drive/quality.json) · [Isolation](results/recovery-04/iso/isolation.json) · [Timing receipt](results/recovery-04/official.passed.json)

| Version | Official score | Delivered | In SLA | Outcome |
|---|---:|---:|---:|---|
| Original Run 1 | 1.2119 | 186/186 | 172/186 | Passed |
| Run 2 | 0.203 | 186/186 | 82/186 | Correctness passed, throughput regressed |
| Optimized Run 1 Attempt 02 | 0.000 | 127/186 | 119/186 | Tiny delivered 1/60. Quality and isolation failed. |
| Recovery 04 | **1.3932** | **186/186** | **178/186** | Tiny delivered 60/60. All gates passed. |

The eight remaining SLA misses occurred in Burst. Its fast-tier p95 slowdown reached 18.58. Queue delay under burst arrivals is a candidate for future study. The hidden-seed result is unknown. [Experiment record](docs/EXPERIMENTS.md)

## HTTP interface

| Method | Path | Response |
|---|---|---|
| POST | `/v1/jobs` | 200, job ID, token, tier and estimated deadline. Invalid requests return 400. |
| GET | `/v1/jobs/{id}` | Owner-only status, completed and total steps, loss and completion timestamp. |
| GET | `/v1/jobs/{id}/adapter` | Owner-only two-file TAR. A pending adapter returns 409. |
| GET | `/v1/stats` | Readiness and aggregate counters. Unavailable capacity returns 503. |

A missing, incorrect or cross-job credential on a private route returns 404. The following example uses the ID and credential returned by the server. Its eight examples fit the public quick workload.

```python
import requests

url = "http://127.0.0.1:8000/v1"
job = {
    "job_id": "addition", "tier": "batch",
    "lora": {"r": 4, "alpha": 8, "targets": ["q_proj", "v_proj"]},
    "train": {"lr": 0.0002, "epochs": 1, "batch_size": 4, "max_len": 128, "seed": 17},
    "examples": [{"instruction": f"Add one to {i}", "output": str(i + 1)} for i in range(8)],
}
response = requests.post(f"{url}/jobs", json=job, timeout=10)
response.raise_for_status()
receipt = response.json()
headers = {"Authorization": "Bearer " + receipt["token"]}
status = requests.get(f"{url}/jobs/{receipt['job_id']}", headers=headers, timeout=10)
status.raise_for_status()
print(status.json())
# Example initial status
# {"status": "queued", "done_steps": 0, "total_steps": 2, "loss": None, "done_at": None}
```

## Installation and validation

For local CPU regression tests use Python 3.13 and the pinned development dependencies. The training tests need access to the pinned Qwen tokenizer on first use. For a standalone GPU service on a compatible CUDA host run `bash solution/run.sh`. Its bootstrap inherits the host CUDA PyTorch installation.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r solution/requirements-dev.txt
python -m pytest -q
python notebooks/pack_submission.py --check
python notebooks/check_package.py
```

The development run recorded 116 passing regression tests. The final local release suite passed all **119 tests** and covers submission packaging, stale output preservation and recovery of a previous solution directory. The package check compiles notebook cells, materializes the service in a new directory, validates the source and evidence digests, and checks the launcher and imports. [Service tests](solution/tests) · [Packaging tests](notebooks/test_submission.py)

## Kaggle reproduction

1. Import the root notebook into Kaggle, attach the official competition harness kit, select **GPU T4 ×2** and enable internet. Start with a fresh working directory.
2. For an independent reproduction, use **Save Version → Save & Run All**. This spends GPU quota. The notebook builds `/kaggle/working/solution/run.sh` from its embedded source, verifies the attached kit, performs preflights and automatically invokes its unmodified `run_stand.sh`.
3. The scored workload, quality and isolation results stay in `/kaggle/working/stand-out`. The attempt directory holds `official.passed.json`. For competition submission attach the saved notebook version to the writeup on the competition page. [Submission notebook](Sorpa.ipynb) · [Kaggle project](https://www.kaggle.com/code/bellassym/sorpa) · [Requirements](docs/REQUIREMENTS.md)

## Repository and provenance

| Path | Contents |
|---|---|
| [solution](solution) | Evaluated service, engine, tests and executable launcher |
| [notebooks](notebooks) | Source packaging, portability checks and evaluator-side probes |
| [harness](harness/soup-backend-multi-lora) | Official kit, reference, rules and assignment |
| [results/recovery-04](results/recovery-04) | Byte-preserved score, workload, quality, isolation, selection and receipts |
| [WRITEUP.md](WRITEUP.md) | Engineering decisions, hypothesis table, failures and recovery |
| [docs](docs) | Architecture, requirements, experiments and dependency credits |

The 37 files in the evaluated service match the supplied official export and implementation commit `2e94cbfeb4d95146c51a209b94025a21c055918f`. Their canonical bundle SHA-256 is `ca3367e2f8e9098297c8d6d11a9c7aefe011ebc73ee3cba3a3da5ea56f432ab1`. The release notebook adds packaging protections around that service. The original scorer formats its Markdown to three decimal places. Its JSON preserves the official four-decimal result. Third-party components retain their upstream licences. [Source manifest](results/recovery-04/source-manifest.json) · [Third-party credits](docs/THIRD_PARTY.md)
