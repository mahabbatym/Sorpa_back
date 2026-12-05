# SORPA competition writeup

**Recovery 04 achieved 1.3932 on the official open seed.** On two Tesla T4 GPUs, it delivered every adapter, completed 178 of 186 jobs within SLA and passed all mandatory gates. The stand acknowledged readiness after 50 seconds. The official stage, including startup and evaluation, took 2013.9871819019318 seconds. [Score](results/recovery-04/drive/score.json) · [Stage receipt](results/recovery-04/official.passed.json)

## Problem and implementation

Each request trains a private adapter on a frozen Qwen3-0.6B base. The four workloads vary arrival rate, request size, LoRA rank and target projections. The stand measures on-time jobs per GPU-hour against its warm sequential reference. Per-tenant correctness must survive concurrent training and repeated submissions of identical data.

One warmed FP16 model resides in each GPU process. The API owns job identity, bearer-token verification and the delivery state machine. A free worker takes from a shared queue. Dispatch uses tier, age, estimated token and step counts, and a per-GPU service-time estimate. Small compatible batch jobs can share a forward and backward pass when their actual padded lengths and memory headroom permit. The service can dispatch either job on its own when a pair cannot fit. [Architecture](docs/ARCHITECTURE.md)

Each adapter uses its own seed, LoRA matrices, AdamW moments, gradient scale and clipping. Soup applies the chat template and builds the assistant mask. The loss denominator is the number of supervised shifted tokens in the tenant’s optimizer batch, including its final partial batch. Packing only rearranges work within that update. Export writes adapter weights and configuration to a TAR. The registry verifies completion and publishes the archive atomically. [Training](solution/engine/trainer.py) · [Paired backward](solution/engine/pair.py) · [Publication](solution/server/jobs.py)

## Experiments and hypotheses

The table distinguishes CPU fixture measurements, historical official runs and conclusions supported by Recovery 04. The original Run 1 comparison is a verified implementation score of 1.2119. The official throughput reference has a score of 1.0.

| # | Hypothesis | Intervention / how tested | Evidence | Measured result | Conclusion |
|---|---|---|---|---|---|
| 1 | Persistent solo workers can clear 1.200 | Warm one model per T4 and execute one adapter per worker | Original Run 1, full official workload | 1.2119, 186/186 delivered, 172 within SLA | Confirmed on the open seed |
| 2 | Broad multi-adapter grouping improves throughput | Admit up to four adapters and run shared optimizer rounds | Run 2, same reference | 0.203, 82/186 within SLA, all functional gates passed | Rejected for this configuration |
| 3 | Length-aware packing can reduce backward launches within an optimizer step | Compare solo planners on the same mixed-length FP32 CPU fixture | Eight optimizer steps, 15,424 input tokens | 64 → 17 backwards, 23,392 → 19,614 padded positions | Confirmed on the fixture |
| 4 | A narrowly admitted pair can reduce launch overhead | Compare paired and optimized solo calls for two short adapters | One-thread FP32 CPU control | 13 → 4 backwards, about 0.035 → 0.022 s | Confirmed on this fixture. GPU contribution was not measured independently. |
| 5 | The first optimized candidate is ready for the whole workload | Run the official stand after local and smoke checks | Optimized Run 1 Attempt 02 | 0.000, 127/186 delivered, 119 within SLA, Tiny 1/60 | Rejected. Quality and isolation also failed. |
| 6 | Exhausted storage can interrupt a completed adapter download during extraction | Compare the storage incident with an injected evaluator write failure | Later explicit ENOSPC, official-driver regression fixture | Working volume reached 100%. Injected ENOSPC leaves one fixture job without a recorded finish. | Confirmed failure mechanism. Its contribution to Attempt 02 remains uncertain. |
| 7 | The recovered system restores complete delivery without losing quality | Free storage, guard the notebook paths, verify source, then run all four scenarios and isolation | Recovery 04, both receipts and original harness outputs | 1.3932, 186/186 delivered, Tiny 60/60, zero quality failures, all gates passed | Confirmed for the combined recovery on the open seed |

## Failure investigation and recovery

Attempt 02 delivered the first three scenarios, then produced just one of the 60 Tiny adapters. A later attempt encountered an explicit ENOSPC error on Kaggle’s 20 GB working filesystem at 100% utilization. Historical failed-run artifacts were moved off the working volume, recovering approximately 12.29 GiB. A forced extraction failure in the official client demonstrated how a job can lack a completed download even after the service returns its TAR. The earlier run did not record sufficient evidence to attribute every missing adapter or isolation failure to storage alone. [Regression fixture](notebooks/test_submission.py) · [Experimental record](docs/EXPERIMENTS.md)

Recovery used a verified solution directory, protected earlier attempt metadata, checked disk capacity and retained compact validation evidence. The backend bounds worker recovery and verifies adapter publication. The subsequent stand scored 186 adapters with no missing deliveries. The packet includes the actual selection decision and official pass receipt. [Selection](results/recovery-04/selection.json) · [Delivery ledger](results/recovery-04/drive/drive.json)

## Final benchmark

| Workload | Within SLA | Delivered | Jobs in SLA/GPU-h | Reference | Ratio | Mean / maximum loss shift |
|---|---:|---:|---:|---:|---:|---:|
| Steady | 40/40 | 40/40 | 255.6 | 182.1 | 1.4036 | −0.002591 / 0.013094 |
| Burst | 48/56 | 56/56 | 203.1 | 114.9 | 1.7676 | +0.000286 / 0.017225 |
| Hetero | 30/30 | 30/30 | 152.5 | 128.5 | 1.1868 | +0.000146 / 0.045141 |
| Tiny | 60/60 | 60/60 | 387.4 | 302.8 | 1.2794 | +0.001433 / 0.070870 |

Each scenario stayed inside both loss thresholds. Canary A’s loss fell from 7.3137578964 to 1.0628098547. Neighbours N0, N1 and N2 each passed the 0.03 loss tolerance. The garbage-neighbour delta was 0.0002065265. The official mean fast p95 tie-break was 6.11. [Quality](results/recovery-04/drive/quality.json) · [Isolation](results/recovery-04/iso/isolation.json)

## Reproduction, provenance and limits

The root notebook builds the service in the canonical Kaggle directory and runs the attached official stand automatically. Training code and tests match all 37 source files exported from Recovery 04. The archive also contains the run profile, both matching selection receipts and the exact elapsed-time receipt. The local executed notebook snapshot ends after the official stage started. The completion evidence comes from the exported Kaggle files. The release notebook has cleared outputs and revised packaging. It has been exercised locally, including materialization and source verification. Its GPU result is the historical Recovery 04 measurement. [Notebook](Sorpa.ipynb) · [Manifest](results/recovery-04/source-manifest.json) · [Reproduction instructions](README.md#kaggle-reproduction)

The release improves on the verified Run 1 score by 14.96%. Eight Burst jobs still missed their deadlines. The scheduler is non-preemptive, and in-memory job state lasts for one service session. Hidden-seed judging remains outstanding.

The service uses Qwen3-0.6B, Transformers, Soup and safetensors under Apache-2.0, PyTorch under its BSD-style licence, FastAPI and Pydantic under MIT, and Uvicorn under BSD-3-Clause. Evaluation uses PEFT and Accelerate under Apache-2.0 and Databricks Dolly under CC BY-SA 3.0. The upstream project links, dependency versions and additional notices are recorded in the dependency credits. [Third-party projects and licences](docs/THIRD_PARTY.md)
