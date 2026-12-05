# Experiment record

| Version | Official score | In SLA | Delivered | Evidence |
|---|---:|---:|---:|---|
| Original Run 1 | 1.2119 | 172/186 | 186/186 | Saved executed baseline, all gates passed |
| Run 2 | 0.203 | 82/186 | 186/186 | Historical comparison record, correctness passed |
| Optimized Run 1 Attempt 02 | 0.000 | 119/186 | 127/186 | Saved executed notebook, quality and isolation failed |
| Recovery 04 | 1.3932 | 178/186 | 186/186 | Archived Kaggle workload, score and receipts |

The local recovery archive preserves the baseline notebook, Attempt 02 snapshot, Run 2 comparison and CPU measurements. The open seed was 20261127 and the isolation seed was 4242. The historical baseline notebook is accessible in Git history. [Original Run 1](https://github.com/mahabbatym/Sorpa_back/blob/5e2144502aecf139f5fb20c473416f8cbadc4c66/Sorpa.ipynb) · [Final official record](../results/recovery-04/drive/score.json)

## What changed

Run 2 admitted up to four active adapters per worker. Historical GPU utilization was approximately 30% per device against about 60% in Run 1. The observed drop in throughput combines scheduling, padding, routing and synchronization costs. Their individual GPU contributions were not measured.

The optimized continuation restricted sharing to compatible short batches. In a controlled one-thread CPU fixture, mixed-length packing reduced backward calls from 64 to 17 for the same eight optimizer updates. The short pair reduced backwards from 13 to four against the optimized solo control. These measurements motivated the GPU evaluation. Attempt 02 then exposed a delivery failure that the local timings did not predict. [Hypothesis table](../WRITEUP.md#experiments-and-hypotheses)

## Storage and selection

On the 20 GB Kaggle working filesystem, a subsequent attempt explicitly failed with ENOSPC. Moving failed-run artifacts elsewhere recovered about 12.29 GiB. Recovery 04 passed the official checks and delivered all 60 Tiny adapters. This sequence establishes the storage incident and subsequent recovery. It does not isolate a single cause for Attempt 02.

The release retains the raw score, drive and quality records, isolation rounds, readiness and duration, profile, selection and source hashes. Paths in the manifest map each file back to its ZIP member. The original Markdown scorer rounds the score for display. The score JSON is authoritative at four decimals. [Source and evidence manifest](../results/recovery-04/source-manifest.json)

## Release packaging

The recorded backend source digest, tools digest and reference digest match the evaluated export. The original profile retained an older hash for the stand-side validation library after a notebook-only recovery edit. The manifest records both hashes. Source identity was checked separately against the exported solution and Git tree.

The release reuses the recovered solution-directory replacement logic and generates a fresh attempt identifier on Run All. It checks for prior official output, verifies the attached kit, cleans successful preflight adapter copies, and preserves official output. Its packing check works from the release files in a shallow clone. These changes affect notebook orchestration only. The available notebook snapshot captured the launch of the final stand. All final results and the pass receipt came from the original export. No second GPU evaluation was performed for packaging.
