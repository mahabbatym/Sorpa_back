# SORPA multi-LoRA training backend

SORPA trains independent LoRA adapters for concurrent tenants on a shared, frozen Qwen3-0.6B. The objective is to deliver adapters within their SLA on two 15 GiB Tesla T4 GPUs while preserving held-out quality and tenant isolation.

**Submission status, 5 December 2026.** The verified Run 1 scored **1.2119** and passed every official gate. Its optimized continuation passed local correctness checks and awaits official two-T4 validation. The verified package is the submission choice until the continuation passes every gate and scores above 1.2119. [Executed Run 1 notebook](docs/validation/run1-executed.ipynb)

| Implementation | Official score | In SLA | Evidence |
| --- | ---: | ---: | --- |
| Verified Run 1 | **1.2119** | 172/186 | Saved official notebook output, all gates passed |
| Historical Run 2 | 0.203 | 82/186 | Submission brief, all functional gates passed, score below 1.20 |
| Optimized Run 1 | Pending | Pending | 95 local service tests and 9 notebook checks passed |

## Service

Each T4 has one persistent process, tokenizer and frozen FP16 base model. The API assigns a private job ID and token, exposes optimizer progress, and publishes each completed PEFT archive atomically.

- **Dispatch.** The next available GPU pulls from a common queue. The scheduler estimates work from request size, truncation, epochs and optimizer steps. Measured completion times on that GPU inform deadline risk. Fast jobs take priority under ordinary load. Age and latest safe start promote waiting jobs. Dispatch begins immediately when a worker is available.
- **Microbatches.** The trainer preserves each seeded optimizer batch and its supervised-token denominator. It partitions that batch using actual token lengths, a 2,048-padded-token cap and the retry row limit. The solo planner accepts a different partition only if its padded-token count and microbatch count both equal or improve on Run 1, with at least one improvement.
- **Short compatible jobs.** When a backlog exists, a worker can share one frozen forward/backward between two batch jobs. Admission checks tier, work estimate, steps, rank and target projections, then verifies actual sequence sizes and available memory. Each adapter has its own initialization, token-normalized loss, gradient clipping, AdamW state, progress and export. Longer, fast and retry jobs run individually.
- **Recovery.** A rejected pair returns to the queue for solo dispatch. Allocation failure reduces the retry row cap. A crashed worker can be replaced and unfinished jobs restart from their own seeds. Output is visible only after all requested steps complete.

## Measured engineering results

On a fixed single-thread, two-layer CPU Qwen fixture, variable-length training fell from **0.256 s to 0.161 s** and from 64 to 17 backwards for the same eight optimizer steps. On the short two-job fixture, pairing took **0.022 s**, compared with 0.035 s for the same optimized code run solo. The official GPU suite measures latency, quality, isolation and all four scenarios. [Experiment record and raw measurements](docs/EXPERIMENTS.md)

## Final Kaggle validation

1. Open the **existing Sorpa** notebook in Kaggle and import this checkout's `Sorpa.ipynb` into that notebook. Select a clean **T4 ×2** session with **Internet on**. The file embeds the service, tests, validation tools and hash-checked official kit. [Final validation notebook](Sorpa.ipynb)
2. Leave `ATTEMPT = "01"` for a clean session and `RUN_OFFICIAL = False`. Run all cells. They verify source and package versions, run pytest and FP32 parity on CPU and both GPUs, exercise HTTP and repeatability, check paired isolation and FP16 timing, evaluate a real reference quality sample, then run the two-GPU quick workload.
3. Inspect `quick-comparison.json`. The notebook blocks the stand if any quick job misses SLA, either GPU lacks completed work, a correctness gate fails, or a scenario is materially slower than its archived Run 1 quick result.
4. After the preflight passes, set **`RUN_OFFICIAL = True` in section 9** and run **only that cell once**. Keep the same live kernel and attempt. Save the entire directory `/kaggle/working/sorpa-runs/run1-optimized/01/` as version output. It includes the source manifest, package versions, smoke comparisons, official logs, GPU samples, adapters, `drive/score.json`, `iso/isolation.json` and `selection.json`.
5. Use the verified fallback if a gate fails, evidence is incomplete, repeatability fails or the official score is at most 1.2119. Started stages are write-once. A kernel restart in the same live runtime can reattach through preparation; a fresh session requires a fresh attempt or preserved version output.

## Reproducibility

| Setting | Recorded value |
| --- | --- |
| Optimized service commit | `72c0995e00705edb85ddf5ca64fd7c3d4866873b` |
| Optimized solution SHA-256 | `58b8089c994e9bf729d52869de57b11f44b2e99cf044e6e9c8d174a2e28b41f2` |
| Original Run 1 training commit | `0484c803da64b45faf8b628f794744dcf88dec5f` |
| Verified fallback repository commit | `5e2144502aecf139f5fb20c473416f8cbadc4c66` |
| Verified fallback solution SHA-256 | `bffa24fcbb22e1d0beec0057b729abc3bb548ca03c04502cfb3b98de45000739` |
| Reference SHA-256 | `2950407beb5257864949feb8faea2fad1d83594c970d95ee91b1f9434b055466` |
| Model revision | `Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca` |
| Official environment | `SORPA_GPU_COUNT=2`, `ISO_SEED=4242`, reference seed `20261127`; profiling disabled |
| Kaggle runtime | Python 3.13.16, Torch 2.11.0+cu130, CUDA 13.0, SM 7.5 |
| Libraries | Transformers 5.16.1, PEFT 0.20.0, Accelerate 1.16.0, Soup CLI 0.78.0, safetensors 0.8.0, tokenizers 0.23.3 |

Run 1's saved bundle includes two launcher files absent or different in its original training commit. The fallback package restores both byte-for-byte. To obtain that exact repository and notebook without disturbing a working directory, run `git worktree add --detach ../sorpa-verified 5e2144502aecf139f5fb20c473416f8cbadc4c66`. Its root `Sorpa.ipynb` contains the passing receipt.

For local correctness checks, use Python 3.13 in a virtual environment. The first test run needs the pinned Qwen tokenizer in the Hugging Face cache. The development requirements pin CPU Torch 2.9.1. The Kaggle launcher preserves the image's CUDA Torch and installs the recorded service and evaluator packages.

```bash
python -m pip install -r solution/requirements-dev.txt
python -m pytest -q solution/tests notebooks/test_submission.py
python notebooks/pack_submission.py --check
PYTHONPATH=solution python notebooks/parity_probe.py cpu
```

In a diagnostic service session, `SORPA_PROFILE_DIR=/path/to/output` enables per-GPU JSONL for queue wait, formation, collate and transfer, forward, backward, optimizer, export, worker latency and peak allocated memory. Microbatch rows include input and padded tokens, padding fraction, batch size and active adapters. Profiling synchronizes CUDA for attribution. The validation notebook clears this setting for official timing and samples utilization externally.
