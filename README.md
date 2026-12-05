# SORPA multi-LoRA backend

This release packages the verified Run 1 service for two 15 GiB Tesla T4 GPUs. The official open-seed score was **1.2119**, above the 1.20 threshold. The API, quality, isolation and four-scenario gates passed. All 186 adapters were delivered and 172 met their SLA.

| Scenario | In SLA | Makespan | Ratio |
| --- | ---: | ---: | ---: |
| Steady | 40/40 | 355.0 s | 1.1137 |
| Burst | 42/56 | 511.3 s | 1.2872 |
| Hetero | 30/30 | 355.4 s | 1.1821 |
| Tiny | 60/60 | 280.1 s | 1.2731 |

Each GPU keeps a frozen FP16 Qwen3-0.6B resident in a separate process. Available workers take jobs from the fast and batch queues. Each request owns its seeded LoRA parameters, FP32 optimizer and PEFT archive. The trainer splits logical batches to fit memory, accumulates token-normalized gradients and retries a failed allocation with a smaller microbatch.

## Provenance

The original training/server commit is `0484c803da64b45faf8b628f794744dcf88dec5f`. This checkout includes the exact `run.sh` and `bootstrap_env.py` that were embedded in the passing Kaggle run. The canonical JSON digest of the entire solution tree is `bffa24fcbb22e1d0beec0057b729abc3bb548ca03c04502cfb3b98de45000739`. The executed notebook records the original source bundle, package versions, GPU parity, API, quality sample and official score. [Original executed Sorpa notebook](Sorpa.ipynb)

The later Run 2 scored **0.203** according to the submission brief. Its shared-worker implementation is outside this release.

## Reproduce

Use the existing Sorpa Kaggle notebook with Internet enabled and two Tesla T4 GPUs. The archived notebook is self-contained. Its saved output already supplies the official result. For an intentional replay, import its contents into the existing notebook in a clean session, choose a fresh attempt name and execute its cells in order. The original settings use `SORPA_GPU_COUNT=2`, `ISO_SEED=4242` and the unmodified reference seed `20261127`. The model revision is `c1899de289a04d12100db370d81485cdf75e47ca`. The recorded runtime was Python 3.13.16, Torch 2.11.0+cu130, Transformers 5.16.1, PEFT 0.20.0 and Soup CLI 0.78.0.

For the repository evaluation entry point on the matching Linux CUDA image, run `bash solution/run.sh` to start the service. The official stand launches its own service with `ISO_SEED=4242 SORPA_GPU_COUNT=2 bash harness/soup-backend-multi-lora/run_stand.sh "$PWD/solution" "$PWD/stand-out"` in an evaluation environment with the notebook's pinned packages.
