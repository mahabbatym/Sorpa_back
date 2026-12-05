# Run 1 submission record · 5 December 2026

The original executed notebook contains both the official score output and the source that produced it. Its file SHA-256 is `e0f88308d3a8ffd1cabdc24ec36e76c9cc5b468b14975154417ef9c402170b9a`. The raw historical Kaggle output directory was unavailable locally. Run 2 figures below are transcribed from the supplied submission brief. New official results belong in a fresh attempt directory. [Original Run 1 evidence](validation/run1-executed.ipynb)

## Official record

| Entry | Training commit / source SHA-256 | Run configuration | Gates / tests | Quick / official runtime | GPU utilization | Official padding | Score |
| --- | --- | --- | --- | --- | --- | --- | ---: |
| Run 1 | `0484c803da64b45faf8b628f794744dcf88dec5f` / `bffa24fcbb22e1d0beec0057b729abc3bb548ca03c04502cfb3b98de45000739` | Two T4s, single resident adapter/GPU | 76 tests, exact three-device FP32 probe, 14/14 quick, 7/7 quality sample, all official gates | Quick makespans ≈4.5 / 151.9 / 6.0 / 8.0 s; official stage ≈2,077 s | ≈60% each | Unavailable | **1.2119** |
| Run 2, historical | `142b430298fe68749361e1acb5964d87baeb7f8c` / `37ee716e5d69487016a04e35db1583f16873950246a723db6a5358a5a4fb1950` | `SORPA_MODE=day3 SORPA_LENGTH_GROUPING=0`; 4 slots, 1,024 tokens, shared, answer-only, fast priority, admission and OOM recovery enabled | All official functional gates passed, below threshold | Quick unavailable; official stage ≈4,035 s | ≈30% each | Four reported samples only | **0.203** |
| Optimized Run 1 | `72c0995e00705edb85ddf5ca64fd7c3d4866873b` / `58b8089c994e9bf729d52869de57b11f44b2e99cf044e6e9c8d174a2e28b41f2` | Adaptive packing, bounded two-adapter admission, shared deadline-aware queue; profiling off | 95 local service and 9 orchestration tests, real HTTP API probe, CPU parity | GPU pending | GPU pending | GPU pending | Pending |

All three entries use `SORPA_GPU_COUNT=2`, `ISO_SEED=4242` and the official reference seed `20261127` for comparable GPU validation. The service does not consume the reference seed or job identities. The baseline's reported peak memory was about 14.3 / 14.8 GiB.

| Scenario | Run 1 in SLA | Run 1 makespan / ratio | Run 1 fast p95 | Run 2 in SLA | Run 2 makespan / ratio | Optimized official |
| --- | ---: | --- | ---: | ---: | --- | --- |
| Steady | 40/40 | 355.0 s / 1.1137 | 2.228 | 10/40 | 734.3 s / 0.1345 | Pending |
| Burst | 42/56 | 511.3 s / 1.2872 | 1.663 | 10/56 | 1,163.1 s / 0.1349 | Pending |
| Hetero | 30/30 | 355.4 s / 1.1821 | 2.652 | 9/30 | 851.3 s / 0.1479 | Pending |
| Tiny | 60/60 | 280.1 s / 1.2731 | 2.102 | 53/60 | 497.4 s / 0.6334 | Pending |

## Investigation

The saved Git comparison contains the full patch, diffstat and changed-file list between the two training commits. It covers 19 files, 1,883 additions and 112 deletions. The starting checkout was `day3-shared@d9cc0b5e1e6d893ce9e3323773f429b53d4dcecc` with modified `notebooks/day3_shared.ipynb` and untracked `DAY3_AUDIT_REPORT.md` and `notebooks/prepare_kaggle_transfer.py`. Its origin was `https://github.com/mahabbatym/Sorpa_back.git` for fetch and push. Local safety branch `safety/2026-12-05-before-run1` preserves all three at `7b6de11d2603b87115669212aaac2c816d77b004`. [Run 1 to Run 2 Git comparison](validation/run1-to-run2-diff.zip)

| Changed area in Run 2 | Difference from Run 1 and plausible effect |
| --- | --- |
| Scheduler, API and registry | Per-tier FIFO changed to deadline-first ordering, fitting scans, group progress, completion and admission callbacks. Overdue jobs could stop a fitting scan. One persistent process still owned each GPU. |
| Admission and GPU assignment | Each worker requested additional jobs at round boundaries. Free-memory estimates, adapter rank cost and reserving a slot for future fast arrivals could underfill a device. The parent and child exchanged a blocking request and response. |
| Group and microbatch formation | Up to four adapters entered one round. A 1,024-padded-token limit and disabled length grouping could split otherwise compatible steps. Supplied examples show 478,758 input tokens expanding to 656,766 padded positions and 700,081 to 999,497. |
| Model and optimizer | Routed projections computed per-owner deltas. The shared path used token losses, per-owner normalization and separate AdamW updates, with per-owner finite checks. Recorded counts included 836 backwards in 94 rounds and 1,279 in 141 rounds. Answer-only projection already existed in the Run 1 service. |
| Launcher and non-runtime files | The successful Run 1 archive already contained the repaired launcher/bootstrap. Tests, notebook configuration and documentation also changed. The official harness was identical. |

Utilization halved while all 186 adapters were delivered and quality passed in both runs. The available records do not isolate the share of the slowdown due to packing, admission, synchronization or routing.

## Local measurements

Both service trees trained and exported two jobs with identical input data and eight optimizer steps per fixture. The CPU probe used a frozen two-layer FP32 Qwen, one arm64 CPU thread, Torch 2.9.1 and deterministic pretokenized examples. Times are medians of five repetitions after one warm-up. Padding is the fraction of padded positions occupied by padding. These fixtures isolate service computation and exclude arrivals, HTTP, tokenizer time and GPU work. [Raw timings, counts and correctness](validation/optimized-cpu.json)

| Fixture | Run 1 → optimized time | Input tokens | Padded positions | Padding fraction | Backwards | Optimizer steps |
| --- | --- | ---: | --- | --- | --- | --- |
| Mixed lengths | 0.256 → 0.161 s | 15,424 | 23,392 → 19,614 | 34.06% → 21.36% | 64 → 17 | 8 → 8 |
| Two short adapters | 0.059 → 0.022 s | 2,176 | 2,256 → 2,304 | 3.55% → 5.56% | 32 → 4 | 8 → 8 |

Across both fixtures padding fell from 31.38% to 19.70%. Pairing accepted 48 additional padded positions on the short fixture. A control using the same optimized code with two solo calls took 0.035 s and 13 backwards. Running the paired call took 0.022 s and four backwards. The observed burst SLA misses, real T4 memory headroom and production GPU utilization still require the fresh official result.

To reproduce these CPU measurements from the optimized checkout with the development packages installed, run the following once in a clean directory layout.

```bash
git worktree add --detach ../sorpa-verified 5e2144502aecf139f5fb20c473416f8cbadc4c66
PYTHONPATH=../sorpa-verified/solution python notebooks/cpu_measure.py
PYTHONPATH=solution python notebooks/cpu_measure.py
PYTHONPATH=solution python notebooks/cpu_measure.py --paired
```

The CPU PEFT probe produced the same maximum errors for both snapshots with the installed Torch version. In the four-step end-to-end parity test, forward and gradient errors were zero, maximum weight error was 1.49e-8 and loss error was 4.77e-7. Repeated seeded jobs, fresh-process export/reload, independent paired updates, rejection, OOM and crash recovery passed. The localhost probe used a real reduced Qwen trainer and the unmodified official API checker.

## Acceptance

The full-model FP16 paired preflight compares identical solo and paired jobs. It stops on any per-step loss divergence above 0.01 or a paired median more than 25% slower than solo. The two-GPU quick guard allows each archived scenario time a 25% margin plus two seconds of polling jitter, and requires every quick job in SLA. These engineering guards operate outside scoring. The official gate requires all adapters, the published tolerances and every scenario. The official score must strictly exceed 1.2119 to select the optimized snapshot. Otherwise the verified fallback package remains the submission choice. [Notebook and launch sequence](../README.md)
