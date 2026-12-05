# Submission contract

The competition kit is the authority for runtime, evaluation and delivery. Section 5.1 requires a competition-page writeup with an attached Kaggle notebook that builds the solution and runs the official harness automatically. The brief sets the submission deadline at 6 December 2026, 21:00 UTC+5. [Assignment brief](../harness/soup-backend-multi-lora/backend-brief-en.pdf) · [Machine-readable rules](../harness/soup-backend-multi-lora/contest.json)

| Requirement | Release behavior |
|---|---|
| Hardware and startup | Kaggle T4 ×2, internet enabled for setup. The service binds to 127.0.0.1:8000 and must answer the readiness probe within 300 s. |
| Runtime isolation | The launcher prepares the pinned model before readiness. The service operates on submitted training records and local model files. The stand owns scoring, validation examples and deadlines. |
| Tenant training | Frozen Qwen3-0.6B, requested target projections, per-job LoRA weights, seeded training, assistant-only cross-entropy and independent AdamW state. |
| Adapter delivery | The owner can download a TAR containing adapter_config.json and adapter_model.safetensors at its root. Other credentials return 404. |
| Open-seed evaluation | The attached official kit runs against /kaggle/working/solution. The notebook retains /kaggle/working/stand-out and attempt receipts. |
| Quality and isolation | Mean loss shift ≤0.01 per scenario, maximum ≤0.10 per adapter. Neighbour and garbage tolerances are 0.03. Canary learning must improve loss by more than 1.0. |
| Scoring | The harness computes the geometric mean of the four on-time jobs/GPU-hour ratios. All gates and full delivery are required. Passing threshold 1.2. |
| Judging | Judges use a separate hidden seed on a clean two-T4 machine. This release documents the official open-seed evaluation. |

The final notebook includes its source and evaluation helpers. See the reproduction instructions and the ABI exercised by the checker. [README](../README.md) · [API checks](../harness/soup-backend-multi-lora/stand_drive.py)
