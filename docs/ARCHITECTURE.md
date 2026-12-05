# Architecture

## Admission and dispatch

One Uvicorn process validates each request and assigns a UUID and bearer credential. The registry stores a digest of the credential. Each GPU has a dispatcher thread and a spawned training process. Readiness follows tokenizer, frozen-model and optimizer warm-up on both workers. Every dispatch reads the same condition-protected queue. [API](../solution/server/api.py) · [Registry](../solution/server/jobs.py)

Before dispatch the scheduler estimates work from truncated text length, epoch count and optimizer steps. A moving average of seconds per work unit adjusts each GPU’s estimated start deadline. Fast requests take priority over ordinary batches, with age promotion at dispatch boundaries. Work already executing is non-preemptive. Pair admission considers only first-attempt short batch jobs of similar cost with matching rank, targets, step count and batch size. It leaves work for the other GPU. [Scheduler](../solution/engine/scheduler.py)

## One optimizer per tenant

Each GPU keeps a frozen FP16 Qwen base resident. An adapter starts from its own seed with FP32 LoRA parameters. Soup formats Alpaca records and builds assistant labels. The trainer shifts labels, filters ignored targets and applies the LM head to supervised positions. Microbatch losses accumulate against the total supervised-token count for the current tenant’s optimizer step. AdamW uses per-job moments and loss scaling, gradient clipping at 1.0 and weight decay of 0.01. [Trainer](../solution/engine/trainer.py) · [Optimizer](../solution/engine/optim.py)

The solo planner partitions rows within an existing optimizer batch under a 2,048-padded-token budget. For a pair, row ownership selects each LoRA delta. The two token-normalized losses share a backward pass, then each optimizer updates its own parameters. The pair path checks all planned steps for padding and GPU headroom before its first update. A rejected pair returns to solo dispatch. [Packing](../solution/engine/batching.py) · [Paired updates](../solution/engine/pair.py)

## Completion and recovery

A worker reports completed optimizer steps over IPC. On a recoverable error the registry resets progress and retries from the job seed. Memory pressure reduces the permitted microbatch width. A worker progress timeout bounds stalled IPC. After export the registry checks the archive and expected step count, then publishes the TAR by rename. Owner-authenticated downloads remain available for the lifetime of the process. The queue and job registry are in memory. [Workers](../solution/engine/process_worker.py) · [Export](../solution/engine/export.py)

The evaluator runs in a separate environment, drives the backend over loopback, stops the service, then evaluates the downloaded adapters with PEFT. The notebook validates the attached kit and keeps official results in the Kaggle working directory. The service fetches the pinned model before readiness and enters offline mode. [Launcher](../solution/run.sh) · [Official stand](../harness/soup-backend-multi-lora/run_stand.sh)
