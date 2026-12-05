"""Directional CPU-only training comparison on two deterministic example sets.

Run once per source with that solution on PYTHONPATH. --paired exercises the
optimized pair path on the short set. Every timed run trains and exports both jobs.
"""
import argparse
import json
import platform
import statistics
import tempfile
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from engine import trainer
from engine.scheduler import WorkItem
from server.schemas import JobRequest


def measure(paired, directory):
    torch.manual_seed(31)
    torch.set_num_threads(1)
    cfg = Qwen3Config(vocab_size=256, hidden_size=48, head_dim=16, intermediate_size=96,
                      num_attention_heads=3, num_key_value_heads=1, num_hidden_layers=2)
    cfg._attn_implementation = "eager"
    model = Qwen3ForCausalLM(cfg).eval().requires_grad_(False)
    # Deterministic pretokenized synthetic examples isolate the training loop.
    def encode(row, tok, max_len):
        n = int(row["instruction"])
        ids = [(i % 230) + 1 for i in range(n)]
        return dict(input_ids=ids, attention_mask=[1] * n, labels=[-100] * (n - 5) + ids[-5:])

    class Tokenizer:
        pad_token_id = 0

    result = {}
    for name, lengths, size in (("variable", [24, 110, 48, 300] * 8, 16), ("short_pair", [32, 36] * 8, 8)):
        jobs = []
        for owner in (1, 2):
            spec = JobRequest(job_id=str(owner), tier="batch", lora=dict(r=8, alpha=16, targets=["q_proj","v_proj"]),
                              train=dict(lr=.0002, epochs=2, batch_size=size, max_len=1024, seed=owner),
                              examples=[dict(instruction=str(n), output="x") for n in lengths])
            jobs.append(WorkItem(str(owner), spec))
            (directory/str(owner)).mkdir(exist_ok=True)
        times = []
        from contextlib import ExitStack
        for run in range(6):
            counts = dict(input_tokens=0, padded_tokens=0, backward_calls=0, optimizer_steps=0)
            def collate(rows, pad, device):
                counts["input_tokens"] += sum(len(row["input_ids"]) for row in rows)
                counts["padded_tokens"] += len(rows) * max(len(row["input_ids"]) for row in rows)
                counts["backward_calls"] += 1  # Each measured microbatch contains real causal targets.
                return original(rows, pad, device)
            def report(*args):
                counts["optimizer_steps"] += 1
            original = trainer.collate
            with ExitStack() as stack:
                stack.enter_context(patch.object(trainer, "encode", encode))
                stack.enter_context(patch.object(trainer, "collate", collate))
                if paired and name == "short_pair":
                    from engine import pair
                    stack.enter_context(patch.object(pair, "encode", encode))
                    stack.enter_context(patch.object(pair, "collate", collate))
                start = perf_counter()
                if paired and name == "short_pair":
                    assert pair.train_pair(model, Tokenizer(), jobs, directory, report)
                else:
                    for job in jobs:
                        trainer.train(model, Tokenizer(), job.spec, directory/job.id/"trained.tar", report)
                times.append(perf_counter() - start)
        assert counts["optimizer_steps"] == sum(j.spec.total_steps for j in jobs)
        result[name] = dict(**counts, padding_fraction=1-counts["input_tokens"]/counts["padded_tokens"],
                            median_s=statistics.median(times[1:]), samples_s=times[1:])
    return dict(host=platform.machine(), torch=torch.__version__, threads=1, results=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--paired", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as dest:
        print(json.dumps(measure(args.paired, Path(dest)), indent=2))
