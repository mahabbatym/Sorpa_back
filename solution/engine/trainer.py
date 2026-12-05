from contextlib import nullcontext

import torch

from engine.batching import microbatches, padded_tokens
from engine.data import batches, collate, encode
from engine.export import export_trained
from engine.lora import attach
from engine.loss import token_loss_sum
from engine.optim import JobOptimizer


def train(model, tokenizer, spec, destination, report, micro_limit=None, *, profile=None):
    tr = spec.train
    device = next(model.parameters()).device
    rows = [encode(example.model_dump(), tokenizer, tr.max_len) for example in spec.examples]
    with attach(model, spec.lora, tr.seed) as layers:
        optimizer = JobOptimizer((p for layer in layers.values() for p in (layer.A, layer.B)), tr.lr,
                                 fp16=next(model.parameters()).dtype == torch.float16)
        for step, batch in enumerate(batches(rows, tr), 1):
            with profile.measure("formation_s", device) if profile else nullcontext():
                parts = microbatches(batch, tr.max_len, micro_limit)
                counts = [sum(label != -100 for row in part for label in row["labels"][1:]) for part in parts]
                count = sum(counts)

            def accumulate(scale, fp32):
                total = torch.zeros((), device=device)
                for part, targets in zip(parts, counts):
                    if not targets:
                        continue
                    with profile.measure("collate_h2d_s", device) if profile else nullcontext():
                        tensors = collate(part, tokenizer.pad_token_id or 0, device)
                    with profile.measure("forward_s", device) if profile else nullcontext():
                        loss = token_loss_sum(model, *tensors, fp32=fp32) / count
                    with profile.measure("backward_s", device) if profile else nullcontext():
                        (loss * scale).backward()
                    total += loss.detach()
                    if profile:
                        tokens = sum(len(row["input_ids"]) for row in part)
                        padded = padded_tokens(part)
                        profile.emit("microbatch", step=step, batch_size=len(part), input_tokens=tokens,
                                     padded_tokens=padded, padding_ratio=(padded - tokens) / padded)
                return total

            loss = optimizer.step(accumulate, profile=profile)
            report(loss)
            if profile:
                profile.emit("optimizer_step", step=step)
        with profile.measure("save_s", device) if profile else nullcontext():
            export_trained(layers, spec.lora, destination)
        if profile:
            profile.emit("export")
