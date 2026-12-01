import torch

from engine.data import batches, collate, encode
from engine.export import export_trained
from engine.lora import attach
from engine.loss import token_loss_sum
from engine.optim import JobOptimizer


def train(model, tokenizer, spec, destination, report, micro_limit=None):
    tr = spec.train
    device = next(model.parameters()).device
    rows = [encode(example.model_dump(), tokenizer, tr.max_len) for example in spec.examples]
    micro = min(tr.batch_size, max(1, 2048 // tr.max_len), micro_limit or tr.batch_size)
    with attach(model, spec.lora, tr.seed) as layers:
        optimizer = JobOptimizer((p for layer in layers.values() for p in (layer.A, layer.B)), tr.lr,
                                 fp16=next(model.parameters()).dtype == torch.float16)
        for batch in batches(rows, tr):
            count = sum(label != -100 for row in batch for label in row["labels"][1:])

            def accumulate(scale, fp32):
                total = torch.zeros((), device=device)
                for start in range(0, len(batch), micro):
                    part = batch[start:start + micro]
                    if not any(label != -100 for row in part for label in row["labels"][1:]):
                        continue
                    tensors = collate(part, tokenizer.pad_token_id or 0, device)
                    loss = token_loss_sum(model, *tensors, fp32=fp32) / count
                    (loss * scale).backward()
                    total += loss.detach()
                return total.item()

            report(optimizer.step(accumulate))
        export_trained(layers, spec.lora, destination)
