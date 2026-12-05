"""Share one frozen forward/backward for two short, compatible batch jobs."""
from contextlib import contextmanager, nullcontext

import torch
from torch import nn
from torch.nn import functional as F

from engine.batching import padded_tokens
from engine.data import batches, collate, encode
from engine.export import export_trained
from engine.lora import attach
from engine.optim import JobOptimizer


class PairLinear(nn.Module):
    def __init__(self, first, second):
        super().__init__()
        self.base = first.base
        self.adapters = nn.ModuleList((first, second))
        self.split = 0

    def forward(self, x):
        base = self.base(x)
        left, right = x.split((self.split, x.size(0) - self.split))
        delta = torch.cat([layer.delta(part) for layer, part in zip(self.adapters, (left, right))])
        return (base + delta).to(base.dtype)


@contextmanager
def paired_layers(model, items):
    # Materialize each adapter with exactly the solo initializer and seed.
    banks = []
    for item in items:
        with attach(model, item.spec.lora, item.spec.train.seed) as layers:
            banks.append(layers)
    installed = []
    try:
        for name, layer in banks[0].items():
            parent, _, key = name.rpartition(".")
            module = model.get_submodule(parent)
            pair = PairLinear(layer, banks[1][name])
            setattr(module, key, pair)
            installed.append((module, key, pair))
        yield banks, [p for _, _, p in installed]
    finally:
        for module, key, pair in installed:
            setattr(module, key, pair.base)


def paired_backward(model, tok, left, right, optimizers, device, profile):
    counts = [sum(v != -100 for row in part for v in row["labels"][1:]) for part in (left, right)]
    if not sum(counts):
        return [torch.zeros((), device=device) for _ in counts]
    with profile.measure("collate_h2d_s", device) if profile else nullcontext():
        ids, attention, labels = collate(left + right, tok.pad_token_id or 0, device)
    with profile.measure("forward_s", device) if profile else nullcontext():
        hidden = model.model(input_ids=ids, attention_mask=attention, use_cache=False).last_hidden_state
        targets = labels[:, 1:]
        active = targets != -100
        logits = model.lm_head(hidden[:, :-1][active])
        per_token = F.cross_entropy(logits.float(), targets[active], reduction="none")
        losses = [part.sum() / max(1, n) for part, n in zip(per_token.split(counts), counts)]
    with profile.measure("backward_s", device) if profile else nullcontext():
        (losses[0] * optimizers[0].scale + losses[1] * optimizers[1].scale).backward()
    return [loss.detach() for loss in losses]


def pair_headroom(device):
    free, _ = torch.cuda.mem_get_info(device)
    stats = torch.cuda.memory_stats(device)
    cached = stats["reserved_bytes.all.current"] - stats["allocated_bytes.all.current"]
    # Split blocks may still be pinned by adjacent live allocations.
    return free + max(0, cached - stats.get("inactive_split_bytes.all.current", 0))


def train_pair(model, tok, items, root, report, profiles=None):
    device = next(model.parameters()).device
    profile = profiles[items[0].id] if profiles else None
    plans = []
    with profile.measure("formation_s", device) if profile else nullcontext():
        for item in items:
            spec = item.spec
            rows = [encode(r.model_dump(), tok, spec.train.max_len) for r in spec.examples]
            plans.append(list(batches(rows, spec.train)))
        rounds = list(zip(*plans, strict=True))
        # Reject the entire pair before the first update when its actual lengths
        # would split a solo batch, inflate padding materially, or exhaust headroom.
        for left, right in rounds:
            size = padded_tokens(left + right)
            if size > 1024 or size * 8 > 9 * (padded_tokens(left) + padded_tokens(right)):
                return False
    if device.type == "cuda":
        available = pair_headroom(device)
        if available < 8 * 2**30:
            return False
    fp16 = next(model.parameters()).dtype == torch.float16
    with paired_layers(model, items) as (banks, projections):
        optimizers = [JobOptimizer((p for layer in bank.values() for p in (layer.A, layer.B)),
                                   item.spec.train.lr, fp16) for bank, item in zip(banks, items)]
        for step, (left, right) in enumerate(rounds, 1):
            for layer in projections:
                layer.split = len(left)
            for opt in optimizers:
                opt.optimizer.zero_grad(set_to_none=True)
            losses = paired_backward(model, tok, left, right, optimizers, device, profile)
            for item, opt, loss in zip(items, optimizers, losses):
                with profile.measure("optimizer_s", device) if profile else nullcontext():
                    value = opt.finish(loss, opt.scale)
                if value is None:
                    # Nothing has been published. The dispatcher retries both from seed, solo.
                    raise FloatingPointError("nonfinite paired gradient")
                report(item, value)
            if profile:
                rows = left + right
                tokens = sum(len(r["input_ids"]) for r in rows)
                padded = padded_tokens(rows)
                profile.emit("microbatch", active_adapters=2, step=step, batch_size=len(rows),
                             input_tokens=tokens, padded_tokens=padded, padding_ratio=(padded - tokens) / padded,
                             partner=items[1].id, partner_queue_wait_s=profiles[items[1].id].queue_wait)
        for bank, item in zip(banks, items):
            owner_profile = profiles[item.id] if profiles else None
            with owner_profile.measure("save_s", device) if owner_profile else nullcontext():
                export_trained(bank, item.spec.lora, root / item.id / "trained.tar")
            if owner_profile:
                owner_profile.emit("export", active_adapters=2)
    return True
