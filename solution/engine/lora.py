import math
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as F


class BatchedLoRALinear(nn.Module):
    """One active adapter per worker for V0. Base storage is shared across jobs."""
    def __init__(self, base, rank, alpha, generator):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        a = torch.empty(rank, base.in_features, dtype=torch.float32)
        nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=generator)
        self.A = nn.Parameter(a.to(base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, dtype=torch.float32, device=base.weight.device))

    def delta(self, x):
        return F.linear(F.linear(x.to(self.A.dtype), self.A), self.B) * self.scale

    def forward(self, x):
        base = self.base(x)
        return (base + self.delta(x)).to(base.dtype)


@contextmanager
def attach(model, lora, seed):
    rng = torch.Generator(device="cpu").manual_seed(seed % (1 << 64))
    layers = {}
    try:
        for name, module in list(model.named_modules()):
            parent, _, target = name.rpartition(".")
            if target in lora.targets:
                if not isinstance(module, nn.Linear):
                    raise TypeError("expected a linear target")
                layer = BatchedLoRALinear(module, lora.r, lora.alpha, rng)
                setattr(model.get_submodule(parent), target, layer)
                layers[name] = layer
        found = {name.rsplit(".", 1)[-1] for name in layers}
        if found != set(lora.targets):
            raise RuntimeError("missing requested LoRA targets")
        yield layers
    finally:
        for name, layer in layers.items():
            parent, _, target = name.rpartition(".")
            setattr(model.get_submodule(parent), target, layer.base)
