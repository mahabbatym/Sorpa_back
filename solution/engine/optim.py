import logging
import math
from contextlib import nullcontext
import torch


class JobOptimizer:
    def __init__(self, parameters, lr, fp16):
        self.params = list(parameters)
        self.optimizer = torch.optim.AdamW(self.params, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
        self.fp16 = fp16
        self.scale = 128.0 if fp16 else 1.0

    def step(self, accumulate, *, profile=None):
        for attempt in range(4 if self.fp16 else 1):
            fp32 = self.fp16 and attempt == 3
            if fp32:
                logging.getLogger("sorpa").warning("retrying optimizer step with FP32 base computation")
            scale = 1.0 if fp32 else self.scale
            self.optimizer.zero_grad(set_to_none=True)
            loss = accumulate(scale, fp32)
            device = self.params[0].device
            with profile.measure("optimizer_s", device) if profile else nullcontext():
                value = self.finish(loss, scale)
                if value is not None:
                    return value
            self.scale = max(self.scale / 8, 1.0)
        raise FloatingPointError("nonfinite adapter step")

    def finish(self, loss, scale):
        with torch.no_grad():
            for p in self.params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
            if scale != 1.0:
                torch._foreach_div_([p.grad for p in self.params], scale)
            norm = torch.nn.utils.clip_grad_norm_(self.params, 1.0)
            if isinstance(loss, torch.Tensor):
                # Transfer both scalars together after all gradient kernels.
                loss, norm = torch.stack((loss, norm)).tolist()
            else:
                norm = norm.item()
        if math.isfinite(loss) and math.isfinite(norm):
            self.optimizer.step()
            return loss
        return None
