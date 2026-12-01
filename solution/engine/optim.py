import logging
import math
import torch


class JobOptimizer:
    def __init__(self, parameters, lr, fp16):
        self.params = list(parameters)
        self.optimizer = torch.optim.AdamW(self.params, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
        self.fp16 = fp16
        self.scale = 128.0 if fp16 else 1.0

    def step(self, accumulate):
        for attempt in range(4 if self.fp16 else 1):
            fp32 = self.fp16 and attempt == 3
            if fp32:
                logging.getLogger("sorpa").warning("retrying optimizer step with FP32 base computation")
            scale = 1.0 if fp32 else self.scale
            self.optimizer.zero_grad(set_to_none=True)
            loss = accumulate(scale, fp32)
            with torch.no_grad():
                for p in self.params:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    else:
                        p.grad.div_(scale)
                norm = torch.nn.utils.clip_grad_norm_(self.params, 1.0)
            if math.isfinite(loss) and torch.isfinite(norm).item():
                self.optimizer.step()
                return loss
            self.scale = max(self.scale / 8, 1.0)
        raise FloatingPointError("nonfinite adapter step")
