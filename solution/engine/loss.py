import torch
from torch.nn import functional as F


def token_loss_sum(model, ids, attention, labels, fp32=False):
    target = labels[:, 1:]
    active = target != -100
    kwargs = dict(input_ids=ids, attention_mask=attention, use_cache=False)
    if fp32:
        # Temporary compute copies. The resident fp16 parameters retain their storage and values.
        weights = {name: p.float() for name, p in model.model.named_parameters() if p.dtype == torch.float16}
        backbone = torch.func.functional_call(model.model, weights, (), kwargs)
    else:
        backbone = model.model(**kwargs)
    hidden = backbone.last_hidden_state[:, :-1][active]
    logits = F.linear(hidden, model.lm_head.weight.float()) if fp32 else model.lm_head(hidden)
    return F.cross_entropy(logits.float(), target[active], reduction="sum")
