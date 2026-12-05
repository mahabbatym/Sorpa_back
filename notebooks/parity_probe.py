"""Stand-side numerical probe. Run with the selected solution on PYTHONPATH."""
import copy
import json
import sys

import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM

from engine.lora import attach
from engine.loss import token_loss_sum
from engine.optim import JobOptimizer
from server.schemas import LoRA


def compare(device):
    torch.manual_seed(21)
    config = Qwen3Config(vocab_size=64, hidden_size=16, head_dim=8, intermediate_size=32,
                         num_attention_heads=2, num_key_value_heads=1, num_hidden_layers=2)
    config._attn_implementation = "eager"
    model = Qwen3ForCausalLM(config).eval().requires_grad_(False).to(device)
    targets = ["q_proj", "v_proj"]
    reference = get_peft_model(copy.deepcopy(model), LoraConfig(
        r=4, lora_alpha=8, lora_dropout=0, target_modules=targets, task_type="CAUSAL_LM")).eval()
    ids = torch.tensor([[4, 7, 9, 2]], device=device)
    mask = torch.ones_like(ids)
    labels = ids.clone()
    labels[:, :2] = -100
    errors = dict(loss=0., gradients=0., weights=0., logits=0.)
    with attach(model, LoRA(r=4, alpha=8, targets=targets), 17) as layers:
        pairs = []
        for name, layer in layers.items():
            peer = reference.base_model.model.get_submodule(name)
            for key in "AB":
                ours = getattr(layer, key)
                theirs = getattr(peer, "lora_" + key).default.weight
                with torch.no_grad():
                    theirs.copy_(ours)
                pairs.append((ours, theirs))
        operation = JobOptimizer([a for a, _ in pairs], 2e-4, False)
        ref_params = [b for _, b in pairs]
        optimizer = torch.optim.AdamW(ref_params, lr=2e-4, weight_decay=.01)
        for _ in range(3):
            optimizer.zero_grad()
            out = reference(input_ids=ids, attention_mask=mask, labels=labels, use_cache=False)
            out.loss.backward()

            def backward(scale, fp32):
                loss = token_loss_sum(model, ids, mask, labels, fp32=fp32) / 2
                (loss * scale).backward()
                for a, b in pairs:
                    torch.testing.assert_close(a.grad, b.grad, atol=1e-5, rtol=0)
                    errors["gradients"] = max(errors["gradients"], (a.grad-b.grad).abs().max().item())
                return loss.item()

            actual = operation.step(backward)
            errors["loss"] = max(errors["loss"], abs(actual-out.loss.item()))
            torch.nn.utils.clip_grad_norm_(ref_params, 1.)
            optimizer.step()
            for a, b in pairs:
                errors["weights"] = max(errors["weights"], (a-b).abs().max().item())
        with torch.no_grad():
            errors["logits"] = (model(ids).logits - reference(ids).logits).abs().max().item()
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    print(json.dumps({"device": device, "dtype": "float32", "steps": 3, "max_abs": errors}), flush=True)
    assert max(errors.values()) <= 1e-5, errors


if __name__ == "__main__":
    for device in sys.argv[1:]:
        compare(device)
