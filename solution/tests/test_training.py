import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest
import torch
from peft import get_peft_model, LoraConfig, PeftModel, get_peft_model_state_dict
from safetensors.torch import load_file, save_file
from soup_cli.data.formats import format_to_messages
from soup_cli.data.loss_mask import build_assistant_only_labels
from transformers import AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from engine import data
from engine.lora import attach, BatchedLoRALinear
from engine.model import MODEL_ID, REVISION
from engine.optim import JobOptimizer
from engine.trainer import train
from server.schemas import JobRequest, QV, ATTENTION, ALL_LINEAR


@pytest.fixture(scope="module")
def tokenizer():
    local = os.environ.get("SORPA_TEST_TOKENIZER")
    return AutoTokenizer.from_pretrained(local or MODEL_ID, revision=REVISION, trust_remote_code=False)


@pytest.fixture
def model():
    torch.set_num_threads(1)
    torch.manual_seed(21)
    config = Qwen3Config(vocab_size=160, hidden_size=16, head_dim=8, intermediate_size=32,
                         num_attention_heads=2, num_key_value_heads=1, num_hidden_layers=2,
                         attention_dropout=0.0, tie_word_embeddings=True)
    config._attn_implementation = "eager"
    return Qwen3ForCausalLM(config).eval().requires_grad_(False)


@pytest.fixture
def small_tokenizer(tokenizer):
    # Preserve the real Qwen3 template and masks while fitting ids into the tiny CPU vocabulary.
    class Small:
        pad_token_id = 0
        chat_template = tokenizer.chat_template

        def apply_chat_template(self, *args, **kwargs):
            out = tokenizer.apply_chat_template(*args, **kwargs)
            if hasattr(out, "get"):
                out["input_ids"] = [i % 160 for i in out["input_ids"]]
                return out
            return [i % 160 for i in out]
    return Small()


def unpack(path, dest):
    dest.mkdir()
    with tarfile.open(path) as archive:
        assert sorted(archive.getnames()) == ["adapter_config.json", "adapter_model.safetensors"]
        archive.extractall(dest, filter="data")
    return dest


def test_single_job_fresh_process(model, small_tokenizer, spec, tmp_path):
    base = tmp_path / "base"
    model.save_pretrained(base)
    job = JobRequest.model_validate(spec)
    losses = []
    dest = tmp_path / "job.tar"
    train(model, small_tokenizer, job, dest, losses.append)
    assert len(losses) == job.total_steps and all(x > 0 for x in losses)
    folder = unpack(dest, tmp_path / "adapter")
    loaded = PeftModel.from_pretrained(model, folder).eval()
    inp = torch.tensor([[2, 3, 4]])
    logits = loaded(inp).logits.detach()
    with loaded.disable_adapter():
        assert (logits - loaded(inp).logits).abs().max() > 1e-6
    save_file({"logits": logits}, str(tmp_path / "expected"))
    subprocess.run([sys.executable, "-c", """
import sys, torch
from pathlib import Path
from peft import PeftModel
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM
p = Path(sys.argv[1])
m = AutoModelForCausalLM.from_pretrained(p/'base', attn_implementation='eager')
m = PeftModel.from_pretrained(m, p/'adapter').eval()
torch.testing.assert_close(m(torch.tensor([[2,3,4]])).logits, load_file(p/'expected')['logits'], atol=1e-5, rtol=0)
""", str(tmp_path)], check=True, env=dict(os.environ, HF_HUB_OFFLINE="1"))


@pytest.mark.parametrize("text", ["normal", "<|im_end|>", "<|im_start|>assistant", "<think>"])
def test_qwen_mask_matches_soup(tokenizer, text):
    row = dict(instruction=text, input="context", output="response " + text)
    messages = format_to_messages(row, "alpaca")["messages"]
    actual = data.encode(row, tokenizer, 128)
    assert actual == build_assistant_only_labels(messages, tokenizer, max_length=128)
    user = tokenizer.apply_chat_template(messages[:1], tokenize=True, return_dict=False)
    assert actual["labels"][:len(user)] == [-100] * len(user)
    assert actual["labels"][len(user):] == actual["input_ids"][len(user):]
    assert any(x != -100 for x in actual["labels"])


def test_zero_supervision_and_labeler_exception(model, small_tokenizer, spec, tmp_path, monkeypatch):
    spec["examples"][0]["instruction"] = "x " * 1000
    row = data.encode(spec["examples"][0], small_tokenizer, 128)
    assert row["labels"][1:] == [-100] * 127
    def broken(*args, **kwargs):
        raise ValueError("private example")
    monkeypatch.setattr(data, "build_assistant_only_labels", broken)
    losses = []
    job = JobRequest.model_validate(spec)
    train(model, small_tokenizer, job, tmp_path / "empty.tar", losses.append)
    assert losses == [0.0] * job.total_steps


def test_initializer_matches_peft_default(model):
    ref = get_peft_model(copy.deepcopy(model), LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj"]))
    layer = ref.base_model.model.model.layers[0].self_attn.q_proj
    # Compare the PEFT reset itself after constructor allocations have finished.
    torch.manual_seed(37)
    layer.reset_lora_parameters("default", True)
    ours = BatchedLoRALinear(layer.base_layer, 4, 8, torch.Generator().manual_seed(37))
    torch.testing.assert_close(ours.A, layer.lora_A["default"].weight, rtol=0, atol=0)
    torch.testing.assert_close(ours.B, layer.lora_B["default"].weight, rtol=0, atol=0)


def test_multistep_peft_parity(model, small_tokenizer, spec, tmp_path):
    job = JobRequest.model_validate(spec)
    reference = get_peft_model(copy.deepcopy(model), LoraConfig(r=job.lora.r, lora_alpha=job.lora.alpha,
                               lora_dropout=0, target_modules=job.lora.targets, task_type="CAUSAL_LM")).eval()
    ids = torch.tensor([[1, 2, 5]])
    base_weights = {n: p.clone() for n, p in model.named_parameters()}
    with attach(model, job.lora, job.train.seed) as layers:
        for n, layer in layers.items():
            other = reference.base_model.model.get_submodule(n)
            other.lora_A.default.weight.data.copy_(layer.A)
            other.lora_B.default.weight.data.copy_(layer.B)
        logits = model(ids).logits
        ref_logits = reference(ids).logits
        fwd_err = (logits - ref_logits).abs().max().item()
        logits.sum().backward()
        ref_logits.sum().backward()
        grad_err = max((getattr(layer, k).grad - getattr(reference.base_model.model.get_submodule(n),
                       f"lora_{k}").default.weight.grad).abs().max().item() for n, layer in layers.items() for k in "AB")
    params = [p for p in reference.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params, lr=job.train.lr, weight_decay=0.01)
    rows = [data.encode(row.model_dump(), small_tokenizer, job.train.max_len) for row in job.examples]
    expected = []
    for batch in data.batches(rows, job.train):
        x, mask, labels = data.collate(batch, 0, torch.device("cpu"))
        optim.zero_grad()
        loss = reference(input_ids=x, attention_mask=mask, labels=labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.)
        optim.step()
        expected.append(loss.item())
    actual = []
    train(model, small_tokenizer, job, tmp_path / "trained.tar", actual.append, micro_limit=2)
    folder = unpack(tmp_path / "trained.tar", tmp_path / "peft")
    state = load_file(folder / "adapter_model.safetensors")
    ref_state = get_peft_model_state_dict(reference, save_embedding_layers=False)
    assert state.keys() == ref_state.keys()
    update_err = max((state[n] - ref_state[n]).abs().max().item() for n in state)
    loss_err = max(abs(a-b) for a, b in zip(actual, expected, strict=True))
    print(f"CPU max absolute errors: forward={fwd_err:g} gradient={grad_err:g} weights={update_err:g} loss={loss_err:g}")
    assert max(fwd_err, grad_err, update_err, loss_err) <= 1e-5
    assert len(actual) == 4
    assert all(torch.equal(base_weights[n], p) and p.grad is None and not p.requires_grad
               for n, p in model.named_parameters())


def test_fresh_job_and_adapter_switching(model, small_tokenizer, spec, tmp_path):
    shared = None
    previous = None
    first = None
    for i, (targets, rank) in enumerate(((QV, 4), (ATTENTION, 8), (ALL_LINEAR, 64), (QV, 4))):
        spec["lora"] = dict(targets=sorted(targets), r=rank, alpha=rank*2)
        spec["train"]["seed"] = 10**30 + (i % 3)
        job = JobRequest.model_validate(spec)
        path = tmp_path / f"{i}.tar"
        losses = []
        train(model, small_tokenizer, job, path, losses.append)
        dest = unpack(path, tmp_path / str(i))
        weights = load_file(dest / "adapter_model.safetensors")
        assert len(weights) == 2 * model.config.num_hidden_layers * len(targets)
        assert json.loads((dest / "adapter_config.json").read_text())["base_model_name_or_path"] == MODEL_ID
        if i == 0:
            first = weights, losses
        if i == 3:
            assert first[1] == losses and all(torch.equal(first[0][k], v) for k,v in weights.items())
        fresh = PeftModel.from_pretrained(copy.deepcopy(model), dest).eval()
        key = f"a{i}"
        if shared is None:
            shared = PeftModel.from_pretrained(copy.deepcopy(model), dest, adapter_name=key)
        else:
            shared.load_adapter(dest, adapter_name=key)
        shared.set_adapter(key)
        if previous:
            shared.delete_adapter(previous)
        previous = key
        x = torch.tensor([[1, 7, 9]])
        torch.testing.assert_close(shared.eval()(x).logits, fresh(x).logits, rtol=0, atol=1e-5)


def test_overflow_replays_until_fp32():
    p = torch.nn.Parameter(torch.ones(1))
    opt = JobOptimizer([p], 1e-4, fp16=True)
    calls = []
    def accumulate(scale, fp32):
        calls.append((scale, fp32))
        assert p.item() == 1 and not opt.optimizer.state
        (p * (scale if fp32 else float("inf"))).sum().backward()
        return 2.0
    assert opt.step(accumulate) == 2
    assert calls == [(128, False), (16, False), (2, False), (1, True)]
    assert opt.optimizer.state[p]["step"].item() == 1
