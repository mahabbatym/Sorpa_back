MODEL_ID = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"


def prepare():
    import torch
    from huggingface_hub import snapshot_download
    import os
    n = int(os.environ.get("SORPA_GPU_COUNT", "2"))
    if n not in (1, 2) or torch.cuda.device_count() < n:
        raise SystemExit(f"Training requires {n} CUDA GPU(s); visible: {torch.cuda.device_count()}")
    print(snapshot_download(MODEL_ID, revision=REVISION, allow_patterns=[
        "model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json", "generation_config.json"
    ]))


def load(path, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    opts = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(path, **opts)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float16, attn_implementation="sdpa", **opts)
    model.requires_grad_(False).eval().to(device)
    if any(p.dtype != torch.float16 for p in model.parameters() if p.is_floating_point()):
        raise RuntimeError("unexpected base weight precision")
    return model, tokenizer


if __name__ == "__main__":
    prepare()
