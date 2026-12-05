import io
import json
import tarfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Adapter:
    config: dict
    weights: bytes


def publish_adapter(adapter: Adapter, destination: Path) -> None:
    """Only called with a server-generated, job-unique destination."""
    partial = destination.with_suffix(".partial")
    try:
        with tarfile.open(partial, mode="w", format=tarfile.USTAR_FORMAT) as archive:
            for name, data in (
                ("adapter_config.json", json.dumps(adapter.config, allow_nan=False).encode()),
                ("adapter_model.safetensors", adapter.weights),
            ):
                member = tarfile.TarInfo(name)
                member.size = len(data)
                archive.addfile(member, io.BytesIO(data))
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True)


def export_trained(layers, lora, destination):
    from safetensors.torch import save
    from engine.model import MODEL_ID, REVISION

    config = dict(peft_type="LORA", task_type="CAUSAL_LM", inference_mode=True,
                  base_model_name_or_path=MODEL_ID, revision=REVISION, r=lora.r,
                  lora_alpha=lora.alpha, lora_dropout=0.0, bias="none", target_modules=lora.targets)
    weights = {}
    for name, layer in layers.items():
        for key, tensor in (("A", layer.A), ("B", layer.B)):
            weights[f"base_model.model.{name}.lora_{key}.weight"] = tensor.detach().cpu().contiguous()
    # One CPU-owned snapshot per worker; only the final TAR consumes disk space.
    serialized = save(weights, metadata={"format": "pt"})
    publish_adapter(Adapter(config, serialized), destination)


def check_archive(path):
    size = path.stat().st_size
    with tarfile.open(path, "r:") as archive:
        members = archive.getmembers()
        if (len(members) != 2 or {m.name for m in members} !=
                {"adapter_config.json", "adapter_model.safetensors"} or
                any(not m.isfile() or m.size <= 0 or m.offset_data + m.size > size for m in members)):
            raise ValueError("invalid worker export")
    return size
