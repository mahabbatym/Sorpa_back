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
