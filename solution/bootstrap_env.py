"""Provision from the image interpreter without invoking ensurepip or replacing CUDA torch."""
from importlib.metadata import version
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import sysconfig
import venv


def provision(folder, requirements, packages, imports):
    folder = Path(folder).absolute()
    check = folder/"sorpa-environment.json"
    py = folder/"bin/python"
    req_files = [Path(requirements), Path(requirements).with_name("requirements.txt")]
    identity = {"python": sys.executable, "version": sys.version, "torch": version("torch"),
                "requirements": [hashlib.sha256(f.read_bytes()).hexdigest() for f in req_files],
                "packages": list(packages)}
    if folder.exists() and any(folder.iterdir()):
        if not check.is_file() or json.loads(check.read_bytes()) != identity:
            raise RuntimeError(f"Incomplete or incompatible environment preserved at {folder}. "
                               "Select a new empty environment directory.")
    else:
        folder.mkdir(parents=True, exist_ok=True)
        venv.EnvBuilder(system_site_packages=True, with_pip=False).create(str(folder))
        # Debian images can install CUDA, pip and sitecustomize dependencies in
        # dist-packages outside the prefixes automatically inherited by a venv.
        purelib = Path(sysconfig.get_path("purelib", scheme="venv",
                                         vars={"base": str(folder), "platbase": str(folder)}))
        inherited = [str(Path(p).resolve()) for p in sys.path if p and
                     Path(p).name in ("site-packages", "dist-packages") and Path(p).is_dir()]
        (purelib/"sorpa-image.pth").write_text("\n".join(inherited) + "\n")
        subprocess.run([sys.executable, "-m", "pip", "--python", str(py), "install",
                        "--disable-pip-version-check", "-r", str(requirements),
                        "torch==" + identity["torch"], *packages], check=True)
    subprocess.run([str(py), "-c", "import sys,torch; from pathlib import Path; "
                    "assert Path(sys.prefix).resolve() == Path(sys.argv[1]).resolve(); "
                    "assert torch.__version__ == sys.argv[2]; " + imports,
                    str(folder), identity["torch"]], check=True)
    if not check.exists():
        with check.open("x") as stream:
            json.dump(identity, stream)
    return py


if __name__ == "__main__":
    provision(sys.argv[1], Path(__file__).with_name("requirements-engine.txt"), [],
              "import fastapi, uvicorn; from transformers import Qwen3ForCausalLM; "
              "from soup_cli.data.loss_mask import build_assistant_only_labels")
