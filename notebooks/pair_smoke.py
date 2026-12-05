"""Check a real T4 paired update against two solo jobs before official timing."""
import json
import statistics
import sys
import tarfile
import tempfile
from pathlib import Path
from time import perf_counter

import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load

from engine.model import load as load_model, MODEL_ID, REVISION
from engine.pair import train_pair
from engine.scheduler import WorkItem
from engine.trainer import train
from server.schemas import JobRequest


def run(device):
    model_path = snapshot_download(MODEL_ID, revision=REVISION, local_files_only=True)
    model, tokenizer = load_model(model_path, device)
    jobs = []
    for seed in (23, 79):
        spec = JobRequest(job_id=str(seed), tier="batch", lora=dict(r=8, alpha=16, targets=["q_proj", "v_proj"]),
                          train=dict(lr=.0002, epochs=1, batch_size=4, max_len=256, seed=seed),
                          examples=[dict(instruction=f"Add {i} and {seed}.", output=str(i+seed)) for i in range(8)])
        jobs.append(WorkItem(str(seed), spec))
    times = {"solo": [], "pair": []}
    result = {}
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        for job in jobs:
            (root/job.id).mkdir()
        # Warm both layouts. Alternate order across three measured repetitions.
        for order in (("solo","pair"), ("pair","solo"), ("solo","pair"), ("pair","solo")):
            for mode in order:
                losses = {job.id: [] for job in jobs}
                start = perf_counter()
                if mode == "pair":
                    assert train_pair(model, tokenizer, jobs, root, lambda job, v: losses[job.id].append(v))
                else:
                    for job in jobs:
                        train(model, tokenizer, job.spec, root/job.id/"trained.tar", losses[job.id].append)
                torch.cuda.synchronize(device)
                times[mode].append(perf_counter() - start)
                result[mode] = losses
                for job in jobs:
                    (root/job.id/"trained.tar").replace(root/job.id/f"{mode}.tar")
        weight_error = 0.
        for job in jobs:
            banks = []
            for mode in times:
                assert len(result[mode][job.id]) == job.spec.total_steps
                with tarfile.open(root/job.id/f"{mode}.tar") as tar:
                    banks.append(load(tar.extractfile("adapter_model.safetensors").read()))
            assert banks[0].keys() == banks[1].keys()
            for key in banks[0]:
                weight_error = max(weight_error, (banks[0][key]-banks[1][key]).abs().max().item())
                assert torch.isfinite(banks[0][key]).all() and torch.isfinite(banks[1][key]).all()
        loss_error = max(abs(a-b) for job in jobs for a,b in zip(result["pair"][job.id], result["solo"][job.id]))
        median = {key: statistics.median(values[1:]) for key, values in times.items()}
        print(json.dumps(dict(device=device, median_s=median, samples_s=times, max_weight_error=weight_error,
                              max_loss_error=loss_error)), flush=True)
        # FP16 kernel layouts can round differently. The subsequent reference sample
        # and the official gate check held-out quality on full-sized jobs.
        if loss_error > .01 or median["pair"] > 1.25 * median["solo"]:
            raise RuntimeError("Paired T4 smoke exceeded the loss or 25% timing regression guard")


if __name__ == "__main__":
    run(sys.argv[1])
