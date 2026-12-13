import argparse
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess

import numpy as np
import torch
from accelerate import Accelerator, DistributedDataParallelKwargs

from andi.data.loading import MRI_Volume
from andi.diffusion.process import Diffusion
from andi.models.unet import UNet
from andi.runtime.records import split_manifest, verify_environment, write_json
from andi.runtime.inference import anomaly_map
from andi.runtime.scoring import score
from andi.runtime.tracking import Tracking


def configure(config, protocol, slice_batch):
    if config["seed"] != 73 or config["batch_size"] != 1 or config["workers"] != 2 or config["size"] != 128:
        raise ValueError("Released evaluation configuration changed")
    required = dict(start=75, stop=200, noise_steps=1000, beta_start=0.0001, beta_end=0.02, pyramid=False, gmean=True, max=True, training_seed=None)
    if any(config[key] != value for key, value in required.items()):
        raise ValueError("Released scientific configuration changed")
    if protocol == "author-evaluation" and slice_batch != 155:
        raise ValueError("Author evaluation requires all 155 slices; chunking must use a separately labeled protocol")
    if protocol == "paired-experiment-v1" and slice_batch != 8:
        raise ValueError("Frozen paired protocol requires slice batch 8")
    config.update(protocol=protocol, slice_batch=slice_batch)
    return config


def hardware():
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one allocated CUDA GPU is required")
    if socket.gethostname().split(".")[0] == "node-02":
        raise RuntimeError("node-02 remains excluded pending ECC clearance")
    gpu_id = os.environ.get("SLURM_JOB_GPUS", "")
    if not os.environ.get("SLURM_JOB_ID") or not gpu_id or "," in gpu_id:
        raise RuntimeError("Run in a single-GPU Slurm allocation")
    ecc = subprocess.check_output(["nvidia-smi", "-i", gpu_id, "--query-gpu=ecc.errors.uncorrected.volatile.total", "--format=csv,noheader,nounits"], text=True).strip().splitlines()
    if len(ecc) != 1 or (ecc[0].strip() not in ("N/A", "[N/A]") and int(ecc[0]) != 0):
        raise RuntimeError(f"GPU ECC health check failed: {ecc}")
    return dict(node=socket.gethostname(), gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), ecc=ecc,
                cudnn_benchmark=torch.backends.cudnn.benchmark, cudnn_deterministic=torch.backends.cudnn.deterministic,
                cudnn_tf32=torch.backends.cudnn.allow_tf32, matmul_tf32=torch.backends.cuda.matmul.allow_tf32)


def initialize(config, split):
    torch.manual_seed(config["seed"])
    accelerator = Accelerator(kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)])
    if accelerator.num_processes != 1 or accelerator.mixed_precision != "no" or accelerator.device.type != "cuda":
        raise RuntimeError("Author path requires single-process FP32 CUDA")
    model = UNet().to(device=accelerator.device)
    model.load_state_dict(torch.load(config["checkpoint"], map_location="cpu", weights_only=True), strict=True)
    diffusion = Diffusion(1000, 128, 1e-4, .02, accelerator.device)
    loader_config = dict(config, path_to_csv=f"splits/BraTS21/scans_{split}.csv")
    loader = MRI_Volume(loader_config, hist=False, shift=False)
    model, loader = accelerator.prepare(model, loader)
    model.eval()
    return model, diffusion, loader


def preflight_settings(manifest):
    result = {key: manifest[key] for key in ("splits", "protocol", "config", "environment")}
    result["backend"] = {key: value for key, value in manifest["backend"].items() if key != "node"}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("preflight", "evaluate", "score"))
    parser.add_argument("--config", type=Path, default=Path("conf/baseline.json"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--protocol", choices=("author-evaluation", "paired-experiment-v1"))
    parser.add_argument("--slice-batch", type=int)
    parser.add_argument("--wandb", choices=("disabled", "offline", "online"), default="offline")
    parser.add_argument("--gate", type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,100}", args.run_id):
        raise ValueError("Use a unique lowercase run identity")
    output = Path("runs") / args.run_id
    if args.phase == "score":
        manifest = json.loads((output / "manifest.json").read_text())
        if len(manifest["artifacts"]) != len(manifest["subjects"]):
            raise ValueError("Replay requires complete subject coverage")
        score(output, manifest)
        return
    config = json.loads(args.config.read_text())
    protocol = args.protocol or config["protocol"]
    configure(config, protocol, args.slice_batch or config["slice_batch"])
    if protocol == "paired-experiment-v1":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False
    environment = verify_environment()
    backend = hardware()
    manifest = dict(splits=split_manifest(), protocol=protocol, config=config, environment=environment,
                    backend=backend, seed_policy="author global seed before model construction" if protocol == "author-evaluation" else "CUDA seed = test_offset + ((73 + split_row)*1000 + timestep)*32 + axial_batch; test_offset=2**40; val_offset=0",
                    historical_training_seed=None, artifacts=[])
    if args.phase == "evaluate":
        if args.gate is None:
            raise ValueError("A successful preflight report is required")
        gate = json.loads(args.gate.read_text())
        if gate["status"] != "passed" or gate["settings"] != preflight_settings(manifest):
            raise ValueError("Preflight settings differ; rerun preflight on this backend")
    output.mkdir(parents=True, exist_ok=False)
    scratch_root = Path("/local/nvme/s92aabba/andi-bender")
    if not os.path.ismount("/local/nvme"):
        raise RuntimeError("Node-local NVMe mount is required")
    scratch_root.mkdir(parents=True, exist_ok=True)
    required_bytes = (251 if args.phase == "evaluate" else 1) * 128 * 128 * 155 * 5 + 2 * 1024**3
    if shutil.disk_usage(scratch_root).free < required_bytes * 2:
        raise RuntimeError("Insufficient NVMe capacity for retained maps plus margin")
    scratch = scratch_root / args.run_id
    scratch.mkdir(exist_ok=False)
    manifest.update(scratch=str(scratch), scratch_budget_bytes=required_bytes * 2, run_id=args.run_id,
                    phase=args.phase, subjects=manifest["splits"]["val" if args.phase == "preflight" else "test"]["subjects"][:1] if args.phase == "preflight" else manifest["splits"]["test"]["subjects"])
    write_json(output / "manifest.json", manifest)
    tracking = Tracking(args.wandb, args.run_id, output, manifest, config["hourly_rate"])
    success = False
    try:
        model, diffusion, loader = initialize(config, "val" if args.phase == "preflight" else "test")
        torch.cuda.reset_peak_memory_stats()
        for row, (image, label) in enumerate(loader):
            subject = manifest["subjects"][row]
            result, seconds = anomaly_map(model, diffusion, image, protocol, 73, row,
                                          "val" if args.phase == "preflight" else "test", config["slice_batch"])
            file = scratch / f"{subject}.npz"
            np.savez(file, anomaly_map=result, label=label[0].cpu().numpy().astype(bool))
            manifest["artifacts"].append(dict(subject=subject, file=file.name,
                                              shape=list(result.shape), dtype=str(result.dtype), seconds=seconds))
            write_json(output / "manifest.json", manifest)
            tracking.log(dict(subject_seconds=seconds, subjects_completed=row + 1,
                              peak_gpu_gib=torch.cuda.max_memory_allocated() / 2**30), step=row)
            if args.phase == "preflight":
                break
        if len(manifest["artifacts"]) != len(manifest["subjects"]):
            raise RuntimeError("Incomplete subject coverage")
        report = score(output, manifest)
        for kernel, metrics in report["metrics"].items():
            tracking.log({f"mf{kernel}/auprc": metrics["auprc"], f"mf{kernel}/dice": metrics["mean_patient_yen_dice"]})
        if args.phase == "preflight":
            write_json(output / "gate.json", dict(status="passed", settings=preflight_settings(manifest),
                                                    full_slice_batch_fit=config["slice_batch"], peak_gpu_gib=torch.cuda.max_memory_allocated() / 2**30))
        write_json(output / "completed.json", dict(subjects=len(manifest["artifacts"]), checkpoint=config["checkpoint"]))
        success = True
    except Exception as error:
        write_json(output / "failure.json", dict(type=type(error).__name__, message=str(error), action="retain artifacts; new run identity required; no automatic retry"))
        raise
    finally:
        tracking.finish(success)


if __name__ == "__main__":
    main()
