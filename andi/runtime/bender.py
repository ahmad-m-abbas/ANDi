import argparse
import csv
import json
import os
from pathlib import Path
import re
import time

import torch
import yaml

from andi.evaluation.evaluate import main as evaluate
from andi.runtime.tracking import Tracking


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=("preflight", "evaluate"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--config", type=Path, default=Path("conf/eval.yml"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--wandb", choices=("disabled", "offline", "online"), default="offline")
    parser.add_argument("--hourly-rate", type=float, default=0.0)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,100}", args.run_id):
        raise ValueError("Use a unique lowercase run name")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Run in a single-GPU Bender allocation")
    source = Path.cwd()
    checkpoint = args.checkpoint.resolve()
    data = args.data.resolve()
    if not checkpoint.is_file() or not data.is_dir():
        raise FileNotFoundError("Checkpoint or dataset path is unavailable")
    config = yaml.safe_load(args.config.read_text())
    split = source / "splits/BraTS21" / ("scans_val.csv" if args.phase == "preflight" else "scans_test.csv")
    with split.open(newline="") as stream:
        rows = list(csv.reader(stream))
    if args.phase == "preflight":
        rows = rows[:2]
    output = source / "runs" / args.run_id
    output.mkdir(parents=True, exist_ok=False)
    (output / "conf").mkdir()
    if args.phase == "preflight":
        split = output / "subjects.csv"
        with split.open("w", newline="") as stream:
            csv.writer(stream).writerows(rows)
    config.update(model=str(checkpoint), dataset_path=str(data), path_to_csv=str(split),
                  output=str(output / "ANDi.csv"), output_mf=str(output / "ANDi_mf.csv"),
                  anomaly_map_output=str(output / "anomaly_maps.npy"), label_output=str(output / "labels.npy"))
    (output / "conf/eval.yml").write_text(yaml.safe_dump(config, sort_keys=False))
    record = dict(status="running", phase=args.phase, checkpoint=str(checkpoint), config=config,
                  subjects=[row[0] for row in rows[1:]], gpu=torch.cuda.get_device_name(),
                  torch=str(torch.__version__), cuda=torch.version.cuda)
    report = output / "run.json"
    report.write_text(json.dumps(record, indent=2) + "\n")
    tracking = Tracking(args.wandb, args.run_id, output, config, args.hourly_rate)
    success = False
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    try:
        os.chdir(output)
        evaluate()
        metrics = {}
        for name, file in (("raw", "ANDi.csv"), ("median", "ANDi_mf.csv")):
            with (output / file).open(newline="") as stream:
                scores = {row["thr"]: float(row["value"]) for row in csv.DictReader(stream)}
            metrics[name + "/auprc"] = scores["AUPRC"]
            metrics[name + "/yen_dice"] = scores["yen"]
            metrics[name + "/ceiling_dice"] = max(value for key, value in scores.items() if key not in ("AUPRC", "yen"))
        record.update(status="completed", seconds=time.perf_counter() - start,
                      peak_gpu_gib=torch.cuda.max_memory_allocated() / 2**30, metrics=metrics)
        tracking.log(dict(metrics, evaluation_seconds=record["seconds"], peak_gpu_gib=record["peak_gpu_gib"]))
        success = True
    except Exception as error:
        record.update(status="failed", error=str(error), error_type=type(error).__name__)
        raise
    finally:
        os.chdir(source)
        report.write_text(json.dumps(record, indent=2) + "\n")
        tracking.finish(success)


if __name__ == "__main__":
    main()
