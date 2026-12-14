"""Wait for verified final jobs, then evaluate their selected weights sequentially on CPU."""

import argparse
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

from balle2018.runtime import ROOT, output_path
from variable_rate.experiments import run_dir
from variable_rate.experiments.run_final_experiments import (
    FINAL,
    launch,
    publish,
    read,
    running,
    worker_lock,
)

RESULTS = ROOT / "variable_rate/results/final"


def evaluate_all(training, output, update, smoke):
    import pandas as pd
    import torch

    from balle2018.analysis import plot_rd
    from balle2018.classical import benchmark
    from balle2018.codec import Codec
    from balle2018.data import read_manifest
    from balle2018.evaluate import evaluate
    from balle2018.runtime import sha256, write_json
    from variable_rate.calibration import GRID, TARGETS, calibrate, compare
    from variable_rate.experiments.final_report import report, target_plot
    from variable_rate.rate_control import diagnose

    torch.set_num_threads(4)
    repeats = 1 if smoke else 3
    jobs = read(training / "plan.json")["jobs"]
    checkpoints = {name: run_dir(name, training) / "best.pt" for name in jobs}
    tests = {"smoke": training / "data/test.json"} if smoke else {
        "kodak": Path("balle2018/data/manifests/div2k-pilot/kodak.json"),
        "tecnick": Path("balle2018/data/manifests/tecnick.json")}
    signatures = {}
    for name, checkpoint in checkpoints.items():
        digest = sha256(checkpoint)
        if digest != read(checkpoint.parent / "coding-verification.json")["checkpoint_sha256"]:
            raise ValueError(f"Unverified checkpoint: {checkpoint}")
        signatures[name] = digest
    for dataset, manifest in tests.items():
        paths = read_manifest(manifest)
        if not smoke:
            hashes = read(manifest.with_name(f"{dataset}-metadata.json"))["files"]
            if len(paths) != len(hashes) or any(
                sha256(p) != hashes[os.path.relpath(p, manifest.parent)] for p in paths
            ):
                raise ValueError(f"Test data changed: {manifest}")
    plan = {"checkpoints": signatures, "timing_repeats": repeats, "deltas": list(GRID),
            "manifests": {name: sha256(path) for name, path in tests.items()},
            "targets": [0.25] if smoke else list(TARGETS)}
    if (output / "plan.json").exists() and read(output / "plan.json") != plan:
        raise ValueError("Evaluation inputs differ from existing results")
    publish(output / "plan.json", plan)
    variable = checkpoints["variable"]
    calibration = output / "calibration.json"
    update("calibrating on validation data")
    if not calibration.exists():
        calibrate(Codec(variable), calibration)
    table = read(calibration)
    for dataset, manifest in tests.items():
        folder = output / dataset
        frames, rows = [], []
        for name, cfg in jobs.items():
            update(f"{dataset}: {name}")
            path = folder / name
            if not (path / "summary.json").exists():
                label = "baseline" if cfg["model"]["type"] == "baseline" else name
                evaluate([checkpoints[name]], manifest, path, labels=[label],
                         deltas=GRID if cfg["mixed_start_step"] else (1.0,),
                         save_recon=True, save_bitstreams=True, verify_saved=True,
                         repeats=repeats, threads=4)
            frames.append(pd.read_csv(path / "summary.csv"))
            rows.append(pd.read_csv(path / "per_image.csv").assign(run=name))
        learned = pd.concat(rows, ignore_index=True)
        learned.to_csv(folder / "learned.csv", index=False)
        write_json(folder / "rate-control.json", diagnose(learned[learned.method == "variable"]))
        update(f"{dataset}: JPEG and JPEG2000 sweeps")
        classical = folder / "classical"
        if not (classical / "summary.json").exists():
            benchmark(manifest, classical, repeats=repeats)
        frames.append(pd.read_csv(classical / "summary.csv"))
        summary = pd.concat(frames, ignore_index=True)
        summary.to_csv(folder / "all-points.csv", index=False)
        for metric in ("psnr", "ms_ssim"):
            fig, _ = plot_rd(summary, folder / f"rd-{metric}.png", metric=metric)
            import matplotlib.pyplot as plt

            plt.close(fig)
        update(f"{dataset}: classical size matching")
        matched = folder / "matched"
        if not (matched / "summary.json").exists():
            anchors = learned[learned.method.isin(["baseline", "variable"]) & (learned.delta == 1)]
            anchors.to_csv(folder / "anchors.csv", index=False)
            benchmark(manifest, matched, folder / "anchors.csv", repeats=repeats, save=True)
        update(f"{dataset}: generating results")
        report(folder, summary, learned, training, smoke)
    # Produce the main results on both datasets before doing the slower searches.
    for dataset, manifest in tests.items():
        update(f"{dataset}: target-rate experiments")
        path = output / dataset / "targets"
        if not (path / "metadata.json").exists():
            compare(variable, manifest, table, path, targets=plan["targets"],
                    progress=lambda i, n: update(f"{dataset}: target searches {i}/{n}"))
        target_plot(path)


def worker(training, output, smoke=False):
    def update(stage):
        if (output / "stop.request").exists():
            raise InterruptedError("Evaluation paused by user")
        publish(output / "status.json", {"pid": os.getpid(), "stage": stage,
                "updated": datetime.now().astimezone().isoformat(timespec="seconds")})

    with worker_lock(output):
        (output / "stop.request").unlink(missing_ok=True)
        update("waiting for training")
        caffeinate = None
        try:
            while running(training):
                time.sleep(15)
                update("waiting for training")
            if read(training / "status.json")["state"] != "completed":
                update("training incomplete; resume training and relaunch evaluation")
                return
            if not smoke:
                caffeinate = subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])
            os.environ.setdefault("MPLBACKEND", "Agg")
            evaluate_all(training, output, update, smoke)
            update("completed")
        except InterruptedError:
            (output / "stop.request").unlink(missing_ok=True)
            update("paused")
        except BaseException as exc:
            update(f"failed: {exc!r}")
            raise
        finally:
            if caffeinate is not None and caffeinate.poll() is None:
                caffeinate.terminate()
                caffeinate.wait()


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--background", action="store_true")
    group.add_argument("--status", action="store_true")
    group.add_argument("--stop", action="store_true")
    group.add_argument("--smoke-dir", type=Path, help="Path from run_final_experiments.py --smoke")
    args = parser.parse_args()
    if args.smoke_dir:
        args.smoke_dir = output_path(args.smoke_dir, "variable", "runs")
        if not args.smoke_dir.name.startswith("final-smoke-"):
            parser.error("Expected a final-smoke-* training folder")
        output = args.smoke_dir / "evaluation"
        output.mkdir(exist_ok=True)
        worker(args.smoke_dir, output, smoke=True)
    elif args.status:
        path = RESULTS / "status.json"
        print(read(path) if path.exists() else "No final evaluation yet", "active:", running(RESULTS))
    elif args.stop:
        if not running(RESULTS):
            parser.error("No active evaluation worker")
        (RESULTS / "stop.request").touch()
        print("Evaluation will pause between stages.")
    else:
        RESULTS.mkdir(parents=True, exist_ok=True)
        if args.background:
            launch(RESULTS, __file__)
        else:
            worker(FINAL, RESULTS)


if __name__ == "__main__":
    main()
