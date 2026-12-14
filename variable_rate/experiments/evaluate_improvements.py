"""Score every warm-start branch against the original mixed model; refresh figures."""

import fcntl
import os
import subprocess
import sys
from datetime import datetime

import pandas as pd
import torch

from balle2018.runtime import ROOT, sha256
from variable_rate.calibration import GRID
from variable_rate.experiments.analyze_delta import paired_bd
from variable_rate.experiments.evaluate_delta import OUTPUT as DELTA
from variable_rate.experiments.evaluate_delta import inputs, measure
from variable_rate.experiments.run_final_experiments import (
    launch,
    publish,
    read,
    running,
    worker_lock,
)
from variable_rate.experiments.run_improvements import BRANCHES
from variable_rate.experiments.run_improvements import OUTPUT as TRAINING

OUTPUT = ROOT / "variable_rate/results/improvements"


def finished(folder, field):
    with (folder / "worker.lock").open() as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        if read(folder / "status.json")[field] != "completed":
            raise RuntimeError(f"Resume {folder} before restarting this evaluation")


def score(dataset, update):
    folder = OUTPUT / dataset
    folder.mkdir(exist_ok=True)
    files, plan = inputs(dataset)
    hashes = {}
    for name in BRANCHES:
        path = TRAINING / name
        hashes[name] = sha256(path / "best.pt")
        if hashes[name] != read(path / "coding-verification.json")["checkpoint_sha256"]:
            raise ValueError(f"Unverified branch {name}")
    plan["branches"] = hashes
    if (folder / "plan.json").exists() and read(folder / "plan.json") != plan:
        raise ValueError(f"Existing results have different inputs: {dataset}")
    publish(folder / "plan.json", plan)
    src = (DELTA / dataset / "per_image.csv" if dataset == "validation" else
           ROOT / "variable_rate/results/final" / dataset / "learned.csv")
    frame = pd.read_csv(src)
    anchor = frame[frame.run == "variable"]
    expected = {(str(p), q, d) for p in files for q in range(4) for d in GRID}

    def check(rows, digest):
        seen = set(rows[["image", "quality", "delta"]].itertuples(index=False, name=None))
        if (len(rows) != len(expected) or seen != expected or
                not rows.checkpoint_sha256.eq(digest).all()):
            raise ValueError("Incomplete sweep or unexpected checkpoint")

    check(anchor, plan["checkpoints"]["variable"])
    comparisons = []
    frames = []
    for name in BRANCHES:
        update(f"{dataset}: {name}")
        settings = [(name, q, d) for q in range(4) for d in GRID]
        rows = measure(folder / name, files, settings, hashes, training=TRAINING, reuse=True)
        check(rows, hashes[name])
        result = paired_bd(rows, anchor)
        print(name, "vs original mixed model", result, flush=True)
        comparisons.append({"test": name, "anchor": "variable", **result})
        frames.append(rows)
    frames.insert(0, anchor[frames[0].columns])
    frame = pd.concat(frames, ignore_index=True)
    frame.to_csv(folder / "per_image.csv", index=False)
    frame.groupby(["run", "quality", "delta"])[["file_bpp", "psnr", "ms_ssim"]].mean().to_csv(
        folder / "summary.csv")
    pd.DataFrame(comparisons).to_csv(folder / "bd-rate.csv", index=False)
    publish(folder / "completed.json", {"dataset": dataset, "measurements": len(frame)})


def refresh():
    subprocess.run([sys.executable, "-m", "variable_rate.figures"], cwd=ROOT, check=True)


def worker():
    def update(stage):
        publish(OUTPUT / "status.json", {"pid": os.getpid(), "stage": stage,
                "updated": datetime.now().astimezone().isoformat(timespec="seconds")})

    with worker_lock(OUTPUT):
        update("waiting for training")
        try:
            finished(TRAINING, "branch")
            subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
            torch.set_num_threads(4)
            update("refreshing training figures")
            refresh()
            for dataset in ("validation", "kodak", "tecnick"):
                if dataset == "tecnick":
                    update("waiting for main test sweeps")
                    finished(ROOT / "variable_rate/results/final", "stage")
                if not (OUTPUT / dataset / "completed.json").exists():
                    score(dataset, update)
                update("refreshing figures")
                refresh()
            update("completed")
        except BaseException as exc:
            update(f"failed: {exc!r}")
            raise


if __name__ == "__main__":
    os.chdir(ROOT)
    OUTPUT.mkdir(exist_ok=True)
    if sys.argv[1:] == ["--background"]:
        launch(OUTPUT, __file__)
    elif sys.argv[1:] == ["--status"]:
        print(read(OUTPUT / "status.json"), "active:", running(OUTPUT))
    elif not sys.argv[1:]:
        worker()
    else:
        raise SystemExit("Use --background or --status")
