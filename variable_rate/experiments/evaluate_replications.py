"""Evaluate the preselected seed-42 codec now, then drain verified training jobs on CPU."""

import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch

from balle2018.codec import Codec
from balle2018.data import read_image
from balle2018.metrics import image_metrics
from balle2018.runtime import ROOT, sha256
from variable_rate.calibration import GRID, TARGETS, calibration_table, compare
from variable_rate.experiments.evaluate_delta import FIXED, MANIFESTS, inputs, measure
from variable_rate.experiments.evaluate_delta import OUTPUT as DELTA
from variable_rate.experiments.match_delta import learned_match, summarize_matches
from variable_rate.experiments.run_final_experiments import (
    launch,
    publish,
    read,
    running,
    worker_lock,
)
from variable_rate.experiments.run_replications import RESULTS, TRAIN, stamp, status
from variable_rate.rate_control import diagnose

PRIMARY = "anchored-cosine"
CHECKPOINT = ROOT / "variable_rate/runs/improvements" / PRIMARY / "best.pt"
IMPROVEMENTS = ROOT / "variable_rate/results/improvements"
TESTS = ("kodak", "tecnick")


def check_sweep(frame, files, name, digest):
    keys = ["image", "quality", "delta"]
    expected = {(str(p), q, d) for p in files for q in range(4) for d in GRID}
    if (len(frame) != len(expected) or not frame.run.eq(name).all()
            or set(frame[keys].itertuples(index=False, name=None)) != expected
            or not frame.checkpoint_sha256.eq(digest).all()
            or not np.isfinite(frame[["file_bpp", "psnr", "ms_ssim"]]).all().all()
            or (frame.file_bytes <= 0).any()):
        raise ValueError(f"Expected complete, verified 20-point measurements for {name}")


def bind(folder, plan):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "plan.json"
    if path.exists() and read(path) != plan:
        raise ValueError(f"Evaluation inputs changed: {folder}")
    publish(path, plan)


def validation_table(files, digest):
    data = pd.read_csv(IMPROVEMENTS / "validation/per_image.csv", float_precision="round_trip")
    frame = data[data.run == PRIMARY]
    check_sweep(frame, files, PRIMARY, digest)
    return calibration_table(frame.rename(columns={"file_bpp": "bpp"}), digest,
                             sha256(MANIFESTS["validation"]))


def matched(codec, dataset, files, path, progress):
    """Reuse classical and original codec rows only at identical per-image byte targets."""
    path.mkdir(exist_ok=True)
    source = DELTA / dataset
    data = pd.read_csv(source / "per_image.csv", float_precision="round_trip")
    anchors = data[(data.run == FIXED) & (data.delta == 1)].set_index("image")
    old = pd.read_csv(source / "matched/per_image.csv", float_precision="round_trip")
    if (not anchors.index.is_unique or set(anchors.index) != set(map(str, files)) or
            not anchors.checkpoint_sha256.eq(read(source / "plan.json")["checkpoints"][FIXED]).all()
            or not old.target_bytes.eq(old.image.map(anchors.file_bytes)).all()):
        raise ValueError("Matched classical targets differ from fixed files")
    rows = []
    for i, image in enumerate(files):
        part = path / f"{i:04d}.json"
        anchor = anchors.loc[str(image)]
        target = int(anchor.file_bytes)
        if not part.exists():
            progress(i + 1, len(files))
            x = read_image(image).unsqueeze(0)
            blob, decoded, settings = learned_match(codec, x, target)
            publish(part, {"image": str(image), "method": PRIMARY, "target_bytes": target,
                           "file_bytes": len(blob), "file_bpp": 8 * len(blob) / x.shape[-2:].numel(),
                           "error_percent": 100 * (len(blob) / target - 1),
                           "anchor_psnr": float(anchor.psnr), "anchor_ms_ssim": float(anchor.ms_ssim),
                           "checkpoint_sha256": codec.checkpoint_hash, **settings,
                           **image_metrics(x, decoded)})
        row = read(part)
        if (row["image"] != str(image) or row["target_bytes"] != target
                or row["checkpoint_sha256"] != codec.checkpoint_hash):
            raise ValueError(f"Stale matched file: {part}")
        rows.append(row)
    pairs = [(PRIMARY, name) for name in ("JPEG", "JPEG2000", "variable", "conditioning-only")]
    summarize_matches(path, pd.concat([old, pd.DataFrame(rows)], ignore_index=True), anchors, pairs)
    publish(path / "completed.json", {"images": len(files), "checkpoint": codec.checkpoint_hash})


def primary(datasets, digest, update):
    folder = RESULTS / "primary"
    folder.mkdir(exist_ok=True)
    table = validation_table(datasets["validation"], digest)
    publish(folder / "calibration.json", table)
    codec = Codec(CHECKPOINT)
    if codec.checkpoint["manifest_hashes"]["val_manifest"] != table["validation_sha256"]:
        raise ValueError("Calibration split differs from the selected checkpoint")
    for ds in TESTS:
        dest = folder / ds
        dest.mkdir(exist_ok=True)
        if not (dest / "matched/completed.json").exists():
            matched(codec, ds, datasets[ds], dest / "matched",
                    lambda i, n: update(f"{ds}: matching {PRIMARY} {i}/{n}"))
    for ds in TESTS:
        dest = folder / ds / "targets"
        if not (dest / "metadata.json").exists():
            compare(CHECKPOINT, MANIFESTS[ds], table, dest,
                    progress=lambda i, n: update(f"{ds}: target searches {PRIMARY} {i}/{n}"))
        data = pd.read_csv(dest / "targets-per-image.csv")
        expected = {(str(p), t, s) for p in datasets[ds] for t in TARGETS
                    for s in ("grid", "calibrated", "refined")}
        keys = data[["image", "target_bpp", "strategy"]]
        if len(data) != len(expected) or set(keys.itertuples(index=False, name=None)) != expected:
            raise ValueError(f"Incomplete target searches: {ds}")
    publish(folder / "completed.json", {"checkpoint": digest, "method": PRIMARY})


def sweep(name, datasets, update):
    receipt = read(TRAIN / name / "ready.json")
    digest = sha256(TRAIN / name / "best.pt")
    if (digest != receipt["checkpoint_sha256"] or receipt["files"] != 20 or
            receipt["maximum_absolute_difference"] > 1e-6):
        raise ValueError(f"Unverified model: {name}")
    folder = RESULTS / name
    bind(folder, {"checkpoint": digest, "grid": list(GRID), "training": sha256(TRAIN / "plan.json")})
    settings = [(name, q, d) for q in range(4) for d in GRID]
    counts = {}
    for ds, files in datasets.items():
        update(f"{name}: {ds}")
        dest = folder / ds
        dest.mkdir(exist_ok=True)
        frame = measure(dest / "images", files, settings, {name: digest}, training=TRAIN,
                        reuse=True, progress=lambda i, n: update(f"{name}: {ds} {i}/{n}"))
        check_sweep(frame, files, name, digest)
        frame.to_csv(dest / "per_image.csv", index=False)
        frame.groupby(["quality", "delta"])[["file_bpp", "psnr", "ms_ssim"]].mean().to_csv(
            dest / "summary.csv")
        publish(dest / "rate-control.json", diagnose(frame))
        counts[ds] = len(frame)
    publish(folder / "completed.json", {"checkpoint": digest, "measurements": counts})


def refresh(deadline):
    # A failed publication must not block later measurements. Retry at the next milestone.
    for module in ("variable_rate.experiments.analyze_replications", "variable_rate.figures"):
        try:
            subprocess.run([sys.executable, "-m", module], cwd=ROOT, check=True,
                           timeout=max(1, deadline - time.time()))
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            print(f"Refresh failed: {exc}", flush=True)
            return False
    return True


def worker():
    request = RESULTS / "stop.request"
    spec = read(TRAIN / "plan.json")
    deadline = spec["deadline"]

    def report(stage):
        publish(RESULTS / "status.json", {"pid": os.getpid(), "stage": stage, "updated": stamp()})

    def update(stage):
        if request.exists() or time.time() >= deadline - 600:
            raise InterruptedError
        report(stage)

    with worker_lock(RESULTS):
        request.unlink(missing_ok=True)
        try:
            update("verifying evaluation inputs")
            torch.set_num_threads(4)
            subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])
            digest = sha256(CHECKPOINT)
            if digest != read(CHECKPOINT.parent / "coding-verification.json")["checkpoint_sha256"]:
                raise ValueError("Unverified primary checkpoint")
            datasets, plans = {}, {}
            for ds in MANIFESTS:
                datasets[ds], plans[ds] = inputs(ds)
                if plans[ds] != read(DELTA / ds / "plan.json"):
                    raise ValueError(f"Reference input changed: {ds}")
            sources = [TRAIN / "plan.json", IMPROVEMENTS / "validation/per_image.csv"]
            sources += [DELTA / ds / p for ds in TESTS
                        for p in ("per_image.csv", "matched/per_image.csv")]
            bind(RESULTS, {"primary": digest, "datasets": plans, "targets": list(TARGETS),
                           "sources": {str(p.relative_to(ROOT)): sha256(p) for p in sources}})
            if not (RESULTS / "primary/completed.json").exists():
                primary(datasets, digest, update)
            dirty = True
            while True:
                update("checking verified checkpoints")
                training = read(TRAIN / "status.json")
                pending = [n for n in spec["jobs"] if (TRAIN / n / "ready.json").exists()
                           and not (RESULTS / n / "completed.json").exists()]
                if pending:
                    sweep(pending[0], datasets, update)
                    dirty = True
                    continue
                if dirty:
                    update("refreshing paired analyses and figures")
                    published = refresh(deadline)
                    dirty = False
                if training["stage"] in ("completed", "cutoff", "paused", "failed"):
                    outcome = training["stage"]
                    if not published:
                        outcome += " (refresh failed; see log)"
                    report(outcome)
                    return
                if not running(TRAIN):
                    raise RuntimeError("Training interrupted. Restart training and evaluation.")
                update("waiting for next verified checkpoint")
                time.sleep(20)
        except InterruptedError:
            report("paused" if request.exists() else "cutoff")
            if not request.exists() and time.time() < deadline:
                refresh(deadline)
        except BaseException as exc:
            report(f"failed: {exc!r}")
            raise


if __name__ == "__main__":
    os.chdir(ROOT)
    if sys.argv[1:] == ["--status"]:
        status()
    elif sys.argv[1:] == ["--background"]:
        RESULTS.mkdir(exist_ok=True)
        launch(RESULTS, __file__)
    elif not sys.argv[1:]:
        RESULTS.mkdir(exist_ok=True)
        worker()
    else:
        raise SystemExit("Use --background or --status")
