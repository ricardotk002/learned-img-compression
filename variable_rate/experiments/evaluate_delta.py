"""Score mixed vs fixed-Δ training with identical inference controls, on CPU."""

import argparse
import os
from pathlib import Path

import pandas as pd
import torch

from balle2018.codec import Codec
from balle2018.data import read_image, read_manifest
from balle2018.metrics import image_metrics
from balle2018.runtime import ROOT, environment, portable_path, sha256
from variable_rate.calibration import GRID
from variable_rate.experiments import FINAL, crop_path, run_dir
from variable_rate.experiments.run_final_experiments import publish, read, worker_lock
from variable_rate.search_cache import SearchCodec

SPLITS = Path("balle2018/data/manifests/div2k-pilot")
MANIFESTS = {"validation": SPLITS / "val-crops.json", "kodak": SPLITS / "kodak.json",
             "tecnick": Path("balle2018/data/manifests/tecnick.json")}
FIXED = "baseline-lambda0.0067"
LEVELS = {"variable": 4, "conditioning-only": 4, "quantization-only": 1, FIXED: 1}
OUTPUT = ROOT / "variable_rate/results/delta-ablation"


def controls(extra):
    """The primary evaluation has 30 of these 50 controls on each test image."""
    return [(run, q, d) for run, levels in LEVELS.items() for q in range(levels) for d in GRID
            if ((run in ("conditioning-only", FIXED)) and d != 1) == extra]


def inputs(dataset):
    manifest = MANIFESTS[dataset]
    files = read_manifest(manifest)
    if dataset == "validation":
        crops = read(SPLITS / "validation-crops-metadata.json")["images"]
        hashes = {crop_path(c["crop"]): c["crop_sha256"] for c in crops}
    else:
        metadata = read(manifest.with_name(f"{dataset}-metadata.json"))
        hashes = {(manifest.parent / path).resolve(): h for path, h in metadata["files"].items()}
        if set(files) & set(read_manifest(MANIFESTS["validation"])):
            raise ValueError("Test images overlap validation")
    if set(files) != set(hashes) or any(sha256(p) != hashes[p] for p in files):
        raise ValueError(f"Data changed: {manifest}")
    if set(files) & set(read_manifest(SPLITS / "train.json")):
        raise ValueError("Training images cannot be used for this comparison")
    checkpoints = {}
    for run in LEVELS:
        path = run_dir(run)
        digest = sha256(path / "best.pt")
        if digest != read(path / "coding-verification.json")["checkpoint_sha256"]:
            raise ValueError(f"Unverified checkpoint: {run}")
        checkpoints[run] = digest
    plan = {"dataset": dataset, "manifest_sha256": sha256(manifest), "checkpoints": checkpoints,
            "grid": list(GRID), "images": len(files), "environment": environment(),
            "metric": "Total file bpp and clamped decoded RGB; one CPU/rANS pass, no timings"}
    # Match the repository-relative image identifiers written by balle2018.evaluate.
    return [Path(portable_path(path)) for path in files], plan


@torch.no_grad()
def measure(folder, files, settings, checkpoints, *, training=FINAL, reuse=False, progress=None):
    folder.mkdir(exist_ok=True)
    codecs, rows = {}, []
    for i, path in enumerate(files):
        part = folder / f"{i:04d}.json"
        if part.exists():
            rows.extend(read(part))
            continue
        if progress:
            progress(i + 1, len(files))
        x = read_image(path).unsqueeze(0)
        image_rows = []
        encoders = {}
        for run, q, delta in settings:
            if run not in codecs:
                codec = Codec(run_dir(run, training) / "best.pt")
                if (codec.checkpoint_hash != checkpoints[run] or
                        codec.checkpoint["manifest_hashes"]["val_manifest"] !=
                        sha256(MANIFESTS["validation"])):
                    raise ValueError(f"Unexpected model or validation split: {run}")
                codecs[run] = codec
            codec = codecs[run]
            if run not in encoders:
                encoders[run] = SearchCodec(codec, x) if reuse else codec
            blob, _ = encoders[run].encode(x, q, delta)
            if reuse and i == 0 and blob != codec.encode(x, q, delta)[0]:
                raise ValueError(f"Cache mismatch: {run}, {q}, {delta}")
            decoded, _ = codec.decode(blob)
            image_rows.append({"image": str(path), "run": run, "quality": q, "delta": delta,
                               "checkpoint_sha256": codec.checkpoint_hash, "file_bytes": len(blob),
                               "file_bpp": 8 * len(blob) / x.shape[-2:].numel(),
                               **image_metrics(x, decoded)})
        publish(part, image_rows)
        rows.extend(image_rows)
        print(f"{folder.parent.name} {folder.name}: {i + 1}/{len(files)}", flush=True)
    return pd.DataFrame(rows)


def evaluate(dataset, extras_only=False):
    folder = OUTPUT / dataset
    folder.mkdir(parents=True, exist_ok=True)
    with worker_lock(folder):
        files, plan = inputs(dataset)
        if (folder / "plan.json").exists() and read(folder / "plan.json") != plan:
            raise ValueError(f"Experiment inputs changed in {folder}")
        publish(folder / "plan.json", plan)
        extra = measure(folder / "extra", files, controls(True), plan["checkpoints"])
        extra.to_csv(folder / "extra.csv", index=False)
        if extras_only:
            return
        primary = ROOT / "variable_rate/results/final" / dataset / "learned.csv"
        if primary.exists() and dataset != "validation":
            frame = pd.read_csv(primary)
            original = frame.loc[frame.run.isin(LEVELS), extra.columns]
        else:
            original = measure(folder / "original", files, controls(False), plan["checkpoints"])
        frame = pd.concat([original, extra], ignore_index=True)
        keys = ["image", "run", "quality", "delta"]
        expected = {(str(p), *c) for p in files for c in controls(False) + controls(True)}
        if (len(frame) != len(expected) or set(frame[keys].itertuples(index=False, name=None))
                != expected or not frame.checkpoint_sha256.eq(frame.run.map(plan["checkpoints"])).all()):
            raise ValueError("Expected each image/control exactly once with the verified checkpoint")
        frame.sort_values(keys).to_csv(folder / "per_image.csv", index=False)
        print(f"{dataset}: {len(frame)} measurements in {folder}", flush=True)


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=MANIFESTS)
    parser.add_argument("--extras-only", action="store_true",
                        help="Precompute only the 20 controls missing from the primary sweep")
    args = parser.parse_args()
    torch.set_num_threads(4)
    for dataset in args.datasets:
        evaluate(dataset, args.extras_only)


if __name__ == "__main__":
    main()
