"""Experiment definitions, data provenance and validation-only training diagnostics."""

import json
import math
from pathlib import Path

import torch

from balle2018.codec import Codec
from balle2018.data import pad_image, read_image, read_manifest, save_image
from balle2018.runtime import (
    ROOT,
    choose_device,
    load_checkpoint,
    portable_path,
    sha256,
    write_json,
)
from balle2018.train import check_config
from variable_rate.experiments import crop_path, run_dir

MANIFESTS = Path("balle2018/data/manifests/div2k-pilot")
LAMBDAS = (0.0018, 0.0035, 0.0067, 0.013)
DELTAS = (0.5, 0.75, 1.0, 1.5, 2.0)


def experiments():
    configs = ROOT / "variable_rate/configs/final"
    jobs = {name: json.loads((configs / f"{name}.json").read_text())
            for name in ("variable", "conditioning-only", "quantization-only")}
    baseline = json.loads((ROOT / "balle2018/configs/final.json").read_text())
    for value in (0.0067, 0.0018, 0.0035, 0.013):
        name = f"baseline-lambda{value}"
        jobs[name] = {**baseline, "lambdas": [value], "output": portable_path(run_dir(name))}

    for name, cfg in jobs.items():
        check_config(cfg)
        mixed = name in ("variable", "quantization-only")
        conditioned = name in ("variable", "conditioning-only")
        if not (cfg["output"] == portable_path(run_dir(name))
                and cfg["train_manifest"] == str(MANIFESTS / "train.json")
                and cfg["val_manifest"] == str(MANIFESTS / "val-crops.json")
                and cfg["device"] == "mps" and cfg["steps"] == 50000
                and cfg["mixed_start_step"] == (25000 if mixed else None)
                and cfg.get("lr_restart_step") == (None if mixed else 25000)
                and cfg["delta_range"] == ([0.5, 2] if mixed else [1, 1])
                and cfg["model"].get("conditioning", cfg["model"]["type"] == "variable")
                == conditioned
                and (not conditioned or tuple(cfg["lambdas"]) == LAMBDAS)):
            raise ValueError(f"Unexpected final experiment settings: {name}")
    return jobs


def check_data():
    """Verify the original held-out IDs as well as the separate crop paths."""
    choose_device("mps")
    splits = {}
    for split, count in (("train", 760), ("val", 40), ("val-crops", 40), ("kodak", 24)):
        files = read_manifest(MANIFESTS / f"{split}.json")
        if len(files) != count:
            raise ValueError(f"Expected {count} {split} images, got {len(files)}")
        splits[split] = files
    expected = {}
    for dataset in ("div2k-train-hr", "kodak"):
        metadata = json.loads((MANIFESTS / f"{dataset}-metadata.json").read_text())
        expected.update({(MANIFESTS / path).resolve(): digest
                         for path, digest in metadata["files"].items()})
    crops = json.loads((MANIFESTS / "validation-crops-metadata.json").read_text())["images"]
    if ([crop_path(c["source"]) for c in crops] != splits["val"]
            or [crop_path(c["crop"]) for c in crops] != splits["val-crops"]):
        raise ValueError("Validation crop provenance does not match held-out originals")
    expected.update({crop_path(c["crop"]): c["crop_sha256"] for c in crops})
    files = [path for paths in splits.values() for path in paths]
    if len(set(files)) != len(files) or set(files) != set(expected):
        raise ValueError("Overlapping or unexpected dataset files")
    for path in files:
        if sha256(path) != expected[path]:
            raise ValueError(f"Image checksum changed: {path}")
    print("MPS available. Verified 760 train, 40 held-out originals, 40 crops, 24 Kodak.",
          flush=True)


def smoke_jobs(root):
    from balle2018.tests.fixtures import make_data

    make_data(root / "data")
    jobs = experiments()
    for name, cfg in jobs.items():
        cfg.update(output=str(root / name), steps=4, batch_size=1, crop_size=64,
                   train_manifest=str(root / "data/train.json"),
                   val_manifest=str(root / "data/val.json"),
                   validate_every=2, save_every=1, log_every=1)
        cfg["model"] = {**cfg["model"], "N": 16, "M": 24}
        if cfg["mixed_start_step"]:
            cfg["mixed_start_step"] = 2
        else:
            cfg["lr_restart_step"] = 2
    return jobs


def plot_curves(output):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 4), layout="constrained")
    train, validation = fig.subplots(1, 2)
    rows = [json.loads(line) for line in (output / "train.jsonl").read_text().splitlines()]
    train.plot([r["step"] for r in rows], [r["loss"] for r in rows], linewidth=0.8)
    train.set(title="Sampled training RD loss", xlabel="Update", yscale="log")
    rows = [json.loads(line) for line in (output / "validation.jsonl").read_text().splitlines()]
    for phase in ("fixed", "mixed"):
        points = [r for r in rows if r["phase"] == phase]
        if points:
            validation.plot([r["step"] for r in points], [r["loss"] for r in points],
                            ".-", label=phase)
    validation.set(title="Phase-specific validation RD loss", xlabel="Update")
    validation.legend()
    fig.savefig(output / "learning-curves.png", dpi=130)


@torch.no_grad()
def preview(model, step, records, output, source):
    x = read_image(source).unsqueeze(0).to(next(model.parameters()).device)
    folder = output / "previews"
    if not (folder / "original.png").exists():
        save_image(x, folder / "original.png")
    for q in sorted({0, model.levels - 1}):
        for delta in sorted({r["delta"] for r in records}):
            image = model(pad_image(x), q, delta)["x_hat"][..., :x.shape[-2], :x.shape[-1]]
            save_image(image, folder / f"{step:06d}-q{q}-d{delta:g}.png")
    plot_curves(output)


@torch.no_grad()
def verify_checkpoint(cfg, *, deltas=None):
    """Check the selected checkpoint and independently reopen files on one validation crop."""
    output = Path(cfg["output"])
    latest = load_checkpoint(output / "latest.pt")
    boundary = cfg["mixed_start_step"]
    fixed = boundary if boundary is not None else cfg["steps"]
    counts = {"fixed": fixed, "mixed": cfg["steps"] - fixed}
    phase = "mixed" if counts["mixed"] else "fixed"
    if (latest["step"] != cfg["steps"] or latest["phase_updates"] != counts
            or latest["config"] != cfg or latest["phase"] != phase):
        raise ValueError(f"Incomplete or incorrect training stages in {output}")
    codec = Codec(output / "best.pt")
    selected = codec.checkpoint
    if (selected["phase"] != phase or selected["config"] != cfg
            or not math.isfinite(selected["best"]) or selected["best"] != latest["best"]):
        raise ValueError(f"Unexpected validation checkpoint in {output}")
    source = read_manifest(cfg["val_manifest"])[0]
    x = read_image(source).unsqueeze(0)
    folder = output / "verification"
    folder.mkdir(exist_ok=True)
    if deltas is None:
        deltas = DELTAS if phase == "mixed" else (1.0,)
    for q in range(codec.model.levels):
        for delta in deltas:
            blob, _ = codec.encode(x, q, delta)
            (folder / f"q{q}-d{delta:g}.lic").write_bytes(blob)
    decoder = Codec(output / "best.pt")
    maximum = 0.0
    for q in range(codec.model.levels):
        for delta in deltas:
            restored, _ = decoder.decode((folder / f"q{q}-d{delta:g}.lic").read_bytes())
            expected = codec.model(pad_image(x), q, delta)["x_hat"]
            expected = expected[..., :x.shape[-2], :x.shape[-1]].clamp(0, 1)
            torch.testing.assert_close(restored, expected, rtol=0, atol=1e-6)
            maximum = max(maximum, (restored - expected).abs().max().item())
    plot_curves(output)
    result = {"checkpoint_sha256": codec.checkpoint_hash, "selected_step": selected["step"],
              "phase": phase, "validation_image": source.name, "phase_updates": counts,
              "quality_updates": latest["quality_updates"], "training_seconds":
              latest["training_elapsed_seconds"], "files": codec.model.levels * len(deltas),
              "maximum_absolute_difference": maximum}
    # Bind continuations to this run's actual parents, including the 50k endpoint.
    result["latest_sha256"] = sha256(output / "latest.pt")
    if (output / "stage1.pt").is_file():
        result["stage1_sha256"] = sha256(output / "stage1.pt")
    write_json(output / "coding-verification.json", result)
    return result
