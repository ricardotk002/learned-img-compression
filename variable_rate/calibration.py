"""Compare a preset grid, full measured search and validation-prioritized search."""

import json
import math
import time
from pathlib import Path

import pandas as pd
import torch

from balle2018.analysis import frontier
from balle2018.codec import Codec
from balle2018.data import read_image, read_manifest
from balle2018.metrics import image_metrics
from balle2018.runtime import checkpoint_input_path, portable_path, sha256, write_json
from variable_rate.search_cache import SearchCodec

TARGETS = (0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60)
GRID = (0.5, 0.75, 1.0, 1.5, 2.0)


def calibrate(codec, output):
    """Use only the checkpoint's original validation manifest for the lookup table."""
    checkpoint = codec.checkpoint
    config = checkpoint["config"]
    manifest = checkpoint_input_path(config["val_manifest"], config["model"]["type"], config)
    digest = sha256(manifest)
    if digest != checkpoint["manifest_hashes"]["val_manifest"]:
        raise ValueError("Validation manifest changed")
    rows = []
    for path in read_manifest(manifest):
        x = read_image(path).unsqueeze(0)
        for q in range(codec.model.levels):
            for delta in GRID:
                blob, _ = codec.encode(x, q, delta)
                decoded, _ = codec.decode(blob)
                mse = (decoded - x).square().mean().item()
                rows.append({"quality": q, "delta": delta, "psnr": -10 * math.log10(max(mse, 1e-12)),
                             "bpp": len(blob) * 8 / x.shape[-2:].numel()})
    table = calibration_table(pd.DataFrame(rows), codec.checkpoint_hash, digest)
    write_json(output, table)
    return table


def calibration_table(rows, checkpoint_hash, validation_hash):
    """Rank controls from verified validation measurements (one row per crop and control)."""
    means = rows.groupby(["quality", "delta"], as_index=False)[["psnr", "bpp"]].mean()
    efficient = set(map(tuple, frontier(means.bpp, means.psnr)))
    controls = [{**row, "efficient": (row["bpp"], row["psnr"]) in efficient}
                for row in means.to_dict("records")]
    return {"checkpoint_sha256": checkpoint_hash, "validation_sha256": validation_hash,
            "controls": controls}


def search(codec, image, target, table=None, iterations=8):
    """Without a table test the preset grid. With one, refine the first covering q."""
    if not math.isfinite(target) or target <= 0:
        raise ValueError("Expected positive target rate")
    count, best = 0, None
    minimum, maximum = math.inf, 0

    def probe(q, delta):
        nonlocal count, best, minimum, maximum
        blob, _ = codec.encode(image, q, delta)
        bpp = 8 * len(blob) / image.shape[-2:].numel()
        count += 1
        minimum, maximum = min(minimum, bpp), max(maximum, bpp)
        if best is None or abs(bpp - target) < abs(best["bpp"] - target):
            best = {"blob": blob, "bpp": bpp, "quality": q, "delta": delta}
        return bpp

    if table is None:
        for q in range(codec.model.levels):
            for delta in GRID:
                probe(q, delta)
    else:
        if table["checkpoint_sha256"] != codec.checkpoint_hash:
            raise ValueError("Calibration and model checkpoint differ")
        ranked = sorted(table["controls"], key=lambda r: (
            not r["efficient"], abs(math.log(r["bpp"] / target)), -r["psnr"]))
        for q in dict.fromkeys(r["quality"] for r in ranked):
            left, right = GRID[0], GRID[-1]
            high, low = probe(q, left), probe(q, right)
            if (high - target) * (low - target) > 0:
                continue
            for _ in range(iterations):
                mid = math.sqrt(left * right)
                rate = probe(q, mid)
                if (high - target) * (rate - target) <= 0:
                    right = mid
                else:
                    left, high = mid, rate
            break
    return {**best, "target_bpp": target, "error_bpp": best["bpp"] - target,
            "probes": count, "outside_tested_range": not minimum <= target <= maximum}


def compare(checkpoint, manifest, table, output, targets=TARGETS, progress=None):
    codec = Codec(checkpoint)
    files = read_manifest(manifest)
    config = codec.checkpoint["config"]
    for key in ("val_manifest", "train_manifest"):
        source = checkpoint_input_path(config[key], config["model"]["type"], config)
        if set(files) & set(read_manifest(source)):
            raise ValueError(f"Test files overlap {key}")
    output = Path(output)
    parts = output / "images"
    parts.mkdir(parents=True, exist_ok=True)
    identity = {"checkpoint_sha256": codec.checkpoint_hash, "manifest_sha256": sha256(manifest),
                "calibration": table, "targets": list(targets), "threads": torch.get_num_threads(),
                "encoder": "per-request quality cache; winner verified by uncached encode"}
    if (output / "plan.json").exists() and json.loads((output / "plan.json").read_text()) != identity:
        raise ValueError("Existing searches used different inputs")
    write_json(output / "plan.json", identity)
    rows = []
    warmed = False
    for index, path in enumerate(files):
        part = parts / f"{index:04d}.json"
        if part.exists():
            rows.extend(json.loads(part.read_text()))
            continue
        if progress:
            progress(index + 1, len(files))
        image_rows = []
        x = read_image(path).unsqueeze(0)
        if not warmed:
            codec.encode(x)
            warmed = True
        for target in targets:
            for strategy in ("grid", "refined", "calibrated"):
                start = time.perf_counter()
                # Include all feature extraction and start cold for every strategy/target.
                encoder = SearchCodec(codec, x)
                if strategy == "refined":
                    result = encoder.search(x, target)
                else:
                    result = search(encoder, x, target, table if strategy == "calibrated" else None)
                elapsed = time.perf_counter() - start
                result["transform_passes"] = len(encoder.cache)
                del encoder
                blob = result.pop("blob")
                reference, _ = codec.encode(x, result["quality"], result["delta"])
                if blob != reference:
                    raise ValueError(f"Cached bitstream differs from reference: {path}, {strategy}")
                decoded, _ = codec.decode(blob)
                error = abs(result["error_bpp"])
                image_rows.append({"image": portable_path(path), "strategy": strategy, **result,
                                   "search_seconds": elapsed, "absolute_error_bpp": error,
                                   "absolute_error_percent": 100 * error / target,
                                   **image_metrics(x, decoded)})
        write_json(part.with_suffix(".tmp"), image_rows)
        part.with_suffix(".tmp").replace(part)
        rows.extend(image_rows)
        print(f"Target searches: {index + 1}/{len(files)}", flush=True)
    frame = pd.DataFrame(rows)
    for bound in (1, 5, 10):
        frame[f"within_{bound}_percent"] = 100 * (frame.absolute_error_percent <= bound)
    frame.to_csv(output / "targets-per-image.csv", index=False)
    summaries = []
    for (strategy, target), group in frame.groupby(["strategy", "target_bpp"]):
        reachable = group[~group.outside_tested_range]
        metrics = ["absolute_error_bpp", "absolute_error_percent", "bpp", "psnr", "ms_ssim",
                   "probes", "transform_passes", "search_seconds", "within_1_percent",
                   "within_5_percent", "within_10_percent"]
        summaries.append({"strategy": strategy, "target_bpp": target, "images": len(group),
                          "outside_tested_range": len(group) - len(reachable),
                          "reachable_mape": reachable.absolute_error_percent.mean(),
                          **group[metrics].mean().to_dict()})
    pd.DataFrame(summaries).to_csv(output / "targets-summary.csv", index=False)
    write_json(output / "metadata.json", {**identity,
               "timing": "Includes cold cache creation and all probes; excludes reference "
                         "verification, decoding and metrics"})
