"""Full-file JPEG/JP2 benchmarks and per-image matching to measured learned file sizes."""

import argparse
import io
import json
import statistics
import time
from pathlib import Path

import numpy as np
import pandas as pd
import PIL
import torch
from PIL import Image, features

from balle2018.data import read_image, read_manifest
from balle2018.metrics import image_metrics
from balle2018.runtime import (
    environment,
    input_path,
    output_path,
    portable_path,
    recorded_path,
    sha256,
    write_json,
)

SWEEPS = {"JPEG": (3, 5, 10, 15, 25, 40, 60, 80),
          "JPEG2000": (200, 150, 100, 75, 50, 35, 25, 15)}


def encode(image, method, setting):
    buffer = io.BytesIO()
    if method == "JPEG":
        image.save(buffer, format="JPEG", quality=int(setting), subsampling=2, optimize=True)
    elif method == "JPEG2000":
        image.save(buffer, format="JPEG2000", irreversible=True, mct=1,
                   quality_mode="rates", quality_layers=[float(setting)])
    else:
        raise ValueError(f"Unsupported codec: {method}")
    return buffer.getvalue()


def decode(blob):
    with Image.open(io.BytesIO(blob)) as im:
        return im.convert("RGB")  # force decoding inside the timed interval


def match(image, method, target):
    """Closest tested setting by bytes alone. No reference distortion in the search."""
    if target <= 0:
        raise ValueError("Target byte count must be positive")
    candidates = {}

    def probe(setting):
        if setting not in candidates:
            candidates[setting] = len(encode(image, method, setting))
        return candidates[setting]

    if method == "JPEG":
        low, high = 1, 100
        while low <= high:
            mid = (low + high) // 2
            if probe(mid) < target:
                low = mid + 1
            else:
                high = mid - 1
        # Optimized Huffman coding can produce small local non-monotonicities.
        for quality in range(max(1, low - 2), min(100, low + 2) + 1):
            probe(quality)
    else:
        # OpenJPEG targets a compression ratio; refine against *container* bytes.
        ratio = max(1.0, 3 * image.width * image.height / target)
        for _ in range(6):
            size = probe(ratio)
            if abs(size - target) <= 0.002 * target:
                break
            ratio = min(4096.0, max(1.0, ratio * size / target))
            if ratio in candidates:
                break
    return min(candidates, key=lambda value: abs(candidates[value] - target)), len(candidates)


def anchors(path, files, manifest):
    frame = pd.read_csv(path)
    metadata = Path(path).with_name("summary.json")
    if metadata.exists() and json.loads(metadata.read_text())["metadata"]["manifest_sha256"] != sha256(manifest):
        raise ValueError("Anchor and evaluation manifests differ")
    keys = ["method", "checkpoint_sha256", "quality", "delta"]
    for i, (_, group) in enumerate(frame.groupby(keys, sort=False, dropna=False)):
        rows = {recorded_path(row.image).resolve(): row for row in group.itertuples()}
        if set(rows) != set(files) or len(rows) != len(group):
            raise ValueError("Expected one anchor row for each evaluation image")
        yield i, rows


@torch.no_grad()
def benchmark(manifest, output, match_csv=None, repeats=3, threads=4, save=False):
    if repeats < 1 or threads < 1:
        raise ValueError("Threads and repeats must be positive")
    if not all(features.check(c) for c in ("jpg", "jpg_2000")):
        raise RuntimeError("Pillow requires both JPEG and JPEG2000 support")
    torch.set_num_threads(threads)
    output = Path(output)
    files = read_manifest(manifest)
    targets = list(anchors(match_csv, files, manifest)) if match_csv else None
    if targets == []:
        raise ValueError("Empty anchor CSV")
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, path in enumerate(files):
        x = read_image(path).unsqueeze(0)
        image = Image.fromarray(x[0].permute(1, 2, 0).mul(255).round().byte().numpy())
        pixels = image.width * image.height
        for method, settings in SWEEPS.items():
            if index == 0:
                decode(encode(image, method, settings[0]))
            for point, entry in (targets if targets else enumerate(settings)):
                info = {}
                if targets:
                    anchor = entry[path]
                    if (anchor.width, anchor.height) != image.size:
                        raise ValueError(f"Wrong anchor dimensions: {path}")
                    start = time.perf_counter()
                    setting, probes = match(image, method, anchor.file_bytes)
                    info = {"search_seconds": time.perf_counter() - start, "probes": probes,
                            "anchor": anchor.method, "anchor_sha256": anchor.checkpoint_sha256,
                            "anchor_quality": anchor.quality, "anchor_delta": anchor.delta,
                            "target_bytes": int(anchor.file_bytes), "anchor_psnr": anchor.psnr,
                            "anchor_ms_ssim": anchor.ms_ssim}
                else:
                    setting = entry
                enc, dec = [], []
                for _ in range(repeats):
                    start = time.perf_counter()
                    blob = encode(image, method, setting)
                    middle = time.perf_counter()
                    reconstructed = decode(blob)
                    end = time.perf_counter()
                    enc.append(middle - start)
                    dec.append(end - middle)
                if targets:
                    info["error_percent"] = 100 * (len(blob) / info["target_bytes"] - 1)
                y = torch.from_numpy(np.array(reconstructed)).permute(2, 0, 1)[None].float() / 255
                rows.append({"method": method, "image": portable_path(path), "point": point,
                             "setting": setting, "file_bytes": len(blob), "width": image.width,
                             "height": image.height, "file_bpp": len(blob) * 8 / pixels,
                             "encode_seconds": statistics.median(enc),
                             "decode_seconds": statistics.median(dec), **info, **image_metrics(x, y)})
                if save:
                    folder = output / method / str(point)
                    folder.mkdir(parents=True, exist_ok=True)
                    suffix = "jpg" if method == "JPEG" else "jp2"
                    (folder / f"{index:04d}-{path.stem}.{suffix}").write_bytes(blob)
        print(f"Classical: {index + 1}/{len(files)} {path.name}", flush=True)

    frame = pd.DataFrame(rows)
    group = frame.groupby(["method", "point"], sort=False)
    metrics = ["file_bpp", "psnr", "ms_ssim", "encode_seconds", "decode_seconds"]
    summary = group[metrics].mean()
    summary["images"] = group.size()
    if targets:
        for col in ("anchor", "anchor_sha256", "anchor_quality", "anchor_delta"):
            summary[col] = group[col].first()
        summary["mean_abs_error_percent"] = group.error_percent.apply(lambda s: s.abs().mean())
        summary["max_abs_error_percent"] = group.error_percent.apply(lambda s: s.abs().max())
        summary["over_2_percent"] = group.error_percent.apply(lambda s: (s.abs() > 2).sum())
        summary["mean_search_seconds"] = group.search_seconds.mean()
    else:
        summary["setting"] = group.setting.first()
    summary = summary.reset_index()
    frame.to_csv(output / "per_image.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    write_json(output / "summary.json", {
        "metadata": {**environment(), "manifest_sha256": sha256(manifest),
                     "anchor_sha256": sha256(match_csv) if match_csv else None,
                     "pillow": PIL.__version__, "jpeg": features.version("jpg"),
                     "libjpeg_turbo": features.version("libjpeg_turbo"),
                     "openjpeg": features.version("jpg_2000"), "device": "cpu",
                     "metric_threads": threads, "timing_repeats": repeats,
                     "settings": "JPEG 4:2:0 optimized Huffman; JP2 irreversible, MCT, one layer",
                     "timing": "Median PIL in-memory operations; excludes search, disk and metrics",
                     "rate": "Mean per-image whole-file bpp; distortion on decoded RGB"},
        "points": json.loads(summary.to_json(orient="records", double_precision=15))})
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--match-csv", help="Learned per_image.csv; omit for independent sweeps")
    parser.add_argument("--timing-repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--save", action="store_true", help="Save compressed JPG and JP2 files")
    args = parser.parse_args()
    destination = output_path(args.output, "baseline", "results/classical")
    anchors_csv = input_path(args.match_csv) if args.match_csv else None
    print(benchmark(input_path(args.manifest), destination, anchors_csv,
                    args.timing_repeats, args.threads, args.save).to_string(index=False))
