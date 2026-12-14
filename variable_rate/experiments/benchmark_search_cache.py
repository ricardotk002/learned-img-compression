"""Pair uncached and cached measured searches on a fixed subset of validation."""

import os
import time

import pandas as pd
import torch

from balle2018.codec import Codec
from balle2018.data import read_image, read_manifest
from balle2018.runtime import ROOT, checkpoint_input_path, environment, sha256, write_json
from variable_rate.calibration import search
from variable_rate.experiments.run_final_experiments import FINAL, read
from variable_rate.search_cache import SearchCodec


def benchmark(output, target=0.30):
    path = FINAL / "variable"
    codec = Codec(path / "best.pt")
    config = codec.checkpoint["config"]
    manifest = checkpoint_input_path(config["val_manifest"], "variable", config)
    if (codec.checkpoint_hash != read(path / "coding-verification.json")["checkpoint_sha256"]
            or sha256(manifest) != codec.checkpoint["manifest_hashes"]["val_manifest"]):
        raise ValueError("Unverified model or validation split")
    files = read_manifest(manifest)[::5]
    warmup = read_image(files[0]).unsqueeze(0)
    codec.encode(warmup)
    SearchCodec(codec, warmup).encode(warmup)
    rows = []
    for i, image in enumerate(files):
        x = read_image(image).unsqueeze(0)
        for strategy in ("grid", "refined"):
            row = {"image": image.name, "strategy": strategy, "target_bpp": target}
            results = {}
            # Alternate order to reduce systematic warm-up/thermal effects.
            for cached in (bool(i % 2), not bool(i % 2)):
                start = time.perf_counter()
                encoder = SearchCodec(codec, x) if cached else codec
                result = (encoder.search(x, target) if strategy == "refined"
                          else search(encoder, x, target))
                elapsed = time.perf_counter() - start
                row["cached_seconds" if cached else "original_seconds"] = elapsed
                results[cached] = result
                if cached:
                    row["transform_passes"] = len(encoder.cache)
                del encoder
            if results[True] != results[False]:
                raise ValueError(f"Search result or file changed: {image}, {strategy}")
            rows.append({**row, "probes": result["probes"], "bpp": result["bpp"],
                         "quality": result["quality"], "delta": result["delta"]})
        print(f"Verified {i + 1}/{len(files)} images", flush=True)
    frame = pd.DataFrame(rows)
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "per_image.csv", index=False)
    summary = frame.groupby("strategy")[["original_seconds", "cached_seconds", "probes",
                                         "transform_passes"]].mean()
    summary["speedup"] = summary.original_seconds / summary.cached_seconds
    summary.to_csv(output / "summary.csv")
    write_json(output / "metadata.json", {
        **environment(), "threads": torch.get_num_threads(), "checkpoint_sha256": codec.checkpoint_hash,
        "validation_sha256": sha256(manifest), "selected_images": "validation[::5]",
        "identical_winners": len(rows), "timing": "One cold search per method after warm-up; "
        "includes every probe, excludes decode and verification. Speedup = ratio of means.",
    })
    print(summary.to_string())


if __name__ == "__main__":
    os.chdir(ROOT)
    torch.set_num_threads(4)
    benchmark(ROOT / "variable_rate/results/search-cache-validation")
