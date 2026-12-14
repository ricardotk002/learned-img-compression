"""Match the fixed λ=0.0067 files, holding the learned quality's λ constant."""

import argparse
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image

from balle2018 import classical
from balle2018.codec import Codec
from balle2018.data import read_image
from balle2018.metrics import image_metrics
from variable_rate.experiments.evaluate_delta import FINAL, FIXED, LEVELS, OUTPUT, ROOT, inputs
from variable_rate.experiments.run_final_experiments import publish, read, worker_lock
from variable_rate.search_cache import SearchCodec


def paired_differences(matches, anchors, extra_pairs=()):
    """Resample matched images rather than treating the two codecs as independent."""
    rng = np.random.default_rng(42)
    samples = rng.integers(len(anchors), size=(10000, len(anchors)))
    rows = []
    for metric in ("psnr", "ms_ssim"):
        table = matches.pivot(index="image", columns="method", values=metric)
        table[FIXED] = anchors[metric]
        if len(table) != len(anchors) or table.isna().any().any():
            raise ValueError("Incomplete matched pairs")
        pairs = [(method, FIXED) for method in table.columns if method != FIXED]
        for test, reference in pairs + [("conditioning-only", "variable"), *extra_pairs]:
            diff = (table[test] - table[reference]).to_numpy()
            lo, hi = np.percentile(diff[samples].mean(axis=1), [2.5, 97.5])
            rows.append({"test": test, "reference": reference, "metric": metric,
                         "images": len(diff), "wins": (diff > 0).sum(), "difference": diff.mean(),
                         "low_95": lo, "high_95": hi})
    return pd.DataFrame(rows)


def learned_match(codec, x, target):
    """Only vary Δ; the candidate byte counts alone select the reconstruction."""
    q = codec.checkpoint["config"]["lambdas"].index(0.0067)
    result = SearchCodec(codec, x).search(x, 8 * target / x.shape[-2:].numel(), qualities=[q])
    blob = result["blob"]
    if blob != codec.encode(x, q, result["delta"])[0]:
        raise ValueError("Search file failed verification")
    decoded, _ = codec.decode(blob)
    return blob, decoded, dict(quality=q, delta=result["delta"],
                               outside_tested_range=result["outside_tested_range"])


def summarize_matches(output, matches, anchors, extra_pairs=()):
    matches["abs_error_percent"] = matches.error_percent.abs()
    matches["over_2_percent"] = matches.abs_error_percent > 2
    matches["psnr_difference"] = matches.psnr - matches.anchor_psnr
    matches["ms_ssim_difference"] = matches.ms_ssim - matches.anchor_ms_ssim
    matches.to_csv(output / "per_image.csv", index=False)
    paired_differences(matches, anchors, extra_pairs).to_csv(output / "paired.csv", index=False)
    summary = matches.groupby("method").agg(
        images=("image", "size"), file_bpp=("file_bpp", "mean"), psnr=("psnr", "mean"),
        ms_ssim=("ms_ssim", "mean"), mean_abs_error_percent=("abs_error_percent", "mean"),
        over_2_percent=("over_2_percent", "sum"), psnr_difference=("psnr_difference", "mean"),
        ms_ssim_difference=("ms_ssim_difference", "mean"))
    summary.loc[FIXED] = {"images": len(anchors), "mean_abs_error_percent": 0,
                          "over_2_percent": 0, "psnr_difference": 0, "ms_ssim_difference": 0,
                          **anchors[["file_bpp", "psnr", "ms_ssim"]].mean().to_dict()}
    summary.to_csv(output / "summary.csv")
    print(summary.to_string())


def match(dataset):
    files, plan = inputs(dataset)
    folder = OUTPUT / dataset
    if plan != read(folder / "plan.json"):
        raise ValueError("The ablation data or checkpoints changed")
    frame = pd.read_csv(folder / "per_image.csv")
    anchors = frame[(frame.run == FIXED) & (frame.delta == 1)].set_index("image")
    if (not anchors.index.is_unique or set(anchors.index) != set(map(str, files)) or
            not anchors.checkpoint_sha256.eq(plan["checkpoints"][FIXED]).all()):
        raise ValueError("Expected one verified anchor per image")
    output = folder / "matched"
    output.mkdir(exist_ok=True)
    with worker_lock(output):
        models = {run: Codec(FINAL / run / "best.pt") for run in LEVELS if run != FIXED}
        rows = []
        for i, path in enumerate(files):
            part = output / f"{i:04d}.json"
            if part.exists():
                rows.extend(read(part))
                continue
            anchor = anchors.loc[str(path)]
            x = read_image(path).unsqueeze(0)
            pixels = x.shape[-2:].numel()
            target = int(anchor.file_bytes)
            matched = []

            def record(method, blob, decoded, **settings):
                matched.append({"image": str(path), "method": method, "target_bytes": target,
                                "file_bytes": len(blob), "file_bpp": 8 * len(blob) / pixels,
                                "error_percent": 100 * (len(blob) / target - 1),
                                "anchor_psnr": float(anchor.psnr),
                                "anchor_ms_ssim": float(anchor.ms_ssim), **settings,
                                **image_metrics(x, decoded)})

            for name, codec in models.items():
                blob, decoded, settings = learned_match(codec, x, target)
                record(name, blob, decoded, **settings)
            image = Image.fromarray(x[0].permute(1, 2, 0).mul(255).round().byte().numpy())
            for method in classical.SWEEPS:
                setting, _ = classical.match(image, method, target)
                blob = classical.encode(image, method, setting)
                rgb = torch.from_numpy(np.array(classical.decode(blob)))
                record(method, blob, rgb.permute(2, 0, 1)[None].float() / 255, setting=setting)
            publish(part, matched)
            rows.extend(matched)
            print(f"{dataset}: {i + 1}/{len(files)}", flush=True)
        summarize_matches(output, pd.DataFrame(rows), anchors)


if __name__ == "__main__":
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["kodak", "tecnick"])
    torch.set_num_threads(4)
    match(parser.parse_args().dataset)
