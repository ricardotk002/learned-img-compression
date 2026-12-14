"""Paired image bootstrap and rate coverage for the equal-control Δ ablation."""

import argparse

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from balle2018.analysis import bd_rate, frontier
from variable_rate.calibration import TARGETS
from variable_rate.experiments.evaluate_delta import FIXED, LEVELS, MANIFESTS, OUTPUT
from variable_rate.experiments.run_final_experiments import read

FULL, COND, QUANT = "variable", "conditioning-only", "quantization-only"


def paired_bd(test, anchor, draws=1000, seed=42):
    """Resample the same images for both curves, then rebuild both mean frontiers."""
    def arrays(frame):
        rates = frame.pivot(index="image", columns=["quality", "delta"], values="file_bpp")
        psnr = frame.pivot(index="image", columns=["quality", "delta"], values="psnr")
        values = np.stack([rates, psnr], axis=-1)
        if not np.isfinite(values).all():
            raise ValueError("Incomplete operating points")
        return rates.index, values

    images, a = arrays(anchor)
    other, b = arrays(test)
    if not images.equals(other):
        raise ValueError("Pairing requires identical images")

    def compute(x, y):
        return bd_rate(*x.mean(axis=0).T, *y.mean(axis=0).T)

    try:
        result = compute(a, b)
    except ValueError as exc:
        return {"unavailable": str(exc)}
    rng = np.random.default_rng(seed)
    changes = []
    for idx in rng.integers(len(images), size=(draws, len(images))):
        try:
            changes.append(compute(a[idx], b[idx])["bd_rate_percent"])
        except ValueError:
            # A resample may lose overlap or have fewer than four usable points.
            continue
    result.update(images=len(images), draws=draws, valid=len(changes), seed=seed)
    if len(changes) >= 0.95 * draws:
        lo, hi = np.percentile(changes, [2.5, 97.5])
        result.update(low_95=lo, high_95=hi)
    return result


def coverage(frame, targets=TARGETS):
    """A target in a quality's measured span need not have a close grid file."""
    rates = frame.pivot(index="image", columns=["quality", "delta"], values="file_bpp")
    ranges = frame.groupby(["image", "quality"]).file_bpp.agg(["min", "max"])
    for target in targets:
        inside = (ranges["min"] <= target) & (target <= ranges["max"])
        errors = (rates - target).abs() * 100 / target
        error = errors.min(axis=1)
        native = errors.xs(1.0, axis=1, level="delta").min(axis=1)
        yield {"target_bpp": target, "images": len(rates),
               "bracketed": int(inside.groupby(level="image").any().sum()),
               "grid_within_5pct": int((error <= 5).sum()), "grid_mape": error.mean(),
               "delta1_within_5pct": int((native <= 5).sum()), "delta1_mape": native.mean()}


def analyze(folder):
    plan = read(folder / "plan.json")
    frame = pd.read_csv(folder / "per_image.csv")
    if (frame.image.nunique() != plan["images"] or
            not frame.checkpoint_sha256.eq(frame.run.map(plan["checkpoints"])).all()):
        raise ValueError("Unexpected inputs for the ablation")
    points = frame.groupby(["run", "quality", "delta"], as_index=False)[
        ["file_bpp", "psnr", "ms_ssim"]].mean()
    points.to_csv(folder / "summary.csv", index=False)
    models = {name: frame[frame.run == name] for name in LEVELS}
    for name in (FULL, COND):
        models[f"{name}:d1"] = models[name][models[name].delta == 1]
        for q in range(4):
            models[f"{name}:q{q}"] = models[name][models[name].quality == q]
    pairs = [(FULL, COND), (QUANT, FIXED), (FULL, QUANT), (f"{FULL}:d1", f"{COND}:d1"),
             (FULL, f"{FULL}:d1"), (COND, f"{COND}:d1")]
    pairs.extend((f"{FULL}:q{q}", f"{COND}:q{q}") for q in range(4))
    comparisons = pd.DataFrame([
        {"test": test, "anchor": anchor, **paired_bd(models[test], models[anchor])}
        for test, anchor in pairs])
    comparisons.to_csv(folder / "bd-rate.csv", index=False)
    print(folder.name, comparisons.round(3).to_string(index=False), sep="\n")
    spans = [{"run": run, **row} for run in LEVELS for row in coverage(models[run])]
    pd.DataFrame(spans).to_csv(folder / "coverage.csv", index=False)
    # Interpolate mean curves only. These are not per-image target-search outcomes.
    curves = []
    for name, group in points.groupby("run"):
        for metric in ("psnr", "ms_ssim"):
            f = frontier(group.file_bpp, group[metric])
            if len(f) < 2:
                continue
            curve = PchipInterpolator(np.log(f[:, 0]), f[:, 1], extrapolate=False)
            for target in TARGETS:
                if f[0, 0] <= target <= f[-1, 0]:
                    curves.append({"run": name, "bpp": target, "metric": metric,
                                   "interpolated": float(curve(np.log(target)))})
    pd.DataFrame(curves).to_csv(folder / "interpolated.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="+", choices=MANIFESTS)
    for dataset in parser.parse_args().datasets:
        analyze(OUTPUT / dataset)
