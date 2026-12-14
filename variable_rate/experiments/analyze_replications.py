"""Within-seed contrasts, across-seed dispersion, and the separate fixed-model reference."""

import hashlib
import os

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator

from balle2018.analysis import frontier
from variable_rate.experiments.analyze_delta import coverage, paired_bd
from variable_rate.experiments.evaluate_replications import (
    IMPROVEMENTS,
    PRIMARY,
    TESTS,
    check_sweep,
)
from variable_rate.experiments.run_final_experiments import read
from variable_rate.experiments.run_replications import (
    CONTROL,
    CURRICULUM,
    EXTENDED,
    METHODS,
    RESULTS,
    ROOT,
    SEEDS,
    TRAIN,
)

ANALYSIS = RESULTS / "analysis"
REFERENCE = ROOT / "variable_rate/results/final"
PAIRS = (("mixed-cosine", "variable"), ("anchored-cosine", "variable"),
         ("anchored-cosine", "mixed-cosine"))


def export(frame, name):
    path = ANALYSIS / name
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def models(dataset):
    """Only admit complete sweeps with the same image set and validation-selected weights."""
    old = pd.read_csv(IMPROVEMENTS / dataset / "per_image.csv")
    spec = read(IMPROVEMENTS / dataset / "plan.json")
    hashes = {**spec["checkpoints"], **spec["branches"]}
    frames = {}
    files = old.image.unique()
    if len(files) != spec["images"]:
        raise ValueError("Reference dataset size changed")
    for key in METHODS:
        frame = old[old.run == key]
        check_sweep(frame, files, key, hashes[key])
        frames[f"s42-{key}"] = frame
    for name in read(TRAIN / "plan.json")["jobs"]:
        folder = RESULTS / name
        if not (folder / "completed.json").exists():
            continue
        digest = read(folder / "completed.json")["checkpoint"]
        if digest != read(TRAIN / name / "ready.json")["checkpoint_sha256"]:
            raise ValueError(f"Selected checkpoint changed: {name}")
        frame = pd.read_csv(folder / dataset / "per_image.csv")
        check_sweep(frame, files, name, digest)
        frames[name] = frame
    if dataset in TESTS:
        data = pd.read_csv(REFERENCE / dataset / "learned.csv")
        fixed = data[data.method == "baseline"].copy()
        signatures = read(REFERENCE / "plan.json")["checkpoints"]
        if (not fixed.checkpoint_sha256.eq(fixed.run.map(signatures)).all()
                or set(fixed.image) != set(files) or not fixed.delta.eq(1).all()
                or fixed["lambda"].nunique() != 4 or len(fixed) != 4 * len(files)):
            raise ValueError("Unexpected fixed reference")
        # One column per lambda for paired_bd; all four original codecs used q=0.
        fixed["quality"] = fixed["lambda"].rank(method="dense").astype(int) - 1
        frames["fixed-family"] = fixed
    return frames


def common_gap(frames):
    """Use one common PSNR interval across the four-model family and three seed-42 runs."""
    curves = {}
    for key in ["fixed-family", *[f"s42-{method}" for method in METHODS]]:
        means = frames[key].groupby(["quality", "delta"])[["file_bpp", "psnr"]].mean()
        curves[key] = frontier(means.file_bpp, means.psnr)
    lower = max(points[0, 1] for points in curves.values())
    upper = min(points[-1, 1] for points in curves.values())
    if lower >= upper or min(map(len, curves.values())) < 4:
        raise ValueError("No valid shared fixed-family comparison")
    areas = {}
    for key, points in curves.items():
        curve = PchipInterpolator(points[:, 1], np.log(points[:, 0]), extrapolate=False)
        areas[key] = curve.integrate(lower, upper) / (upper - lower)
    return [{"test": name, "anchor": "fixed-family", "quality_min": lower, "quality_max": upper,
             "bd_rate_percent": 100 * np.expm1(value - areas["fixed-family"])}
            for name, value in areas.items() if name != "fixed-family"]


def contrasts(frames):
    for seed in SEEDS:
        for test, anchor in PAIRS:
            if all(f"s{seed}-{k}" in frames for k in (test, anchor)):
                yield seed, test, anchor, "replication"
    if CONTROL in frames:
        for test in METHODS[1:]:
            yield 42, test, "fixed-cosine", "sampling"
    if EXTENDED in frames:
        yield 42, "extended", PRIMARY, "extra-budget"
    if CURRICULUM in frames:
        yield 42, "curriculum", "mixed-cosine", "exploratory"
    if "fixed-family" in frames:
        for name in METHODS:
            yield 42, name, "fixed-family", "pairwise-fixed"


def summarize_seeds(rows):
    """Each observation is one paired contrast between two schedules at the same seed."""
    observed = rows[rows.experiment == "replication"]
    groups = observed.groupby(["dataset", "test", "anchor"])
    summary = []
    for (ds, test, anchor), g in groups:
        if sorted(g.seed) != list(SEEDS) or not g.bd_rate_percent.notna().all():
            continue
        values = g.bd_rate_percent
        summary.append({"dataset": ds, "test": test, "anchor": anchor, "seeds": len(values),
                        "mean_bd_rate_percent": values.mean(), "sample_sd": values.std(ddof=1),
                        "seeds_saving_bits": int((values < 0).sum())})
    return pd.DataFrame(summary)


def analyze():
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    rows, gaps, means, ranges, targets = [], [], [], [], []
    cache = ANALYSIS / "paired.csv"
    previous = {}
    if cache.exists():
        for row in pd.read_csv(cache).to_dict("records"):
            previous[row["identity"]] = row
    for ds in ("validation", *TESTS):
        frames = models(ds)
        for name, group in frames.items():
            mean = group.groupby(["quality", "delta"], as_index=False)[
                ["file_bpp", "psnr", "ms_ssim"]].mean()
            means.append(mean.assign(dataset=ds, model=name))
            if name != "fixed-family":
                ranges.extend(dict(dataset=ds, model=name, **row) for row in coverage(group))
        if ds in TESTS:
            gaps.extend(dict(dataset=ds, **r) for r in common_gap(frames))
            for name, base in (("variable", REFERENCE), (PRIMARY, RESULTS / "primary")):
                folder = base / ds / "targets"
                if (folder / "metadata.json").exists():
                    data = pd.read_csv(folder / "targets-per-image.csv")
                    grouped = data.groupby("strategy", as_index=False)
                    metrics = grouped[["probes", "within_1_percent", "within_5_percent",
                                       "absolute_error_percent", "psnr", "ms_ssim"]].mean()
                    targets.append(metrics.assign(dataset=ds, model=name))
        for seed, test, anchor, kind in contrasts(frames):
            x = frames[f"s{seed}-{test}"]
            y = frames[anchor if anchor == "fixed-family" else f"s{seed}-{anchor}"]
            # Results depend on both entire per-image curves, not just their mean rates.
            signature = hashlib.sha256()
            for data in (x, y):
                keys = ["image", "quality", "delta", "checkpoint_sha256", "file_bpp", "psnr"]
                signature.update(pd.util.hash_pandas_object(data[keys], index=False).values.tobytes())
            identity = signature.hexdigest()
            if identity in previous:
                rows.append(previous[identity])
            else:
                result = paired_bd(x, y)
                result["bootstrap_seed"] = result.pop("seed", None)
                rows.append(dict(dataset=ds, seed=seed, experiment=kind, test=test, anchor=anchor,
                                 identity=identity, **result))
    paired = pd.DataFrame(rows)
    export(paired, "paired.csv")
    export(pd.DataFrame(gaps), "common-fixed.csv")
    export(pd.concat(means, ignore_index=True), "operating-points.csv")
    export(pd.DataFrame(ranges), "coverage.csv")
    export(pd.concat(targets, ignore_index=True), "controllers.csv")
    counts = summarize_seeds(paired)
    if not counts.empty:
        export(counts, "seed-summary.csv")
    print(paired.drop(columns="identity").round(3).to_string(index=False))
    print("Analysis:", ANALYSIS)


if __name__ == "__main__":
    os.chdir(ROOT)
    analyze()
