"""Build benchmark tables from completed evaluation CSVs, without weights or PyTorch.

    python -m benchmarks.compare
    python -m benchmarks.compare --results benchmarks/.cache/preview --bd-draws 100

The sampling unit is an image, never an operating point or timing repeat.
The intervals quantify test-image variation for the selected weights.
"""

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.stats import wilcoxon

from balle2018.analysis import bd_rate, frontier
from benchmarks import progress

HERE = Path(__file__).resolve().parent
FIXED = "balle2018_l0.0067"
QUALITY = ["psnr", "ms_ssim", "lpips"]
METRICS = ["bpp", *QUALITY, "encode_ms", "decode_ms", "encode_ms_mp", "decode_ms_mp"]
CURVES = ["jpeg", "jpeg2000", "balle2018", "original", "variable", "elic", "mlicpp"]
LABELS = {
    "jpeg": "JPEG", "jpeg2000": "JPEG2000",
    "balle2017": "Ballé 2017 RGB", "balle2018": "Ballé 2018",
    "original": "Variable · original", "variable": "Variable · anchored + cosine",
    "elic": "ELIC", "elic_control": "ELIC · control", "elic_no_spatial": "ELIC · no spatial",
    "mlicpp": "MLIC++ · official", "mlicpp_full": "MLIC++ · full fine-tune",
    "mlicpp_no_global": "MLIC++ · no global", "mlicpp_no_local": "MLIC++ · no local",
    "mlicpp_no_channel": "MLIC++ · no channel", "mlicpp_dec_0.0": "MLIC++ · MSE decoder",
    "mlicpp_dec_0.01": "MLIC++ · LPIPS decoder",
}

# Previously reported means, used only for regression checks, never as inputs
# to a curve. MLIC++ historically scored uint8 images, so check its rate only.
REFERENCES = {
    "kodak": {
        "balle2017_l512": (1.2189, 29.82),
        "balle2018_l0.0067": (0.40899, 29.515),
        "original_q2_d1": (0.40600, 28.984),
        "variable_q2_d1": (0.39635, 29.273),
        "elic_l0.0032": (0.2603, 28.74),
        "elic_l0.0075": (0.4181, 30.30),
        "elic_l0.015": (0.5626, 31.44),
        "elic_l0.03": (0.7406, 32.48),
        "mlicpp_l0.0018": (0.1075, None),
        "mlicpp_l0.0035": (0.1747, None),
        "mlicpp_l0.0067": (0.2721, None),
        "mlicpp_l0.013": (0.4129, None),
        "mlicpp_l0.025": (0.5923, None),
        "mlicpp_l0.0483": (0.8026, None),
        "mlicpp_full_l0.0067": (0.2776, None),
        "mlicpp_full_l0.0483": (0.8219, None),
    },
    "tecnick": {
        "balle2018_l0.0018": (0.13052, 28.251),
        "balle2018_l0.0035": (0.20901, 29.841),
        "balle2018_l0.0067": (0.31275, 31.299),
        "balle2018_l0.013": (0.46366, 32.889),
    },
}


def reference_checks(info, frame):
    if info["limit"] or len(info["images"]) != {"kodak": 24, "tecnick": 100}.get(info["dataset"]):
        return pd.DataFrame()
    measured = frame.set_index("point")
    rows = []
    for key, (bpp, psnr) in REFERENCES[info["dataset"]].items():
        if key not in measured.index:
            continue
        for metric, reference, tolerance in (("bpp", bpp, 0.001), ("psnr", psnr, 0.02)):
            if reference is not None:
                value = measured.at[key, metric]
                rows.append(dict(point=key, metric=metric, previous=reference, measured=value,
                                 tolerance=tolerance, within_tolerance=abs(value - reference) <= tolerance))
    return pd.DataFrame(rows)


def load(folder):
    info = json.loads((folder / "protocol.json").read_text())
    path = folder / "per_image.csv"
    if hashlib.sha256(path.read_bytes()).hexdigest() != info["per_image_sha256"]:
        raise ValueError(f"{path}: file does not match protocol")
    df = pd.read_csv(path, keep_default_na=False)
    expected = {}
    for name, model in info["models"].items():
        for point in model["presets"]:
            expected[point] = (model, "")
        for anchor in info["match_targets"][name]:
            expected[f"{name}_at_{anchor}"] = (model, anchor)
    if set(df.point) != set(expected) or not df.dataset.eq(info["dataset"]).all():
        raise ValueError(f"{path}: incorrect dataset or operating points")
    if df.duplicated(["point", "image"]).any():
        raise ValueError("Duplicate image/point observations")
    indexed = df.set_index(["point", "image"])
    for point, g in df.groupby("point"):
        model, anchor = expected[point]
        if (set(g.image) != set(info["images"]) or not g.variant.eq(model["variant"]).all()
                or not g.checkpoint_sha256.eq(model["checkpoint_sha256"]).all()
                or not g.anchor.eq(anchor).all()):
            raise ValueError(f"{point}: incomplete or incompatible observations")
        if anchor:
            targets = indexed.loc[anchor].loc[g.image, "file_bytes"].to_numpy()
            if not np.array_equal(targets, g.target_bytes.astype(int)):
                raise ValueError(f"{point}: wrong byte targets")
    for col in ["quality", "lambda", "delta", "setting", "target_bytes", "size_error_pct", "probes", "search_ms"]:
        df[col] = pd.to_numeric(df[col], errors="coerce") if col in df else np.nan
    if (df.groupby("image")[["height", "width"]].nunique() != 1).any().any():
        raise ValueError("Resolution mismatch")
    pixels = df.height * df.width
    if not np.allclose(df.bpp, df.file_bytes * 8 / pixels, rtol=1e-10, atol=0):
        raise ValueError("Bitrate and byte counts disagree")
    for op in ("encode", "decode"):
        df[f"{op}_ms_mp"] = df[f"{op}_ms"] * 1e6 / pixels
    if not np.isfinite(df[METRICS]).all().all() or (df.bpp <= 0).any():
        raise ValueError("Missing or invalid benchmark measurements")
    return df.sort_values(["point", "image"]), info


def aggregate(df, samples):
    rows = []
    for point, group in df.groupby("point"):
        first = group.iloc[0]
        row = dict(variant=first.variant, point=point, anchor=first.anchor, images=len(group))
        for key in ("lambda", "quality", "delta", "setting"):
            row[key] = first[key] if group[key].nunique() == 1 else np.nan
        for metric in METRICS:
            values = group[metric].to_numpy()
            row[metric] = values.mean()
            row[f"{metric}_sd"] = values.std(ddof=1) if len(values) > 1 else np.nan
            if len(values) > 1:
                lo, hi = np.percentile(values[samples].mean(axis=1), [2.5, 97.5])
                row[f"{metric}_low95"], row[f"{metric}_high95"] = lo, hi
        for op in ("encode", "decode"):
            row[f"{op}_mp_s"] = 1000 / row[f"{op}_ms_mp"]
        if first.anchor:
            row.update(mean_abs_error_pct=group.size_error_pct.abs().mean(),
                       max_abs_error_pct=group.size_error_pct.abs().max(),
                       over_2pct=int((group.size_error_pct.abs() > 2).sum()),
                       search_ms=group.search_ms.mean(), mean_probes=group.probes.mean())
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["variant", "bpp"])


def curve_data(presets):
    """Images × presets × metrics, with a common image order for every curve."""
    arrays = {}
    for name, g in presets.groupby("variant"):
        arrays[name] = np.stack([g.pivot(index="image", columns="point", values=k).to_numpy()
                                 for k in ["bpp", "psnr", "ms_ssim"]], axis=-1)
    return arrays


def coordinates(data, metric):
    rate, psnr, sim = data.mean(axis=0).T
    quality = psnr if metric == "psnr" else -10 * np.log10(1 - sim)
    return rate, quality


def bd_comparisons(presets, samples, status=None, label=""):
    arrays = curve_data(presets)
    rows = []
    names = [k for k in CURVES if k in arrays]
    metrics = ("psnr", "ms_ssim_db")
    for reference, test in progress.steps(combinations(names, 2), status, "Comparisons",
                                          f"{label} · BD-rate ({len(samples):,} bootstrap draws)", len(metrics)):
        a, b = arrays[reference], arrays[test]
        for metric in metrics:
            row = dict(test=test, reference=reference, metric=metric, images=len(a),
                       draws=len(samples), valid=0, status="ok")
            try:
                row.update(bd_rate(*coordinates(a, metric), *coordinates(b, metric)))
            except ValueError as exc:
                rows.append({**row, "status": str(exc)})
                continue
            estimates = []
            if len(a) > 1:
                for indices in samples:
                    try:
                        result = bd_rate(*coordinates(a[indices], metric), *coordinates(b[indices], metric))
                        estimates.append(result["bd_rate_percent"])
                    except ValueError:
                        # Resampling can remove the overlap or a frontier point.
                        continue
            row["valid"] = len(estimates)
            if len(estimates) >= 0.95 * len(samples):
                row["low95"], row["high95"] = np.percentile(estimates, [2.5, 97.5])
            rows.append(row)
    return pd.DataFrame(rows, columns=["test", "reference", "metric", "images", "bd_rate_percent",
                                      "quality_min", "quality_max", "low95", "high95", "draws", "valid", "status"])


def common_rates(presets):
    """Interpolate dataset mean frontiers, not per-image encodings."""
    rows = []
    for name, g in presets.groupby("variant"):
        if name not in CURVES:
            continue
        for metric in QUALITY:
            sign = -1 if metric == "lpips" else 1
            points = frontier(g.bpp, sign * g[metric])
            if len(points) < 4:
                continue
            curve = PchipInterpolator(np.log(points[:, 0]), points[:, 1], extrapolate=False)
            for target in (0.2, 0.3, 0.4, 0.5, 0.6):
                if points[0, 0] <= target <= points[-1, 0]:
                    rows.append((name, target, metric, float(sign * curve(np.log(target)))))
    return pd.DataFrame(rows, columns=["variant", "target_bpp", "metric", "interpolated"])


def pairs(points):
    """Only compare targeted file sizes or the corresponding training controls."""
    for point, g in points.items():
        first = g.iloc[0]
        if first.anchor:
            yield "matched", point, first.anchor
            if first.variant == "variable" and f"original_at_{FIXED}" in points:
                yield "schedule", point, f"original_at_{FIXED}"
        elif first.variant == "elic_no_spatial":
            yield "spatial", point, point.replace("elic_no_spatial", "elic_control")
        elif first.variant.startswith("mlicpp_no_"):
            yield "context", point, point.replace(first.variant, "mlicpp_full")
        elif first.variant == "mlicpp_dec_0.01":
            yield "decoder", point, point.replace("dec_0.01", "dec_0.0")


def paired_tests(df, samples, status=None, label=""):
    points = {point: g.set_index("image").sort_index() for point, g in df.groupby("point")}
    rows, ablations = [], []
    metrics = ["bpp", *QUALITY, "encode_ms", "decode_ms"]
    for kind, test, reference in progress.steps(pairs(points), status, "Comparisons",
                                                f"{label} · paired tests ({len(samples):,} bootstrap draws)",
                                                len(metrics)):
        a, b = points[test], points[reference]
        if not a.index.equals(b.index):
            raise ValueError("Unpaired image sets")
        if kind == "decoder" and not a.bitstream_sha256.equals(b.bitstream_sha256):
            raise ValueError(f"{test}: decoder-only variants produced different files")
        base = dict(contrast=kind, test=test, reference=reference, images=len(a))
        if kind != "matched":
            changes = {f"delta_{k}": a[k].mean() - b[k].mean() for k in METRICS}
            rates = a.bpp.to_numpy()[samples].mean(axis=1) / b.bpp.to_numpy()[samples].mean(axis=1)
            lo, hi = np.percentile(100 * (rates - 1), [2.5, 97.5]) if len(a) > 1 else (np.nan, np.nan)
            ablations.append(dict(**base, variant=a.variant.iloc[0], lmbda=a["lambda"].iloc[0],
                                  rate_change_pct=100 * (a.bpp.mean() / b.bpp.mean() - 1),
                                  rate_low95=lo, rate_high95=hi, **changes))
        for metric in metrics:
            diff = (a[metric] - b[metric]).to_numpy()
            lo, hi, p = np.nan, np.nan, np.nan
            if len(diff) > 1:
                lo, hi = np.percentile(diff[samples].mean(axis=1), [2.5, 97.5])
                p = wilcoxon(diff, alternative="two-sided").pvalue if np.any(diff) else 1.0
            wins = diff > 0 if metric in ("psnr", "ms_ssim") else diff < 0
            rows.append(dict(**base, metric=metric, mean_diff=diff.mean(), low95=lo, high95=hi,
                             win_pct=wins.mean() * 100, ties=int((diff == 0).sum()), p_value=p))
    tests = pd.DataFrame(rows, columns=["contrast", "test", "reference", "images", "metric", "mean_diff",
                                       "low95", "high95", "win_pct", "ties", "p_value"])
    p = tests.p_value.dropna().sort_values()
    tests["p_holm"] = (p * np.arange(len(p), 0, -1)).cummax().clip(upper=1)
    ablations = pd.DataFrame(ablations, columns=["contrast", "test", "reference", "images", "variant",
                                                "lmbda", "rate_change_pct", "rate_low95", "rate_high95",
                                                *(f"delta_{k}" for k in METRICS)])
    return tests, ablations


def complexity_table(info):
    data = []
    for name, c in info["complexity"].items():
        model = info["models"][name]
        data.append(dict(variant=model["variant"], point=name, **c, presets=len(model["presets"]),
                         parameter_mb=c["parameter_bytes"] / 1e6, checkpoint=model["checkpoint"]))
    return pd.DataFrame(data, columns=["variant", "point", "step", "epoch", "parameters", "parameter_bytes",
                                       "parameter_mb", "presets", "checkpoint"])


def save_csv(frame, path):
    tmp = path.with_suffix(".part")
    frame.to_csv(tmp, index=False, float_format="%.12g")
    tmp.replace(path)


def markdown(frame, columns):
    if frame.empty:
        return ["No eligible measurements.", ""]
    lines = ["| " + " | ".join(columns.values()) + " |", "|" + "---|" * len(columns)]
    for row in frame[list(columns)].itertuples(index=False, name=None):
        cells = []
        for value in row:
            if pd.isna(value):
                cells.append("—")
            elif isinstance(value, str):
                cells.append(LABELS.get(value, value))
            else:
                cells.append(f"{value:.5g}")
        lines.append("| " + " | ".join(cells) + " |")
    return [*lines, ""]


def analyze(folder, args, label):
    progress.stage(args.progress_file, "Comparisons", f"{label} · validating files and aggregating metrics")
    df, info = load(folder)
    rng = np.random.default_rng(args.seed)
    n = len(info["images"])
    samples = rng.integers(n, size=(args.draws, n))
    aggregated = aggregate(df, samples)
    sweep = aggregated[aggregated.anchor == ""]
    matched = aggregated[aggregated.anchor != ""]
    targets = sorted(set(matched.anchor))
    matched = pd.concat([matched, sweep[sweep.point.isin(targets)]], ignore_index=True)
    if not matched.empty:
        matched.loc[matched.anchor == "", "anchor"] = matched.point
        matched.loc[matched.point == matched.anchor, "mean_abs_error_pct"] = 0
    bd = bd_comparisons(df[df.anchor == ""], rng.integers(n, size=(args.bd_draws, n)), args.progress_file, label)
    tests, ablations = paired_tests(df, samples, args.progress_file, label)
    progress.stage(args.progress_file, "Comparisons", f"{label} · checking references and exporting tables")
    interpolated = common_rates(sweep)
    for name, table in (("aggregate", sweep), ("matched_rate", matched), ("bd_rate", bd),
                        ("interpolated", interpolated), ("statistics", tests), ("ablations", ablations)):
        save_csv(table, folder / f"{name}.csv")
    prefix = "PREVIEW · " if info["limit"] else ""
    lines = [f"## {prefix}{folder.name.title()} ({n} images)", "",
             f"CPU: {info['environment'].get('cpu', '')} · {info['environment']['threads']} threads · "
             f"timed repetitions per file: {info['timing_repeats']}.", ""]
    checks = reference_checks(info, sweep)
    if not checks.empty:
        save_csv(checks, folder / "reference_checks.csv")
        lines.extend([f"{checks.within_tolerance.sum()}/{len(checks)} checks agree with the archived "
                      f"means within 0.001 bpp or 0.02 dB. [Check details]({folder.name}/reference_checks.csv). "
                      "MLIC++ uses rate only for this check because its historical PSNR used 8-bit images.", ""])
    metrics = {"bpp": "bpp ↓", "psnr": "PSNR ↑", "ms_ssim": "MS-SSIM ↑", "lpips": "LPIPS ↓",
               "encode_ms": "Encode (ms)", "decode_ms": "Decode (ms)"}
    if FIXED in targets:
        lines += ["### Matched file sizes – Ballé 2018 λ=0.0067 targets", ""]
        lines += markdown(matched[matched.anchor == FIXED], {"variant": "Method", **metrics,
                                                             "mean_abs_error_pct": "Mean abs. size error (%)"})
    elif matched.empty:
        lines += ["Preset sweeps only. No per-image file-size matching was performed.", ""]
        at_rate = interpolated[interpolated.target_bpp == 0.4]
        if not at_rate.empty:
            lines += ["### Interpolated quality at 0.4 bpp", ""]
            table = at_rate.pivot(index="variant", columns="metric", values="interpolated")
            lines += markdown(table.reindex(columns=QUALITY).reset_index(),
                              {"variant": "Method", **{k: metrics[k] for k in QUALITY}})
    lines += ["### PSNR BD-rate", ""] + markdown(bd[bd.metric == "psnr"], {
        "test": "Test", "reference": "Reference", "bd_rate_percent": "BD-rate (%)", "low95": "Low 95%",
        "high95": "High 95%", "quality_min": "Min dB", "quality_max": "Max dB", "status": "Status"})
    if not ablations.empty:
        lines += ["### Controlled comparisons", ""] + markdown(ablations, {
            "test": "Test point", "reference": "Control point", "rate_change_pct": "Δ rate (%)",
            "delta_psnr": "Δ dB", "delta_ms_ssim": "Δ MS-SSIM", "delta_lpips": "Δ LPIPS"})
    lines += ["### Measured presets", ""] + markdown(sweep, {"point": "Operating point", **metrics})
    print(f"{folder.name}: {len(sweep)} presets, {len(bd)} BD comparisons, {len(tests)} paired tests")
    return lines, complexity_table(info)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--bd-draws", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--progress-file", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    paths = sorted(args.results.glob("*/per_image.csv"))
    if not paths or min(args.draws, args.bd_draws) < 1:
        parser.error("Need completed per_image.csv files and positive bootstrap counts")
    report = ["# Learned image compression benchmark", "",
              "Native full-image RGB; clamped decoded floats; AlexNet LPIPS (lower is better). "
              "Rate includes file headers and side information. Times exclude search, setup, I/O and metrics. "
              "CPU times reflect these implementations, including reference arithmetic coders.", "",
              "Each point is an unweighted image mean. Negative BD-rate saves bits at equal quality. "
              "PCHIP integrates log rate only over pairwise overlap, with ≥4 nondominated presets per curve. "
              "MS-SSIM dB uses −10 log10(1 − mean MS-SSIM). Isolated points and ablations are excluded. "
              "Interpolated values are distinct from byte-matched encodings.", "",
              f"Paired image bootstrap: {args.draws} draws ({args.bd_draws} for BD-rate), seed {args.seed}. "
              "BD intervals need ≥95% valid resamples. Differences are test minus reference. "
              "Two-sided Wilcoxon p-values use Holm correction per dataset. "
              "Intervals reflect image variability for selected checkpoints, not training variability.", "",
              "Ballé 2017 and ELIC used Imagenette; Ballé 2018 and variable rate used DIV2K (50k updates "
              "per model, 200k total for the fixed family). MLIC++ uses official pretrained weights or "
              "DIV2K fine-tunes. Training budgets differ; only paired ablations isolate changes.", ""]
    complexity = []
    for index, path in enumerate(paths, start=1):
        label = f"{path.parent.name.title()} ({index}/{len(paths)})"
        lines, table = analyze(path.parent, args, label)
        report.extend(lines)
        complexity.append(table)
    models = pd.concat(complexity, ignore_index=True).drop_duplicates()
    if models.point.duplicated().any():
        raise ValueError("Inconsistent model complexity between datasets")
    save_csv(models, args.results / "model_complexity.csv")
    if not models.empty:
        family = models.groupby("variant", as_index=False).agg(
            checkpoints=("point", "size"), presets=("presets", "sum"), parameter_mb=("parameter_mb", "sum"))
        report += ["## Deployment storage", "", "All checkpoints needed for each preset sweep, "
                   "counting learned parameters only (decimal MB).", ""]
        report += markdown(family, {"variant": "Method", "checkpoints": "Checkpoints",
                                    "presets": "Presets", "parameter_mb": "Parameter MB"})
    (args.results / "summary.md").write_text("\n".join(report), encoding="utf-8")


if __name__ == "__main__":
    main()
