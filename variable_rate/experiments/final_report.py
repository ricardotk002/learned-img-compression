"""Generate figures and tables from one dataset's finished measurements."""

import json

import pandas as pd
from matplotlib.figure import Figure
from PIL import Image

from balle2018.analysis import bd_rate
from balle2018.runtime import recorded_path, write_json
from variable_rate.experiments import run_dir


def visual_examples(folder, learned, matched):
    fixed = learned[learned.run == "baseline-lambda0.0067"].reset_index(drop=True)
    examples = [22, 12] if folder.name == "kodak" else list(range(min(2, len(fixed))))
    fig = Figure(figsize=(14, 3.4 * len(examples)), layout="constrained")
    axes = fig.subplots(len(examples), 5, squeeze=False)
    for line, index in enumerate(examples):
        anchor = fixed.iloc[index]
        options = learned[(learned.image == anchor.image) & (learned.method == "variable")]
        nearest = options.loc[(options.file_bytes - anchor.file_bytes).abs().idxmin()]
        items = [("Original", recorded_path(anchor.image), None),
                 ("Fixed", folder / anchor.run / anchor.reconstruction, anchor),
                 (f"Variable q{nearest.quality} Δ={nearest.delta:g}",
                  folder / nearest.run / nearest.reconstruction, nearest)]
        pairs = matched[(matched.image == anchor.image) &
                        (matched.anchor_sha256 == anchor.checkpoint_sha256)]
        for row in pairs.itertuples():
            path = folder / "matched" / row.method / str(row.point)
            items.append((row.method, next(path.glob(f"{index:04d}-*")), row))
        w, h = anchor.width, anchor.height
        r = min(128, w // 2, h // 2)
        cx, cy = (492, 180) if folder.name == "kodak" and index == 22 else (w // 2, h // 2)
        for ax, (label, path, point) in zip(axes[line], items, strict=True):
            with Image.open(path) as image:
                ax.imshow(image.crop((cx - r, cy - r, cx + r, cy + r)))
            caption = (path.stem if point is None else
                       f"{point.file_bpp:.3f} bpp / {point.psnr:.2f} dB / {point.ms_ssim:.4f}")
            ax.set_title(f"{label}\n{caption}", fontsize=9)
            ax.axis("off")
    fig.savefig(folder / "matched-crops.png", dpi=180)


def report(folder, summary, learned, training, smoke):
    methods = summary.groupby("method", sort=False)
    fixed = methods.get_group("baseline")
    variable = methods.get_group("variable")
    matched = pd.read_csv(folder / "matched/per_image.csv")
    visual_examples(folder, learned, matched)
    diagnostics = json.loads((folder / "rate-control.json").read_text())
    bd = {}
    for anchor in ("baseline", "JPEG", "JPEG2000"):
        reference = methods.get_group(anchor)
        for name, group in methods:
            if name == anchor:
                continue
            key = f"{name} vs {anchor}"
            try:
                bd[key] = bd_rate(reference.file_bpp, reference.psnr, group.file_bpp, group.psnr)
            except ValueError as exc:
                bd[key] = {"unavailable": str(exc)}
    write_json(folder / "bd-rate.json", bd)
    cost = []
    for run, group in learned.groupby("run", sort=False):
        info = json.loads((run_dir(run, training) / "coding-verification.json").read_text())
        pixels = group.height * group.width
        cost.append({"run": run, "training_hours": info["training_seconds"] / 3600,
                     "selected_step": info["selected_step"], "quality_updates": info["quality_updates"],
                     "phase_updates": info["phase_updates"],
                     "encode_ms_per_mp": (group.encode_seconds * 1e9 / pixels).mean(),
                     "decode_ms_per_mp": (group.decode_seconds * 1e9 / pixels).mean()})
    pd.DataFrame(cost).to_csv(folder / "training-and-cost.csv", index=False)
    fig = Figure(figsize=(10, 4), layout="constrained")
    rates, curves = fig.subplots(1, 2)
    for q, group in variable.groupby("quality"):
        group = group.sort_values("delta")
        rates.plot(group.delta, group.file_bpp, ".-", label=f"q={int(q)}")
        curves.plot(group.file_bpp, group.psnr, ".-", label=f"q={int(q)}")
    rates.set(xlabel="Quantization step Δ", ylabel="File bpp")
    curves.set(xlabel="File bpp", ylabel="RGB PSNR (dB)")
    for ax in (rates, curves):
        ax.grid(alpha=0.25)
        ax.legend()
    fig.savefig(folder / "control-sweeps.png", dpi=180)
    fixed_mb = fixed.parameter_bytes.sum() / 1e6
    variable_mb = variable.parameter_bytes.iloc[0] / 1e6
    lines = [f"# {folder.name} — {'synthetic correctness check only' if smoke else 'final evaluation'}",
             "", f"{learned.image.nunique()} images; {len(learned)} saved learned files verified "
             f"against quantized forward inference (max error {learned.verification_max_error.max():g}).",
             f"Full model: {diagnostics['violations']} rate reversals / "
             f"{diagnostics['comparisons']} per-image adjacent comparisons.", "",
             f"Parameter storage: {fixed_mb:.2f} MB for four fixed models vs {variable_mb:.2f} MB "
             f"for one conditioned model ({100 * (1 - variable_mb / fixed_mb):.2f}% less).",
             "Training budget is equal per model. The four fixed runs use four times the total updates.",
             "", "## Measured operating points", "",
             "|Method|Setting|File bpp|RGB PSNR|MS-SSIM|Encode ms|Decode ms|",
             "|---|---|---:|---:|---:|---:|---:|"]
    for point in summary.to_dict("records"):
        method = point["method"]
        if method in ("JPEG", "JPEG2000"):
            setting = f"{point['setting']:g}"
        elif method == "baseline":
            setting = f"λ={point['lambda']:g}"
        else:
            setting = f"q={point['quality']:g}, Δ={point['delta']:g}"
        lines.append(f"|{method}|{setting}|{point['file_bpp']:.5f}|{point['psnr']:.3f}|"
                     f"{point['ms_ssim']:.5f}|{point['encode_seconds']*1000:.2f}|"
                     f"{point['decode_seconds']*1000:.2f}|")
    lines += ["", "## Matched classical files", ""]
    for method, group in matched.groupby("method"):
        error = group.error_percent.abs()
        lines.append(f"- {method}: mean absolute mismatch {error.mean():.2f}%; "
                     f"{(error > 2).sum()}/{len(group)} pairs exceed 2%.")
    lines += ["", "## BD-rate (negative means fewer bits for the first method)", ""]
    for label, result in bd.items():
        value = (result["unavailable"] if "unavailable" in result else
                 f"{result['bd_rate_percent']:+.2f}% on {result['quality_min']:.2f}–"
                 f"{result['quality_max']:.2f} dB")
        lines.append(f"- {label}: {value}")
    lines += ["", "![PSNR](rd-psnr.png)", "![MS-SSIM](rd-ms_ssim.png)",
              "![Rate sweeps](control-sweeps.png)", "![Same image crops](matched-crops.png)",
              "Crops use the λ=0.0067 anchor and nearest tested file sizes. Captions give "
              "full-image bpp / PSNR / MS-SSIM. See `matched/per_image.csv` for residual mismatch."]
    (folder / "REPORT.md").write_text("\n".join(lines) + "\n")


def target_plot(path):
    frame = pd.read_csv(path / "targets-summary.csv")
    fig = Figure(figsize=(12, 4), layout="constrained")
    axes = fig.subplots(1, 3)
    for ax, metric, label in zip(axes, ("bpp", "absolute_error_percent", "search_seconds"),
                                 ("Achieved bpp", "Mean absolute error (%)", "Search time (s)")):
        for strategy, points in frame.groupby("strategy"):
            ax.plot(points.target_bpp, points[metric], ".-", label=strategy)
        ax.set(xlabel="Target bpp", ylabel=label)
        ax.grid(alpha=0.25)
    axes[0].plot(frame.target_bpp.unique(), frame.target_bpp.unique(), "k--", label="ideal")
    axes[0].legend()
    fig.savefig(path / "accuracy.png", dpi=180)
