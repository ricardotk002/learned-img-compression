"""Render report-ready PDF and PNG panels from benchmarks.compare outputs.

    python -m benchmarks.generate_figures
    python -m benchmarks.generate_figures --results benchmarks/.cache/preview
"""

import argparse
import json
import os
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

from balle2018.analysis import frontier
from benchmarks import progress
from benchmarks.compare import FIXED, HERE, LABELS, QUALITY

os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".cache/matplotlib"))
mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

INK, GREY, LINE = "#12263C", "#53697A", "#DAE3EA"
BLUE, TEAL, ORANGE, PLUM, RED = "#3158BC", "#007967", "#B04A0A", "#804690", "#AC3657"
COLORS = {
    "jpeg": "#768595", "jpeg2000": PLUM, "balle2017": "#96662A", "balle2018": INK,
    "variable": BLUE, "original": "#6395C3", "elic": TEAL, "mlicpp": RED,
    "mlicpp_full": RED, "elic_control": TEAL, "elic_no_spatial": ORANGE,
    "mlicpp_dec_0.0": INK, "mlicpp_dec_0.01": RED, "mlicpp_no_global": PLUM,
    "mlicpp_no_channel": ORANGE, "mlicpp_no_local": TEAL,
}
MARKERS = {"jpeg": "x", "jpeg2000": "v", "balle2017": "*", "balle2018": "D", "variable": "o",
           "original": "s", "elic": "^", "mlicpp": "P", "mlicpp_full": "X"}
UNITS = {"psnr": "RGB PSNR (dB) ↑", "ms_ssim": "RGB MS-SSIM ↑", "lpips": "LPIPS ↓",
         "bpp": "File bpp ↓", "encode_ms": "Encode (ms)", "decode_ms": "Decode (ms)"}
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.titlepad": 9, "axes.edgecolor": LINE, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": GREY, "ytick.color": GREY, "axes.spines.right": False,
    "axes.spines.top": False, "axes.axisbelow": True, "grid.color": LINE, "grid.linewidth": 0.65,
    "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 1.75, "lines.markersize": 5,
    "pdf.fonttype": 42, "savefig.facecolor": "white", "image.interpolation": "nearest",
})


def panels(title, n=1, width=8, height=4):
    fig, axes = plt.subplots(1, n, figsize=(width, height), squeeze=False, layout="constrained")
    fig.suptitle(title, x=0.01, ha="left", fontsize=13, weight="bold")
    for ax in axes[0]:
        ax.grid(axis="y")
    return fig, axes[0]


def save(fig, path, dpi):
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        meta = {"CreationDate": None, "ModDate": None} if ext == "pdf" else {}
        fig.savefig(path.with_suffix("." + ext), dpi=dpi, bbox_inches="tight", metadata=meta)
    plt.close(fig)


def curves(ax, data, variants, metric):
    for key in variants:
        g = data[data.variant == key]
        if g.empty:
            continue
        sign = -1 if metric == "lpips" else 1
        points = frontier(g.bpp, sign * g[metric])
        if len(g) >= 4:
            ax.scatter(g.bpp, g[metric], color=COLORS[key], s=14, alpha=0.25)
        style = ("--" if key in ("jpeg", "jpeg2000", "original") else "-") if len(points) >= 4 else "none"
        ax.plot(points[:, 0], sign * points[:, 1], marker=MARKERS[key], color=COLORS[key],
                linestyle=style, markersize=10 if key == "balle2017" else 5, label=LABELS[key])
    ax.set_xlabel("Total file bitrate (bits/pixel)")
    ax.set_ylabel(UNITS[metric])
    ax.grid(axis="x", alpha=0.45)


def rd_figures(data, main, title, out, dpi):
    for metric in QUALITY:
        fig, (ax,) = panels(f"{title}   /   Rate–distortion", height=4.4)
        curves(ax, data, main, metric)
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
        save(fig, out / f"rd_{metric}", dpi)
    if not {"variable", "original"} <= set(data.variant):
        return
    fig, axes = panels(f"{title}   /   Variable-rate training", 2, 10, 4)
    for ax, metric in zip(axes, ("psnr", "lpips")):
        curves(ax, data, ("balle2018", "original", "variable"), metric)
        ax.legend()
    save(fig, out / "variable_training", dpi)
    fig, (ax,) = panels(f"{title}   /   Anchored + cosine operating points")
    symbols = {0.5: "s", 0.75: "D", 1: "o", 1.5: "^", 2: "X"}
    for q, color in enumerate((PLUM, TEAL, BLUE, ORANGE)):
        g = data[(data.variant == "variable") & (data.quality == q)].sort_values("delta")
        ax.plot(g.bpp, g.psnr, "-", color=color, label=f"q = {q}")
        for row in g.itertuples():
            ax.scatter(row.bpp, row.psnr, marker=symbols[row.delta], color=color, ec="white",
                       s=65, lw=0.6, zorder=3)
    ax.margins(y=0.12)
    ax.set(xlabel="Total file bitrate (bits/pixel)", ylabel=UNITS["psnr"])
    legend = ax.legend(loc="upper left")
    ax.add_artist(legend)
    ax.legend(handles=[Line2D([], [], ls="none", marker=marker, color=GREY, label=f"Δ = {delta:g}")
                       for delta, marker in symbols.items()], loc="lower right")
    save(fig, out / "variable_controls", dpi)


def bd_figure(bd, title, out, dpi):
    usable = bd[(bd.metric == "psnr") & (bd.status == "ok")]
    references = [k for k in ("jpeg", "jpeg2000", "balle2018") if k in set(usable.reference)]
    if not references:
        return
    fig, axes = panels(f"{title}   /   PSNR BD-rate with paired 95% intervals", len(references), 12, 3.4)
    for ax, reference in zip(axes, references):
        g = usable[usable.reference == reference].sort_values("bd_rate_percent")
        y = np.arange(len(g))
        ax.set_title("vs " + LABELS[reference])
        ax.barh(y, g.bd_rate_percent, color=g.test.map(COLORS), height=0.56)
        ax.hlines(y, g.low95, g.high95, lw=2, color=INK)
        ax.plot(g.bd_rate_percent, y, "o", color=INK, ms=4, mec="white")
        ax.set_yticks(y, g.test.map(LABELS), fontsize=8)
        ax.axvline(0, lw=0.9, color=GREY)
        ax.set_xlabel("Rate change (%) · lower is better")
        ax.grid(False)
        ax.grid(axis="x")
    save(fig, out / "bd_rate", dpi)


def quality_panels(data, title, out, dpi, key="variant"):
    if len(data) < 2:
        return
    fig, axes = panels(title, 3, 11, max(2.5, len(data) * 0.44 + 1.1))
    y = np.arange(len(data))
    for i, (ax, metric) in enumerate(zip(axes, QUALITY)):
        if f"{metric}_low95" in data:
            ax.hlines(y, data[f"{metric}_low95"], data[f"{metric}_high95"], color=GREY)
        ax.scatter(data[metric], y, s=54, c=data[key].map(COLORS), ec="white", zorder=3)
        ax.set_yticks(y, data[key].map(LABELS) if i == 0 else [""] * len(data))
        ax.set_title(UNITS[metric])
        ax.margins(x=0.1, y=0.16)
        ax.ticklabel_format(style="plain", axis="x", useOffset=False)
        ax.locator_params(axis="x", nbins=4)
    save(fig, out, dpi)


def performance(data, main, title, out, dpi):
    candidates = data[data.variant.isin(main)].copy()
    candidates["distance"] = abs(candidates.bpp - 0.4)
    subset = candidates.loc[candidates.groupby("variant").distance.idxmin()].sort_values("encode_ms_mp")
    y = np.arange(len(subset))
    fig, axes = panels(f"{title}   /   CPU coding cost", 2, 10, max(3.5, len(subset) * 0.52 + 1.4))
    ax = axes[0]
    ax.set_title("Nearest measured preset to 0.4 bpp")
    ax.hlines(y, subset.encode_ms_mp, subset.decode_ms_mp, color=GREY)
    ax.scatter(subset.encode_ms_mp, y, marker="o", s=50, label="Encode", color=BLUE, zorder=3)
    ax.scatter(subset.decode_ms_mp, y, marker="D", s=32, label="Decode", color=TEAL, zorder=3)
    ax.set_yticks(y, [f"{LABELS[r.variant]}  ·  {r.bpp:.3f} bpp" for r in subset.itertuples()], fontsize=8)
    ax.set(xscale="log", xlabel="Milliseconds / megapixel  ·  log scale")
    ax.grid(False)
    ax.grid(axis="x")
    ax.legend(loc="lower right", ncol=2)
    ax = axes[1]
    ax.set_title("Main comparison presets")
    for key, g in candidates.groupby("variant"):
        ax.scatter(g.encode_ms_mp + g.decode_ms_mp, g.psnr, marker=MARKERS[key],
                   s=32, color=COLORS[key], label=LABELS[key])
    ax.set(xscale="log", xlabel="Round trip (ms/megapixel)  ·  log scale", ylabel=UNITS["psnr"])
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5))
    save(fig, out / "latency", dpi)


def storage(models, out, dpi):
    if models.empty:
        return
    data = models.groupby("variant").agg(mb=("parameter_mb", "sum"),
                                        models=("point", "size"), presets=("presets", "sum")).sort_values("mb")
    y = np.arange(len(data))
    fig, (ax,) = panels("Parameter storage for all measured presets", height=1.5 + len(data) * 0.38)
    bars = ax.barh(y, data.mb, color=[COLORS[k] for k in data.index], height=0.62)
    ax.bar_label(bars, labels=[f"{row.mb:,.1f} MB" for row in data.itertuples()], padding=4, fontsize=8)
    ax.set_yticks(y, [f"{LABELS[k]}   ·   {int(row.models)} model{'s' if row.models != 1 else ''}, "
                      f"{int(row.presets)} preset{'s' if row.presets != 1 else ''}"
                      for k, row in data.iterrows()], fontsize=8)
    ax.set_xlabel("Parameters only (decimal MB)  ·  optimizer state excluded")
    ax.set_xlim(0, data.mb.max() * 1.28)
    ax.grid(False)
    ax.grid(axis="x")
    save(fig, out / "performance/storage", dpi)


def ablation_figures(data, ablations, models, title, out, dpi):
    elic = data[data.variant.isin(["elic_control", "elic_no_spatial"])].sort_values("variant")
    if len(elic) == 2:
        rates = " / ".join(f"{x:.3f}" for x in elic.bpp)
        quality_panels(elic, f"{title}   /   ELIC spatial context at λ = 0.015   ·   {rates} bpp",
                       out / "elic_spatial", dpi)
    g = ablations[ablations.contrast == "context"]
    if not g.empty:
        fig, axes = panels(f"{title}   /   MLIC++ context removal vs full fine-tune", 3, 11, 3.5)
        params = models.groupby("variant").parameters.mean()
        for i, (rate, sub) in enumerate(g.groupby("lmbda")):
            sub = sub.sort_values("variant")
            x = np.arange(len(sub))
            pos = x + (i - 0.5) * 0.36
            color = (BLUE, TEAL)[i]
            axes[0].bar(pos, sub.rate_change_pct, width=0.34, label=f"λ={rate}", color=color)
            axes[0].vlines(pos, sub.rate_low95, sub.rate_high95, color=INK, lw=1.25)
            axes[1].bar(pos, sub.delta_encode_ms, width=0.34, color=color)
            if i == 0:
                axes[2].bar(x, (params["mlicpp_full"] - sub.variant.map(params)) / 1e6,
                            color=sub.variant.map(COLORS), width=0.6)
            for ax, caption in zip(axes, ("Rate change (%)", "Encoding change (ms)", "Parameters saved (M)")):
                ax.set_xticks(x, [k.split("_")[-1].title() for k in sub.variant])
                ax.set_title(caption)
                ax.axhline(0, color=GREY, lw=0.8)
        axes[0].legend()
        save(fig, out / "mlicpp_context", dpi)
    dec = data[data.variant.isin(["mlicpp_dec_0.0", "mlicpp_dec_0.01"])]
    if not dec.empty:
        fig, axes = panels(f"{title}   /   Decoder fine-tuning with identical bitstreams", 2, 9, 3.7)
        for ax, metric in zip(axes, ("psnr", "lpips")):
            for key, sub in dec.groupby("variant"):
                ax.plot(sub.bpp, sub[metric], "o", color=COLORS[key], label=LABELS[key], ms=7)
            for _, pair in dec.groupby("lambda"):
                ax.plot(pair.bpp, pair[metric], color=GREY, lw=1, zorder=0)
            ax.set(xlabel="Measured bpp", ylabel=UNITS[metric])
            ax.margins(x=0.18, y=0.18)
        axes[0].legend(loc="lower right")
        save(fig, out / "mlicpp_decoder", dpi)


def paired_panel(raw, tests, title, out, dpi):
    g = raw[(raw.anchor == FIXED) | (raw.point == FIXED)]
    if g.variant.nunique() < 2:
        return
    fig, axes = panels(f"{title}   /   Byte-targeted comparisons vs Ballé 2018", 2, 10, 3.8)
    table = g.pivot(index="image", columns="variant", values="psnr")
    differences = table.drop(columns="balle2018").sub(table.balle2018, axis=0)
    labels = differences.columns
    for i, key in enumerate(labels):
        offsets = np.linspace(-0.15, 0.15, len(differences))
        axes[0].scatter(differences[key], i + offsets, s=16, alpha=0.7, color=COLORS[key])
        axes[0].plot(differences[key].mean(), i, "D", color=INK, mec="white", ms=7)
    axes[0].set_yticks(range(len(labels)), [LABELS[k] for k in labels])
    axes[0].axvline(0, color=GREY, lw=1)
    axes[0].set_xlabel("PSNR difference (dB)  ·  diamonds show means")
    axes[0].set_title("Paired images")
    wins = tests[tests.reference == FIXED].pivot(index="test", columns="metric", values="win_pct")
    wins = wins.loc[[f"{k}_at_{FIXED}" for k in labels], QUALITY].to_numpy()
    axes[1].grid(False)
    axes[1].imshow(wins, vmin=0, vmax=100, cmap="Blues", aspect="auto", origin="lower")
    for (i, j), value in np.ndenumerate(wins):
        axes[1].text(j, i, f"{value:.1f}%", ha="center", va="center", color="white" if value > 60 else INK)
    axes[1].set_xticks(range(3), ["PSNR ↑", "MS-SSIM ↑", "LPIPS ↓"])
    axes[1].set_yticks(range(len(labels)), [LABELS[k] for k in labels])
    axes[1].set_title("Images beating the reference")
    save(fig, out / "paired_quality", dpi)


def crops(folder, raw, title, out, dpi):
    for name, cols in {
        "matched_crops": [("reference", "Original"), (FIXED, "Fixed"),
                          (f"original_at_{FIXED}", "Original VR"), (f"variable_at_{FIXED}", "Improved VR"),
                          (f"jpeg_at_{FIXED}", "JPEG"), (f"jpeg2000_at_{FIXED}", "JPEG2000")],
        "decoder_crops": [("reference", "Original"), ("mlicpp_dec_0.0_l0.0067", "MSE decoder"),
                          ("mlicpp_dec_0.01_l0.0067", "LPIPS decoder")],
    }.items():
        roots = sorted((folder / "crops").glob("kodim*"))
        if not roots:
            continue
        cols = [(key, label) for key, label in cols if all((r / f"{key}.png").is_file() for r in roots)]
        if len(cols) < 3:
            continue
        fig, axes = plt.subplots(len(roots), len(cols), squeeze=False, layout="constrained",
                                 figsize=(len(cols) * 2.1, 2.4 * len(roots) + 0.5))
        fig.suptitle(f"{title}   /   Center details (192 × 192)", fontsize=12, weight="bold")
        for row, root in zip(axes, roots):
            frame = raw[raw.image == root.name + ".png"].set_index("point")
            for ax, (key, label) in zip(row, cols):
                ax.imshow(plt.imread(root / f"{key}.png"))
                ax.set_title(label, fontsize=9, pad=3)
                ax.set_xticks([])
                ax.set_yticks([])
                if key == "reference":
                    ax.set_xlabel(root.name)
                else:
                    point = frame.loc[key]
                    ax.set_xlabel(f"{point.bpp:.3f} bpp · {point.lpips:.3f} LPIPS", fontsize=8)
        save(fig, out / name, dpi)


def dataset_figures(folder, models, output, dpi):
    def read(name):
        return pd.read_csv(folder / f"{name}.csv")

    info = json.loads((folder / "protocol.json").read_text())
    title = f"{folder.name.title()} · {len(info['images'])} images"
    if info["limit"]:
        title = "PREVIEW · " + title
    out = output / folder.name
    data = read("aggregate")
    raw = read("per_image")
    variants = set(data.variant)
    main = [k for k in MARKERS if k in variants and k != "original" and
            not (k == "mlicpp_full" and "mlicpp" in variants)]
    if not main:
        main = sorted(variants)
    rd_figures(data, main, title, out, dpi)
    bd_figure(read("bd_rate"), title, out, dpi)
    repeats = info["timing_repeats"]
    timing = "single pass" if repeats == 1 else f"median of {repeats} passes"
    performance(data, main, f"{title} · {timing}", output / "performance" / folder.name, dpi)
    matched = read("matched_rate")
    quality_panels(matched[matched.anchor == FIXED], f"{title}   /   Matched sizes with 95% intervals",
                   out / "matched_quality", dpi)
    common = read("interpolated")
    frame = common[(common.target_bpp == 0.4) & common.variant.isin(main)]
    interpolated = frame.pivot(index="variant", columns="metric", values="interpolated")
    quality_panels(interpolated.reindex(columns=QUALITY).dropna().reset_index(),
                   f"{title}   /   Interpolated quality at 0.4 bpp", out / "quality_040", dpi)
    ablation_figures(data, read("ablations"), models, title, output / "ablations" / folder.name, dpi)
    paired_panel(raw, read("statistics"), title, out, dpi)
    crops(folder, raw, title, out, dpi)
    return title, data, main


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--progress-file", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    output = args.output or (args.results.parent / "figures" if args.results.name == "results"
                             else args.results / "figures")
    paths = sorted(args.results.glob("*/aggregate.csv"))
    if not paths or args.dpi < 1:
        parser.error("Run benchmarks.compare first and select positive DPI")
    models = pd.read_csv(args.results / "model_complexity.csv")
    storage(models, output, args.dpi)
    datasets = []
    for index, path in enumerate(paths):
        progress.stage(args.progress_file, "Figures", f"{path.parent.name.title()} · PDF and PNG",
                       index, len(paths))
        datasets.append(dataset_figures(path.parent, models, output, args.dpi))
    if len(datasets) > 1:
        progress.stage(args.progress_file, "Figures", "Cross-dataset comparison", len(paths), len(paths))
        fig, axes = panels("Cross-dataset rate–distortion", len(datasets), 12, 4.5)
        for ax, (title, data, variants) in zip(axes, datasets):
            ax.set_title(title)
            curves(ax, data, variants, "psnr")
            ax.legend(ncol=2, fontsize=7)
        save(fig, output / "generalization", args.dpi)
    print(f"Saved PDF and PNG figures to {output}")


if __name__ == "__main__":
    main()
