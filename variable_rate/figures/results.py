"""Measurements from file coding, image-level pairing and target searches."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from balle2018.analysis import bd_rate, frontier
from variable_rate.figures.style import (
    BLUE,
    COLOR,
    COND,
    DELTA,
    FINAL,
    FIX,
    FULL,
    GREY,
    INK,
    LABEL,
    MARK,
    NAMES,
    ORANGE,
    PLUM,
    QUAL,
    QUANT,
    RESULTS,
    TEAL,
    polish,
    title,
)
from variable_rate.figures.training import BRANCH

LEARNED = ["baseline", FULL, COND, QUANT]
CLASSIC = ["JPEG", "JPEG2000"]
ALT = {FIX: "Fixed + Δ", COND: "Conditioning + Δ", FULL: "Full variable",
       QUANT: "Quantization only", "JPEG": "JPEG", "JPEG2000": "JPEG 2000"}


def pair(heading, subtitle, height=4.5, bottom=.255):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, height))
    fig.subplots_adjust(left=.072, right=.976, top=1 - 1.15 / height, bottom=bottom, wspace=.225)
    title(fig, heading, subtitle)
    return fig, axes


def rd(book, dataset, frame, equal=False):
    methods = [FIX, FULL, COND, QUANT] if equal else LEARNED + CLASSIC
    name = "Equal inference controls" if equal else "Rate–distortion comparison"
    subtitle = ("Five Δ values per available quality   ·   both fixed-Δ checkpoints also tested at non-unit steps"
                if equal else "Independent sweeps   ·   mean whole-file rates and decoded RGB quality   ·   higher curves are better")
    fig, axes = pair(f"{name}  /  {NAMES[dataset]}", subtitle, 4.6)
    for ax, metric, label in zip(axes, ["psnr", "ms_ssim"], ["(a) PSNR (dB)", "(b) MS-SSIM"]):
        for method in methods:
            g = frame[frame["run" if equal else "method"] == method]
            if not equal:
                g = g[g.file_bpp.between(.055, .91)]
            a = frontier(g.file_bpp, g[metric])
            if len(a) == 0:
                raise ValueError(f"No points for {method}")
            ax.plot(*a.T, marker=MARK.get(method, "D"), ms=4.8, lw=1.6, mew=.6, mec="white",
                    color=COLOR[method], ls="--" if method in CLASSIC else "-",
                    label=(ALT if equal else LABEL)[method])
        ax.set_title(label)
        if not equal:
            ax.set_xlim(.055, .91)
            ax.set_xticks([.1, .2, .3, .4, .5, .6, .7, .8])
            # Keep independent classical sweeps outside the displayed range from flattening the plot.
            visible = frame[frame.file_bpp.between(.055, .91)][metric]
            span = visible.max() - visible.min()
            ax.set_ylim(visible.min() - span * .05, min(1 if metric == "ms_ssim" else np.inf,
                                                        visible.max() + .07 * span))
        polish(ax, "File rate (bits/pixel)")
    h, labels = axes[0].get_legend_handles_labels()
    fig.legend(h, labels, ncol=len(h), loc="lower center", bbox_to_anchor=(.5, .02),
               fontsize=9.1, columnspacing=1.05, handletextpad=.5, handlelength=1.95)
    note = ("Both conditioned models have 20 settings. The single-λ models use five each; "
            "the fixed + Δ curve uses only the λ=0.0067 checkpoint." if equal else
            "The four independent fixed-rate models are one curve. Conditioning only uses "
            "four qualities at Δ=1. The classical sweeps are independent of the learned files. "
            "The displayed rate range focuses on the learned models.")
    filename = f"12-{dataset}-equal-controls" if equal else f"11-{dataset}-rate-distortion"
    source = f"variable_rate/results/delta-ablation/{dataset}/summary.csv" if equal else f"variable_rate/results/final/{dataset}/all-points.csv"
    book.add(fig, filename, f"{NAMES[dataset]}. {note} Lines connect observed nondominated "
             "dataset means separately for each metric; the operating points need not be "
             "identical between panels. Rates count headers and both entropy streams.",
             f"`{source}`.")


def control_sweeps(book, dataset, frame):
    fig, axes = pair(f"Rate control in one checkpoint  /  {NAMES[dataset]}",
                     "Full variable model   ·   four quality indices sharing weights   ·   five quantization steps per quality")
    for q, g in frame.groupby("quality"):
        g = g.sort_values("delta")
        for ax, x, y in [(axes[0], "delta", "file_bpp"), (axes[1], "file_bpp", "psnr")]:
            ax.plot(g[x], g[y], marker="os^D"[int(q)], ms=6, color=QUAL[int(q)],
                    label=f"q = {int(q)}   ·   λ = {g['lambda'].iloc[0]:g}", mec="white", mew=.7)
    axes[0].set_title("(a) Mean file rate (bits/pixel)")
    axes[1].set_title("(b) RGB PSNR (dB)")
    axes[0].set_xticks([.5, .75, 1, 1.5, 2], [".50", ".75", "1", "1.5", "2"])
    polish(axes[0], "Quantization step Δ")
    polish(axes[1], "File rate (bits/pixel)")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, loc="lower center",
               bbox_to_anchor=(.5, .01), columnspacing=1.2, handlelength=1.7)
    book.add(fig, f"13-{dataset}-control-sweeps",
             "Every marker represents a full-image mean. At a fixed q, increasing Δ reduces the "
             "number of coded bits. Overlapping curves illustrate why different control pairs "
             "can yield similar rates but different reconstruction quality.",
             f"`variable_rate/results/final/{dataset}/variable/summary.csv`.")


def effects(book, datasets):
    fig, axes = pair("Does mixed-step training help at equal PSNR?",
                     "BD-rate of mixed versus fixed-step training   ·   paired 95% image-bootstrap intervals   ·   negative favors mixed",
                     height=3.8, bottom=.185)
    fig.subplots_adjust(left=.128, wspace=.32)
    for ax, (test, ref, heading) in zip(axes, [(FULL, COND, "(a) With quality conditioning"),
                                             (QUANT, FIX, "(b) Without conditioning")]):
        ax.axvline(0, color=GREY, lw=1, ls="--")
        for i, ds in enumerate(datasets):
            frame = pd.read_csv(DELTA / ds / "bd-rate.csv")
            r = frame[(frame.test == test) & (frame.anchor == ref)].iloc[0]
            mid = r.bd_rate_percent
            color = BLUE if test == FULL else ORANGE
            ax.errorbar(mid, i, xerr=[[mid - r.low_95], [r.high_95 - mid]],
                        color=color, marker="o", capsize=4, lw=2, ms=6)
            ax.text(mid, i - .21, f"{mid:+.2f}%", ha="center", va="bottom", fontsize=10.3,
                    weight="bold", color=color)
        ax.set_yticks(range(len(datasets)), ["DIV2K val." if ds == "validation" else ds.title()
                                               for ds in datasets])
        ax.set_ylim(len(datasets) - .54, -.66)
        ax.set_title(heading)
        ax.set_xlabel("BD-rate (%)")
        ax.grid(axis="x")
        ax.spines["left"].set_visible(False)
    # Keep the two panels on one scale, including the entire bootstrap range.
    low = min(ax.dataLim.xmin for ax in axes)
    high = max(ax.dataLim.xmax for ax in axes)
    margin = .13 * (high - low)
    for ax in axes:
        ax.set_xlim(low - margin, high + margin)
    book.add(fig, "14-mixed-training-effect",
             "Mixed versus fixed-step training with identical inference controls. (a) Full variable "
             "versus conditioning + Δ; (b) quantization only versus fixed λ=0.0067 + Δ. BD-rate "
             "integrates log rate using PCHIP over each pair's shared PSNR interval. Each of 1,000 "
             "paired image resamples rebuilds both frontiers. Intervals do not estimate seed variability.",
             "`variable_rate/results/delta-ablation/*/bd-rate.csv`.")


def targeting(book, ds):
    frame = pd.read_csv(DELTA / ds / "coverage.csv")
    fig, axes = pair(f"Changing Δ at inference  /  {NAMES[ds]}",
                     "Conditioning-only checkpoint   ·   choose the closest file by bytes   ·   seven target rates",
                     height=4.3, bottom=.235)
    g = frame[frame.run == COND].sort_values("target_bpp")
    for ax, key, label in zip(axes, ["mape", "within_5pct"],
                              ["(a) Mean absolute rate error", "(b) Images within 5% of target"]):
        for j, (method, color, text) in enumerate([("delta1", GREY, "Δ = 1 only  ·  4 settings"),
                                                  ("grid", TEAL, "Vary Δ  ·  20 settings")]):
            y = g[f"{method}_{key}"]
            if key == "within_5pct":
                y = y / g.images * 100
            ax.bar(np.arange(len(g)) + (j - .5) * .37, y, .35, color=color, label=text)
        ax.set_xticks(range(len(g)), [f"{t:.2f}" for t in g.target_bpp])
        ax.yaxis.set_major_formatter(PercentFormatter(100, 0))
        ax.set_title(label)
        polish(ax, "Requested rate (bits/pixel)")
    axes[1].set_ylim(0, 100)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc="lower center",
               bbox_to_anchor=(.5, .005))
    book.add(fig, f"15-{ds}-inference-flexibility",
             f"For the same conditioning-only weights, allowing five steps per quality reduces "
             f"mean absolute percentage error from {g.delta1_mape.mean():.2f}% to {g.grid_mape.mean():.2f}% "
             "across all image–target pairs, including requests outside the measured range. "
             "Only the tested grid is used here; there is no continuous refinement.",
             f"`variable_rate/results/delta-ablation/{ds}/coverage.csv`.")


def matched(book, ds, improved=False):
    root = RESULTS / "replications/primary" if improved else DELTA
    folder = root / ds / "matched"
    summary = pd.read_csv(folder / "summary.csv").set_index("method")
    anchor = summary.loc[FIX]
    order = ["JPEG2000", QUANT, FIX, COND, FULL, "JPEG"]
    if improved:
        order.insert(3, "anchored-cosine")
    labels = {**ALT, FIX: "Fixed · λ = 0.0067", "anchored-cosine": "Anchored + cosine"}
    colors = {**COLOR, "anchored-cosine": PLUM}
    tags = [labels[n] for n in order]
    heading = "Matched sizes with anchored + cosine" if improved else "Matched file sizes"
    fig, axs = pair(f"{heading}  /  {NAMES[ds]}",
                    f"Target: each image’s fixed λ = 0.0067 file   ·   mean {anchor.file_bpp:.3f} bpp"
                    "   ·   labels show mean decoded quality", 4.85 if improved else 4.45, .155)
    fig.subplots_adjust(left=.192, right=.962, wspace=.20)
    for i, metric in enumerate(["psnr", "ms_ssim"]):
        ax = axs[i]
        values = summary.loc[order, metric]
        span = values.max() - values.min()
        ax.set_title(["(a) RGB PSNR (dB)", "(b) MS-SSIM"][i])
        ax.axvline(anchor[metric], lw=1.1, color=INK, ls="--")
        ax.set_xlim(values.min() - span * .09, values.max() + span * .32)
        ax.set_ylim(len(values) - .5, -.6)
        ax.set_yticks(range(len(values)), tags if i == 0 else [""] * len(values))
        ax.spines["left"].set_visible(False)
        ax.grid(axis="y")
        for j, (name, v) in enumerate(values.items()):
            ax.plot([anchor[metric], v], [j, j], color=colors[name], lw=1.45)
            ax.scatter(v, j, s=48, color=colors[name], edgecolor="white", lw=.7, zorder=4)
            ax.text(v + .042 * span, j, f"{v:.{2 if not i else 4}f}", va="center",
                    color=INK, fontsize=9.6, weight="bold",
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.3))
    err = summary.mean_abs_error_percent
    code = "28" if improved else "16"
    book.add(fig, f"{code}-{ds}-matched-quality",
             "Per-image byte targets use a fixed model at Δ=1 (dashed line). Learned alternatives "
             "hold the training λ at 0.0067 and search only Δ. Each point is a mean over all images, "
             f"not a value interpolated from an RD curve. Mean absolute size mismatch: JPEG "
             f"{err['JPEG']:.2f}%, JPEG 2000 {err['JPEG2000']:.2f}%, learned alternatives at most "
             f"{err.drop(CLASSIC).max():.3f}%.",
             f"`variable_rate/results/{folder.relative_to(RESULTS)}/summary.csv`.")


def paired_images(book):
    g = pd.read_csv(DELTA / "kodak/matched/per_image.csv")
    table = g.pivot(index="image", columns="method", values="psnr")
    diff = table[COND] - table[FULL]
    fig, ax = plt.subplots(figsize=(9.5, 3.55))
    fig.subplots_adjust(left=.085, right=.98, top=.755, bottom=.235)
    title(fig, "Conditioning + inference Δ versus full variable  /  Kodak",
          "Per-image difference in RGB PSNR at matched size   ·   positive values favor the conditioning-only checkpoint")
    ax.bar(np.arange(1, len(diff) + 1), diff, color=np.where(diff > 0, TEAL, BLUE), width=.7)
    ax.axhline(diff.mean(), color=INK, ls="--", lw=1.25)
    ax.set_xticks(range(1, 25), [f"{n:02d}" for n in range(1, 25)])
    ax.set_ylim(0, diff.max() * 1.23)
    ax.set_xlim(.25, 24.75)
    ax.text(.985, .93, f"Mean: {diff.mean():+.3f} dB    ·    {sum(diff > 0)}/24 positive",
            transform=ax.transAxes, ha="right", va="top", weight="bold", fontsize=10.2)
    polish(ax, "Kodak image number", "PSNR gain (dB)")
    book.add(fig, "17-kodak-paired-gains", "Difference between the conditioning-only and full variable "
             "checkpoints at the fixed λ=0.0067 file size for each Kodak image. Both use q=2 with "
             "Δ adjusted by file size alone. The horizontal line is the paired mean.",
             "`variable_rate/results/delta-ablation/kodak/matched/per_image.csv`.")


def speed(book):
    s = pd.read_csv(RESULTS / "search-cache-validation/summary.csv")
    fig, ax = plt.subplots(figsize=(8.2, 3.35))
    fig.subplots_adjust(left=.205, right=.965, top=.745, bottom=.205)
    title(fig, "Reusing encoder features during rate search",
          "Eight DIV2K validation crops   ·   0.30 bpp target   ·   all 16 selected files were byte-identical")
    for i, row in enumerate(s.itertuples()):
        for j, v in enumerate([row.original_seconds, row.cached_seconds]):
            y = 2 * i + j
            ax.barh(y, v, height=.69, color=[GREY, TEAL][j])
            ax.text(v + .11, y, f"{v:.2f} s", va="center", fontsize=9.5)
        ax.text(s.original_seconds.max() * 1.26, 2 * i + .5, f"{row.speedup:.2f}×",
                color=TEAL, weight="bold", ha="right", va="center", fontsize=13)
    ax.set_yticks([0, 1, 2, 3], ["Grid · original", "Grid · cached", "Refined · original", "Refined · cached"])
    ax.set_ylim(3.62, -.65)
    ax.set_xlim(0, s.original_seconds.max() * 1.28)
    ax.set_xlabel("Mean search time (seconds)")
    ax.grid(axis="x")
    book.add(fig, "18-search-cache", "Paired timing diagnostic on every fifth validation crop. "
             "Order alternated by image. Speedup is the ratio of mean search times including "
             "all candidate encodes, excluding decode and verification. Concurrent M4 workloads "
             "were present; this is not an isolated device benchmark.",
             "`variable_rate/results/search-cache-validation/summary.csv`.")


def targets(book, ds, improved=False):
    root = RESULTS / "replications/primary" if improved else FINAL
    path = root / ds / "targets/targets-summary.csv"
    g = pd.read_csv(path)
    heading = "Rate search with anchored + cosine" if improved else "Target-rate search"
    fig, axs = pair(f"{heading}  /  {NAMES[ds]}",
                    "All image–target pairs   ·   actual file bytes   ·   each search starts with an empty feature cache")
    for method, col, marker in [("grid", GREY, "s"), ("refined", BLUE, "^"), ("calibrated", TEAL, "o")]:
        rows = g[g.strategy == method].sort_values("target_bpp")
        for ax, metric in zip(axs, ["within_1_percent", "probes"]):
            ax.plot(rows.target_bpp, rows[metric], color=col, marker=marker, label=method.title())
    for ax, heading in zip(axs, ["(a) Files within 1% of target", "(b) Mean probes per search"]):
        ax.set_title(heading)
        polish(ax, "Target rate (bits/pixel)")
        ax.set_ylim(bottom=0)
    axs[0].set_ylim(0, 104)
    axs[0].yaxis.set_major_formatter(PercentFormatter(100))
    fig.legend(*axs[0].get_legend_handles_labels(), ncol=3, loc="lower center", bbox_to_anchor=(.5, .025))
    code = "30" if improved else "19"
    book.add(fig, f"{code}-{ds}-rate-controller", "Accuracy and probe cost at seven rates. The denominator "
             "includes images for which the target was outside the measured range. Each probe "
             "serializes the file. All three strategies reuse transforms within a single search.",
             f"`variable_rate/results/{path.relative_to(RESULTS)}`.")


def fixed_effects(book, ds, frame):
    fixed = frame[frame.method == "baseline"]
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    fig.subplots_adjust(left=.222, right=.966, top=.74, bottom=.21)
    title(fig, f"Rate cost relative to four fixed models  /  {NAMES[ds]}",
          "BD-rate at equal PSNR   ·   positive values mean more bits   ·   pair-specific overlap shown in dB")
    values = []
    for name in [FULL, COND, QUANT]:
        test = frame[frame.method == name]
        try:
            values.append((name, bd_rate(fixed.file_bpp, fixed.psnr, test.file_bpp, test.psnr)))
        except ValueError:
            continue
    if not values:
        plt.close(fig)
        return
    extent = max(abs(v["bd_rate_percent"]) for _, v in values) or 1
    for i, (name, result) in enumerate(values):
        value = result["bd_rate_percent"]
        ax.barh(i, value, color=COLOR[name], height=.49)
        ax.text(max(value, 0) + .035 * extent, i, f"{value:+.2f}%", va="center", weight="bold")
        ax.text(1.65 * extent, i, f"{result['quality_min']:.2f}–{result['quality_max']:.2f} dB",
                color=GREY, va="center", ha="right", fontsize=9)
    ax.set_yticks(range(len(values)), [LABEL[name] for name, _ in values])
    ax.set_ylim(len(values) - .45, -.55)
    ax.set_xlim(min(0, min(v["bd_rate_percent"] for _, v in values)) - extent * .025, extent * 1.69)
    ax.set_xlabel("Bitrate change (%)")
    ax.spines["left"].set_visible(False)
    ax.axvline(0, color=GREY, lw=1)
    book.add(fig, f"20-{ds}-fixed-reference", "BD-rate against four fixed operating points. "
             "Conditioning only is evaluated at Δ=1. Each row integrates over its own overlap, "
             "so bar differences are not a direct pairwise comparison between rows.",
             f"`variable_rate/results/final/{ds}/all-points.csv`.")


def classical_pairs(book, ds):
    src = FINAL / ds / "matched/per_image.csv"
    data = pd.read_csv(src)
    data["difference"] = data.anchor_psnr - data.psnr
    data["target_rate"] = data.target_bytes * 8 / (data.height * data.width)
    fig, axes = pair(f"Classical codecs at matched file sizes  /  {NAMES[ds]}",
                     "Learned minus classical PSNR (dB)   ·   positive values favor the learned codec   ·   bars show paired 95% intervals")
    rng = np.random.default_rng(42)
    span = 0
    for ax, name, heading in zip(axes, ["baseline", FULL],
                                 ["(a) Four fixed models", "(b) Full variable model at Δ = 1"]):
        for kind in CLASSIC:
            group = data[(data.anchor == name) & (data.method == kind)]
            points = []
            for _, g in group.groupby("point"):
                values = g.difference.to_numpy()
                idx = rng.integers(0, len(g), (10000, len(g)))
                lo, hi = np.percentile(values[idx].mean(axis=1), [2.5, 97.5])
                points.append([g.target_rate.mean(), values.mean(), lo, hi])
            x, y, lo, hi = np.array(sorted(points)).T
            span = max(span, np.abs(lo).max(), np.abs(hi).max())
            ax.errorbar(x, y, yerr=[y - lo, hi - y], marker=MARK[kind], lw=1.65,
                        capsize=3, ms=6, color=COLOR[kind], label=f"Relative to {LABEL[kind]}")
        ax.axhline(0, color=INK, lw=1)
        ax.set_title(heading)
        polish(ax, "Mean learned file rate (bits/pixel)")
    for ax in axes:
        ax.set_ylim(-span * 1.08, span * 1.08)
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=2, loc="lower center",
               bbox_to_anchor=(.5, .015))
    errs = data.groupby("method").error_percent.agg(lambda s: s.abs().mean())
    book.add(fig, f"24-{ds}-classical-pairs", "Each learned file supplies its own byte target. "
             "The vertical axis is the image-wise difference in RGB PSNR, averaged by anchor. "
             "Error bars are paired 95% bootstrap percentile intervals over images (10,000 draws). "
             f"Mean absolute rate mismatch was {errs['JPEG']:.2f}% for JPEG and "
             f"{errs['JPEG2000']:.2f}% for JPEG 2000. All pairs are included.",
             f"`variable_rate/results/final/{ds}/matched/per_image.csv`.")


def accounting(book, ds):
    f = pd.read_csv(FINAL / ds / "variable/summary.csv")
    fig, axs = pair(f"From likelihood estimates to actual files  /  {NAMES[ds]}",
                    "Full variable model   ·   one point per control   ·   both entropy streams and the container are counted")
    for q, rows in f.groupby("quality"):
        rows = rows.sort_values("file_bpp")
        a = rows.file_bpp
        for ax, v in zip(axs, [100 * (a - rows.estimated_bpp) / a,
                               100 * (rows.header_bpp + rows.z_bpp) / a]):
            ax.plot(a, v, marker="os^D"[int(q)], ms=5.2, color=QUAL[int(q)], label=f"q = {q}")
    for ax, heading in zip(axs, ["(a) File minus estimated rate", "(b) Header and side-stream share"]):
        ax.set_title(heading)
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=1))
        ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
        polish(ax, "File rate (bits/pixel)")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=4,
               bbox_to_anchor=(.5, .012))
    book.add(fig, f"25-{ds}-rate-accounting", "Percentages use the ratio of dataset mean rates. "
             "Left: (complete file rate − likelihood estimate) / complete file rate. "
             "Right: (header + z payload) / complete file rate. The side stream is essential "
             "for conditional entropy decoding and is not simply container overhead.",
             f"`variable_rate/results/final/{ds}/variable/summary.csv`.")


def improvements(book, ds):
    folder = RESULTS / "improvements" / ds
    points = pd.read_csv(folder / "summary.csv")
    delta = pd.read_csv(folder / "bd-rate.csv").set_index("test")
    fig, axes = pair(f"Second-stage training interventions  /  {NAMES[ds]}",
                     "Matched 25k initialization   ·   equal 50k total budget   ·   five inference steps per quality")
    for name, (label, col) in BRANCH.items():
        rows = points[points.run == name]
        pts = frontier(rows.file_bpp, rows.psnr)
        axes[0].plot(*pts.T, color=col, ls="-" if "anchored" in name else "--",
                     marker="o", ms=3.5, label=label)
    axes[0].set_title("(a) RGB PSNR (dB)")
    polish(axes[0], "File rate (bits/pixel)")
    ax = axes[1]
    ax.set_title("(b) BD-rate vs original mixed model")
    ax.axvline(0, color=GREY, ls=":", lw=1)
    for i, (name, row) in enumerate(delta.iterrows()):
        label, col = BRANCH[name]
        v = row.get("bd_rate_percent", np.nan)
        if np.isfinite(v):
            ax.plot(v, i, "o", color=col, ms=6)
            if np.isfinite(row.get("low_95", np.nan)):
                ax.hlines(i, row.low_95, row.high_95, lw=2, color=col)
        value = f"{v:+.2f}%" if np.isfinite(v) else "unavailable"
        ax.text(.02, i - .25, f"{label}   {value}", color=col, weight="bold",
                transform=ax.get_yaxis_transform(), va="center", fontsize=9.5)
    ax.set_ylim(len(delta) - .6, -.6)
    ax.set_yticks([])
    ax.set_xlabel("Rate change at equal PSNR (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), ncol=4, loc="lower center",
               bbox_to_anchor=(.5, .01))
    book.add(fig, f"26-{ds}-training-interventions", "All four schedules start from the same "
             "25k checkpoint. Each is selected by validation only. Negative BD-rate indicates "
             "fewer bits than the original mixed-step schedule at equal PSNR. Intervals are "
             "paired image-bootstrap percentiles and describe these specific trained models.",
             f"`variable_rate/results/improvements/{ds}/summary.csv`, `variable_rate/results/improvements/{ds}/bd-rate.csv`.")


def render(book):
    datasets = [ds for ds in NAMES if (DELTA / ds / "bd-rate.csv").exists()]
    tests = ("kodak", "tecnick")
    primary = {ds: pd.read_csv(FINAL / ds / "all-points.csv") for ds in tests
               if (FINAL / ds / "all-points.csv").exists()}
    for ds, frame in primary.items():
        rd(book, ds, frame)
    for ds in tests:
        if ds in datasets:
            rd(book, ds, pd.read_csv(DELTA / ds / "summary.csv"), True)
    for ds in tests:
        if (FINAL / ds / FULL / "summary.json").exists():
            control_sweeps(book, ds, pd.read_csv(FINAL / ds / FULL / "summary.csv"))
    effects(book, [d for d in ("validation", "kodak", "tecnick") if d in datasets])
    for ds in tests:
        if ds in datasets:
            targeting(book, ds)
    for ds in tests:
        if (DELTA / ds / "matched/summary.csv").exists():
            matched(book, ds)
    paired_images(book)
    if (RESULTS / "search-cache-validation/summary.csv").exists():
        speed(book)
    for ds in tests:
        if (FINAL / ds / "targets/metadata.json").exists():
            targets(book, ds)
    for ds, frame in primary.items():
        fixed_effects(book, ds, frame)


def extra(book):
    for ds in ("kodak", "tecnick"):
        if (FINAL / ds / "matched/summary.json").exists():
            classical_pairs(book, ds)
        if (FINAL / ds / "variable/summary.json").exists():
            accounting(book, ds)
    for ds in ("validation", "kodak", "tecnick"):
        if (RESULTS / "improvements" / ds / "completed.json").exists():
            improvements(book, ds)
