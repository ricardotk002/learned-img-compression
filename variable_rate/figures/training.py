"""Training figures use logged observations, not resampled test metrics."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

from balle2018.analysis import frontier
from balle2018.runtime import ROOT, method_name
from variable_rate.experiments import run_dir
from variable_rate.figures.style import (
    BLUE,
    COLOR,
    COND,
    FINAL,
    FIX,
    FIXED,
    FULL,
    GREY,
    INK,
    LABEL,
    LIGHT,
    ORANGE,
    PLUM,
    QUAL,
    QUANT,
    RUNS,
    TEAL,
    lines,
    polish,
    read,
    title,
)

BRANCH = {FULL: ("Mixed", BLUE), "anchored": ("Anchored", TEAL),
          "mixed-cosine": ("Mixed + cosine", ORANGE),
          "anchored-cosine": ("Anchored + cosine", PLUM)}


def curves(ax, folder, boundary, chosen, color):
    records = lines(folder / "validation.jsonl")
    train = pd.DataFrame(lines(folder / "train.jsonl"))
    window = round(2000 / read(folder / "config.json")["log_every"])
    smooth = train.loss.rolling(window, min_periods=window).mean()
    if boundary:
        ax.axvspan(boundary / 1000, records[-1]["step"] / 1000, color=LIGHT, zorder=-3)
        ax.axvline(boundary / 1000, color="#8698B1", lw=.9, ls="--")
    ax.plot(train.step / 1000, smooth, color="#93A3B5", lw=1.05)
    for stage in ("fixed", "mixed"):
        obs = [r for r in records if r["phase"] == stage]
        if obs:
            ax.plot([r["step"] / 1000 for r in obs], [r["loss"] for r in obs], color=color)
    selected = next(r for r in records if r["step"] == chosen)
    ax.scatter([chosen / 1000], [selected["loss"]], color=color, s=49, zorder=5,
               edgecolor="white", linewidth=1.2)
    ax.set_yscale("log")
    low, high = ax.get_ylim()
    ticks = [i * j for j in (.1, 1, 10) for i in (1, 1.5, 2, 3, 5, 7) if low < i * j < high]
    if len(ticks) > 5:
        ticks = ticks[::2]
    ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlim(0, records[-1]["step"] / 1000 * 1.035)
    ax.grid(axis="y")
    ax.text(.945, .9, f"Selected: {chosen / 1000:g}k", transform=ax.transAxes, color=color,
            ha="right", va="top", weight="bold", fontsize=9)


def all_runs(book):
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.3))
    fig.subplots_adjust(left=.055, right=.985, top=.774, bottom=.13, hspace=.52, wspace=.29)
    title(fig, "Training and checkpoint selection  /  seven 50k runs",
          "Rate–distortion loss (log scale)   ·   independent vertical scales   ·   dots mark validation-selected checkpoints")
    for ax, name in zip(axes.flat, FIXED + [COND, QUANT, FULL]):
        folder = run_dir(name)
        chosen = read(folder / "coding-verification.json")["selected_step"]
        curves(ax, folder, 25000, chosen, COLOR[name])
        ax.set_xticks([0, 25, 50])
        ax.set_title(LABEL[name], color=COLOR[name], fontsize=10.2, pad=6)
    ax = axes[-1, -1]
    ax.axis("off")
    for y, col, text in [(.9, "#93A3B5", "Training · 2k mean"), (.72, INK, "Validation · 1k steps")]:
        ax.plot([.02, .16], [y, y], color=col, transform=ax.transAxes)
        ax.text(.22, y, text, va="center", transform=ax.transAxes, fontsize=9.3)
    ax.text(.02, .49, "After 25k updates", weight="bold", color=BLUE, transform=ax.transAxes)
    ax.text(.02, .395, "All schedules restart.\nOnly the full and\nquantization-only runs\nbegin sampling Δ.",
            color=GREY, va="top", transform=ax.transAxes, linespacing=1.28, fontsize=9.3)
    fig.text(.5, .025, "Optimizer updates (thousands)", ha="center")
    book.add(fig, "05-training-all-runs",
             "Training curves are trailing means of the logged minibatch samples over 2,000 updates. "
             "Validation uses 40 held-out DIV2K crops. The mixed-stage objective averages Δ = 0.5, 1, 2; "
             "the preceding stage uses Δ = 1. Compare trends within each panel, not loss magnitudes "
             "across λ or stages. The phase-specific best checkpoint is used for file tests.",
             "`{balle2018,variable_rate}/runs/final/*/{train.jsonl,validation.jsonl,coding-verification.json}`.")


def convergence(book):
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 3.9))
    fig.subplots_adjust(left=.08, right=.97, top=.7, bottom=.17, wspace=.25)
    title(fig, "Conditioned training at a common quantization step",
          "DIV2K validation   ·   Δ = 1 for both models   ·   mean loss across four λ values   ·   lower is better")
    for name in (FULL, COND):
        folder = run_dir(name)
        hist = lines(folder / "validation.jsonl")
        chosen = read(folder / "coding-verification.json")["selected_step"]
        step = np.array([row["step"] / 1000 for row in hist])
        loss = np.array([np.mean([p["loss"] for p in row["operating_points"] if p["delta"] == 1])
                         for row in hist])
        for i, ax in enumerate(axs):
            idx = step >= (26 if i else 1)
            ax.plot(step[idx], loss[idx], color=COLOR[name], marker="o" if i else None,
                    ms=3.3, label=LABEL[name], linestyle="--" if name == COND else "-")
            ax.scatter([chosen / 1000], loss[step == chosen / 1000], color=COLOR[name],
                       s=60, edgecolor="white", zorder=5)
    axs[0].axvline(25, color=GREY, ls=":", lw=1)
    axs[0].set_xticks([0, 10, 20, 30, 40, 50])
    axs[0].set_ylabel("Rate–distortion loss")
    axs[0].legend()
    for ax, desc in zip(axs, ["(a) Entire training run", "(b) Second stage enlarged"]):
        ax.set_title(desc)
        polish(ax, "Updates (thousands)")
    book.add(fig, "06-common-step-validation",
             "Recomputing validation loss at Δ=1 avoids the change in the validation grid at the "
             "25k boundary. The highlighted checkpoints are the ones selected by each original "
             "training objective. The final 50k snapshot is not used for evaluation.",
             "`variable_rate/runs/final/{variable,conditioning-only}/validation.jsonl`.")


def pilots(book):
    fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.85))
    fig.subplots_adjust(left=.055, right=.98, bottom=.18, top=.69, wspace=.32)
    title(fig, "From 90-minute pilots to the 50k-update experiments",
          "Pilot training loss and validation (log scale) at left   ·   measured Kodak file rates at right")
    ax = axes[-1]
    for i, key in enumerate(["baseline", "variable"]):
        method = ROOT / method_name(key)
        folder = method / "runs/div2k-pilot"
        pilot = pd.read_csv(method / "results/div2k-pilot/summary.csv")
        final = pd.read_csv(FINAL / "kodak" / (FIX if i == 0 else FULL) / "summary.csv")
        curves(axes[i], folder, 15563 if i else None, pilot.training_step.iloc[0], COLOR[key])
        axes[i].set_xlabel("Updates (thousands)")
        axes[i].set_title(["(a) Fixed pilot", "(b) Variable pilot"][i])
        for df, marker, label in [(pilot, "o", "Pilot"), (final, "D", "50k")]:
            pts = frontier(df.file_bpp, df.psnr)
            ax.plot(*pts.T, marker=marker, ms=4.5, color=COLOR[key], mfc="white" if df is pilot else COLOR[key],
                    ls="--" if df is pilot else "-", label=label if i else None)
    ax.set_title("(c) Kodak · RGB PSNR (dB)")
    ax.legend(loc="lower right")
    polish(ax, "File rate (bpp)")
    book.add(fig, "07-pilot-to-final", "Time-limited pilot training and evaluation. Grey is sampled "
             "training loss, averaged over 2k updates; color shows validation. Panel (c) uses "
             "the variable model's nondominated mean PSNR points (blue) and individual fixed "
             "λ=0.0067 models (black). Pilots and final runs have different training schedules.",
             "`{balle2018,variable_rate}/{runs,results}/div2k-pilot/`, `variable_rate/results/final/kodak/`.")


def controls(book):
    fig, axs = plt.subplots(1, 2, figsize=(9.4, 4))
    fig.subplots_adjust(left=.087, right=.978, top=.708, bottom=.18, wspace=.275)
    title(fig, "How the quality levels separate during training",
          "Full variable model   ·   DIV2K validation   ·   fixed evaluation step Δ = 1   ·   dashed line marks the stage change")
    data = pd.DataFrame([dict(p, step=row["step"] / 1000)
                         for row in lines(RUNS / "final/variable/validation.jsonl")
                         for p in row["operating_points"] if p["delta"] == 1])
    for i, (metric, desc) in enumerate([("bpp", "(a) Estimated rate (bpp)"),
                                        ("mse", "(b) RGB mean squared error")]):
        ax = axs[i]
        for q, group in data.groupby("quality"):
            ax.plot(group.step, group[metric] * (1000 if i else 1), color=QUAL[q], label=f"q = {q}")
        polish(ax, "Updates (thousands)")
        ax.set_title(desc + ("  × 10⁻³" if i else ""))
        ax.axvline(25, color=GREY, lw=1, ls="--")
        ax.set_xlim(0, 51)
    axs[1].legend(ncol=2, columnspacing=.95, loc="upper right")
    book.add(fig, "08-learning-quality-levels", "Quality separation in the conditioned model. "
             "Rate is the likelihood estimate including both streams; MSE is measured on "
             "unclamped validation outputs. File-based rate and decoded quality are shown separately.",
             "`variable_rate/runs/final/variable/validation.jsonl`.")


def budget(book):
    fig, axs = plt.subplots(1, 3, figsize=(9.6, 2.85))
    fig.subplots_adjust(left=.135, right=.975, top=.585, bottom=.09, wspace=.18)
    title(fig, "Cost of supporting four quality levels",
          "Four independent fixed models versus one shared conditional model   ·   original training budget on Apple M4")
    names = FIXED + [FULL]
    cost = [read(run_dir(n) / "coding-verification.json")["training_seconds"] / 3600 for n in names]
    storage = [pd.read_csv(FINAL / "kodak" / n / "summary.csv").parameter_bytes.iloc[0] / 1e6 for n in names]
    for i, (a, b, desc, fmt) in enumerate([
            (sum(storage[:-1]), storage[-1], "Weights (MB)", ".2f"),
            (200, 50, "Updates (thousands)", ".0f"),
            (sum(cost[:-1]), cost[-1], "Training time (hours)", ".2f")]):
        ax = axs[i]
        ax.set_title(desc, fontsize=10.4)
        ax.barh([1, 0], [a, b], color=[INK, BLUE], height=.57)
        ax.set_xlim(0, a * 1.34)
        ax.set_ylim(-.57, 1.57)
        for y, v in enumerate([b, a]):
            ax.text(v + a * .04, y, format(v, fmt), va="center", weight="bold", fontsize=10)
        ax.set_yticks([1, 0], ["4 fixed", "1 full variable"] if i == 0 else ["", ""])
        ax.set_xticks([])
        ax.spines[:].set_visible(False)
    book.add(fig, "09-storage-and-training-budget", f"The shared model reduces parameter storage "
             f"by {100 * (1 - storage[-1] / sum(storage[:-1])):.2f}%. Storage is trainable parameter "
             "bytes (decimal MB), excluding optimizer state. Times include validation; equal "
             "updates per checkpoint do not imply equal total updates across model families.",
             "`{balle2018,variable_rate}/runs/final/*/coding-verification.json`, "
             "`variable_rate/results/final/kodak/*/summary.csv`.")


def intervention_design(book):
    from variable_rate.experiments.run_improvements import sample

    cfg = read(RUNS / "improvements/plan.json")["jobs"]["anchored-cosine"]
    boundary = cfg["mixed_start_step"]
    steps = np.arange(boundary + 1, cfg["steps"] + 1)
    draws = np.array([[sample(cfg["control_seed"], int(i), anchored)[1] for i in steps]
                      for anchored in (False, True)])
    # Keep the atom at exactly 1 separate from the continuous log-uniform component.
    edges = 2. ** np.linspace(-1, 1, 9)
    fractions = []
    for d in draws:
        counts, _ = np.histogram(d[d != 1], bins=edges)
        fractions.append(np.insert(counts, 4, (d == 1).sum()) * 100 / len(d))
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.6))
    fig.subplots_adjust(left=.085, right=.978, top=.735, bottom=.29, wspace=.26)
    title(fig, "Follow-up design  /  two sampling rules × two learning-rate schedules",
          "Shared 25k warm start   ·   same crops and quality draws   ·   planned controls for 25k further updates per branch")
    a, b = axes
    for j, (name, col) in enumerate([("Mixed", BLUE), ("Anchored", TEAL)]):
        a.bar(np.arange(9) + (j - .5) * .38, fractions[j], width=.36, color=col, label=name)
    a.text(4.19, fractions[1][4] + 1.5, f"{fractions[1][4]:.1f}%", color=TEAL, ha="center",
           weight="bold")
    a.set_title("(a) Share of updates (%)")
    a.set_xticks([0, 2, 4, 6, 8], ["0.55", "0.77", "= 1", "1.30", "1.83"])
    a.set_ylim(0, 62)
    a.legend(loc="upper left", fontsize=9)
    polish(a, "Δ bin center (log spacing) or exact anchor")
    ref = pd.DataFrame(lines(RUNS / "final/variable/train.jsonl"))
    ref = ref[ref.step > boundary]
    b.plot(ref.step / 1000, ref.lr * 1e5, color=BLUE, ls="--", label="Original plateau run")
    floor = cfg["cosine_min_lr"]
    phase = (steps - boundary - 1) / len(steps)
    lr = floor + (cfg["learning_rate"] - floor) * (1 + np.cos(np.pi * phase)) / 2
    b.plot(steps / 1000, lr * 1e5, color=PLUM, label="Planned cosine decay")
    b.set_title("(b) Main learning rate  × 10⁻⁵")
    b.set_ylim(0, 11.2)
    b.legend(loc="lower left", fontsize=9)
    polish(b, "Updates (thousands)")
    fig.text(.5, .06, "Original: mixed + plateau      |      New: anchored + plateau, anchored + cosine, mixed + cosine",
             ha="center", color=INK, fontsize=10, weight="bold")
    book.add(fig, "10-follow-up-design", "Experimental design, not outcome data. The sampling "
             "histograms replay the deterministic seed-42 control sequence in eight equal log bins "
             "and a separate exact Δ=1 bin. The plateau trace is measured on the original mixed "
             "run; the anchored plateau schedule can respond differently to validation. Cosine "
             "decay is specified in advance. No optimizer or weight initialization is repeated.",
             "`variable_rate/runs/improvements/plan.json`, `variable_rate/experiments/run_improvements.py`, `variable_rate/runs/final/variable/train.jsonl`.")


def branches(book):
    fig, axs = plt.subplots(1, 2, figsize=(9.6, 4.4))
    fig.subplots_adjust(left=.067, right=.98, top=.733, bottom=.27, wspace=.24)
    title(fig, "Follow-up experiment  /  quantization sampling × learning rate",
          "Identical 25k checkpoint, training images and quality draws   ·   25k additional updates per branch")
    handles = []
    for name, (label, col) in BRANCH.items():
        folder = RUNS / ("final" if name == FULL else "improvements") / name
        df = pd.DataFrame([row for row in lines(folder / "train.jsonl") if row["step"] > 25000])
        val = pd.DataFrame([row for row in lines(folder / "validation.jsonl") if row["step"] > 25000])
        style = "-" if "anchored" in name else "--"
        axs[0].plot(df.step / 1000, df.lr * 1e5, lw=2, color=col, ls=style)
        axs[1].plot(val.step / 1000, val.loss, color=col, ls=style, lw=1.5)
        best = val.loc[val.loss.idxmin()]
        axs[1].scatter(best.step / 1000, best.loss, color=col, edgecolor="white", s=44, zorder=4)
        handles.append(Line2D([], [], color=col, ls=style, label=label))
    for ax, desc in zip(axs, ["(a) Learning rate  × 10⁻⁵", "(b) Validation rate–distortion loss"]):
        ax.set_title(desc)
        polish(ax, "Updates (thousands)")
    fig.legend(handles=handles, ncol=4, loc="lower center", bbox_to_anchor=(.5, .015))
    book.add(fig, "10b-follow-up-training", "The two cosine schedules coincide. The first "
             "factor replaces half the mixed-step samples in expectation by Δ=1. The second "
             "factor replaces plateau scheduling by cosine decay. All validation objectives "
             "use the same 12 controls. Dots denote selected checkpoints.",
             "`variable_rate/runs/improvements/`, `variable_rate/runs/final/variable/`.")


def render(book):
    all_runs(book)
    convergence(book)
    if (FINAL / "kodak" / FIX / "summary.json").exists() and all(
        (ROOT / method / "results/div2k-pilot/summary.csv").is_file()
        and (ROOT / method / "runs/div2k-pilot/train.jsonl").is_file()
        for method in ("balle2018", "variable_rate")
    ):
        pilots(book)
    controls(book)
    if all((FINAL / "kodak" / n / "summary.json").exists() for n in FIXED):
        budget(book)
    if (RUNS / "improvements/plan.json").exists():
        intervention_design(book)
    if all((RUNS / "improvements" / n / "coding-verification.json").exists()
           for n in BRANCH if n != FULL):
        branches(book)
