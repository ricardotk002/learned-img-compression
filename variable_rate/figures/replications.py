"""Publication panels for verified replication results, never partial training logs."""

import matplotlib.pyplot as plt
import pandas as pd

from balle2018.analysis import frontier
from variable_rate.experiments.run_replications import CONTROL, CURRICULUM, EXTENDED, METHODS, SEEDS
from variable_rate.figures import images, results
from variable_rate.figures.style import (
    BLUE,
    GREY,
    INK,
    NAMES,
    ORANGE,
    PLUM,
    RESULTS,
    RUNS,
    TEAL,
    lines,
    polish,
    read,
    title,
)

ROOT = RESULTS / "replications"
ANALYSIS = ROOT / "analysis"
PRIMARY = ROOT / "primary"
TESTS = ("kodak", "tecnick")
COLORS = {"variable": BLUE, "mixed-cosine": ORANGE, "anchored-cosine": PLUM,
          "fixed-cosine": TEAL, "extended": INK, "curriculum": GREY}
LABELS = {"variable": "Original mixed", "mixed-cosine": "Mixed + cosine",
          "anchored-cosine": "Anchored + cosine", "fixed-cosine": "Δ = 1 + cosine",
          "extended": "Extended to 75k", "curriculum": "Curriculum"}


def gap(book):
    table = pd.read_csv(ANALYSIS / "common-fixed.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.55), sharex=True, sharey=True)
    fig.subplots_adjust(left=.19, right=.978, bottom=.2, top=.66, wspace=.11)
    title(fig, "How close is one variable-rate codec to four fixed models?",
          "Change in bitrate at equal PSNR   ·   one shared quality interval per dataset   ·   zero is parity with the fixed models")
    for ax, ds in zip(axes, TESTS):
        rows = table[table.dataset == ds].set_index("test")
        ax.set_title(f"{ds.title()}  /  {rows.quality_min.iloc[0]:.2f}–{rows.quality_max.iloc[0]:.2f} dB")
        ax.axvline(0, color=INK, lw=1)
        ax.set_yticks([2, 1, 0], [LABELS[m] for m in METHODS])
        for i, name in enumerate(METHODS):
            v = rows.loc[f"s42-{name}", "bd_rate_percent"]
            ax.barh(2 - i, v, color=COLORS[name], height=.55)
            ax.annotate(f"{v:+.2f}%", (v, 2 - i), (5, 0), textcoords="offset points",
                        weight="bold", va="center", color=COLORS[name])
        ax.set_xlabel("BD-rate (%)")
        ax.set_xlim(0, table.bd_rate_percent.max() * 1.34)
        ax.grid(axis="x")
        ax.spines["left"].set_visible(False)
    book.add(fig, "27-common-fixed-reference",
             "All three seed-42 variable-rate schedules are compared with the same four fixed "
             "models over the intersection of all four PSNR ranges. The interval is fixed within "
             "each panel. Pair-specific overlap yields different values in the pairwise analysis.",
             "`variable_rate/results/replications/analysis/common-fixed.csv`.")


def sampling(book, points, paired):
    methods = ["fixed-cosine", "mixed-cosine", "anchored-cosine"]
    if CURRICULUM in points.model.values:
        methods.append("curriculum")
    fig, axes = results.pair("Does training with varying Δ help under cosine decay?",
                             "Same 25k parent   ·   seed 42   ·   four quality levels × five inference steps for every model")
    for ax, ds in zip(axes, TESTS):
        for method, marker in zip(methods, "s^oD"):
            g = points[(points.dataset == ds) & (points.model == f"s42-{method}")]
            pts = frontier(g.file_bpp, g.psnr)
            ax.plot(*pts.T, marker=marker, ms=4.2, color=COLORS[method], label=LABELS[method])
        ax.set_title(f"{ds.title()}  /  RGB PSNR (dB)")
        polish(ax, "Whole-file rate (bits/pixel)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(methods),
               bbox_to_anchor=(.5, .018))
    book.add(fig, "31-cosine-sampling",
             "Only the training step distribution changes. Every model uses the same cosine "
             "schedule, checkpoint selection on the same 12 validation controls and 20 measured "
             "inference settings. Lines connect nondominated means.",
             "`variable_rate/results/replications/analysis/operating-points.csv`.")

    data = paired[paired.experiment == "sampling"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=.118, right=.97, top=.685, bottom=.18, wspace=.14)
    title(fig, "Rate effect of mixed steps with the same learning-rate schedule",
          "Reference: Δ = 1 training with cosine decay   ·   95% paired image intervals   ·   negative values favor the test")
    for ax, method in zip(axes, methods[1:3]):
        ax.set_title(LABELS[method])
        ax.axvline(0, color=GREY, lw=1, ls="--")
        for i, ds in enumerate(("validation", *TESTS)):
            r = data[(data.dataset == ds) & (data.test == method)].iloc[0]
            ax.hlines(i, r.low_95, r.high_95, color=COLORS[method], lw=2)
            ax.plot(r.bd_rate_percent, i, "o", color=COLORS[method])
            ax.annotate(f"{r.bd_rate_percent:+.2f}%", (r.bd_rate_percent, i), (0, 7),
                        textcoords="offset points", ha="center", weight="bold", color=COLORS[method])
        ax.set_yticks([0, 1, 2], ["DIV2K val.", "Kodak", "Tecnick"])
        ax.set_ylim(2.5, -.7)
        ax.margins(x=.19)
        ax.set_xlabel("BD-rate (%)")
        ax.grid(axis="x")
    book.add(fig, "32-cosine-sampling-effect",
             "Pairwise log-rate integration over shared PSNR ranges for each comparison. The "
             "three models start from identical weights and Adam states. Intervals resample "
             "images (1,000 draws) within seed 42, not independent training seeds.",
             "`variable_rate/results/replications/analysis/paired.csv` (sampling).")


def seed_effects(book, paired):
    data = paired[paired.experiment == "replication"]
    summary = pd.read_csv(ANALYSIS / "seed-summary.csv")
    if len(summary) != 9:
        return
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.45), sharey=True)
    fig.subplots_adjust(left=.08, right=.985, top=.715, bottom=.25, wspace=.12)
    title(fig, "Do the rate improvements repeat across training seeds?",
          "Each point compares two schedules from the same 25k checkpoint   ·   negative BD-rate means fewer bits")
    for ax, ds in zip(axes, ("validation", *TESTS)):
        ax.set_title(NAMES[ds], fontsize=10.4)
        ax.axhline(0, lw=1, ls="--", color=GREY)
        for i, (test, anchor) in enumerate((("mixed-cosine", "variable"),
                                           ("anchored-cosine", "variable"),
                                           ("anchored-cosine", "mixed-cosine"))):
            group = data[(data.dataset == ds) & (data.test == test) & (data.anchor == anchor)]
            for j, (seed, marker, color) in enumerate(zip(SEEDS, "o^s", (BLUE, TEAL, ORANGE))):
                value = group.loc[group.seed == seed, "bd_rate_percent"].iloc[0]
                ax.scatter(i + .16 * (j - 1), value, color=color, marker=marker, s=40, zorder=4,
                           label=f"Seed {seed}" if i == 0 else None)
            mean = group.bd_rate_percent.mean()
            ax.plot([i - .29, i + .29], [mean, mean], lw=1.5, color=INK,
                    label="Seed mean" if i == 0 else None)
        ax.set_xticks(range(3), ["Cosine\nvs original", "Both\nvs original", "Both\nvs cosine"])
        ax.set_xlim(-.48, 2.48)
        ax.grid(axis="y")
    axes[0].set_ylabel("BD-rate (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4,
               bbox_to_anchor=(.5, .008))
    book.add(fig, "33-seed-replication",
             "Original uses log-uniform steps and plateau scheduling. Cosine changes only the "
             "schedule. Both adds 50% unit-step anchoring. Each seed is an independent warm-up, "
             "with three paired continuations. Bars mark arithmetic means of the direct, "
             "within-seed contrasts; these are not confidence intervals.",
             "`variable_rate/results/replications/analysis/{paired,seed-summary}.csv`.")


def learning(book, names):
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.25), sharey=True)
    fig.subplots_adjust(left=.08, right=.985, top=.705, bottom=.26, wspace=.13)
    title(fig, "Validation after the shared warm-up",
          "One independent initialization per panel   ·   same 12 control settings   ·   markers identify selected weights")
    for seed, ax in zip(SEEDS, axes):
        ax.set_title(f"Seed {seed}")
        methods = list(METHODS)
        if seed == 42:
            methods.extend(n.split("-", 1)[1] for n in (CONTROL, CURRICULUM) if n in names)
        for method in methods:
            folder = RUNS / "replications" / f"s{seed}-{method}"
            if seed == 42 and method in METHODS:
                folder = RUNS / ("final" if method == "variable" else "improvements") / method
            history = [r for r in lines(folder / "validation.jsonl") if r["step"] > 25000]
            step = read(folder / "coding-verification.json")["selected_step"]
            ax.plot([r["step"] / 1000 for r in history], [r["loss"] for r in history],
                    color=COLORS[method], lw=1.35, label=LABELS[method])
            value = next(r["loss"] for r in history if r["step"] == step)
            ax.scatter(step / 1000, value, color=COLORS[method], edgecolor="white", s=36, zorder=5)
        polish(ax, "Updates (thousands)")
    axes[0].set_ylabel("Rate–distortion loss")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=9,
               columnspacing=1.25, bbox_to_anchor=(.5, .015))
    book.add(fig, "34-seed-training",
             "Each panel has a shared 25k warm-up within the seed. The unit-step cosine control "
             "and optional curriculum are seed-42 experiments. All selections use validation only.",
             "`variable_rate/runs/{final,improvements,replications}/*/validation.jsonl`.")


def extension(book, paired):
    data = paired[paired.experiment == "extra-budget"].set_index("dataset")
    fig, axes = results.pair("Additional training beyond the 50k budget",
                            "Seed 42   ·   anchored + cosine   ·   extension begins at the 50k endpoint, after the first cycle",
                            height=4, bottom=.18)
    for folder, color, label in ((RUNS / "improvements/anchored-cosine", PLUM, "Initial cycle"),
                                 (RUNS / "replications" / EXTENDED, INK, "Extension")):
        v = pd.DataFrame(lines(folder / "validation.jsonl"))
        step = read(folder / "coding-verification.json")["selected_step"]
        axes[0].plot(v.step / 1000, v.loss, color=color, label=label)
        axes[0].scatter(step / 1000, v.loc[v.step == step, "loss"], color=color, zorder=4)
    axes[0].axvline(50, color=GREY, ls=":", lw=1)
    axes[0].set_title("Validation rate–distortion loss")
    axes[0].legend(fontsize=9)
    polish(axes[0], "Updates (thousands)")
    ax = axes[1]
    ax.set_title("BD-rate vs 50k budget (%)")
    ax.axhline(0, color=GREY, lw=1)
    for i, ds in enumerate(("validation", *TESTS)):
        row = data.loc[ds]
        ax.vlines(i, row.low_95, row.high_95, color=INK, lw=2)
        ax.plot(i, row.bd_rate_percent, "o", color=INK)
    ax.set_xticks(range(3), ["DIV2K val.", "Kodak", "Tecnick"])
    ax.set_xlim(-.55, 2.55)
    ax.grid(axis="y")
    book.add(fig, "35-extended-training",
             "Extra-budget result, excluded from the seed replication. The extension starts "
             "at the 50k endpoint and uses a second cosine cycle from 1e−5 to 1e−6. Each "
             "cycle contributes its validation-selected checkpoint. Intervals resample images.",
             "`variable_rate/runs/replications/s42-extended/`, `variable_rate/results/replications/analysis/paired.csv`.")


def render(book):
    if not (ANALYSIS / "paired.csv").exists():
        return
    gap(book)
    for ds in TESTS:
        if (PRIMARY / ds / "matched/completed.json").exists():
            results.matched(book, ds, improved=True)
    if (PRIMARY / "kodak/matched/completed.json").exists():
        images.matched_examples(book, improved=True)
    for ds in TESTS:
        if (PRIMARY / ds / "targets/metadata.json").exists():
            results.targets(book, ds, improved=True)
    points = pd.read_csv(ANALYSIS / "operating-points.csv")
    paired = pd.read_csv(ANALYSIS / "paired.csv")
    names = set(points.model)
    if CONTROL in names:
        sampling(book, points, paired)
    if (ANALYSIS / "seed-summary.csv").exists():
        seed_effects(book, paired)
        learning(book, names)
    if EXTENDED in names:
        extension(book, paired)
