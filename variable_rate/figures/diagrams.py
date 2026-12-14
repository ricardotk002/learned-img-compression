"""Block diagrams in equal physical coordinates; arrows follow the implemented codec."""

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle
from PIL import Image

from variable_rate.figures.style import (
    BLUE,
    FINAL,
    GREY,
    INK,
    LIGHT,
    LINE,
    MINT,
    ORANGE,
    ROOT,
    TEAL,
    WARM,
    read,
)


class Diagram:
    def __init__(self, height, heading):
        self.fig = plt.figure(figsize=(9.4, .094 * height))
        self.ax = self.fig.add_axes([0, 0, 1, 1], xlim=(0, 100), ylim=(height, 0))
        self.ax.axis("off")
        self.text(2, 3.1, heading, 15, bold=True, align="left")

    def text(self, x, y, value, size=10, color=INK, bold=False, align="center"):
        self.ax.text(x, y, value, ha=align, va="center", fontsize=size, color=color,
                     weight="bold" if bold else "normal", zorder=6)

    def box(self, x, y, w, h, label="", detail="", fill=LIGHT, edge=BLUE, size=10.2):
        self.ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                          boxstyle="round,pad=0,rounding_size=0.65",
                          linewidth=1, edgecolor=edge, facecolor=fill, zorder=2))
        if label:
            self.text(x, y - (1.35 if detail else 0), label, size, edge, True)
        if detail:
            self.text(x, y + 1.45, detail, 9.4)

    def arrow(self, *pts, color=INK, dashed=False):
        if len(pts) > 2:
            self.ax.plot(*zip(*pts[:-1]), color=color, lw=1.2, ls="--" if dashed else "-", zorder=3)
        self.ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=4,
                         arrowprops=dict(arrowstyle="-|>", mutation_scale=10.8,
                                         shrinkA=0, shrinkB=0, color=color, lw=1.2,
                                         ls="--" if dashed else "-"))

    def dot(self, x, y, color=INK):
        self.ax.plot(x, y, "o", ms=3.9, color=color, zorder=5)

    def strip(self, y, h, fill="#F2F5F8"):
        self.ax.add_patch(Rectangle((2, y), 96, h, facecolor=fill, edgecolor="none", zorder=0))

    def photo(self, x, y, path):
        with Image.open(path) as im:
            crop = im.crop((382, 82, 654, 354))
            self.ax.imshow(crop, extent=(x - 4.5, x + 4.5, y + 4.5, y - 4.5), aspect="auto")


def hyperprior(book):
    d = Diagram(51, "Scale hyperprior  /  fixed-rate image codec")
    d.text(2, 7.3, "ENCODER", 9, BLUE, True, "left")
    d.text(50, 7.3, "FILE", 9, ORANGE, True)
    d.text(98, 7.3, "DECODER", 9, BLUE, True, "right")
    d.box(50, 25, 11, 31, fill=WARM, edge=ORANGE)
    for y, symbol in [(13.8, "y"), (36.2, "z")]:
        d.text(50, y, f"${symbol}$ stream", 10.5, ORANGE, True)
        d.text(50, y + 2.45, "rANS", 9, ORANGE)
        d.arrow((42, y), (44.5, y))
        d.arrow((55.5, y), (58, y))
    d.text(50, 23.7, "Header", 9.7, ORANGE, True)
    d.text(50, 26.4, "Size, model", 8.8)
    d.text(50, 28.4, "and controls", 8.8)
    d.photo(6.5, 13.8, ROOT / "balle2018/data/kodak/kodim23.png")
    d.text(6.5, 20.1, "RGB  $x$", 10)
    fixed = FINAL / "kodak/baseline-lambda0.0067"
    if (fixed / "summary.json").exists():
        df = pd.read_csv(fixed / "per_image.csv")
        d.photo(93.5, 13.8, fixed / df[df.image.str.endswith("kodim23.png")].reconstruction.iloc[0])
    else:
        d.box(93.5, 13.8, 9, 8, r"$\hat{x}$", "RGB")
    d.text(93.5, 20.1, r"Output  $\hat{x}$", 10)
    for x, name, detail in [(19, "Analysis $g_a$", "4 × stride 2"),
                            (36, "Main encode", r"$\mathrm{round}(y)$"),
                            (64, "Main decode", r"recover $\hat{y}$"),
                            (81, "Synthesis $g_s$", "4 × upsample")]:
        d.box(x, 13.8, 12.5 if x in (19, 81) else 12, 7.8, name, detail, size=9.9)
    for a, b in [(11, 12.75), (25.25, 30), (70, 74.75), (87.25, 89)]:
        d.arrow((a, 13.8), (b, 13.8))
    d.text(27.5, 11.9, "$y$", 11)
    d.text(72.3, 11.9, r"$\hat y$", 11)
    d.dot(27.5, 13.8)
    d.arrow((27.5, 13.8), (27.5, 24.8), (19, 24.8), (19, 32.3), color=TEAL)
    d.text(23.2, 22.8, "$|y|$", 11, TEAL)
    d.box(19, 36.2, 14, 7.8, "Hyper-analysis", "$h_a$  ·  ↓4", MINT, TEAL, 9.7)
    d.arrow((26, 36.2), (30, 36.2), color=TEAL)
    d.text(28, 34.5, "$z$", 11, TEAL)
    for x, label in [(36, "Side encode"), (64, "Side decode")]:
        d.box(x, 36.2, 12, 7.8, label, "factorized", MINT, TEAL, 9.5)
        d.box(x, 25, 12, 6.5, "Scale model", "$h_s$  ·  ↑4", MINT, TEAL, 9.3)
        d.arrow((x, 32.3), (x, 28.25), color=TEAL)
        d.arrow((x, 21.75), (x, 17.7), color=TEAL)
        d.text(x + 1.8, 30.3, r"$\hat{z}$", 11, TEAL)
        d.text(x + 1.8, 19.6, r"$\sigma$", 11, TEAL)
    d.text(74, 31, "Decode the side stream first", 10.2, TEAL, True, "left")
    d.text(74, 35.6, "Both sides reconstruct the same\nscales for the zero-mean\nGaussian model of the main latent.",
           9.4, GREY, align="left")
    d.strip(43, 6.4)
    d.text(50, 46.2, r"Main transform: 5 × 5 filters, GDN / inverse GDN     •     $N=128$, $M=192$"
           r"     •     Latent resolution: $y$ at 1/16, $z$ at 1/64 per axis", 9.7)
    book.add(d.fig, "01-scale-hyperprior",
             "Scale-only hyperprior with a factorized side prior. The encoder locally decodes "
             "the side information to obtain the same Gaussian scales as the decoder. The "
             "whole-file rate includes both rANS streams and the header. Thumbnails: Kodak 23.",
             "`balle2018/model.py`, `balle2018/bitstream.py`, `balle2018/codec.py`.")


def variable(book):
    d = Diagram(51, "Conditional variable-rate codec  /  two independent controls")
    d.box(25, 11.5, 46, 10, fill=LIGHT, edge=BLUE)
    d.text(4, 9, "Quality index  q", 11.3, BLUE, True, "left")
    d.text(4, 12, r"Every convolution:  $u'=\mathrm{softplus}(a_q)\odot u+b_q$", 10.4, align="left")
    d.text(4, 14.6, "Channel-wise scale and bias in all four transforms", 9.5, GREY, align="left")
    d.box(75, 11.5, 46, 10, fill=WARM, edge=ORANGE)
    d.text(54, 9, "Quantization step  Δ", 11.3, ORANGE, True, "left")
    d.text(54, 12, r"Main symbols:  $k=\mathrm{round}(y/\Delta)$      ·      $\hat{y}=\Delta k$", 10.4, align="left")
    d.text(54, 14.6, "Smaller steps usually cost more bits. The side step stays at 1.", 9.1, GREY, align="left")
    d.text(2, 19.4, "MAIN LATENT", 9, BLUE, True, "left")
    d.text(98, 19.4, "q AND Δ TRAVEL IN THE HEADER", 9, GREY, True, "right")
    d.text(3.4, 25.4, "$x$", 15)
    d.text(96.4, 25.4, r"$\hat{x}$", 15)
    for x, w, label, detail, fill, edge in [
        (15, 14, "Analysis", "$g_a(x;q)$", LIGHT, BLUE),
        (34, 14, "Quantize", "$y/\\Delta$ → $k$", WARM, ORANGE),
        (53, 16, "Gaussian rANS", "encode / decode", "#F1F4F7", INK),
        (70, 11, "Restore", r"$\Delta k$", WARM, ORANGE),
        (86, 13, "Synthesis", r"$g_s(\hat{y};q)$", LIGHT, BLUE),
    ]:
        d.box(x, 25.4, w, 7.6, label, detail, fill, edge)
    for a, b in [(5, 8), (22, 27), (41, 45), (61, 64.5), (75.5, 79.5), (92.5, 95)]:
        d.arrow((a, 25.4), (b, 25.4))
    d.text(24.4, 23.5, "$y$", 11)
    d.text(43, 23.5, "$k$", 11)
    d.text(62.7, 23.5, "$k$", 11)
    d.text(77.5, 23.5, r"$\hat{y}$", 11)
    d.dot(24.3, 25.4)
    d.arrow((24.3, 25.4), (24.3, 32.1), (13, 32.1), (13, 34.8), color=TEAL)
    d.text(20.4, 30.4, "$|y|$", 10.3, TEAL)
    d.box(13, 38.5, 17, 7.4, "Hyper-analysis", r"$h_a(|y|;q)$")
    d.box(32.5, 38.5, 15.5, 7.4, "Side stream", r"$z$ → rANS → $\hat{z}$", MINT, TEAL)
    d.box(53, 38.5, 18, 7.4, "Hyper-synthesis", r"$\sigma=h_s(\hat{z};q)$")
    d.arrow((21.5, 38.5), (24.75, 38.5), color=TEAL)
    d.arrow((40.25, 38.5), (44, 38.5), color=TEAL)
    d.arrow((53, 34.8), (53, 29.2), color=ORANGE)
    d.text(55, 32, r"$\sigma/\Delta$", 11.3, ORANGE, True, "left")
    d.text(66, 35.5, "Probability model", 10.3, ORANGE, True, "left")
    d.text(66, 39.5, "Scale the Gaussian in symbol units\nbefore coding. The decoder applies\nthe same scale conversion.", 9.7, GREY, align="left")
    d.strip(44.6, 5)
    d.text(50, 47.1, "q = 0, 1, 2, 3    →    λ = 0.0018, 0.0035, 0.0067, 0.013      •      Δ ∈ [0.5, 2]      •      Shared convolutional weights", 10)
    book.add(d.fig, "02-conditional-variable-rate",
             "The quality index selects channel-wise affine parameters after all 14 convolutional "
             "or transposed convolutional layers. The step Δ controls only the main symbols. "
             "Gaussian scales are lower-bounded and converted to symbol units for entropy coding. "
             "The diagram shows actual inference; training uses additive uniform noise.",
             "`variable_rate/model.py`, `variable_rate/configs/final/variable.json`.")


def design(book):
    d = Diagram(55, "Ablation design  /  seven independently trained models")
    d.text(2.2, 9, "QUALITY CONDITIONING", 9.2, GREY, True, "left")
    d.text(41.5, 8.2, "Fixed quantization", 11.1, INK, True)
    d.text(41.5, 11, "Δ = 1 throughout", 9.8, GREY)
    d.text(79.5, 8.2, "Mixed quantization", 11.1, INK, True)
    d.text(79.5, 11, "Δ = 1, then log-uniform [0.5, 2]", 9.8, GREY)
    for y, name, desc in [(20.3, "Off", "One λ per model"), (35.3, "On", "Four λ values shared")]:
        d.text(2.3, y - 1.5, name, 13, INK, True, "left")
        d.text(2.3, y + 1.7, desc, 10, GREY, align="left")
    for x, y, name, sub, detail, n, m, fill, col in [
        (41.5, 20.3, "Fixed baselines", "4 models × 1 setting", "One model per λ", 1, 1, "#F1F4F7", INK),
        (79.5, 20.3, "Quantization only", "1 model × 5 settings", "Single λ = 0.0067", 1, 5, WARM, ORANGE),
        (41.5, 35.3, "Conditioning only", "1 model × 4 settings", "Four quality indices", 4, 1, MINT, TEAL),
        (79.5, 35.3, "Full variable rate", "1 model × 20 settings", "Four qualities × five steps", 4, 5, LIGHT, BLUE),
    ]:
        d.box(x, y, 36.5, 13.4, fill=fill, edge=col)
        d.text(x - 16.5, y - 3.2, name, 11.6, col, True, "left")
        d.text(x - 16.5, y, sub, 10.3, INK, align="left")
        d.text(x - 16.5, y + 3, detail, 9.4, GREY, align="left")
        for i in range(n):
            for j in range(m):
                d.ax.plot(x + 11.9 + 1.82 * (j - (m - 1) / 2),
                          y + 1.82 * (i - (n - 1) / 2), "o", color=col, ms=5.8)
    d.text(2.2, 45.6, "TRAINING", 9.2, GREY, True, "left")
    d.text(19, 45.6, "50,000 updates per model   ·   760 DIV2K originals   ·   batch 2   ·   256 × 256 crops   ·   seed 42",
           9.9, align="left")
    d.strip(48.4, 5.2)
    d.text(50, 51, "Primary test: 33 files per image.  Additional ablation: apply the same five Δ values to both columns.", 10)
    book.add(d.fig, "03-ablation-design",
             "Two training factors: quality conditioning and variable quantization. Each dot is "
             "a primary operating point per checkpoint; rows encode qualities and columns encode "
             "steps. All seven runs share the update budget and restart the learning-rate schedule "
             "at 25k. The extra inference ablation uses the λ=0.0067 fixed checkpoint.",
             "`variable_rate/runs/final/plan.json`, `variable_rate/experiments/evaluate_delta.py`.")


def controller(book):
    d = Diagram(54, "Validation-calibrated rate control")
    table = pd.DataFrame(read(FINAL / "calibration.json")["controls"])
    d.text(2, 7.1, "OFFLINE   /   VALIDATION ONLY", 9.6, TEAL, True, "left")
    d.box(12, 15.9, 20, 8.4, "40 DIV2K crops", "512 × 512 RGB", MINT, TEAL)
    d.box(36, 15.9, 21, 8.4, "Encode 20 settings", "mean bpp and PSNR", MINT, TEAL)
    d.arrow((22, 15.9), (25.5, 15.9), color=TEAL)
    d.arrow((46.5, 15.9), (50, 15.9), color=TEAL)
    mini = d.fig.add_axes([.51, 1 - 21.7 / 54, .194, 12 / 54])
    p = table[table.efficient].sort_values("bpp")
    mini.scatter(table.bpp, table.psnr, color="#95A3B4", s=14, marker="x", linewidths=1)
    mini.plot(p.bpp, p.psnr, "o-", color=TEAL, ms=3.5, lw=1.2)
    mini.set(xticks=[], yticks=[])
    mini.set_xlabel("File bpp", fontsize=9, labelpad=1)
    mini.text(.02, 1.04, "PSNR", transform=mini.transAxes, fontsize=9, color=GREY)
    d.arrow((71, 15.9), (74.5, 15.9), color=TEAL)
    d.box(86.25, 15.9, 23.5, 8.4, "Store control table",
          f"{len(p)} efficient points flagged", MINT, TEAL)
    d.ax.plot([2, 98], [25, 25], color=LINE, lw=1)
    d.text(2, 27.3, "ONLINE   /   TEST IMAGE AND TARGET BITRATE", 9.6, BLUE, True, "left")
    d.arrow((86.25, 20.1), (86.25, 29.4), (13, 29.4), (13, 31.5), color=TEAL, dashed=True)
    d.box(13, 35.7, 22, 8.4, "Rank quality indices", "frontier, then log-rate gap")
    d.box(39, 35.7, 21, 8.4, "Test endpoints", "Δ = 0.5 and 2")
    d.box(63.5, 35.7, 19, 8.4, "Refine bracket", "8 geometric midpoints")
    d.box(87.5, 35.7, 21, 8.4, "Closest file", "minimum |bpp − target|", WARM, ORANGE)
    d.arrow((24, 35.7), (28.5, 35.7))
    d.arrow((49.5, 35.7), (54, 35.7))
    d.text(51.7, 33.8, "Yes", 8.5, TEAL, True)
    d.arrow((73, 35.7), (77, 35.7))
    d.arrow((39, 39.9), (39, 44.1), (13, 44.1), (13, 39.9), color=BLUE)
    d.text(26, 42.3, "No bracket: try next q", 9.6, BLUE)
    d.arrow((39, 44.1), (87.5, 44.1), (87.5, 39.9), color=ORANGE)
    d.text(64, 42.3, "No q brackets the target: use closest probe", 9.3, ORANGE)
    d.strip(47.4, 5)
    d.text(50, 49.9, "Each probe measures the complete file. Features are reused within a quality; test PSNR never selects a file.", 9.7)
    book.add(d.fig, "04-calibrated-rate-controller",
             "The 40 validation images define efficient quality–step pairs. Candidate qualities "
             "are prioritized using the frontier and distance to the requested log-rate. "
             "At inference the encoder refines the first bracket by geometric bisection and "
             "returns the closest actual file among all probes. Exact rate is not guaranteed.",
             "`variable_rate/results/final/calibration.json`, `variable_rate/calibration.py`, `variable_rate/search_cache.py`.")


def render(book):
    for fn in (hyperprior, variable, design, controller):
        fn(book)
