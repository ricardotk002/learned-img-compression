"""Shared typography, codec identities, and print exports."""

import json

import matplotlib as mpl

from balle2018.runtime import ROOT

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

RUNS = ROOT / "variable_rate/runs"
RESULTS = ROOT / "variable_rate/results"
OUT = RESULTS / "figures"
FINAL = RESULTS / "final"
DELTA = RESULTS / "delta-ablation"
INK, GREY, LINE = "#12263C", "#485E72", "#D6E0E8"
BLUE, TEAL, ORANGE = "#3158BC", "#007967", "#B04A0A"
PLUM, RED = "#804690", "#AC3657"
LIGHT, MINT, WARM = "#EDF3FF", "#E1F4EF", "#FFF0DF"
FULL, COND, QUANT = "variable", "conditioning-only", "quantization-only"
FIX = "baseline-lambda0.0067"
FIXED = [f"baseline-lambda{lam}" for lam in ("0.0018", "0.0035", "0.0067", "0.013")]
LABEL = {FULL: "Full variable", COND: "Conditioning only", QUANT: "Quantization only",
         "baseline": "Fixed models", "JPEG": "JPEG", "JPEG2000": "JPEG 2000",
         **{k: f"Fixed · λ = {k.split('lambda')[1]}" for k in FIXED}}
COLOR = {FULL: BLUE, COND: TEAL, QUANT: ORANGE, "baseline": INK, "JPEG": "#7B828D",
         "JPEG2000": PLUM, **dict.fromkeys(FIXED, INK)}
MARK = {FULL: "o", COND: "s", QUANT: "^", "baseline": "D", "JPEG": "X", "JPEG2000": "v"}
QUAL = [TEAL, BLUE, ORANGE, PLUM]
NAMES = {"kodak": "Kodak · 24 images", "tecnick": "Tecnick · 100 images",
         "validation": "DIV2K · 40 validation crops"}
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 10,
    "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 10, "axes.labelpad": 6, "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": LINE, "axes.spines.right": False, "axes.spines.top": False,
    "axes.axisbelow": True, "grid.color": LINE, "grid.linewidth": 0.6,
    "xtick.color": GREY, "ytick.color": GREY, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 6, "ytick.major.pad": 5,
    "legend.frameon": False, "legend.fontsize": 9.3, "lines.linewidth": 1.85,
    "lines.solid_capstyle": "round", "pdf.fonttype": 42, "svg.fonttype": "path",
    "savefig.facecolor": "white", "figure.facecolor": "white", "image.interpolation": "nearest",
})


def read(path):
    return json.loads(path.read_text())


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def title(fig, heading, subtitle=None):
    h = fig.get_figheight()
    fig.text(.034, 1 - .13 / h, heading, weight="bold", fontsize=14.5, va="top")
    if subtitle:
        fig.text(.035, 1 - .435 / h, subtitle, fontsize=9.5, color=GREY, va="top")


def polish(ax, x=None, y=None):
    ax.grid(axis="y")
    if x:
        ax.set_xlabel(x)
    if y:
        ax.set_ylabel(y)


class Book:
    def __init__(self, out=OUT):
        self.out = out
        for fmt in ("png", "pdf", "svg"):
            (out / fmt).mkdir(parents=True, exist_ok=True)
        self.pages = []
        self.pdf = PdfPages(out / "all-figures.pdf", metadata={"Title": "Learned image compression"})

    def add(self, fig, key, caption, sources):
        print(key, flush=True)
        self.pages.append((key, caption, sources))
        # Same canvas and crop for all formats, including vector PDF in LaTeX.
        for fmt in ("png", "pdf", "svg"):
            fig.savefig(self.out / fmt / f"{key}.{fmt}", dpi=400)
        self.pdf.savefig(fig, dpi=400)
        plt.close(fig)

    def close(self):
        self.pdf.close()
        index = ["# Report figures", "", "[All figures (PDF)](all-figures.pdf) · "
                 "[Contact sheet](overview.jpg)", "",
                 "PDF and SVG retain vector lines and text outlines or embedded fonts. "
                 "PNG files are 400 dpi. Photographs retain their original pixel detail. "
                 "Suggested captions and underlying measurements follow.", ""]
        canvas = Image.new("RGB", (1520, 350 * ((len(self.pages) + 1) // 2)), "#E6EBF1")
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.truetype(mpl.font_manager.findfont("DejaVu Sans"), 16)
        for i, (key, caption, sources) in enumerate(self.pages):
            links = " · ".join(f"[{fmt.upper()}]({fmt}/{key}.{fmt})" for fmt in ("pdf", "svg", "png"))
            index.extend([f"### {key}", "", links, "", caption, "", f"Data: {sources}", ""])
            with Image.open(self.out / "png" / f"{key}.png") as im:
                im.thumbnail((734, 295), Image.Resampling.LANCZOS)
                x, y = i % 2 * 760, i // 2 * 350
                draw.rectangle((x + 6, y + 5, x + 754, y + 308), fill="white")
                canvas.paste(im, (x + (760 - im.width) // 2, y + 8 + (295 - im.height) // 2))
                draw.text((x + 12, y + 315), key, fill=INK, font=font)
        canvas.save(self.out / "overview.jpg", quality=92)
        (self.out / "README.md").write_text("\n".join(index))
