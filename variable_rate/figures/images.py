"""Qualitative panels reconstructed from actual preview and bitstream outputs."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from PIL import Image

from balle2018.runtime import recorded_path
from variable_rate.figures.style import (
    BLUE,
    COND,
    DELTA,
    FINAL,
    FIX,
    FULL,
    GREY,
    INK,
    PLUM,
    QUANT,
    RESULTS,
    RUNS,
    TEAL,
    title,
)


def panel(fig, left, top, width, pixels, label=None, footer=None, ink=INK):
    """Place an image at a given width in inches, preserving pixel aspect."""
    w, h = fig.get_size_inches()
    height = width * pixels.shape[0] / pixels.shape[1]
    ax = fig.add_axes([left / w, 1 - (top + height) / h, width / w, height / h])
    ax.imshow(pixels, interpolation="nearest")
    ax.axis("off")
    if label:
        ax.text(.5, 1.055, label, transform=ax.transAxes, ha="center", weight="bold",
                color=ink, fontsize=10.3, va="bottom")
    if footer:
        ax.text(.5, -.062, footer, transform=ax.transAxes, ha="center",
                color=GREY, fontsize=9.1, va="top", linespacing=1.25)
    return ax


def rgb(path):
    with Image.open(path) as im:
        return np.array(im.convert("RGB"))


def training_example(book):
    folder = RUNS / "final/variable/previews"
    fig = plt.figure(figsize=(9.6, 4.18))
    title(fig, "Reconstruction during training  /  DIV2K validation",
          "Same crop at every update   ·   full variable model   ·   q = 3, Δ = 1   ·   enlarged lettering below")
    for i, step in enumerate([0, 1000, 10000, 25000, 50000]):
        image = rgb(folder / (f"{step:06d}-q3-d1.png" if step else "original.png"))
        x = .19 + i * 1.86
        ax = panel(fig, x, 1.045, 1.77, image, f"{step:,} updates" if step else "Original")
        if not step:
            ax.add_patch(Rectangle((100, 292), 240, 152, linewidth=1.35,
                                   edgecolor="#FFE172", facecolor="none"))
        panel(fig, x, 2.88, 1.77, image[292:444, 100:340])
    book.add(fig, "21-training-reconstruction",
             "Validation crop 0025 and the same detail across training. Images are saved "
             "training previews, not test files. The last column shows the 50k endpoint; "
             "the selected full-model checkpoint used in the file experiments is 48k.",
             "`variable_rate/runs/final/variable/previews/`.")


def rate_example(book):
    folder = FINAL / "kodak/variable"
    data = pd.read_csv(folder / "per_image.csv")
    data = data[data.image.str.endswith("kodim23.png")]
    fig = plt.figure(figsize=(9.6, 5.15))
    title(fig, "One model, three file sizes  /  Kodak 23",
          "Full variable checkpoint at 48k   ·   identical 192 × 152 pixel details   ·   metrics refer to the entire image")
    original = rgb(recorded_path(data.image.iloc[0]))
    for i, (q, d) in enumerate([(None, None), (0, 2), (2, 1), (3, .5)]):
        x = .19 + i * 2.33
        if i:
            row = data[(data.quality == q) & (data.delta == d)].iloc[0]
            image = rgb(folder / row.reconstruction)
            name = f"q = {q},  Δ = {d:g}"
            text = f"{row.file_bpp:.3f} bpp  ·  {row.psnr:.2f} dB\n{row.file_bytes:,} bytes"
        else:
            image, name, text = original, "Original", "768 × 512 pixels\nReference RGB"
        ax = panel(fig, x, 1.04, 2.23, image, name, ink=BLUE if i else INK)
        if not i:
            ax.add_patch(Rectangle((407, 112), 192, 152, linewidth=1.4,
                                   edgecolor="#FFE172", facecolor="none"))
        panel(fig, x, 2.61, 2.23, image[112:264, 407:599], footer=text)
    book.add(fig, "22-kodak-variable-reconstruction",
             "Kodak 23 compressed with one conditioned model at three preset controls. "
             "The reference box identifies the region enlarged below. Byte counts include "
             "the complete container. PSNR is computed on the decoded float RGB image.",
             "`variable_rate/results/final/kodak/variable/per_image.csv` and saved reconstructions.")


def matched_examples(book, improved=False):
    import torch

    from balle2018 import classical
    from balle2018.codec import Codec
    from balle2018.data import read_image

    torch.set_num_threads(4)
    folder = (RESULTS / "replications/primary" if improved else DELTA) / "kodak/matched"
    data = pd.read_csv(folder / "per_image.csv", float_precision="round_trip")
    fixed = pd.read_csv(FINAL / "kodak" / FIX / "per_image.csv")
    last = "anchored-cosine" if improved else QUANT
    models = {name: Codec(RUNS / "final" / name / "best.pt") for name in (COND, FULL)}
    models[last] = Codec(RUNS / ("improvements" if improved else "final") / last / "best.pt")
    fig = plt.figure(figsize=(10, 6.27))
    title(fig, "Matched-size reconstruction details  /  Kodak",
          "Per-image target: fixed λ = 0.0067   ·   144 × 144 pixel crops   ·   full-image rate and RGB PSNR below each detail")
    columns = [("source", "Original"), ("JPEG", "JPEG"), ("JPEG2000", "JPEG 2000"),
               (FIX, "Fixed"), (FULL, "Full variable"), (COND, "Cond. + Δ"),
               (last, "Anchor + cos." if improved else "Quant. only")]
    for j, (number, left, top) in enumerate([(23, 424, 120), (5, 245, 60), (1, 198, 21)]):
        anchor = fixed[fixed.image.str.endswith(f"kodim{number:02d}.png")].iloc[0]
        source = recorded_path(anchor.image)
        x = read_image(source).unsqueeze(0)
        orig = rgb(source)
        for i, (name, label) in enumerate(columns):
            if name == "source":
                image, text = orig, f"Kodak {number:02d}\nReference"
            else:
                if name == FIX:
                    row = anchor
                    image = rgb(FINAL / "kodak" / FIX / anchor.reconstruction)
                else:
                    row = data[(data.image == anchor.image) & (data.method == name)].iloc[0]
                    if name in models:
                        codec = models[name]
                        blob, _ = codec.encode(x, int(row.quality), float(row.delta))
                        decoded, _ = codec.decode(blob)
                        image = np.rint(decoded[0].permute(1, 2, 0).numpy() * 255).astype("uint8")
                    else:
                        blob = classical.encode(Image.fromarray(orig), name, row.setting)
                        image = np.array(classical.decode(blob))
                    if len(blob) != row.file_bytes or row.target_bytes != anchor.file_bytes:
                        raise ValueError(f"Matched bytes changed: {number}, {name}")
                text = f"{row.file_bpp:.3f} bpp\n{row.psnr:.2f} dB"
            colors = {COND: TEAL, FULL: BLUE, "anchored-cosine": PLUM}
            panel(fig, .145 + i * 1.4, 1.04 + 1.755 * j, 1.31,
                  image[top:top + 144, left:left + 144], label if j == 0 else None,
                  text, ink=colors.get(name, INK))
    code = "29" if improved else "23"
    book.add(fig, f"{code}-kodak-matched-details",
             "Identical crops of Kodak images 23, 05 and 01, chosen for feather detail, lettering "
             "and masonry. Rows have different target file sizes. Learned alternatives hold λ "
             "at 0.0067 and tune Δ by file size only. JPEG and JPEG 2000 are matched independently. "
             "Rate and PSNR are measured on the whole image, not the crop.",
             f"`variable_rate/results/{folder.relative_to(RESULTS)}/per_image.csv`, `variable_rate/results/final/kodak/`, "
             "`balle2018/data/kodak/`, `variable_rate/runs/final/*/best.pt`." +
             (" Improved model: `variable_rate/runs/improvements/anchored-cosine/best.pt`." if improved else ""))


def render(book):
    training_example(book)
    rate_example(book)
    matched_examples(book)
