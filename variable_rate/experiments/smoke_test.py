"""End-to-end synthetic correctness check, not a compression benchmark."""

import argparse
import copy
import json
import time
from pathlib import Path

import torch

from balle2018.analysis import plot_rd
from balle2018.codec import Codec
from balle2018.data import pad_image, read_image
from balle2018.evaluate import evaluate
from balle2018.runtime import choose_device, output_path, write_json
from balle2018.tests.fixtures import make_data
from balle2018.train import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--output", default="variable_rate/runs/smoke")
    args = parser.parse_args()
    output = output_path(args.output, "variable", "runs/smoke")
    if output.exists():
        raise FileExistsError(f"Use a new smoke output directory: {output}")
    device = choose_device(args.device)
    make_data(output / "data")
    base = json.loads(Path("balle2018/configs/default.json").read_text())
    base.update({"train_manifest": str(output / "data/train.json"),
                 "val_manifest": str(output / "data/val.json"), "steps": 4,
                 "crop_size": 64, "batch_size": 1, "log_every": 1, "validate_every": 2,
                 "save_every": 2, "device": str(device)})
    results = []
    for kind in ("baseline", "variable"):
        config = copy.deepcopy(base)
        config["model"] = {"type": kind, "N": 16, "M": 24, "levels": 1 if kind == "baseline" else 2}
        config["output"] = str(output / kind)
        if kind == "variable":
            config.update({"lambdas": [0.0035, 0.013], "mixed_start_step": 2,
                           "delta_range": [0.5, 2.0], "validation_deltas": [0.5, 1, 2]})
        started = time.perf_counter()
        checkpoint = run(config)
        train_seconds = time.perf_counter() - started
        # Resume into mixed stage/another training step with full optimizer state.
        config["steps"] = 5
        checkpoint = run(config, resume=checkpoint)
        codec = Codec(checkpoint)
        x = read_image(output / "data/image5.png").unsqueeze(0)
        for quality in range(codec.model.levels):
            for delta in ([1.0] if kind == "baseline" else [0.5, 0.7, 1, 2]):
                blob, _ = codec.encode(x, quality, delta)
                bitstream = output / f"{kind}-q{quality}-d{delta}.lic"
                bitstream.write_bytes(blob)
                restored, _ = codec.decode(bitstream.read_bytes())
                with torch.no_grad():
                    expected = codec.model(pad_image(x), quality, delta)["x_hat"]
                expected = expected[..., :x.shape[-2], :x.shape[-1]].clamp(0, 1)
                torch.testing.assert_close(restored, expected, rtol=0, atol=1e-6)
        points = evaluate([str(checkpoint)], output / "data/test.json", output / f"eval-{kind}",
                          deltas=[1] if kind == "baseline" else [0.5, 1, 2],
                          save_recon=True, save_bitstreams=True)
        results.extend(points)
        print(f"{kind}: training/resume/round-trip/evaluation passed ({train_seconds:.2f}s initial run)")
    import pandas as pd

    fig, _ = plot_rd(pd.DataFrame(results), output / "rd.png")
    import matplotlib.pyplot as plt

    plt.close(fig)
    write_json(output / "verification.json", {"device": str(device), "passed": True,
               "note": "Synthetic tiny-model smoke check; these are not research results",
               "checks": ["scratch training", "optimizer/RNG resume", "mixed-stage transition",
                          "quality/delta file round trips", "PSNR/MS-SSIM evaluation", "RD plot"]})
    print(f"Smoke check passed. Artifacts: {output}")


if __name__ == "__main__":
    main()
