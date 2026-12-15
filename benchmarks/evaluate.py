"""Measure native RGB images using complete, independently decodable files.

Run from the repository root after preparing the datasets and local weights
as described in benchmarks/README.md:
  python -m benchmarks.evaluate --prepare-mlic --check
  python -m benchmarks.evaluate --resume --output benchmarks/.cache/reproduction
  python -m benchmarks.evaluate --watch --output benchmarks/.cache/reproduction

The default run evaluates all checkpoints, ablations and byte matches on
Kodak and Tecnick, then builds comparison tables and figures for both.
Use --presentation only to reproduce the earlier reduced Tecnick study.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import subprocess
import sys
from copy import copy
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

from benchmarks import progress
from benchmarks.progress import write_json

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
MANIFESTS = HERE.parent / "balle2018/data/manifests"
DATASETS = {"kodak": MANIFESTS / "div2k-pilot/kodak.json", "tecnick": MANIFESTS / "tecnick.json"}
FAMILIES = ("balle2017", "balle2018", "variable", "elic", "mlicpp", "jpeg", "jpeg2000")
LAMBDAS = (0.0018, 0.0035, 0.0067, 0.013)
DELTAS = (0.5, 0.75, 1.0, 1.5, 2.0)
FIXED = "balle2018_l0.0067"
MLIC_COMMIT = "4aa9d2a512eb9db382172058e6c278fb0d376e17"
# The authors' MSE models, as used in mlic++/mlic_reproduction.ipynb.
OFFICIAL = {
    0.0018: "1rRdM5X5ueWvW5-ZN3gwPoXGECvgIcz-2",
    0.0035: "1SlIsurg4JocEBAWrnp1jiEe1EnFgw5AP",
    0.0067: "1CKpyUXwifJZ9gb0l_Di6R-TMH9f4UmAU",
    0.013: "1Qp4YBea3GkLSGDyYgo7OeaWZa5_rX8kJ",
    0.025: "1krGCTYat0Qkcp0QPaNC5sP3ofrq-eQsv",
    0.0483: "1mIDwO_2Q1sNVriCFiLS1oxgfbVUaHihl",
}
OFFICIAL_SHA256 = {
    0.0018: "2823b3d9abd29eab97dc9aa0c3d1e5053b26a7f59dc8773cc794653a3b53d906",
    0.0035: "5577dcccc7d154c07b9cc14f222606717cac12ac263f569cba11b012994e9fde",
    0.0067: "605731cbb6b153f7c64564763291b21f16866dbf65d6bd2b4a0cedbe85591ce7",
    0.013: "32b9be7434545b5414e0ce3509bc0820e550c770178de6a70df8249dbaf3ac4a",
    0.025: "9c282c7b5827d66a2750b6f9c2aa54639e636c5c2b625bc2a84f37dc03e3399e",
    0.0483: "79d5b8f5101fbcccf6c4de8882fd80340f86423a3db8f64d1b55757f2903d42f",
}
CONTEXTS = {
    "no_local": {"local_context": 2},
    "no_channel": {"channel_context": 4},
    "no_global": {"global_inter_context": 2, "global_intra_context": 2},
}


@dataclass(frozen=True)
class Model:
    family: str
    variant: str
    filename: str = ""
    lmbda: float | None = None

    @property
    def name(self):
        return self.variant if self.lmbda is None else f"{self.variant}_l{self.lmbda:g}"

    def presets(self):
        if self.family == "variable":
            for q, lmbda in enumerate(LAMBDAS):
                for delta in DELTAS:
                    yield f"{self.name}_q{q}_d{delta:g}", {"quality": q, "delta": delta, "lambda": lmbda}
        elif self.family in ("jpeg", "jpeg2000"):
            from balle2018 import classical

            for level in classical.SWEEPS[self.family.upper()]:
                yield f"{self.name}_{level}", {"setting": level}
        else:
            controls = {"quality": 0, "delta": 1.0} if self.family == "balle2018" else {}
            yield self.name, {"lambda": self.lmbda, **controls}


def registry(official):
    # Order is significant: byte targets must exist before the matching passes.
    for lmbda, step in zip(LAMBDAS, (48000, 47000, 48000, 49000)):
        yield Model("balle2018", "balle2018",
                    f"richard/balle2018_lambda{lmbda:.4f}_seed42_50k_step{step}.pt", lmbda)
    for key, schedule, step in (("variable", "anchored-cosine", 49000), ("original", "original", 48000)):
        yield Model("variable", key, f"richard/variable_rate_{schedule}_seed42_50k_step{step}.pt")
    p = "pranjal/selected_models/"
    yield Model("balle2017", "balle2017", p + "balle2017_rgb_lambda512_imagenette10k__best.pt", 512)
    for rate in ("0p0032", "0p0075", "0p015", "0p03"):
        yield Model("elic", "elic", p + f"elic_full_rate_lambda{rate}_adapt5k__best.pt",
                    float(rate.replace("p", ".")))
    for key in ("control", "no_spatial"):
        yield Model("elic", "elic_" + key, p + f"elic_full_{key}_lambda0p015_finetune10k__best.pt", 0.015)
    if official:
        for lmbda in OFFICIAL:
            yield Model("mlicpp", "mlicpp", f"ricardo/official/{lmbda}.pth.tar", lmbda)
    for key in ("full", "no_global", "no_channel", "no_local", "dec_0.0", "dec_0.01"):
        for lmbda in (0.0067, 0.0483):
            yield Model("mlicpp", "mlicpp_" + key, f"ricardo/{key}_{lmbda}.pth.tar", lmbda)
    for family in ("jpeg", "jpeg2000"):
        yield Model(family, family)


def prepare_mlic(args):
    import requests

    from balle2018.runtime import sha256

    if not args.mlic_root.exists():
        subprocess.run(["git", "clone", "https://github.com/JiangWeibeta/MLIC.git",
                        args.mlic_root], check=True)
        subprocess.run(["git", "-C", args.mlic_root, "checkout", "--detach", MLIC_COMMIT], check=True)
    if args.official == "off":
        return
    folder = args.weights / "ricardo/official"
    folder.mkdir(parents=True, exist_ok=True)
    for rate, file_id in OFFICIAL.items():
        path = folder / f"{rate}.pth.tar"
        if path.exists():
            continue
        print("Downloading", path.name, flush=True)
        tmp = path.with_suffix(".part")
        params = {"id": file_id, "export": "download", "confirm": "t"}
        with requests.get("https://drive.usercontent.google.com/download", params=params,
                          timeout=120, stream=True) as response:
            response.raise_for_status()
            if "text/html" in response.headers.get("Content-Type", ""):
                raise ValueError(f"Drive did not return {path.name}; use the reproduction notebook.")
            with tmp.open("wb") as stream:
                for chunk in response.iter_content(2**20):
                    stream.write(chunk)
        if sha256(tmp) != OFFICIAL_SHA256[rate]:
            raise ValueError(f"Unexpected official checkpoint contents: {path.name}")
        tmp.replace(path)


class MLIC:
    def __init__(self, path, variant):
        import compressai.ops
        import torch
        from torch import nn

        class ZeroContext(nn.Module):
            """Match the shape and interface used to train each context ablation."""

            attn_mask = None

            def __init__(self, channels):
                super().__init__()
                self.channels = channels

            def forward(self, x, *args):
                return x.new_zeros(x.shape[0], self.channels, *x.shape[2:])

            def update_resolution(self, *args, **kwargs):
                pass

        with patch.object(compressai.ops, "ste_round", compressai.ops.quantize_ste, create=True):
            import models.mlicpp as upstream
        from config.config import model_config
        from modules.transform import LatentResidualPredictionOld, SynthesisTransformOld
        from utils import utils

        self.stream = utils
        with patch.object(upstream, "SynthesisTransform", SynthesisTransformOld), \
                patch.object(upstream, "LatentResidualPrediction", LatentResidualPredictionOld):
            net = upstream.MLICPlusPlus(config=model_config())
        for name, k in CONTEXTS.get(variant.removeprefix("mlicpp_"), {}).items():
            setattr(net, name, nn.ModuleList(ZeroContext(k * net.slice_ch) for _ in range(net.slice_num)))
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        net.load_state_dict(state["state_dict"])
        self.model = net.eval()
        self.epoch = state.get("epoch")

    def encode(self, x):
        import torch
        from torch.nn import functional as F

        h, w = x.shape[-2:]
        # The upstream GPU stopwatch calls synchronize even on CPU. We time the
        # entire operation externally and use the authors' actual file layout.
        with patch.object(torch.cuda, "synchronize", lambda: None):
            out = self.model.compress(F.pad(x, (0, -w % 64, 0, -h % 64)))
        buf = io.BytesIO()
        self.stream.write_uints(buf, (h, w))
        self.stream.write_body(buf, out["shape"], out["strings"])
        return buf.getvalue()

    def decode(self, blob):
        import torch

        buf = io.BytesIO(blob)
        h, w = self.stream.read_uints(buf, 2)
        strings, shape = self.stream.read_body(buf)
        with patch.object(torch.cuda, "synchronize", lambda: None):
            out = self.model.decompress(strings, shape)
        return out["x_hat"][..., :h, :w]


class Adapter:
    def __init__(self, spec, path):
        self.spec = spec
        self.model = self.codec = None
        self.step = self.epoch = None
        if spec.family in ("balle2018", "variable"):
            from balle2018.codec import Codec

            self.codec = Codec(path)
            self.model = self.codec.model
            config = self.codec.checkpoint["config"]
            self.step = self.codec.checkpoint["step"]
            expected = LAMBDAS if spec.family == "variable" else (spec.lmbda,)
            if tuple(config["lambdas"]) != expected or self.model.levels != len(expected):
                raise ValueError(f"Wrong hyperprior configuration: {path}")
        elif spec.family in ("balle2017", "elic"):
            from balle2017 import codec as b17
            from elic.model import load_checkpoint as load_elic

            loader = b17.load_checkpoint if spec.family == "balle2017" else load_elic
            self.model, state = loader(path)
            self.step = state["step"]
            if spec.family == "balle2017":
                valid = state.get("density_fitted") and self.model.config["image_channels"] == 3
            else:
                context = "no_spatial" if spec.variant == "elic_no_spatial" else "full"
                valid = state["variant"] == "full" and self.model.context_mode == context
            if not valid or state["lambda"] != spec.lmbda:
                raise ValueError(f"Wrong RGB model, context, density or lambda: {path}")
        elif spec.family == "mlicpp":
            self.codec = MLIC(path, spec.variant)
            self.model = self.codec.model
            self.epoch = self.codec.epoch

    def operations(self, x, image, controls):
        """Return an encoder and a decoder which receives only the serialized file."""
        from balle2017 import codec as b17
        from balle2018 import classical
        from elic import codec as elic

        family = self.spec.family
        if family == "balle2017":
            return (lambda: b17.compress(self.model, x, self.spec.lmbda),
                    lambda blob: b17.decompress(self.model, blob)[0])
        if family == "elic":
            return (lambda: elic.compress(self.model, x),
                    lambda blob: elic.decompress(self.model, blob)["x_hat"])
        if family == "mlicpp":
            return lambda: self.codec.encode(x), self.codec.decode
        if self.codec is not None:
            return (lambda: self.codec.encode(x, controls["quality"], controls["delta"])[0],
                    lambda blob: self.codec.decode(blob)[0])
        return (lambda: classical.encode(image, family.upper(), controls["setting"]), classical.decode)

    def verify(self, x, controls, decoded):
        import torch
        from torch.nn import functional as F

        from balle2018.data import pad_image

        h, w = x.shape[-2:]
        if self.spec.family in ("balle2018", "variable"):
            result = self.model(pad_image(x), controls["quality"], controls["delta"])
        elif self.spec.family == "mlicpp":
            result = self.model(F.pad(x, (0, -w % 64, 0, -h % 64)))
        else:
            result = self.model(x)
        expected = result["x_hat"][..., :h, :w].clamp(0, 1)
        torch.testing.assert_close(decoded, expected, rtol=0, atol=1e-6)


def measure(adapter, x, image, controls, lpips, repeats, warmup, target=None):
    import numpy as np
    import torch
    from PIL import Image

    from balle2018 import classical
    from balle2018.metrics import image_metrics
    from variable_rate.search_cache import SearchCodec

    h, w = x.shape[-2:]
    spec = adapter.spec
    match, candidate = {}, None
    if target is not None:
        start = perf_counter()
        if spec.family == "variable":
            found = SearchCodec(adapter.codec, x).search(x, 8 * target / (h * w), qualities=[2])
            controls = {"quality": 2, "delta": found["delta"], "lambda": LAMBDAS[2]}
            candidate, probes = found["blob"], found["probes"]
            match["outside_range"] = found["outside_tested_range"]
        else:
            setting, probes = classical.match(image, spec.family.upper(), target)
            controls = {"setting": setting}
        match.update(target_bytes=target, probes=probes, search_ms=1000 * (perf_counter() - start))
    encode, decode = adapter.operations(x, image, controls)
    if warmup:
        decode(encode())
    enc, dec = [], []
    for _ in range(repeats):
        start = perf_counter()
        blob = encode()
        mid = perf_counter()
        reconstruction = decode(blob)
        end = perf_counter()
        enc.append((mid - start) * 1000)
        dec.append((end - mid) * 1000)
    if candidate is not None and candidate != blob:
        raise ValueError("Cached search and uncached encoder disagree")
    if target is not None:
        match["size_error_pct"] = 100 * (len(blob) / target - 1)
    if isinstance(reconstruction, Image.Image):
        reconstruction = torch.from_numpy(np.array(reconstruction)).permute(2, 0, 1)[None].float() / 255
    decoded = reconstruction.clamp(0, 1)
    if decoded.shape != x.shape or not torch.isfinite(decoded).all():
        raise ValueError("Invalid decoded RGB image")
    if warmup and adapter.model is not None:
        adapter.verify(x, controls, decoded)
    scores = image_metrics(x, decoded)
    scores["lpips"] = lpips(x * 2 - 1, decoded * 2 - 1).item()
    return dict(height=h, width=w, file_bytes=len(blob), bpp=8 * len(blob) / (h * w),
                bitstream_sha256=hashlib.sha256(blob).hexdigest(),
                encode_ms=median(enc), decode_ms=median(dec), **controls, **match, **scores), decoded


def plan(args, models):
    """Record content identities instead of machine-specific absolute paths."""
    from balle2018.runtime import sha256

    hashes = {f"ricardo/official/{rate}.pth.tar": digest for rate, digest in OFFICIAL_SHA256.items()}
    for member, field in (("pranjal", "bundle_path"), ("richard", "filename")):
        manifest = args.weights / member / "manifest.csv"
        if manifest.exists():
            with manifest.open(encoding="utf-8-sig") as stream:
                for row in csv.DictReader(stream):
                    hashes[f"{member}/{row[field]}"] = row["sha256"]
    selected = {}
    for spec in models:
        digest = ""
        if spec.filename:
            digest = sha256(args.weights / spec.filename)
            if digest != hashes.get(spec.filename, digest):
                raise ValueError(f"Checkpoint checksum mismatch: {spec.filename}")
        selected[spec.name] = dict(model=spec.family, variant=spec.variant, checkpoint=spec.filename,
                                   checkpoint_sha256=digest, presets=dict(spec.presets()))
    return selected


def protocol(args, dataset, files, selected, targets):
    from PIL import features

    from balle2018.runtime import environment, sha256

    return {
        "schema": 1, "dataset": dataset, "limit": args.limit,
        "images": {path.name: sha256(path) for path in files},
        "manifest_sha256": sha256(DATASETS[dataset]), "models": selected,
        "match_targets": targets, "environment": {
            **environment(), "machine": platform.machine(), "device": "cpu", "threads": args.threads,
            "cpu": (subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
                    if sys.platform == "darwin" else platform.processor()),
            **{pkg: version(pkg) for pkg in ("Pillow", "torchvision", "lpips", "pytorch-msssim")},
            "jpeg": features.version("jpg"), "jpeg2000": features.version("jpg_2000"),
        },
        "mlic_commit": MLIC_COMMIT if any(v["model"] == "mlicpp" for v in selected.values()) else None,
        "rate": "8 * serialized bytes / original H*W, including headers, side streams and padding",
        "quality": "native full RGB, clamped decoded floats [0,1], PSNR dB, five-scale MS-SSIM, LPIPS AlexNet v0.1 [-1,1]",
        "timing_repeats": args.timing_repeats,
        "timing": ("CPU median ms per image" if args.timing_repeats > 1 else "CPU single measurement in ms per image")
                  + "; warm up each setting; include coding and container, exclude I/O, search, metrics and setup",
        "classical": "optimized JPEG 4:2:0; irreversible JPEG2000, MCT=1, one quality layer",
        "matching": ("nearest tested byte count; variable q=2, delta in [0.5,2]; unmodified target per image"
                     if any(targets.values()) else "disabled"),
        "verification": "compare first decoded image per learned setting to clamped forward, atol=1e-6",
    }


def match_targets(spec, models, args):
    if args.no_match:
        return []
    if spec.family == "variable":
        return [FIXED] if any(m.name == FIXED for m in models) else []
    if spec.family in ("jpeg", "jpeg2000"):
        return [m.name for m in models if m.name == FIXED or m.variant in args.match_classical]
    return []


def dataset_job(args, dataset, models):
    options = copy(args)
    if args.timing_repeats is None:
        options.timing_repeats = 1 if dataset == "tecnick" else 3
    if args.match_classical is None:
        options.match_classical = ["balle2017", "elic", "elic_control", "mlicpp", "mlicpp_full"]
    if args.presentation and dataset == "tecnick":
        # Only the historical presentation run omitted Tecnick controls and searches.
        models = [s for s in models if s.variant == s.family]
        options.no_match = True
    return options, models


def queue_plan(datasets, jobs, selected):
    """Include queued datasets before their individual resume plans exist."""
    queue = {}
    for name, files in datasets.items():
        options, specs = jobs[name]
        queue[name] = progress.workload(
            [p.name for p in files], {s.name: selected[s.name] for s in specs},
            {s.name: match_targets(s, specs, options) for s in specs}, options.timing_repeats)
    return queue


def save_crop(folder, path, point, x, decoded):
    from balle2018.data import save_image

    # Store only a small report crop, never the full test set or full reconstructions.
    if path.stem not in ("kodim01", "kodim05", "kodim23"):
        return
    h, w = x.shape[-2:]
    i, j = h // 2 - 96, w // 2 - 96
    area = (..., slice(i, i + 192), slice(j, j + 192))
    root = folder / "crops" / path.stem
    if not (root / "reference.png").exists():
        save_image(x[area], root / "reference.png")
    save_image(decoded[area], root / f"{point}.png")


def check_extension(folder, cache, previous, requested):
    """Only add models or matches to a complete, compatible, checksummed run."""
    from balle2018.runtime import sha256

    published = json.loads((folder / "protocol.json").read_text())
    digest = published.pop("per_image_sha256")
    complexity = published.pop("complexity")
    if published != previous or sha256(folder / "per_image.csv") != digest:
        raise ValueError("Existing results do not match the saved plan and checksum")
    allowed = dict(previous, models=requested["models"], match_targets=requested["match_targets"])
    if previous["matching"] == "disabled":
        allowed["matching"] = requested["matching"]
    if (allowed != requested or list(previous["images"]) != list(requested["images"])
            or any(requested["models"].get(k) != v for k, v in previous["models"].items())
            or any(not set(v) <= set(requested["match_targets"][k])
                   for k, v in previous["match_targets"].items())):
        raise ValueError("Extension must retain all images, checkpoints, settings, metrics and timing")
    for name in requested["models"].keys() - previous["models"].keys():
        if (cache / name).exists():
            raise ValueError(f"Unexpected cached batches for new model {name}")

    # The evaluator resumes from typed JSON batches. Verify their contents
    # against the published CSV before allowing any of them to be extended.
    with (folder / "per_image.csv").open(newline="", encoding="utf-8") as stream:
        rows = csv.DictReader(stream)
        count = 0
        for name, spec in previous["models"].items():
            root = cache / name
            if spec["checkpoint"] and json.loads((root / "complexity.json").read_text()) != complexity[name]:
                raise ValueError(f"Model metadata mismatch: {name}")
            points = [*spec["presets"], *(f"{name}_at_{a}" for a in previous["match_targets"][name])]
            for idx, image in enumerate(previous["images"]):
                batch = json.loads((root / f"{idx:04d}.json").read_text())
                if [r["point"] for r in batch] != points:
                    raise ValueError(f"Missing or unexpected cached settings: {name} / {image}")
                for row in batch:
                    expected = {k: str(v) for k, v in row.items() if v is not None and v != ""}
                    actual = {k: v for k, v in next(rows, {}).items() if v}
                    if row["image"] != image or expected != actual:
                        raise ValueError(f"Cache and CSV disagree: {name} / {image}")
                    count += 1
        if next(rows, None) is not None:
            raise ValueError("Extra rows in previous CSV")
    print(f"Verified {count:,} measurements for reuse ({digest}).", flush=True)


def evaluate(args, dataset, files, models, selected, lpips):
    from PIL import Image

    from balle2018.data import read_image
    from balle2018.runtime import sha256

    folder = args.output / dataset
    folder.mkdir(parents=True, exist_ok=True)
    cache = args.output / ".cache" / dataset
    targets = {s.name: match_targets(s, models, args) for s in models}
    info = protocol(args, dataset, files, selected, targets)
    plan_file = cache / "plan.json"
    if plan_file.exists() or (folder / "per_image.csv").exists():
        if not plan_file.exists():
            raise ValueError(f"Results in {folder} have no resume cache; use a fresh --output directory")
        if not (args.resume or args.extend):
            raise ValueError(f"Existing run in {folder}: use --resume, --extend or a fresh --output")
        previous = json.loads(plan_file.read_text())
        if previous != info:
            if not args.extend:
                raise ValueError("--resume requires identical settings; use --extend for additional measurements")
            check_extension(folder, cache, previous, info)
            write_json(plan_file, info)
    else:
        write_json(plan_file, info)
    rows, sizes, complexity = [], {}, {}
    for spec in models:
        meta = selected[spec.name]
        settings = [(key, controls, "") for key, controls in spec.presets()]
        settings.extend((f"{spec.name}_at_{anchor}", {}, anchor) for anchor in targets[spec.name])
        adapter = None
        warmed = set()
        print(f"{dataset}: {spec.name} ({len(settings)} settings × {len(files)} images)", flush=True)
        for idx, path in enumerate(files):
            part = cache / spec.name / f"{idx:04d}.json"
            group = json.loads(part.read_text()) if part.exists() else []
            cached = {r["point"]: r for r in group}
            if (len(cached) != len(group) or not cached.keys() <= {p for p, _, _ in settings}
                    or any(r["image"] != path.name or r["checkpoint_sha256"] != meta["checkpoint_sha256"]
                           for r in group)):
                raise ValueError(f"Invalid cached batch: {part}")
            missing = [setting for setting in settings if setting[0] not in cached]
            if missing:
                if adapter is None:
                    adapter = Adapter(spec, args.weights / spec.filename)
                    if adapter.model is not None:
                        params = list(adapter.model.parameters())
                        write_json(part.parent / "complexity.json", dict(
                            parameters=sum(p.numel() for p in params),
                            parameter_bytes=sum(p.numel() * p.element_size() for p in params),
                            step=adapter.step, epoch=adapter.epoch))
                        del params
                x = read_image(path).unsqueeze(0)
                image = None
                if adapter.model is None:
                    image = Image.fromarray(x[0].permute(1, 2, 0).mul(255).round().byte().numpy())
                for point, controls, anchor in missing:
                    target = sizes[anchor, path.name] if anchor else None
                    result, decoded = measure(adapter, x, image, controls, lpips,
                                              args.timing_repeats, point not in warmed, target)
                    warmed.add(point)
                    cached[point] = dict(dataset=dataset, image=path.name, model=spec.family, variant=spec.variant,
                                         point=point, anchor=anchor, checkpoint=spec.filename,
                                         checkpoint_sha256=meta["checkpoint_sha256"], **result)
                    if point == FIXED or anchor == FIXED or spec.variant.startswith("mlicpp_dec_"):
                        save_crop(folder, path, point, x, decoded)
                group = [cached[p] for p, _, _ in settings]
                write_json(part, group)
            rows.extend(group)
            for row in group:
                sizes[row["point"], row["image"]] = row["file_bytes"]
            if (idx + 1) % 10 == 0 or idx + 1 == len(files):
                print(f"  {idx + 1}/{len(files)}", flush=True)
        if spec.filename:
            complexity[spec.name] = json.loads((cache / spec.name / "complexity.json").read_text())
        del adapter
    fields = list(dict.fromkeys(k for row in rows for k in row))
    tmp = folder / "per_image.part"
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    write_json(folder / "protocol.json", {**info, "complexity": complexity, "per_image_sha256": sha256(tmp)})
    tmp.replace(folder / "per_image.csv")
    print(f"Saved {len(rows)} measurements in {folder}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    preset = parser.add_mutually_exclusive_group()
    preset.add_argument("--presentation", action="store_true",
                        help="Full Kodak plus main-only Tecnick; requires the six official MLIC++ weights")
    preset.add_argument("--full", action="store_true",
                        help="Enforce the default full protocol; reject model, match and timing overrides")
    parser.add_argument("--models", nargs="+", choices=["all", *FAMILIES], default=["all"])
    parser.add_argument("--weights", type=Path, default=HERE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--status", action="store_true",
                        help="Show evaluation, comparison and figure progress for --output, then exit")
    parser.add_argument("--watch", action="store_true",
                        help="Refresh status every 15 seconds while the benchmark is running")
    parser.add_argument("--mlic-root", type=Path, default=CACHE / "MLIC")
    parser.add_argument("--prepare-mlic", action="store_true", help="Download pinned code and official weights")
    parser.add_argument("--official", choices=("auto", "off", "required"), default="required",
                        help="Require all six official MLIC++ checkpoints by default")
    parser.add_argument("--check", action="store_true", help="Check environment, inputs and checkpoint loading only")
    parser.add_argument("--limit", type=int, default=0, help="First N images; defaults to a separate preview folder")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--timing-repeats", type=int, help="Override the default: three on Kodak, one on Tecnick")
    parser.add_argument("--resume", action="store_true", help="Start a new run or reuse identical saved batches")
    parser.add_argument("--extend", action="store_true",
                        help="Resume, allowing new checkpoints and matches on a verified completed run")
    parser.add_argument("--report", action=argparse.BooleanOptionalAction, default=True,
                        help="Build comparisons and figures after all selected datasets finish")
    parser.add_argument("--no-match", action="store_true", help="Preset sweeps only")
    parser.add_argument("--match-classical", nargs="+",
                        help="Override the variants JPEG/JP2 match in addition to the fixed hyperprior")
    args = parser.parse_args()
    args.output = args.output or (CACHE / "preview" if args.limit else HERE / "results")
    if args.watch:
        progress.watch(args.output, args.datasets)
        return
    if args.status:
        progress.show_status(args.output, args.datasets)
        return

    import torch
    from filelock import FileLock
    from PIL import features

    from balle2018.data import read_manifest

    if args.presentation or args.full:
        if (args.models != ["all"] or args.official == "off" or args.no_match
                or args.match_classical or args.timing_repeats is not None):
            parser.error("The preset sets the model selection, matching and timing for each dataset")
        args.official = "required"
    if args.threads < 1 or (args.timing_repeats is not None and args.timing_repeats < 1) or args.limit < 0:
        parser.error("Invalid thread count, repetitions or limit")
    os.environ.setdefault("TORCH_HOME", str(CACHE / "torch"))
    torch.set_num_threads(args.threads)
    families = FAMILIES if "all" in args.models else args.models
    if args.prepare_mlic:
        prepare_mlic(args)
    official = False
    if "mlicpp" in families:
        if not (args.mlic_root / "MLIC++/models/mlicpp.py").exists():
            parser.error("MLIC++ source missing; use --prepare-mlic or --mlic-root")
        revision = subprocess.check_output(["git", "-C", args.mlic_root, "rev-parse", "HEAD"], text=True).strip()
        if revision != MLIC_COMMIT:
            parser.error(f"Expected MLIC at {MLIC_COMMIT}")
        sys.path.insert(0, str((args.mlic_root / "MLIC++").resolve()))
        present = [(args.weights / f"ricardo/official/{rate}.pth.tar").exists() for rate in OFFICIAL]
        official = args.official == "required" or (args.official == "auto" and any(present))
        if official and not all(present):
            parser.error("Incomplete official MLIC++ set; use --prepare-mlic or --official off")
        print("Official MLIC++ curve:", "included" if official else "unavailable or disabled")
    models = [s for s in registry(official) if s.family in families]
    eligible = {s.variant for s in models if s.lmbda is not None}
    if args.match_classical and (args.no_match or not {"jpeg", "jpeg2000"}.intersection(families)
                                 or not set(args.match_classical) <= eligible):
        parser.error(f"Matching needs a classical codec and selected fixed variants: {sorted(eligible)}")
    if "jpeg2000" in families and not features.check("jpg_2000"):
        parser.error("Pillow must provide OpenJPEG")
    datasets = {d: read_manifest(DATASETS[d])[:args.limit or None] for d in args.datasets}
    jobs = {name: dataset_job(args, name, models) for name in datasets}
    for name, files in datasets.items():
        if len({p.name for p in files}) != len(files):
            parser.error(f"Duplicate image names in {name}")
        options, specs = jobs[name]
        presets = sum(len(list(s.presets())) for s in specs)
        matches = sum(len(match_targets(s, specs, options)) for s in specs)
        checkpoints = sum(bool(s.filename) for s in specs)
        print(f"{name}: {len(files)} images, {checkpoints} checkpoints, {presets} presets, "
              f"{matches} matched settings/image, timing repetitions: {options.timing_repeats}", flush=True)
    needed = list(dict.fromkeys(s for _, specs in jobs.values() for s in specs))
    selected = plan(args, needed)
    import lpips

    perceptual = lpips.LPIPS(net="alex", verbose=False).eval().requires_grad_(False)
    if args.check:
        for spec in needed:
            Adapter(spec, args.weights / spec.filename)
            print(f"OK: {spec.name}", flush=True)
        return
    (args.output / ".cache").mkdir(parents=True, exist_ok=True)
    with FileLock(args.output / ".cache/run.lock", timeout=0), torch.no_grad():
        stage_file = args.output / ".cache/stage.json"
        stage_file.unlink(missing_ok=True)
        write_json(args.output / ".cache/queue.json",
                   {"pid": os.getpid(), "datasets": queue_plan(datasets, jobs, selected), "report": args.report})
        try:
            for name, files in datasets.items():
                progress.stage(stage_file, "Evaluation", name)
                options, specs = jobs[name]
                evaluate(options, name, files, specs, {s.name: selected[s.name] for s in specs}, perceptual)
            if args.report:
                for module, label in (("compare", "Comparisons"), ("generate_figures", "Figures")):
                    progress.stage(stage_file, label, "starting")
                    subprocess.run([sys.executable, "-m", f"benchmarks.{module}", "--results", args.output,
                                    "--progress-file", stage_file], check=True)
            progress.stage(stage_file, "Complete")
        except BaseException as exc:
            progress.stage(stage_file, "Stopped", f"{type(exc).__name__}: {exc}")
            raise


if __name__ == "__main__":
    main()
