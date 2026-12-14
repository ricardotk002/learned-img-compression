# ELIC baseline

Implementation of the core transform and context design from
[ELIC](https://arxiv.org/abs/2203.10886), with small/full variants, a simplified
logistic hyperlatent prior, and reference arithmetic coding.

Install the repository dependencies and run commands from the repository root.

```text
python -m pip install -r requirements.txt
python -m unittest elic.test_codec elic.test_training elic.test_analysis -v
```

Prepare the shared Imagenette and Kodak manifests if needed:

```text
python -m balle2017.prepare_data --download --saturation-fraction 0.05
```

Train an RGB ELIC-sm checkpoint. `--mixed-steps` controls when training switches
from noisy context and straight-through rounding to mean-centered reconstruction.
These step counts are for a short pilot. Use `--device cpu` to train on a CPU.

```text
python -m elic.train --train-manifest data/train.txt --output runs/elic/pilot.pt --steps 20 --mixed-steps 10 --device cuda
```

For a longer run with held-out validation:

```text
python -m elic.train --train-manifest data/train.txt --val-manifest data/val.txt --output runs/elic/longer/last.pt --steps 2000 --mixed-steps 1000 --batch-size 2 --device cuda
```

By default, validation uses centered crops of the first 32 validation images
every 250 steps. It logs RGB PSNR and estimated rates for both streams in
`last.validation.jsonl`. `last.best.pt` is selected by validation loss.
Use a new output path for each run.

To extend training, pass `--resume` with the latest checkpoint and a larger
total `--steps` target. Repeat the saved variant, context mode, and lambda.
Optimizer and random-generator states are restored. Data-loader order restarts,
so resumed runs are not guaranteed to match uninterrupted training bit for bit.

```text
python -m elic.train --variant full --resume runs/elic/full/last.pt --train-manifest data/train.txt --val-manifest data/val.txt --output runs/elic/full/last.pt --steps 10000 --batch-size 2
```

For a controlled spatial-context ablation, initialize two runs from the same
checkpoint with `--init-checkpoint` and use `--context-mode full` or
`--context-mode no_spatial`. Keep the update count, seed, data, learning rate,
lambda, and validation subset identical. Both runs start with a fresh optimizer.
The ablated model retains channel context but supplies zeros for spatial context.
Its checkpoint fingerprint differs, preventing accidental decoding with the wrong
context configuration. This measures fine-tuning behavior, not training from scratch.

To train the full ELIC transform with three residual bottlenecks per stage and
attention, select `--variant full`. Start with batch size 2 for a GPU pilot:

```text
python -m elic.train --variant full --train-manifest data/train.txt --val-manifest data/val.txt --output runs/elic/full/last.pt --steps 2000 --mixed-steps 1000 --batch-size 2 --device cuda
```

Both variants use the same reference entropy model. Compression and evaluation
select the variant from the checkpoint. Existing ELIC-sm checkpoints are supported.

Compress and independently decompress an image with the same checkpoint:

```text
python -m elic compress --checkpoint runs/elic/pilot.pt --input data/kodak/kodim01.png --output runs/elic/sample.elic
python -m elic decompress --checkpoint runs/elic/pilot.pt --input runs/elic/sample.elic --output runs/elic/sample.png
```

File coding runs on the CPU. The encoder reports whole-file bits per pixel and
separate main stream, hyperlatent stream, and header sizes. This implementation
uses a reference arithmetic coder with quantized scale tables and a learned
factorized logistic prior for hyperlatents. Coding speed and rate differ from
the paper's implementation.

## Evaluate on Kodak

```text
python -m elic.evaluate --checkpoint runs/elic/longer/last.best.pt --test-manifest data/kodak.txt --output runs/elic/longer/kodak
```

The evaluator removes eight pixels from each border, checks the decoded latents
and reconstruction against rounded inference, and reports whole-file bpp,
estimated bpp, RGB and luma PSNR, and luma MS-SSIM. It measures JPEG and JPEG2000
at several settings and searches for a file size close to ELIC's for each image.
Per-image metrics, method averages, reconstructions, and compressed files are
written to the output directory. The existing grayscale Ballé 2017 results use
the same luma metrics and crop, while ELIC and its classical baselines encode RGB.

## Common final evaluation

The common benchmark uses full images by default, clamped float reconstructions,
RGB and luma PSNR/MS-SSIM, actual whole-file rates, matched-size JPEG/JPEG2000,
and independently verified decoding. Optional LPIPS requires `lpips` and a
torchvision build compatible with the installed PyTorch. LPIPS downloads pretrained
AlexNet weights on first use. Grayscale results are scored separately; LPIPS repeats
the grayscale channel three times.

```text
python -m pip install -r elic/requirements-metrics.txt
```

```text
python -m elic.benchmark --checkpoint runs/elic/full/last.best.pt --test-manifest data/kodak.txt --output runs/elic/full/kodak-final --lpips --timing-runs 3
python -m elic.benchmark --codec balle --checkpoint runs/balle2017/best.pt --test-manifest data/kodak.txt --output runs/balle2017/kodak-final --lpips --timing-runs 3
```

CPU encoding/decoding timing excludes file I/O, metrics, and model loading; it
uses the median of the requested repetitions after an image-specific warmup
when `--timing-runs` exceeds one. With one repetition it reports a single
observation after warming the first image only.
The reference arithmetic coder is not representative of optimized production
codec speed. `--max-side 1024` optionally resizes larger images with antialiased
bicubic interpolation. Use `--max-side 0` for a native-resolution stress test.
Resolution changes and metric conventions are recorded in `protocol.json`.
Matching completed outputs are reused, and matching active outputs are waited
for without overwriting them. Different protocols require a fresh directory.
Use a fresh directory to remeasure, or `--no-wait-existing` to fail immediately
when an output already exists. An inactive incomplete run raises an error.
These full-image clamped scores must not be mixed with older cropped raw scores.
RGB JPEG2000 comparisons explicitly enable the multi-component color transform
(MCT), which Pillow otherwise disables by default. Earlier RGB artifacts without
this flag use a different classical baseline and require rescoring.

Completed `elic.benchmark` outputs from before the MCT correction can be updated
without recoding the learned model:

```text
python -m elic.rescore_classical --benchmark runs/elic/full/kodak-final
```

Only JPEG2000 rows/files change, and the old MCT-disabled artifacts are retained
with `.mct0` names. Older `elic.evaluate` outputs use a different schema and
should be rerun with the updated evaluator instead.

Summarize completed benchmarks with explicit labels:

```text
python -m elic.summarize_benchmarks --runs control=runs/elic/control/kodak no-spatial=runs/elic/no-spatial/kodak --output runs/elic/comparison
```

Add `--curve low medium high highest` with at least four compatible labeled
ELIC operating points to compute PSNR BD-rate against the corresponding matched
JPEG/JPEG2000 curves. Integration uses PCHIP interpolation of log bitrate over
the shared PSNR interval. Disjoint or nonmonotonic curves are rejected rather
than extrapolated. The reported interval and classical reference are recorded.

For BD-rate against classical curves with a shared setting across images, first run:

```text
python -m elic.classical --test-manifest data/kodak.txt --output runs/classical/kodak --lpips
```

Then pass `--classical-reference runs/classical/kodak` to the summarizer. These
curves use common JPEG quality values and JPEG2000 ratios. Without this option,
BD-rate uses per-image size-matched references tied to the learned rate allocation;
the two protocols answer different comparisons.

For a separate warmed timing pass after training and other evaluations finish:

```text
python -m elic.timing --checkpoint runs/elic/full/last.best.pt --test-manifest data/kodak.txt --output runs/elic/full/timing.json --limit 3 --repetitions 3
```

This uses the fixed first three images, reports actual CPU file-coding latency,
and separately times neural-only forward inference on the selected device.
GPU measurements synchronize the device; transfers and entropy coding are
excluded from neural-only time. This is not paper-hardware speed parity.
