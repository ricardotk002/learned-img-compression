# Conditional variable-rate hyperprior

One scale-hyperprior checkpoint supports discrete quality levels and continuous
quantization-step control, inspired by [Choi et al., ICCV 2019](https://arxiv.org/abs/1909.04802).
It reuses `balle2018`'s transforms, coding primitives, training engine, and RGB
evaluation protocol. Learned per-quality channel scales/biases condition each
convolution in the analysis/synthesis and hyperprior transforms.

This is a mechanism adaptation: it retains the scale-only Gaussian prior,
factorized hyperlatents, and additive-noise training, rather than reproducing the
paper's full autoregressive architecture and universal quantization.

## Setup and local artifacts

Run from the repository root with Python 3.12:

```text
python -m pip install -r requirements.txt
```

Exact core package versions and optional test/notebook dependencies:

```text
python -m pip install -r variable_rate/requirements-repro.txt
python -m pip install -r balle2018/requirements-dev.txt
```

The pilots and final M4 experiments used Python 3.11. The shared checkout was
checked on Python 3.12. Method-local outputs stay inside `variable_rate/`:
`data/` contains manifests/prepared inputs, `runs/` checkpoints/logs, `results/`
evaluation files/figures/reports, and `.cache/` temporary library/test files.
These artifacts are Git-ignored. Configurations, tests, source and notebooks
are tracked. The joint queue stores the four fixed runs in `balle2018/runs/final/`
and reads shared images and manifests from `balle2018/data/`.

## Final M4 experiments

The completed study comprises **19 runs and continuations, 700,000 optimizer
updates**, excluding the two pilots. Training used Apple M4/MPS. Actual file
coding, decoding, JPEG/JP2 and target searches used the CPU on the same Mac.
All models use N=128/M=192, batch 2 and random 256×256 training crops. The
seed-42 DIV2K split (760 train, 40 held-out 512×512 center crops) stays fixed
across training seeds. No test images participate in checkpoint selection.

### Original models

The [queue](experiments/run_final_experiments.py) trains seven models for
50,000 updates each. All start at Δ=1. At update 25,001 the main learning
rate restarts at 1e−4. Mixed runs switch to log-uniform Δ in [0.5, 2] and
reset validation best because their validation objective changes. Fixed-Δ
runs retain their previous best. Validation runs every 1,000 updates.

| Configuration | Quality conditioning | Second stage | Primary settings/image |
| --- | --- | --- | ---: |
| [Variable](configs/final/variable.json) | Four λ values | Mixed Δ | 20 |
| [Conditioning only](configs/final/conditioning-only.json) | Four λ values | Δ=1 | 4 |
| [Quantization only](configs/final/quantization-only.json) | None, λ=0.0067 | Mixed Δ | 5 |
| [Fixed family](../balle2018/configs/final.json) | Four independent models | Δ=1 | 4 |

The primary test sweep verified all **4,092 saved files** (33 settings × 124
images) against deterministic inference with zero maximum reconstruction
difference. The equal-control ablation also evaluates the conditioning-only
and fixed λ=0.0067 checkpoints at Δ ∈ {0.5, 0.75, 1, 1.5, 2}. It tests the
effect of training with mixed steps while holding inference controls constant.

### Improvements and replication

Each same-seed branch restores the exact 25k weights, Adam states and crop RNG.
Per-step quality draws are paired. Anchoring uses a separate random stream to
force Δ=1 with probability 0.5; non-anchor steps preserve the mixed draw.
Cosine decay reduces the main LR from 1e−4 to 1e−5 over the second 25k updates.
The seed-42 branches cover both sampling policies with plateau and cosine LR.
Seeds 123 and 456 repeat the original, mixed + cosine and anchored + cosine
schedules from independent initializations. Selection uses the mean validation
loss over four qualities × Δ ∈ {0.5, 1, 2} for these second stages.

| PSNR BD-rate contrast, test vs reference | Kodak | Tecnick |
| --- | ---: | ---: |
| Mixed + cosine vs original, mean ± SD | −6.80% ± 0.53 pp | −13.04% ± 1.89 pp |
| Anchored + cosine vs original, mean ± SD | −7.05% ± 0.53 pp | −12.21% ± 2.01 pp |
| Anchored + cosine vs mixed + cosine, mean ± SD | −0.76% ± 0.16 pp | +0.27% ± 0.46 pp |
| Anchored + cosine vs fixed-Δ cosine, seed 42 | +0.58% | −0.64% |
| Curriculum vs mixed + cosine, seed 42 | −0.24% | +1.46% |
| 75k extension vs 50k anchored + cosine, seed 42 | −2.94% | −2.28% |

Negative values mean fewer bits. Cosine decay helped on every seed and dataset.
The seed-42 Δ=1 cosine control remained competitive under identical inference
controls. Gradually widening the Δ range did not consistently help. The 75k
run starts at the **50k endpoint**, decays LR from 1e−5 to 1e−6 and selects
only among extension validations. It has an additional 25k updates.

`paired.csv` integrates log rate vs PSNR with PCHIP, using each pair's
overlap and at least four nondominated points per curve. Its 95% intervals
use 1,000 paired image resamples. `seed-summary.csv` instead reports mean
and sample SD of paired BD-rate differences over three seeds. `common-fixed.csv`
uses one interval per dataset for three seed-42 schedules and the fixed family.
On those intervals, anchoring + cosine reduces the original gap to the fixed
family from +10.81% to +2.79% on Kodak and +21.30% to +1.12% on Tecnick.
Parameter storage falls from 81.21 MB to 20.36 MB (74.93%).

### Matched sizes and rate control

The primary checkpoint is `variable_rate/runs/improvements/anchored-cosine/best.pt`
(seed 42, validation-selected update 49,000 of 50,000). The original variable
model selected update 48,000. At each fixed λ=0.0067 file's byte target, both
conditional encoders use q=2 and choose Δ by bytes alone. The primary model's
PSNR gain over the original was **0.342 dB** on Kodak (95% CI 0.299–0.393)
and **0.663 dB** on Tecnick (0.599–0.735), winning on all 124 images. Intervals
use 10,000 paired image resamples. See the [JPEG and JPEG2000 comparison](../README.md#matched-file-sizes).

The [controller](calibration.py) ranks quality levels using 800 validation
measurements. It probes endpoints, refines the first bracketing interval
for eight steps and checks the winner against a fresh uncached encode.
The [cache](search_cache.py) reuses transforms within a quality level.
Targets are 0.15, 0.20, 0.25, 0.30, 0.40, 0.50 and 0.60 bpp.

| Primary checkpoint | Within 1%, all requests | Within 1%, bracketed requests | Mean probes, calibrated / refined |
| --- | ---: | ---: | ---: |
| Kodak | 95.24% | 100.00% | 10.24 / 58.24 |
| Tecnick | 81.57% | 97.09% | 9.86 / 55.69 |

The calibrated controller used about 82% fewer serialized candidates than
refined search. Bracketed requests are those within the tested range.

### Inspect completed results

Run from the repository root. The [comparison notebook](notebooks/final_comparison.ipynb)
reads the joint reports, matched results and replication tables. With a complete
local artifact set, inspect status or regenerate analyses and print exports:

```text
python -m variable_rate.experiments.run_final_experiments --status
python -m variable_rate.experiments.run_replications --status
python -m variable_rate.experiments.analyze_replications
python -m variable_rate.figures
```

| Under `variable_rate/` | Contents |
| --- | --- |
| `runs/{final,improvements,replications}/` | Plans, checkpoints, logs and coding receipts |
| `results/final/{kodak,tecnick}/` | `REPORT.md`, individual files, learned and classical sweeps, matched anchors and target searches |
| `results/delta-ablation/`, `results/improvements/` | Equal-control ablations and paired seed-42 continuations |
| `results/replications/primary/` | Recalibration, matched comparisons and controller results |
| `results/replications/analysis/` | `paired.csv`, `common-fixed.csv`, `seed-summary.csv`, `coverage.csv`, `operating-points.csv`, `controllers.csv` |
| `results/figures/` | Caption/source catalogue, `overview.jpg`, `all-figures.pdf`, individual PDF/SVG/400-dpi PNG files and `report-figures.zip` |

The full export has 49 figures including the four architecture/experiment
diagrams. The pilot comparison and cache timing panels require their respective
local inputs. Use `--output variable_rate/results/figures-review` for a separate
export. The original archive retains immutable plans, checkpoints and measurement
rows; readers resolve historical image and checkpoint references locally.
New queues use repository-relative paths and bind to their own verified parents.

### Reproduce from a clean checkout

Run these stages on the M4 with the pinned environment above. The queue uses
macOS process locks and `caffeinate`. Use a clean checkout for new training:
the migrated historical plans are bound to the original source hashes. The
final experiments share the baseline manifests, including the fixed split.

```text
python -m balle2018.prepare_data --download
python -m balle2018.prepare_tecnick
python -m variable_rate.experiments.run_final_experiments --check
```

For a short end-to-end check, run `python -m variable_rate.experiments.run_final_experiments --smoke`
and pass its printed directory to `python -m variable_rate.experiments.evaluate_final --smoke-dir PATH`.
The synthetic queue uses its own temporary run directory.

For the full study run these commands in order. The first stages run in the
foreground. Launch both replication workers after the improvements finish:

```text
python -m variable_rate.experiments.run_final_experiments
python -m variable_rate.experiments.evaluate_final
python -m variable_rate.experiments.evaluate_delta validation kodak tecnick
python -m variable_rate.experiments.analyze_delta validation kodak tecnick
python -m variable_rate.experiments.match_delta kodak
python -m variable_rate.experiments.match_delta tecnick
python -m variable_rate.experiments.benchmark_search_cache
python -m variable_rate.experiments.run_improvements
python -m variable_rate.experiments.evaluate_improvements
python -m variable_rate.experiments.run_replications --background
```

Once `variable_rate/runs/replications/plan.json` exists, start the CPU worker:

```text
python -m variable_rate.experiments.evaluate_replications --background
python -m variable_rate.experiments.run_replications --status
```

The replication plan reserves the final 90 minutes of its 24-hour budget for
evaluation and reporting. Extension and curriculum are admitted only if time
permits. `ready.json` identifies verified training outputs; `completed.json`
identifies finished sweeps. The original study completed both optional runs.
For the initial training and evaluation queues use `--stop` on the corresponding
module; `run_replications --stop` requests both replication workers to pause.
Wait for inactive status, then relaunch with `--background`, training first.
Recovery verifies plans, manifests and parent identities, retains the replication
deadline, and resumes from the last saved update or completed evaluation unit.

## Dataset preparation

Use the same DIV2K originals and Kodak images as the baseline. On a fresh checkout,
download them with `python -m balle2018.prepare_data --download`, then create
method-local manifests without downloading a second copy:

```text
python -m variable_rate.prepare_data --root balle2018/data/div2k/DIV2K_train_HR --name div2k-train-hr
python -m variable_rate.prepare_data --root balle2018/data/kodak --name kodak --evaluation
```

Both methods use seed 42, 760 training / 40 held-out validation originals, and
fixed 512x512 validation center crops. Training samples random 256x256 RGB crops
without resizing. Dataset paths can point to any existing image directory;
generated manifests/crops remain method-local. JSON and team-style text manifests
are both supported. Existing migrated pilot manifests remain byte-identical to
their originals; ignored relative links under `variable_rate/data/` reference
the raw photographs in `balle2018/data/` for local resume compatibility.

## Scratch training

Four qualities use lambdas `[0.0018, 0.0035, 0.0067, 0.013]` in
`R_y + R_z + lambda * 255^2 * RGB_MSE` convention. One quality is sampled uniformly
per minibatch. Higher quality indices generally raise rate and improve quality.
Choi uses `D + lambda R`, so its numerical lambdas are not interchangeable.

```text
python -m variable_rate.train --config variable_rate/configs/default.json
```

The general configuration has a step-based switch: 100k updates with delta=1,
then 100k with log-uniform delta in [0.5,2]. For the short timed experiment:

```text
python -m variable_rate.train --config variable_rate/configs/div2k-pilot.json --output variable_rate/runs/new-pilot --max-seconds 5400
```

This initializes randomly, trains for 60 minutes with delta=1, then continues the
same weights and optimizers for 30 minutes with mixed deltas. Both the phase
schedule and time budget include validation time. The final validation/save can
slightly exceed the budget. Cumulative phase time is checkpointed for resume.
`mixed_start_step` and `mixed_start_seconds` are mutually exclusive. CPU/MPS/CUDA
device selection and optimizer details are described in `balle2018/README.md`.

Correct variable quantization/coding uses:

```text
k = round(y / delta)
p(k | z_hat) = unit-bin Gaussian masses with scale sigma(z_hat) / delta
y_hat = delta * k
```

Hyperlatent quantization remains at unit step. The file header stores quality and
delta for decoding. Smaller delta generally increases rate. Finite files have
discrete rates, so exact continuous target rates are not guaranteed.

Resume into a new run, retaining the selected checkpoint used by existing files:

```text
python -m variable_rate.train --config variable_rate/runs/div2k-pilot/config.json --resume variable_rate/runs/div2k-pilot/latest.pt --steps 50000 --output variable_rate/runs/div2k-continued
```

Checkpoint selection averages validation RD losses across qualities and, during
mixed training, the configured validation deltas. Best score and LR scheduler
reset at the phase transition. `best-fixed.pt` and `best-mixed.pt` identify each
phase's best; `stage1.pt` stores the boundary state, and `latest.pt` resumes.
Fixed- and mixed-phase scores average different operating points.

Two additional scratch-trained ablation configurations are provided:

```text
python -m variable_rate.train --config variable_rate/configs/conditioning-only.json
python -m variable_rate.train --config variable_rate/configs/quantization-only.json
```

These are general training templates. The completed 50k ablations use the
[final configurations](configs/final/). The quantization-only model has one
lambda and no quality-conditioning modules.

## Compression and evaluation

```text
python -m variable_rate compress --checkpoint variable_rate/runs/div2k-pilot/best-mixed.pt --input balle2018/data/kodak/kodim01.png --output variable_rate/results/example.lic --quality 3 --delta 0.75
python -m variable_rate decompress --checkpoint variable_rate/runs/div2k-pilot/best-mixed.pt --input variable_rate/results/example.lic --output variable_rate/results/example.png
```

Coding runs on CPU/rANS. Use the same unchanged checkpoint file for decoding;
the container verifies its SHA256. The container and float precision conventions
are shared with `balle2018`.

Evaluate the 20 predeclared pilot controls, then verify and summarize:

```text
python -m variable_rate.evaluate --checkpoints variable_rate/runs/div2k-pilot/best-mixed.pt --manifest variable_rate/data/manifests/div2k-pilot/kodak.json --output variable_rate/results/new-evaluation --deltas 0.5 0.75 1 1.5 2 --save-recon --save-bitstreams --timing-repeats 3
python -m variable_rate.evaluate --verify-files --output variable_rate/results/new-evaluation
python -m variable_rate.summarize_results --evaluation variable_rate/results/new-evaluation --training-run variable_rate/runs/div2k-pilot --compare balle2018/results/div2k-pilot
```

The shared protocol uses **full-image RGB** PSNR/MS-SSIM on clamped decoded float
outputs, with no edge crop. Whole-file bpp includes both streams and headers per
original image pixel. See the baseline README for padding, timing, and aggregation.
This differs from the root README's cropped-luma Ballé 2017/ELIC table.

Reports include raw operating points and their nondominated RD frontier, control
sweeps, monotonicity diagnostics, and coarse grid target-rate errors. `--compare`
requires the same evaluation manifest hash. Optional `--anchor baseline` computes
PSNR BD-rate only if both curves have at least four nondominated points. The
single pilot point is insufficient; the final fixed family provides four.

Refined actual-file-rate search and diagnostics are also available:

```text
python -m variable_rate compress --checkpoint variable_rate/runs/div2k-pilot/best-mixed.pt --input balle2018/data/kodak/kodim01.png --output variable_rate/results/target.lic --target-bpp 0.3
python -m variable_rate.rate_control diagnose --per-image variable_rate/results/div2k-pilot/per_image.csv --output variable_rate/results/div2k-pilot/rate-control.json
python -m variable_rate.rate_control targets --checkpoint variable_rate/runs/div2k-pilot/best-mixed.pt --manifest variable_rate/data/manifests/div2k-pilot/kodak.json --bpps 0.25 0.4 --output variable_rate/results/targets
```

Refined search can take substantially longer than a single encode. It uses bytes
to choose the nearest tested candidate and reports attainable range and error.

## Completed local pilot

90.64 minutes on M4/MPS, 22,522 updates (15,563 fixed-step / 6,959 mixed-step).
Mixed-stage validation selected step 20,000. Kodak means at delta=1:

| Quality | Total bpp | RGB PSNR | RGB MS-SSIM |
|---:|---:|---:|---:|
| 0 | 0.23584 | 26.739 dB | 0.92576 |
| 1 | 0.30250 | 27.572 dB | 0.93958 |
| 2 | 0.35861 | 27.933 dB | 0.94711 |
| 3 | 0.39694 | 28.172 dB | 0.95074 |

The 20 controls span 0.11852–0.66696 bpp and 25.20–28.71 dB. All 480 files exactly
matched deterministic inference. There were zero rate reversals in 384 delta
comparisons and 360 quality comparisons. These results demonstrate useful rate
control, while the fixed-rate pilot is more PSNR-efficient near 0.4 bpp:
28.874 dB at 0.41388 bpp versus 28.172 dB at 0.39694 bpp. These are nearby rates,
not an exact matched-rate BD-rate comparison.

Equal wall time is shared across four objectives; this does not establish an
inherent variable-rate penalty or a converged reproduction. Artifacts remain in
`variable_rate/runs/div2k-pilot/` and `variable_rate/results/div2k-pilot/` locally.

## Tests and notebook

```text
python -m pytest variable_rate/tests -q -p no:cacheprovider
python -m jupyter lab variable_rate/notebooks
```

`notebooks/variable_rate_analysis.ipynb` reads both methods' local results, plots
RD/control sweeps, and examines target-rate errors. It opens without artifacts in
a fresh checkout. Committed notebook outputs are cleared; generated figures and
reports stay under `variable_rate/results/`.
