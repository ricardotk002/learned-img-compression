# Unified image compression benchmark

We evaluated **31 learned checkpoints, JPEG and JPEG2000** on the same
124 photographs. Official MLIC++ was the only learned system to use fewer
bits than JPEG2000 at equal PSNR on both datasets. We timed encoding and
decoding on four Apple M4 CPU threads. Near 0.4 bits per pixel, MLIC++
took about 17 times as long as JPEG2000 on Kodak and 16 times as long on
Tecnick.

## Results

![PSNR versus bits per pixel for seven codecs on Kodak and Tecnick. MLIC++ leads on both datasets.](figures/generalization.png)

Higher curves mean better pixel fidelity at the same bitrate. The star
marks the single Ballé 2017 operating point.

| Comparison | Kodak | Tecnick |
| --- | ---: | ---: |
| Bitrate saved by ELIC vs. Ballé 2018 | 17.59% | 5.55% |
| Bitrate saved by revised vs. original variable-rate training | 6.54% | 14.03% |
| Bitrate saved by official MLIC++ vs. JPEG2000 | 46.37% | 51.26% |
| Bitrate increase after removing MLIC++ channel context | 21.7–26.0% | 36.4–36.5% |
| LPIPS reduction from perceptual decoder training | 53.6–55.1% | 49.0–51.8% |

The first three rows report BD-rate savings over each pair's shared PSNR
range. Training budgets and data differ across systems. The last two rows
show the range across two controlled MLIC++ settings (λ = 0.0067 and 0.0483).

- **ELIC:** Removing spatial context at λ = 0.015 lowered PSNR by 0.257 dB
  on Kodak but raised it by 0.945 dB on Tecnick. Mean MS-SSIM and LPIPS
  worsened on both. File sizes varied in this experiment.
- **Variable rate:** With seed 42, cosine decay and unit-step anchoring
  improved PSNR over the original schedule on all 124 images at matched
  sizes. One model served 20 presets using 20.36 MB of weights, compared
  with 81.21 MB for four fixed models.
- **MLIC++:** Removing channel context cost more bits than removing local
  or global context. With identical bitstreams, optimizing the decoder
  for LPIPS roughly halved that feature distance but cost 0.50–1.05 dB
  in PSNR. Lower LPIPS alone does not establish human preference.

## Evaluation protocol

We count every byte in each compressed file, including headers and side
information. We score full-resolution RGB reconstructions after clamping
to [0, 1], using PSNR, MS-SSIM and AlexNet LPIPS. Timings exclude setup,
file I/O, rate searches and metric computation.

| Dataset | Images | Presets/image | Size matches/image | Timed passes | Measurements |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kodak | 24 | 85 | 32 | 3 (median) | 2,808 |
| Tecnick | 100 | 85 | 32 | 1 | 11,700 |

The two variable-rate schedules target the fixed hyperprior's file size at
λ = 0.0067. JPEG and JPEG2000 each target 15 learned files per image.
In total, we collected **14,508 measurements** and computed **84 BD-rate
comparisons** and **504 paired tests**. We resampled images together across
methods and applied Holm correction separately within each dataset.

## Inputs and setup

Use Python 3.11 or 3.12 in a virtual environment. From the repository root:

```sh
python -m pip install -r requirements.txt -r elic/requirements-metrics.txt timm==1.0.22 einops==0.8.2
```

1. Place the three local checkpoint bundles in `benchmarks/pranjal/`
   (including `selected_models/`), `benchmarks/richard/` and
   `benchmarks/ricardo/`. These 25 project-trained checkpoints are outside
   Git. `registry()` in [evaluate.py](evaluate.py) lists the required filenames.
2. If `balle2018/data/manifests/div2k-pilot/kodak.json` and
   `balle2018/data/manifests/tecnick.json` and their images are not already
   available, run these in order. The first command also prepares DIV2K;
   the Tecnick downloader uses its metadata to check for duplicate images.

   ```sh
   python -m balle2018.prepare_data --download
   python -m balle2018.prepare_tecnick
   ```

3. Fetch the pinned MLIC++ code and six official checkpoints, load the
   AlexNet LPIPS weights and verify all inputs before the long run:

   ```sh
   python -m benchmarks.evaluate --prepare-mlic --check
   ```

   Check that **both** datasets list 31 checkpoints, 85 presets and 32
   matches per image. Missing official weights stop the default run.

## Run the full benchmark

From the repository root:

```sh
python -u -m benchmarks.evaluate --resume --output benchmarks/.cache/reproduction
```

This runs all models, ablations and size matches on both datasets, then
builds tables and figures once. `--resume` works on an empty directory.
After an interruption, repeat the command to reuse compatible saved batches.
The output directory contains `summary.md`, per-dataset tables in `kodak/`
and `tecnick/`, and plots in `figures/`.

## Progress and reruns

In another terminal, use the same output path:

```sh
python3 -m benchmarks.evaluate --watch --output benchmarks/.cache/reproduction
```

`--watch` refreshes every 15 seconds; Ctrl+C stops the display only.
Use `--status` for one snapshot. Estimates exclude comparisons and plots.

To rebuild tables and plots from completed CSVs and protocols without
loading models, run:

```sh
python -m benchmarks.compare --results benchmarks/.cache/reproduction
python -m benchmarks.generate_figures --results benchmarks/.cache/reproduction
```

Without `--output`, evaluation writes to `benchmarks/results/` and plots
to `benchmarks/figures/`. Omit `--results` above to use those paths.
Only the cross-dataset chart is tracked in Git. All tables, crops and
other plots are generated locally.
