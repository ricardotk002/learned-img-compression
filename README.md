# Learned Image Compression

PyTorch implementations of Ballé 2017, the Ballé 2018 scale hyperprior, conditional variable-rate compression, ELIC-sm, and full ELIC, plus an MLIC++ reproduction notebook.

## Setup

```text
python -m pip install -r requirements.txt
```

Training and evaluation commands are available for [Ballé 2017](balle2017/README.md), [Ballé 2018](balle2018/README.md), [variable rate](variable_rate/README.md), and [ELIC](elic/README.md). The hyperprior methods use PyTorch 2.6, torchvision 0.21, and CompressAI 1.2.8. The original M4 experiments used Python 3.11; the repository was checked on Python 3.12. Exact core package versions and optional test/notebook dependencies are documented in the method directories. Datasets, weights, logs and generated results stay in method-local, Git-ignored directories.

## Unified Kodak and Tecnick benchmark

The [unified benchmark](benchmarks/README.md) compares 31 learned checkpoints,
JPEG and JPEG2000 on 124 native-resolution images. At equal PSNR, pretrained
MLIC++ used **46.37% fewer bits on Kodak** and **51.26% fewer on Tecnick**
than JPEG2000.

After [preparing the datasets and checkpoint bundles](benchmarks/README.md#inputs-and-setup),
run all evaluations, comparisons and plots from the repository root:

```sh
python -u -m benchmarks.evaluate --resume --output benchmarks/.cache/reproduction
```

## Historical Kodak pilots

Mean scores on all 24 Kodak images after an eight-pixel crop on each edge. Bitrates include file headers. JPEG and JPEG2000 settings were selected per image to approximate the corresponding learned file size, using the same color mode.

The historical RGB JPEG2000 rows below used Pillow's default disabled color
transform (MCT=0). Current evaluation explicitly enables MCT for RGB. Final
full-image benchmarks use a different protocol and should be reported separately.

| Run | Codec | Actual bpp ↓ | Luma PSNR (dB) ↑ | Luma MS-SSIM ↑ |
| --- | --- | ---: | ---: | ---: |
| Grayscale | **Ballé 2017** | 0.5543 | 29.60 | 0.9464 |
| | JPEG | 0.5543 | 31.55 | 0.9784 |
| | JPEG2000 | 0.5528 | 34.04 | 0.9783 |
| RGB, small | **ELIC-sm** | 0.5136 | 26.33 | 0.9194 |
| | JPEG | 0.5127 | 30.61 | 0.9687 |
| | JPEG2000 | 0.5133 | 29.41 | 0.9390 |
| RGB, full | **ELIC** | 0.5444 | 26.96 | 0.9319 |
| | JPEG | 0.5437 | 30.92 | 0.9726 |
| | JPEG2000 | 0.5442 | 29.61 | 0.9425 |

All three checkpoints trailed their matched-size JPEG and JPEG2000 baselines on both mean luma metrics. Full ELIC gained 0.62 dB over ELIC-sm at 0.031 additional bpp. The Ballé run encodes grayscale, while both ELIC runs encode RGB, so the learned bitrates cover different color information.

## Final baseline and ELIC evaluation

Full-image RGB means on all 24 native Kodak images. Metrics use clamped floating reconstructions; LPIPS uses AlexNet. Rates include complete files. JPEG/JPEG2000 rows below are individually size-matched to the frozen ELIC control; JPEG2000 enables RGB MCT. These scores are separate from the historical cropped-luma pilots above.

| Method | bpp | RGB PSNR (dB) | RGB MS-SSIM | LPIPS |
| --- | ---: | ---: | ---: | ---: |
| Ballé 2017 RGB | 1.2189 | 29.82 | 0.9472 | 0.1748 |
| ELIC control | 0.5706 | 30.68 | 0.9674 | 0.1400 |
| ELIC no spatial | 0.5621 | 30.43 | 0.9654 | 0.1497 |
| ELIC lambda 0.0032 | 0.2603 | 28.74 | 0.9374 | 0.2625 |
| ELIC lambda 0.0075 | 0.4181 | 30.30 | 0.9585 | 0.1797 |
| ELIC lambda 0.015 | 0.5626 | 31.44 | 0.9698 | 0.1333 |
| ELIC lambda 0.03 | 0.7406 | 32.48 | 0.9785 | 0.0897 |
| JPEG matched to control | 0.5720 | 29.70 | 0.9540 | 0.1720 |
| JPEG2000 matched to control | 0.5702 | 32.59 | 0.9687 | 0.1531 |

The control and no-spatial models receive identical 10,000-update fine-tuning budgets from the same 2,000-update weights. Four separate rate models each adapt the selected control for 5,000 further updates. The RGB Ballé baseline trains from scratch for 10,000 updates; differing architecture budgets prevent an architecture-only comparison. Training uses 4,726 filtered Imagenette images, with validation-based checkpoint selection.

The four-point ELIC curve has **−33.43% PSNR BD-rate versus JPEG** and **+28.43% versus JPEG2000** over 28.74–32.48 dB. These references use shared quality/ratio settings, unlike the individually matched table rows. Integration uses PCHIP log-rate interpolation without extrapolation. These are limited-budget results, not the papers’ VVC-relative comparisons.

On 100 held-out DIV2K validation images resized proportionally to a maximum side of 1,024, the control reaches 29.68 dB at 0.6280 bpp; no-spatial reaches 29.94 dB at 0.6223 bpp. Removing spatial context lowers Kodak PSNR by 0.257 dB but raises DIV2K PSNR by 0.263 dB; LPIPS and MS-SSIM worsen on both sets. This is a dataset-dependent single-lambda ablation, not a universal matched-rate gain or native-2K stress test.

Commands for benchmarking, classical curves, BD-rate analysis, and separate timing are in the [ELIC README](elic/README.md#common-final-evaluation). Datasets, weights, and generated artifacts remain local.

## MLIC++ results

[`mlic++/mlic_reproduction.ipynb`](mlic++/mlic_reproduction.ipynb) evaluates the official [MLIC++](https://github.com/JiangWeibeta/MLIC) checkpoints and a short DIV2K training run on Kodak. Scores are RGB means over all 24 images, without the edge crop used above.

| Run | λ | bpp ↓ | PSNR (dB) ↑ | MS-SSIM ↑ |
| --- | ---: | ---: | ---: | ---: |
| **MLIC++**, official weights | 0.0018 | 0.1075 | 29.16 | 0.9278 |
| | 0.0035 | 0.1747 | 30.72 | 0.9511 |
| | 0.0067 | 0.2721 | 32.33 | 0.9673 |
| | 0.0130 | 0.4129 | 34.17 | 0.9788 |
| | 0.0250 | 0.5923 | 35.82 | 0.9857 |
| | 0.0483 | 0.8026 | 37.32 | 0.9901 |
| **MLIC++**, 40-epoch run | 0.0483 | 0.9234 | 27.21 | 0.9470 |

The official weights reproduce the published PSNR BD-rate of −15.14% versus VTM. The 40-epoch run trailed the official λ = 0.0483 checkpoint by 10.1 dB at a higher rate.

## Scale hyperprior and conditional variable rate

One conditioned model uses **20.36 MB of parameters vs 81.21 MB** for four independent fixed-rate models (74.93% less). Each model trained from scratch for 50,000 updates on the same 760/40 DIV2K split on Apple M4. The fixed family therefore received four times the total updates of one conditioned model. Validation selected the weights; CPU/rANS files include the header and both entropy streams.

### Matched file sizes

For each image, the fixed λ=0.0067 model set the byte target. The conditional encoders held quality at 2 and searched Δ; JPEG and JPEG2000 were tuned separately. These are mean **full-image RGB** scores over Kodak (24) and Tecnick (100). The cropped-luma table above uses a different protocol.

| Method | Kodak bpp | PSNR (dB) | MS-SSIM | Tecnick bpp | PSNR (dB) | MS-SSIM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Ballé 2018](balle2018/README.md), fixed | 0.40899 | 29.515 | 0.95594 | 0.31275 | 31.299 | 0.96549 |
| Original variable | 0.40898 | 28.972 | 0.95553 | 0.31274 | 30.694 | 0.96344 |
| [Anchored + cosine](variable_rate/README.md), 50k budget | 0.40897 | 29.314 | 0.95793 | 0.31275 | 31.357 | 0.96653 |
| JPEG | 0.40954 | 28.671 | 0.93824 | 0.31256 | 29.703 | 0.94259 |
| JPEG2000 | 0.40951 | 30.957 | 0.95598 | 0.31267 | 32.677 | 0.96789 |

The improved model gained **0.342 dB on Kodak and 0.663 dB on Tecnick** over the original variable model, with higher PSNR on all 124 images. It beat JPEG on average and trailed JPEG2000 in PSNR. The fixed model led it by 0.201 dB on Kodak and trailed it by 0.058 dB on Tecnick.

### Rate–distortion curves

Mean PSNR BD-rate change vs the original variable schedule, with sample SD over three paired seeds (42, 123, 456). Negative means fewer bits at equivalent quality over the overlapping PSNR range.

| Second-stage training | Kodak | Tecnick |
| --- | ---: | ---: |
| Mixed Δ + cosine decay | −6.80% ± 0.53 pp | −13.04% ± 1.89 pp |
| 50% Δ=1 anchoring + cosine decay | −7.05% ± 0.53 pp | −12.21% ± 2.01 pp |

Cosine decay improved both datasets on every seed. The additional benefit of anchoring depended on the dataset. Against the four fixed models over a common interval per dataset, the seed-42 anchored + cosine model used 2.79% more bits on Kodak and 1.12% more on Tecnick.

See the [fixed-rate results](balle2018/README.md#final-fixed-rate-results), [experiments and reproduction commands](variable_rate/README.md#final-m4-experiments), and [comparison notebook](variable_rate/notebooks/final_comparison.ipynb). The method READMEs also report the earlier 90-minute pilots. Notebooks read local artifacts.

## Published comparisons

| Model | Published Kodak result | Reproduction notes |
| --- | --- | --- |
| Ballé 2017 | Generally better rate–distortion performance than JPEG and JPEG2000, with a clearer MS-SSIM advantage. [§4 and Appendix §6.3](https://arxiv.org/pdf/1611.01704) | The single measured point trailed both codecs. Training used Imagenette for 10,000 steps and a reference arithmetic coder in place of the paper's CABAC-based coder. |
| ELIC-sm | −1.07% PSNR BD-rate and −5.59% MS-SSIM BD-rate versus VVC. [Table 2 and supplementary Table 3](https://openaccess.thecvf.com/content/CVPR2022/html/He_ELIC_Efficient_Learned_Image_Compression_With_Unevenly_Grouped_Space-Channel_Contextual_CVPR_2022_paper.html) | The checkpoint trailed both matched classical codecs. Training used Imagenette for 2,000 steps, with a simplified hyperlatent prior and reference arithmetic coder. |
| Full ELIC | −7.88% PSNR BD-rate and −12.73% MS-SSIM BD-rate versus VVC. [Table 2 and supplementary Table 3](https://openaccess.thecvf.com/content/CVPR2022/html/He_ELIC_Efficient_Learned_Image_Compression_With_Unevenly_Grouped_Space-Channel_Contextual_CVPR_2022_paper.html) | The larger transform improved luma quality at a higher rate after the same 2,000-step training budget and still trailed both matched classical codecs. |
| MLIC++ | −15.14% PSNR BD-rate versus VTM, computed from the [published Kodak curve](https://github.com/JiangWeibeta/MLIC/tree/4aa9d2a/results/kodak). | The official checkpoints matched the published curve. A 40-epoch DIV2K run at λ = 0.0483 reached 27.21 dB at 0.9234 bpp, 10.1 dB below the official checkpoint. |

Published ELIC BD-rates summarize curves relative to VVC. The historical pilots provide one point per model, which is insufficient for BD-rate; the separate final ELIC experiment above supplies four compatible operating points. The papers trained on selected ImageNet subsets with different training schedules.
