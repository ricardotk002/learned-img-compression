"""Full-image classical RD curves with shared JPEG quality/JPEG2000 ratio settings."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import torch
from PIL import Image
from pytorch_msssim import ms_ssim
from balle2017.data import load_image, read_manifest
from balle2017.evaluate import classical_encode, classical_decode
from balle2017.metrics import quality


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--test-manifest', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--jpeg-qualities', nargs='+', type=int, default=[5, 10, 20, 30, 50, 75, 95])
    p.add_argument('--jpeg2000-rates', nargs='+', type=float, default=[160, 96, 64, 48, 32, 24, 16])
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--lpips', action='store_true')
    args = p.parse_args()
    if (args.threads < 1 or any(not 1 <= q <= 100 for q in args.jpeg_qualities)
            or any(not math.isfinite(r) or r < 1 for r in args.jpeg2000_rates)
            or len(set(args.jpeg_qualities)) != len(args.jpeg_qualities)
            or len(set(args.jpeg2000_rates)) != len(args.jpeg2000_rates)):
        p.error('Require positive threads, unique qualities 1..100, and unique finite ratios >=1.')
    if (args.output/'protocol.json').exists():
        p.error('Choose a fresh output directory.')
    torch.set_num_threads(args.threads)
    paths = read_manifest(args.test_manifest)
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = dict(channels=3, crop_border=0, max_side=0, images=len(paths), threads=args.threads,
                    test_manifest=str(args.test_manifest.resolve()),
                    manifest_sha256=hashlib.sha256(args.test_manifest.read_bytes()).hexdigest(),
                    jpeg2000_mct=1, jpeg_qualities=args.jpeg_qualities, jpeg2000_ratios=args.jpeg2000_rates,
                    metric='clamped float reconstruction; RGB and luminance PSNR/MS-SSIM; per-image mean',
                    controls='same JPEG quality or JPEG2000 raw-to-coded ratio for every image at each point',
                    lpips='AlexNet v0.1' if args.lpips else None,
                    rate='whole encoded file bytes per original image pixel')
    (args.output/'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    perceptual = None
    if args.lpips:
        import lpips
        perceptual = lpips.LPIPS(net='alex').eval()
    settings = [('jpeg', q) for q in args.jpeg_qualities]+[('jpeg2000', r) for r in args.jpeg2000_rates]
    rows = []
    for index, path in enumerate(paths, 1):
        x = load_image(path, 3)[None]
        if min(x.shape[-2:]) <= 160:
            raise ValueError('MS-SSIM requires dimensions above 160 pixels.')
        with Image.open(path) as source:
            image = source.convert('RGB')
        with image:
            for method, setting in settings:
                data = classical_encode(image, method, setting)
                reconstruction = classical_decode(data, 'RGB')
                metrics = quality(x, reconstruction)
                metrics['rgb_ms_ssim'] = float(ms_ssim(x, reconstruction, data_range=1, size_average=True))
                if perceptual is not None:
                    metrics['lpips'] = float(perceptual(2*x-1, 2*reconstruction-1))
                folder = args.output/f'{method}-{setting:g}'
                folder.mkdir(exist_ok=True)
                filename = folder/(path.stem+('.jpg' if method == 'jpeg' else '.jp2'))
                filename.write_bytes(data)
                row = dict(image=path.name, method=method, setting=setting, file_bytes=len(data),
                           file=filename.relative_to(args.output).as_posix(), height=x.shape[-2], width=x.shape[-1],
                           actual_bpp=8*len(data)/(x.shape[-2]*x.shape[-1]), **metrics)
                rows.append(row)
                with (args.output/'per_image.jsonl').open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(row)+'\n')
        print(json.dumps(dict(completed=index, total=len(paths), operating_points=len(settings))), flush=True)
    with (args.output/'per_image.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(set().union(*(row.keys() for row in rows))))
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for method, setting in settings:
        group = [row for row in rows if row['method'] == method and row['setting'] == setting]
        metrics = {key: mean(row[key] for row in group) for key, value in group[0].items()
                   if isinstance(value, (int, float)) and key != 'setting'}
        summary.append(dict(method=method, setting=setting, images=len(group), **metrics))
    temporary = args.output/'summary.tmp.json'
    temporary.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    temporary.replace(args.output/'summary.json')


if __name__ == '__main__':
    main()
