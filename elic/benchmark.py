"""Common full-image file-based benchmark for ELIC and the Ballé baseline."""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
from statistics import mean, median
from time import perf_counter, sleep, time

import torch
from PIL import Image
from pytorch_msssim import ms_ssim
from torch.nn import functional as F

from balle2017 import codec as balle_codec
from balle2017.data import load_image, read_manifest, save_image
from balle2017.evaluate import classical_decode, match_classical
from balle2017.metrics import quality
from . import codec as elic_codec
from .model import load_checkpoint


def timed(call, runs):
    result = None
    durations = []
    for _ in range(runs):
        started = perf_counter()
        result = call()
        durations.append(perf_counter()-started)
    return result, median(durations)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--codec', choices=('elic', 'balle'), default='elic')
    p.add_argument('--test-manifest', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--crop-border', type=int, default=0)
    p.add_argument('--max-side', type=int, default=0, help='Zero keeps native resolution.')
    p.add_argument('--limit', type=int, default=0)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--timing-runs', type=int, default=1)
    p.add_argument('--lpips', action='store_true')
    p.add_argument('--skip-classical', action='store_true')
    p.add_argument('--wait-existing', action=argparse.BooleanOptionalAction, default=True,
                   help='Reuse a matching completed run or wait for an active matching run.')
    args = p.parse_args()
    if min(args.crop_border, args.max_side, args.limit) < 0 or min(args.threads, args.timing_runs) < 1:
        p.error('Invalid crop, resolution, limit, thread count or timing repetitions.')
    torch.set_num_threads(args.threads)
    model, saved = (load_checkpoint if args.codec == 'elic' else balle_codec.load_checkpoint)(args.checkpoint)
    if args.codec == 'balle' and not saved.get('density_fitted', False):
        p.error('Ballé checkpoints must contain a fitted density before reporting coded rates.')
    channels = 3 if args.codec == 'elic' else model.config['image_channels']
    paths = read_manifest(args.test_manifest)
    if args.limit:
        paths = paths[:args.limit]
    # Check known training/validation manifests as well as stored legacy provenance.
    known = saved.get('training', {})
    forbidden = set(saved.get('provenance', {}).get('preprocessing', {}).get('accepted', []))
    for key in ('train_manifest', 'val_manifest'):
        if known.get(key) and Path(known[key]).is_file():
            forbidden.update(str(path) for path in read_manifest(known[key]))
    if forbidden & {str(path) for path in paths}:
        p.error('Test manifest overlaps recorded training/validation data.')
    perceptual = None
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = dict(codec=args.codec, channels=channels, crop_border=args.crop_border,
                    max_side=args.max_side, images=len(paths), threads=args.threads,
                    timing_runs=args.timing_runs, device='cpu', torch=torch.__version__,
                    platform=platform.platform(), step=saved.get('step'), lmbda=saved.get('lambda'),
                    variant=saved.get('variant'), context_mode=saved.get('context_mode', 'full'),
                    checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                    checkpoint=str(args.checkpoint.resolve()), test_manifest=str(args.test_manifest.resolve()),
                    metric='clamped float reconstruction; RGB and luminance PSNR/MS-SSIM; per-image mean',
                    lpips='AlexNet v0.1, clamped [0,1] mapped to [-1,1]' if args.lpips else None,
                    resize='bicubic antialias, preserve aspect ratio; no upsampling',
                    timing=('median wall time after image-specific warmup' if args.timing_runs > 1 else
                            'single wall-time observation after first-image model/codec warmup')+'; excludes I/O and metrics',
                    rate='all container bytes divided by encoded H*W; includes padding bits and header',
                    classical='per-image closest file size; JPEG 4:2:0; Pillow OpenJPEG 9/7 with RGB MCT',
                    jpeg2000_mct=int(channels == 3))
    protocol['manifest_sha256'] = hashlib.sha256(args.test_manifest.read_bytes()).hexdigest()
    protocol['skip_classical'] = args.skip_classical
    protocol_path = args.output/'protocol.json'
    if protocol_path.exists():
        existing = json.loads(protocol_path.read_text(encoding='utf-8'))
        keys = ('checkpoint_sha256', 'manifest_sha256', 'codec', 'channels', 'images',
                'crop_border', 'max_side', 'threads', 'timing_runs', 'jpeg2000_mct')
        if (any(existing.get(key) != protocol[key] for key in keys)
                or bool(existing.get('lpips')) != args.lpips
                or existing.get('skip_classical', False) != args.skip_classical):
            p.error('Existing output has a different protocol; choose a fresh directory.')
        if not args.wait_existing:
            p.error('Output already exists; choose a fresh directory.')
        while not (args.output/'summary.json').exists():
            heartbeat = args.output/'per_image.jsonl'
            if time()-(heartbeat if heartbeat.exists() else protocol_path).stat().st_mtime > 300:
                p.error('Existing incomplete benchmark has no recent progress; inspect its log.')
            sleep(10)
        completed = json.loads((args.output/'summary.json').read_text(encoding='utf-8'))
        expected_methods = {args.codec} | (set() if args.skip_classical else {'jpeg-matched', 'jpeg2000-matched'})
        if ({row['method'] for row in completed} != expected_methods
                or any(row['images'] != len(paths) for row in completed)):
            p.error('Existing summary is incomplete or has different methods.')
        print('Reused matching completed benchmark: '+str(args.output), flush=True)
        return
    if (args.output/'per_image.jsonl').exists():
        p.error('Incomplete output has no protocol metadata; choose a fresh directory.')
    (args.output/'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    if args.lpips:
        import lpips
        perceptual = lpips.LPIPS(net='alex').eval()
    rows = []

    def score(x, reconstruction):
        reconstruction = reconstruction.clamp(0, 1)
        metrics = quality(x, reconstruction)
        metrics['rgb_ms_ssim' if channels == 3 else 'gray_ms_ssim'] = float(
            ms_ssim(x, reconstruction, data_range=1, size_average=True))
        if perceptual is not None:
            a, b = (x, reconstruction) if channels == 3 else (x.repeat(1, 3, 1, 1), reconstruction.repeat(1, 3, 1, 1))
            metrics['lpips'] = float(perceptual(2*a-1, 2*b-1))
        return metrics

    for index, path in enumerate(paths, 1):
        x = load_image(path, channels, args.crop_border)[None]
        original_h, original_w = x.shape[-2:]
        if args.max_side and max(original_h, original_w) > args.max_side:
            factor = args.max_side/max(original_h, original_w)
            x = F.interpolate(x, size=(round(original_h*factor), round(original_w*factor)),
                              mode='bicubic', align_corners=False, antialias=True).clamp(0, 1)
        if min(x.shape[-2:]) <= 160:
            raise ValueError('MS-SSIM requires both image dimensions above 160 pixels.')
        pixels = x.shape[-2]*x.shape[-1]
        if args.codec == 'elic':
            encode = lambda: elic_codec.compress(model, x)
            decode = lambda data: elic_codec.decompress(model, data)['x_hat']
        else:
            encode = lambda: balle_codec.compress(model, x, saved['lambda'])
            decode = lambda data: balle_codec.decompress(model, data)[0]
        if index == 1 or args.timing_runs > 1:
            warmup = encode()
            decode(warmup)
        data, encode_seconds = timed(encode, args.timing_runs)
        reconstruction, decode_seconds = timed(lambda: decode(data), args.timing_runs)
        estimated = model(x)
        if not torch.equal(reconstruction, estimated['x_hat']):
            raise AssertionError('File decode differs from forward-inference reconstruction.')
        root = args.output/path.stem
        root.mkdir()
        (root/('image.elic' if args.codec == 'elic' else 'image.b17')).write_bytes(data)
        save_image(x[0], root/'original.png')
        save_image(reconstruction[0], root/'reconstruction.png')
        estimate = float(estimated['y_bpp']+estimated['z_bpp']) if args.codec == 'elic' else float(
            -estimated['likelihoods'].log2().sum()/pixels)
        base = dict(image=path.name, height=x.shape[-2], width=x.shape[-1],
                    original_height=original_h, original_width=original_w)
        group = [dict(base, method=args.codec, file_bytes=len(data), actual_bpp=8*len(data)/pixels,
                      estimated_bpp=estimate, encode_seconds=encode_seconds,
                      decode_seconds=decode_seconds, round_trip_exact=True, **score(x, reconstruction))]
        if not args.skip_classical:
            # Classical codecs receive the exact quantized image written above.
            with Image.open(root/'original.png') as image:
                for method in ('jpeg', 'jpeg2000'):
                    payload, setting = match_classical(image, method, len(data))
                    classical = classical_decode(payload, 'RGB' if channels == 3 else 'L')
                    group.append(dict(base, method=method+'-matched', actual_setting=setting,
                                      file_bytes=len(payload), actual_bpp=8*len(payload)/pixels,
                                      rate_mismatch_percent=100*(len(payload)/len(data)-1), **score(x, classical)))
                    (root/(method+'.bin')).write_bytes(payload)
                    save_image(classical[0], root/(method+'.png'))
        rows.extend(group)
        with (args.output/'per_image.jsonl').open('a', encoding='utf-8') as stream:
            for row in group:
                stream.write(json.dumps(row)+'\n')
        print(json.dumps({'completed': index, 'total': len(paths), **group[0]}), flush=True)
    fields = sorted(set().union(*(row.keys() for row in rows)))
    with (args.output/'per_image.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for method in dict.fromkeys(row['method'] for row in rows):
        group = [row for row in rows if row['method'] == method]
        metrics = {key: mean(row[key] for row in group) for key, value in group[0].items()
                   if isinstance(value, (float, int)) and not isinstance(value, bool)}
        if 'rate_mismatch_percent' in metrics:
            errors = [abs(row['rate_mismatch_percent']) for row in group]
            metrics.update(mean_absolute_rate_mismatch_percent=mean(errors),
                           max_absolute_rate_mismatch_percent=max(errors))
        summary.append(dict(method=method, images=len(group), **metrics))
    temporary = args.output/'summary.tmp.json'
    temporary.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    temporary.replace(args.output/'summary.json')


if __name__ == '__main__':
    main()
