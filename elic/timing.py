"""Separate warmed reference-file coding from neural-only forward latency."""
import argparse
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter
import torch
from balle2017 import codec as balle_codec
from balle2017.data import load_image, read_manifest
from . import codec as elic_codec
from .benchmark import timed
from .model import load_checkpoint


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--codec', choices=('elic', 'balle'), default='elic')
    p.add_argument('--test-manifest', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--limit', type=int, default=3)
    p.add_argument('--repetitions', type=int, default=3)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()
    if min(args.limit, args.repetitions, args.threads) < 1 or args.output.exists():
        p.error('Require positive limits/repetitions/threads and a new output file.')
    torch.set_num_threads(args.threads)
    model, saved = (load_checkpoint if args.codec == 'elic' else balle_codec.load_checkpoint)(args.checkpoint)
    channels = 3 if args.codec == 'elic' else model.config['image_channels']
    paths = read_manifest(args.test_manifest)[:args.limit]
    rows = []
    for path in paths:
        x = load_image(path, channels)[None]
        if args.codec == 'elic':
            encode = lambda: elic_codec.compress(model, x)
            decode = lambda data: elic_codec.decompress(model, data)['x_hat']
        else:
            encode = lambda: balle_codec.compress(model, x, saved['lambda'])
            decode = lambda data: balle_codec.decompress(model, data)[0]
        decode(encode())
        stream, enc = timed(encode, args.repetitions)
        reconstruction, dec = timed(lambda: decode(stream), args.repetitions)
        if not torch.equal(reconstruction, model(x)['x_hat']):
            raise AssertionError('File round trip differs from inference.')
        rows.append(dict(image=path.name, cpu_encode_seconds=enc, cpu_decode_seconds=dec))
    device = torch.device(args.device)
    model.to(device)
    for path, row in zip(paths, rows):
        x = load_image(path, channels)[None].to(device)
        for _ in range(3):
            model(x)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        observations = []
        for _ in range(args.repetitions):
            started = perf_counter()
            model(x)
            if device.type == 'cuda':
                torch.cuda.synchronize()
            observations.append(perf_counter()-started)
        row['neural_forward_seconds'] = median(observations)
    result = dict(checkpoint=str(args.checkpoint), codec=args.codec, channels=channels,
                  images=len(paths), repetitions=args.repetitions, threads=args.threads,
                  neural_device=str(device), gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                  note='CPU actual file encode/decode; neural forward excludes entropy coding and transfers. '
                       'Fixed first images; warmup per image; median repetitions then mean images. Not paper-hardware parity.',
                  per_image=rows,
                  mean={key: mean(row[key] for row in rows) for key in rows[0] if key != 'image'})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result['mean']), flush=True)


if __name__ == '__main__':
    main()
