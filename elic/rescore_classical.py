"""Correct completed common benchmarks to use JPEG2000 RGB color decorrelation."""
import argparse
import csv
import json
from pathlib import Path
import shutil
from statistics import mean

import torch
from PIL import Image
from pytorch_msssim import ms_ssim
from torch.nn import functional as F
from balle2017.data import load_image, read_manifest, save_image
from balle2017.evaluate import classical_decode, match_classical
from balle2017.metrics import quality


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--benchmark', required=True, type=Path)
    p.add_argument('--threads', type=int, default=2)
    args = p.parse_args()
    if args.threads < 1:
        p.error('Threads must be positive.')
    torch.set_num_threads(args.threads)
    root = args.benchmark
    if not (root/'summary.json').is_file():
        p.error('Requires a completed common benchmark.')
    protocol = json.loads((root/'protocol.json').read_text(encoding='utf-8'))
    if any(key not in protocol for key in ('channels', 'crop_border', 'max_side', 'test_manifest')):
        p.error('Requires elic.benchmark output; rerun older evaluators with updated code.')
    if protocol.get('jpeg2000_mct') == int(protocol['channels'] == 3):
        print('JPEG2000 protocol is already explicit and current.', flush=True)
        return
    if protocol['channels'] == 1:
        protocol['jpeg2000_mct'] = 0
        (root/'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')
        return
    rows = [json.loads(line) for line in (root/'per_image.jsonl').read_text(encoding='utf-8').splitlines()]
    paths = read_manifest(protocol['test_manifest'])
    by_name = {path.name: path for path in paths}
    if len(by_name) != len(paths):
        raise ValueError('Rescoring requires unique image basenames.')
    learned = {row['image']: row for row in rows if row['method'] in ('elic', 'balle')}
    perceptual = None
    if protocol.get('lpips'):
        import lpips
        perceptual = lpips.LPIPS(net='alex').eval()
    for filename in ('per_image.jsonl', 'per_image.csv', 'summary.json', 'protocol.json'):
        path = root/filename
        backup = path.with_name(path.stem+'.mct0'+path.suffix)
        if not backup.exists():
            shutil.copy2(path, backup)
    count = 0
    for index, row in enumerate(rows):
        if row['method'] != 'jpeg2000-matched':
            continue
        x = load_image(by_name[row['image']], 3, protocol['crop_border'])[None]
        h, w = x.shape[-2:]
        limit = protocol['max_side']
        if limit and max(h, w) > limit:
            factor = limit/max(h, w)
            x = F.interpolate(x, size=(round(h*factor), round(w*factor)), mode='bicubic',
                              align_corners=False, antialias=True).clamp(0, 1)
        if tuple(x.shape[-2:]) != (row['height'], row['width']):
            raise ValueError('Image preparation differs from the saved benchmark.')
        image_root = root/Path(row['image']).stem
        target = learned[row['image']]['file_bytes']
        with Image.open(image_root/'original.png') as image:
            data, setting = match_classical(image, 'jpeg2000', target)
        reconstruction = classical_decode(data, 'RGB')
        scores = quality(x, reconstruction)
        scores['rgb_ms_ssim'] = float(ms_ssim(x, reconstruction, data_range=1, size_average=True))
        if perceptual is not None:
            scores['lpips'] = float(perceptual(2*x-1, 2*reconstruction-1))
        rows[index] = dict(row, actual_setting=setting, file_bytes=len(data),
                           actual_bpp=8*len(data)/(row['height']*row['width']),
                           rate_mismatch_percent=100*(len(data)/target-1), **scores)
        for suffix in ('bin', 'png'):
            path = image_root/('jpeg2000.'+suffix)
            backup = image_root/('jpeg2000.mct0.'+suffix)
            if path.exists() and not backup.exists():
                shutil.copy2(path, backup)
        (image_root/'jpeg2000.bin').write_bytes(data)
        save_image(reconstruction[0], image_root/'jpeg2000.png')
        count += 1
        print(json.dumps(dict(completed=count, total=len(learned), image=row['image'],
                              jpeg2000_mct=1, psnr=scores['psnr'])), flush=True)
    if count != len(learned):
        raise ValueError('Missing JPEG2000 rows; benchmark was not corrected.')
    (root/'per_image.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows), encoding='utf-8')
    with (root/'per_image.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(set().union(*(row.keys() for row in rows))))
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    for method in dict.fromkeys(row['method'] for row in rows):
        group = [row for row in rows if row['method'] == method]
        values = {key: mean(item[key] for item in group) for key, value in group[0].items()
                  if isinstance(value, (int, float)) and not isinstance(value, bool)}
        if 'rate_mismatch_percent' in values:
            errors = [abs(item['rate_mismatch_percent']) for item in group]
            values.update(mean_absolute_rate_mismatch_percent=mean(errors), max_absolute_rate_mismatch_percent=max(errors))
        summary.append(dict(method=method, images=len(group), **values))
    (root/'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    protocol.update(jpeg2000_mct=1, classical='JPEG 4:2:0; OpenJPEG 9/7 with RGB MCT enabled',
                    classical_correction='JPEG2000-only rescore; neural and JPEG rows unchanged; MCT=0 originals retained')
    (root/'protocol.json').write_text(json.dumps(protocol, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
