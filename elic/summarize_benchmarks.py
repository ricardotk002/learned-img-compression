"""Summarize compatible file benchmarks and optionally compute PSNR BD-rate."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator


def bd_rate(reference, candidate):
    """Integrate log-rate over shared PSNR support; never extrapolate."""
    curves = []
    for points in (reference, candidate):
        points = sorted(points, key=lambda point: point[1])
        if len(points) < 4:
            raise ValueError('At least four operating points per curve are required.')
        rate, distortion = np.asarray(points, dtype=float).T
        if not np.isfinite(rate).all() or not np.isfinite(distortion).all() or (rate <= 0).any():
            raise ValueError('Rates must be positive and all values finite.')
        if (np.diff(distortion) <= 0).any() or (np.diff(rate) <= 0).any():
            raise ValueError('Both quality and bitrate must increase strictly.')
        curves.append((distortion, PchipInterpolator(distortion, np.log(rate))))
    lower = max(curve[0][0] for curve in curves)
    upper = min(curve[0][-1] for curve in curves)
    if lower >= upper:
        raise ValueError('Curves have no overlapping PSNR interval.')
    difference = (curves[1][1].integrate(lower, upper)-curves[0][1].integrate(lower, upper))/(upper-lower)
    return dict(bd_rate_percent=100*np.expm1(difference),
                lower_psnr_db=float(lower), upper_psnr_db=float(upper), interpolator='PCHIP log-rate vs PSNR')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs', nargs='+', required=True, help='label=benchmark_directory entries')
    p.add_argument('--curve', nargs='*', default=[], help='Four or more run labels forming one ELIC RD curve')
    p.add_argument('--classical-reference', type=Path, help='Shared-setting output from elic.classical for BD-rate.')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    records, protocols = [], {}
    for item in args.runs:
        label, directory = item.split('=', 1)
        root = Path(directory)
        if label in protocols:
            p.error('Run labels must be unique.')
        protocols[label] = json.loads((root/'protocol.json').read_text(encoding='utf-8'))
        for row in json.loads((root/'summary.json').read_text(encoding='utf-8')):
            records.append(dict(run=label, **row))
    fields = sorted(set().union(*(record.keys() for record in records)))
    with (args.output/'comparison.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    (args.output/'comparison.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    groups = {}
    for label, protocol in protocols.items():
        key = (protocol['channels'], protocol['crop_border'], protocol['max_side'], protocol['test_manifest'])
        groups.setdefault(key, []).append(label)
    for index, (protocol, labels) in enumerate(groups.items()):
        fig, axes = plt.subplots(1, 2, figsize=(10, 5.2))
        for label in labels:
            for row in (row for row in records if row['run'] == label):
                axes[0].scatter(row['actual_bpp'], row['psnr'], label=label+': '+row['method'], s=30)
                if 'lpips' in row:
                    axes[1].scatter(row['actual_bpp'], row['lpips'], s=30)
        axes[0].set_ylabel('RGB PSNR (dB)' if protocol[0] == 3 else 'Grayscale PSNR (dB)')
        axes[1].set_ylabel('LPIPS (lower is better)')
        for ax in axes:
            ax.set_xlabel('Actual total-file bits per pixel')
            ax.grid(alpha=.25)
        handles, legend_labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, legend_labels, fontsize=6, loc='lower center', ncol=3)
        fig.suptitle(f'{len(labels)} runs; crop {protocol[1]} px; max side {protocol[2] or "native"}')
        fig.tight_layout(rect=(0, min(.38, .045*((len(handles)+2)//3)), 1, 1))
        fig.savefig(args.output/f'rate_quality_{index}.png', dpi=180)
        plt.close(fig)
    if args.curve:
        selected = [protocols[label] for label in args.curve]
        for key in ('channels', 'crop_border', 'max_side', 'test_manifest', 'images', 'metric', 'jpeg2000_mct', 'variant', 'context_mode'):
            if len({str(protocol[key]) for protocol in selected}) != 1:
                p.error('BD-rate requires matching protocols: '+key)
        if any(protocol['codec'] != 'elic' for protocol in selected):
            p.error('The selected RD curve must contain ELIC checkpoints.')
        candidate = [(row['actual_bpp'], row['psnr']) for row in records
                     if row['run'] in args.curve and row['method'] == 'elic']
        if args.classical_reference:
            reference_protocol = json.loads((args.classical_reference/'protocol.json').read_text(encoding='utf-8'))
            for key in ('channels', 'crop_border', 'max_side', 'test_manifest', 'images', 'metric', 'jpeg2000_mct', 'manifest_sha256'):
                if reference_protocol.get(key) != selected[0].get(key):
                    p.error('Classical reference protocol differs: '+key)
            reference_rows = json.loads((args.classical_reference/'summary.json').read_text(encoding='utf-8'))
            references = [(method+'-fixed', [(row['actual_bpp'], row['psnr']) for row in reference_rows
                                             if row['method'] == method], label)
                          for method, label in [('jpeg', 'JPEG (shared quality)'),
                                                ('jpeg2000', 'JPEG2000 (shared ratio, RGB MCT)')]]
        else:
            references = [(method, [(row['actual_bpp'], row['psnr']) for row in records
                                     if row['run'] in args.curve and row['method'] == method], method)
                          for method in ('jpeg-matched', 'jpeg2000-matched')]
        results = {}
        for method, reference, _ in references:
            try:
                results[method] = bd_rate(reference, candidate)
            except ValueError as exc:
                results[method] = dict(unavailable=str(exc))
        (args.output/'bd_rate.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        for points, label in [(candidate, 'Full ELIC (fine-tuned rate settings)')]+[
                (points, label) for _, points, label in references]:
            points = sorted(points)
            ax.plot(*zip(*points), marker='o', label=label)
        for label in args.curve:
            row = next(row for row in records if row['run'] == label and row['method'] == 'elic')
            ax.annotate(f"lambda={protocols[label]['lmbda']:g}", (row['actual_bpp'], row['psnr']),
                        xytext=(4, 5), textcoords='offset points', fontsize=7)
        ax.set(xlabel='Actual total-file bits per pixel', ylabel='Full-image RGB PSNR (dB)',
               title='Measured rate-distortion operating points')
        ax.grid(alpha=.25)
        ax.set_xlim(0, max(rate for rate, _ in candidate)*1.2)
        ax.set_ylim(min(quality for _, quality in candidate)-1, max(quality for _, quality in candidate)+1)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(args.output/'rd_curve.png', dpi=180)
        plt.close(fig)


if __name__ == '__main__':
    main()
