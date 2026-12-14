"""Train ELIC on an RGB patch manifest and save the latest checkpoint."""
import argparse
import itertools
import json
import math
import hashlib
from time import perf_counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from balle2017.data import TrainingImages, load_image, read_manifest
from .model import ELIC


@torch.no_grad()
def validate(model, paths, device, lmbda):
    model.eval()
    totals = dict(loss=0., psnr=0., y_bpp=0., z_bpp=0.)
    for path in paths:
        image = load_image(path, 3)
        h, w = image.shape[-2:]
        top, left = max(0, (h-256)//2), max(0, (w-256)//2)
        x = image[None, :, top:top+256, left:left+256].to(device)
        result = model(x)
        mse = (result['x_hat']-x).square().mean().item()
        y_bpp, z_bpp = (result[key].item() for key in ('y_bpp', 'z_bpp'))
        totals['loss'] += y_bpp+z_bpp+lmbda*255**2*mse
        totals['psnr'] += -10*math.log10(max(mse, 1e-12))
        totals['y_bpp'] += y_bpp
        totals['z_bpp'] += z_bpp
    model.train()
    return {key: value/len(paths) for key, value in totals.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-manifest', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--steps', type=int, required=True)
    parser.add_argument('--variant', choices=('small', 'full'), default='small')
    parser.add_argument('--context-mode', choices=('full', 'no_spatial'), default='full')
    initial = parser.add_mutually_exclusive_group()
    initial.add_argument('--init-checkpoint', type=Path, help='Warm start weights with a new optimizer.')
    initial.add_argument('--resume', type=Path, help='Continue weights, optimizer and update count.')
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    parser.add_argument('--mixed-steps', type=int, default=0)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--lambda', dest='lmbda', type=float, default=.015)
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int, default=2017)
    parser.add_argument('--val-manifest')
    parser.add_argument('--val-limit', type=int, default=32)
    parser.add_argument('--validate-every', type=int, default=250)
    args = parser.parse_args()
    if (min(args.steps, args.batch_size, args.val_limit, args.validate_every, args.lmbda) <= 0
            or not math.isfinite(args.lmbda) or not 0 <= args.mixed_steps <= args.steps
            or not math.isfinite(args.learning_rate) or args.learning_rate <= 0):
        parser.error('Require positive finite run settings, with mixed steps within the run.')
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    dataset = TrainingImages(args.train_manifest, channels=3, saturation_fraction=.05)
    validation = read_manifest(args.val_manifest) if args.val_manifest else []
    if set(validation) & set(dataset.images):
        parser.error('Training and validation manifests overlap.')
    validation = validation[:args.val_limit]
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)
    batches = itertools.chain.from_iterable(iter(loader) for _ in itertools.count())
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    saved = torch.load(args.resume or args.init_checkpoint, map_location='cpu', weights_only=True) if (
        args.resume or args.init_checkpoint) else None
    if args.resume and (saved.get('variant', 'small') != args.variant
                        or saved.get('context_mode', 'full') != args.context_mode
                        or saved['lambda'] != args.lmbda):
        parser.error('Resume requires the saved variant, context mode and lambda.')
    if saved and saved.get('variant', 'small') != args.variant:
        parser.error('Warm start requires the saved architecture variant.')
    model = ELIC(width=saved['width'] if saved else 192, variant=args.variant,
                 context_mode=args.context_mode).to(device)
    if saved:
        weights = {key: value for key, value in saved['model'].items()
                   if key != '_spatial_context_disabled'}
        if args.context_mode == 'no_spatial':
            weights['_spatial_context_disabled'] = model._spatial_context_disabled
        model.load_state_dict(weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    start_step = saved['step'] if args.resume else 0
    if args.resume:
        optimizer.load_state_dict(saved['optimizer'])
        args.learning_rate = optimizer.param_groups[0]['lr']
        args.mixed_steps = saved.get('training', {}).get('mixed_steps', args.mixed_steps)
        if 'torch_rng_state' in saved:
            torch.set_rng_state(saved['torch_rng_state'])
        if device.type == 'cuda' and 'cuda_rng_state' in saved:
            torch.cuda.set_rng_state_all(saved['cuda_rng_state'])
    if args.steps <= start_step:
        parser.error('Target steps must exceed the checkpoint update count.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    best_loss = saved.get('best_loss', float('inf')) if args.resume else float('inf')
    initialization = saved.get('initialization') if args.resume else (
        {'checkpoint': str(args.init_checkpoint), 'step': saved['step'],
         'sha256': hashlib.sha256(args.init_checkpoint.read_bytes()).hexdigest()}
        if args.init_checkpoint else None)
    metrics_path = args.output.with_suffix('.validation.jsonl')
    best_path = args.output.with_name(args.output.stem+'.best'+args.output.suffix)
    if not args.resume and any(path.exists() for path in (args.output, best_path, metrics_path)):
        parser.error('Choose a new output path for this run.')
    print(json.dumps({'train_images': len(dataset), 'validation_images': len(validation),
                      'target_steps': args.steps, 'device': args.device, 'variant': model.variant,
                      'parameters': sum(p.numel() for p in model.parameters()),
                      'context_mode': model.context_mode, 'start_step': start_step,
                      'init_checkpoint': str(args.init_checkpoint) if args.init_checkpoint else None}), flush=True)
    started = perf_counter()
    for step in range(start_step+1, args.steps+1):
        x = next(batches).to(args.device)
        stage = 'mixed' if step <= args.mixed_steps else 'centered'
        result = model(x, stage)
        mse = (result['x_hat']-x).square().mean()
        loss = result['y_bpp']+result['z_bpp']+args.lmbda*255**2*mse
        if not torch.isfinite(loss):
            raise FloatingPointError('Non-finite ELIC loss.')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            progress = {'step': step, 'stage': stage, 'loss': loss.item(), 'mse': mse.item(),
                        'y_bpp': result['y_bpp'].item(), 'z_bpp': result['z_bpp'].item(),
                        'elapsed_seconds': perf_counter()-started}
            if device.type == 'cuda':
                progress['peak_allocated_mib'] = torch.cuda.max_memory_allocated(device)/2**20
                progress['peak_reserved_mib'] = torch.cuda.max_memory_reserved(device)/2**20
            print(json.dumps(progress), flush=True)
        if step == args.steps or step % args.validate_every == 0:
            checkpoint = {'width': model.width, 'variant': model.variant, 'model': model.state_dict(), 'step': step,
                          'optimizer': optimizer.state_dict(), 'lambda': args.lmbda,
                          'context_mode': model.context_mode, 'best_loss': best_loss,
                          'initialization': initialization,
                          'torch_rng_state': torch.get_rng_state(),
                          'training': vars(args) | {'output': str(args.output),
                              'init_checkpoint': str(args.init_checkpoint) if args.init_checkpoint else None,
                              'resume': str(args.resume) if args.resume else None}}
            if device.type == 'cuda':
                checkpoint['cuda_rng_state'] = torch.cuda.get_rng_state_all()
            if validation:
                metrics = validate(model, validation, args.device, args.lmbda)
                report = json.dumps({'step': step, 'validation': metrics})
                print(report, flush=True)
                with metrics_path.open('a', encoding='utf-8') as stream:
                    stream.write(report+'\n')
                if metrics['loss'] < best_loss:
                    best_loss = metrics['loss']
                    checkpoint['best_loss'] = best_loss
                    save_checkpoint(checkpoint, best_path)
            save_checkpoint(checkpoint, args.output)
    print(json.dumps({'status': 'completed', 'step': args.steps}), flush=True)


def save_checkpoint(checkpoint, path):
    temporary = path.with_suffix(path.suffix+'.tmp')
    torch.save(checkpoint, temporary)
    temporary.replace(path)


if __name__ == '__main__':
    main()
