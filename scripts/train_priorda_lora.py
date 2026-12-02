"""Fine-tune PriorDA ViT-S DPT on verified Hypersim RGB and sparse metric Z."""
import argparse
from collections import defaultdict
from contextlib import contextmanager
import json
from pathlib import Path
from time import perf_counter

import runtime
import cv2
import numpy as np
import torch
from torch.nn import functional as F

from download_hypersim_train import DESTINATION
from dpt_lora import add_dpt_lora
from experiment import depth_edges, dump, finite_mean, identity, scores, sha, write_csv
from hypersim_training import first_downloaded_pair, frame, open_verified, split_scenes
from priorda_adapter import MONO, MONO_SHA256, SMALL, SMALL_SHA256, OfficialPriorDA, load_mono
from sampling import clustered


POOL = 5000
VALIDATION_POINTS = (20, 50, 100)
PRE_BATCH_SOURCES = {
    'train_priorda_lora.py': 'e287dfca60ff42980a98c2d32b6fabf2e44d916935fe1ec2137692c402201f19',
    'priorda_adapter.py': 'e849f16cc19443b34e65685b60ccebee3251d22821c6008331eedb345a3a18e4',
}
COMPATIBLE_TRAINER_HASHES = {
    '88370a7b04a55b18c72b777126758adeca8602b242336597cdcb74a3764f0d8b',
    '56c268a54bd4d1fc2fed9a11b41aa7b91fdf7596ee8249926dfaa58a631d8f9d',
}


class Trainer:
    def __init__(self, mode, rank, seed):
        torch.manual_seed(seed)
        for path, expected in ((MONO, MONO_SHA256), (SMALL, SMALL_SHA256)):
            if sha(path) != expected:
                raise ValueError(f'Pretrained checkpoint digest does not match: {path}')
        self.mono = load_mono()
        self.engine = OfficialPriorDA()
        model = self.engine.pipeline.model
        self.adapters = {}
        if mode == 'lora':
            self.adapters = add_dpt_lora(model.depth_head, rank)
        else:
            model.depth_head.requires_grad_(True)
        self.trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
        print(f'PriorDA {mode}: {len(self.adapters)} LoRA layers, '
              f'{sum(p.numel() for p in self.trainable.values()):,} trainable parameters', flush=True)

    @torch.no_grad()
    def prepare_image(self, rgb):
        prior = self.mono.infer_image(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), input_size=518)
        image = torch.from_numpy(np.array(rgb.transpose(2, 0, 1)[None], copy=True, order='C')).cuda()
        return image, prior

    @torch.no_grad()
    def prepare_sparse(self, image, prior, gt, valid, points, seed):
        flat, _ = clustered(prior, valid, points, seed, pool_size=POOL)
        y, x = np.divmod(flat, gt.shape[1])
        measurement = torch.zeros((1, 1, *gt.shape), dtype=torch.float32, device=image.device)
        measurement[0, 0, y, x] = torch.as_tensor(gt[y, x], device=image.device)
        mask = measurement > 0
        conditions = self.engine.conditions(image, measurement, mask, prior, seed)
        excluded = np.zeros(gt.shape, dtype=bool)
        excluded.flat[flat] = True
        return (image, measurement, mask, conditions), excluded

    def predict(self, sample):
        return self.engine.predict(*sample)

    def predict_batch(self, samples):
        images, sparse, masks, conditions = zip(*samples)
        combined = {key: torch.cat([item[key] for item in conditions]) for key in conditions[0]}
        return self.engine.predict_batch(torch.cat(images), torch.cat(sparse), torch.cat(masks), combined)[:, 0]

    def weights(self):
        return {name: parameter.detach().cpu() for name, parameter in self.trainable.items()}

    @torch.no_grad()
    def load_weights(self, weights):
        if weights.keys() != self.trainable.keys():
            raise ValueError('Checkpoint parameter names differ from the selected DPT configuration')
        for name, parameter in self.trainable.items():
            if weights[name].shape != parameter.shape:
                raise ValueError(f'Checkpoint shape differs for {name}')
            parameter.copy_(weights[name])


def train_loss(prediction, gt, mask):
    active = prediction[torch.as_tensor(mask, device=prediction.device)]
    truth = torch.as_tensor(gt[mask], device=prediction.device)
    return F.smooth_l1_loss(torch.log1p(active), torch.log1p(truth), beta=.1)


@torch.no_grad()
def validate(trainer, data, rows, budgets, seed, output):
    records = []
    for row in rows:
        gt, valid, rgb = frame(data, row)
        image, prior = trainer.prepare_image(rgb)
        edge = depth_edges(gt, valid)
        excluded_union = np.zeros_like(valid)
        predictions = {}
        for points in budgets:
            sample, excluded = trainer.prepare_sparse(image, prior, gt, valid, points, identity(row, points, seed))
            excluded_union |= excluded
            prediction = trainer.predict(sample).cpu().numpy()
            if not np.isfinite(prediction).all() or (prediction < 0).any():
                raise ValueError(f'Invalid validation prediction: {row["sampling_id"]} at {points} points')
            predictions[points] = prediction
        for points, prediction in predictions.items():
            records.append(dict(scene=row['scene'], sequence=row['sequence'], frame=row['frame'], points=points,
                                **scores(prediction, gt, valid, excluded_union, edge)))
    write_csv(output, records)
    by_scene = defaultdict(list)
    for row in records:
        by_scene[row['points'], row['scene']].append(row)
    fields = ('absrel_pct', 'rmse_m', 'mae_m', 'delta1_pct', 'edge_mae_m')
    return {
        points: {field: finite_mean([finite_mean([row[field] for row in items])
                                     for (budget, _), items in by_scene.items() if budget == points])
                 for field in fields}
        for points in budgets
    }


def save_state(path, state):
    temp = path.with_suffix('.tmp')
    torch.save(state, temp)
    temp.replace(path)


@contextmanager
def claim_output(output):
    output.mkdir(parents=True, exist_ok=True)
    lock = output / '.training.lock'
    try:
        lock.mkdir()
    except FileExistsError as exc:
        raise ValueError(f'Output already claimed by a training process: {lock}') from exc
    try:
        yield
    finally:
        lock.rmdir()


def update(trainer, optimizer, batch):
    # Each frame contributes equally. Different image sizes use separate forwards
    # and still share one optimizer update for the batch.
    groups = defaultdict(list)
    for sample, gt, mask in batch:
        groups[gt.shape].append((sample, gt, mask))
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.
    for group in groups.values():
        samples, depths, masks = zip(*group)
        predictions = (trainer.predict(samples[0]),) if len(samples) == 1 else trainer.predict_batch(samples)
        losses = [train_loss(pred, gt, mask) for pred, gt, mask in zip(predictions, depths, masks, strict=True)]
        loss = losses[0] if len(losses) == 1 else torch.stack(losses).sum()
        if not torch.isfinite(loss).item():
            raise ValueError('Nonfinite training loss')
        (loss if len(batch) == 1 else loss / len(batch)).backward()
        total_loss += loss.item()
    torch.nn.utils.clip_grad_norm_(trainer.trainable.values(), 1., error_if_nonfinite=True)
    optimizer.step()
    return total_loss


def compatible_setup(saved, current):
    if saved == current:
        return True
    legacy = dict(current)
    if 'batch_size' in saved:
        saved_trainer = saved['source_sha256']['train_priorda_lora.py']
        if saved_trainer not in COMPATIBLE_TRAINER_HASHES:
            return False
        legacy['source_sha256'] = current['source_sha256'] | {'train_priorda_lora.py': saved_trainer}
    else:
        if current['batch_size'] != 1:
            return False
        del legacy['batch_size']
        legacy['source_sha256'] = current['source_sha256'] | PRE_BATCH_SOURCES
    return saved == legacy


def load_resume_checkpoint(source, setup, epochs):
    source = source.resolve(strict=True)
    if (source.parent / '.training.lock').exists():
        raise ValueError(f'Stop the source training run at a saved checkpoint before importing {source}')
    state = torch.load(source, map_location='cpu', weights_only=True)
    if 'optimizer' not in state or 'cursor' not in state:
        raise ValueError('--resume-from needs last.pth with its optimizer and training position')
    epoch, cursor = state['epoch'], state['cursor']
    if epoch < 1 or not 0 <= cursor <= state['setup']['training_frames'] or (epoch, cursor) == (1, 0):
        raise ValueError('Source checkpoint must contain a saved training position')
    if epochs < epoch:
        raise ValueError(f'Use --epochs {epoch} or higher to resume this checkpoint')

    # A new batch size applies from the next unprocessed frame. All other settings match.
    source_batch = state['setup'].get('batch_size', 1)
    if not compatible_setup(state['setup'], dict(setup, batch_size=source_batch)):
        raise ValueError('Source checkpoint training settings or data differ from the requested run')
    best = None
    if epoch > 1:
        best = torch.load(source.with_name('best.pth'), map_location='cpu', weights_only=True)
        priority_points = min(setup['train_points'])
        best_batch = best['setup'].get('batch_size', 1)
        if (not compatible_setup(best['setup'], dict(setup, batch_size=best_batch))
                or not 1 <= best['epoch'] < epoch
                or best['metrics'][priority_points]['absrel_pct'] != state['best']):
            raise ValueError('Source best.pth does not match the checkpoint')
    state['resume_origin'] = dict(checkpoint=str(source), sha256=sha(source), epoch=epoch, cursor=cursor,
                                  completed_epoch=epoch-1,
                                  batch_size=source_batch)
    state['setup'] = setup
    return state, best


def run_training(args, trainer, training, validation, setup):
    output = args.output
    last = output / 'last.pth'
    optimizer = torch.optim.AdamW(trainer.trainable.values(), lr=args.lr, weight_decay=0)
    priority_points = min(args.train_points)
    budgets = sorted(set(VALIDATION_POINTS) | set(args.train_points))
    run_setup = output / 'training_setup.json'
    saved_setup = json.loads(run_setup.read_text(encoding='utf-8')) if run_setup.is_file() else None
    if saved_setup is not None and not compatible_setup(saved_setup, setup):
        raise ValueError(f'Existing output has different training inputs or settings: {output}')
    resume_origin = None

    def record_epoch(epoch, metrics, loss='', selected=False):
        for points, values in metrics.items():
            history.append(dict(epoch=epoch, points=points, loss=loss,
                                selected=selected and points == priority_points, **values))
        print(f'Epoch {epoch} validation at {priority_points} points: '
              f'AbsRel {metrics[priority_points]["absrel_pct"]:.3f}%', flush=True)

    def save_resume(epoch, cursor, running_loss):
        checkpoint = dict(setup=setup, weights=trainer.weights(), optimizer=optimizer.state_dict(),
                          epoch=epoch, cursor=cursor, running_loss=running_loss, skipped=skipped,
                          best=best, history=history)
        if resume_origin is not None:
            checkpoint['resume_origin'] = resume_origin
        save_state(last, checkpoint)

    imported_best = None
    imported = False
    state = None
    if last.is_file():
        state = torch.load(last, map_location='cpu', weights_only=True)
        if (args.resume_from is not None and args.resume_from.resolve() != last.resolve()
                and str(args.resume_from.resolve()) != state.get('resume_origin', {}).get('checkpoint')):
            raise ValueError(f'Existing output belongs to a different run: {output}. Choose another --output.')
    elif args.resume_from is not None:
        state, imported_best = load_resume_checkpoint(args.resume_from, setup, args.epochs)
        imported = True

    if state is not None:
        if not compatible_setup(state['setup'], setup):
            raise ValueError('Checkpoint settings or manifest differ from the current run')
        trainer.load_weights(state['weights'])
        optimizer.load_state_dict(state['optimizer'])
        start_epoch, cursor, running_loss = state['epoch'], state['cursor'], state['running_loss']
        skipped = state.get('skipped', 0)
        history, best = state['history'], state['best']
        resume_origin = state.get('resume_origin')
        del state
        if imported:
            if imported_best is not None:
                save_state(output/'best.pth', imported_best)
                del imported_best
            save_resume(start_epoch, cursor, running_loss)
            print(f'Imported epoch {start_epoch} at {cursor:,} processed images from '
                  f'batch size {resume_origin["batch_size"]} to {args.batch_size}', flush=True)
        if saved_setup != setup:
            dump(run_setup, setup)
        print(f'Resuming epoch {start_epoch}, {cursor:,}/{len(training):,} images already processed', flush=True)
    else:
        dump(run_setup, setup)
        start_epoch, cursor, running_loss, skipped, best, history = 1, 0, 0., 0, float('inf'), []
        metrics = validate(trainer, args.data, validation, budgets, args.seed, output/'val_000.csv')
        record_epoch(0, metrics)
        save_resume(start_epoch, cursor, running_loss)
    write_csv(output/'history.csv', history)

    for epoch in range(start_epoch, args.epochs + 1):
        order = np.random.default_rng(args.seed + epoch).permutation(len(training))
        started = perf_counter()
        next_checkpoint = (cursor // args.checkpoint_every + 1) * args.checkpoint_every
        for start in range(cursor, len(training), args.batch_size):
            processed = min(start + args.batch_size, len(training))
            batch = []
            for ordinal in range(start, processed):
                row = training[order[ordinal]]
                points = args.train_points[ordinal % len(args.train_points)]
                try:
                    gt, valid, rgb = frame(args.data, row)
                    valid_count = np.count_nonzero(valid)
                    if valid_count <= points:
                        skipped += 1
                        print(f'Skipping {row["sampling_id"]} with {valid_count} valid Z pixels for '
                              f'{points} measurements and held-out supervision', flush=True)
                        continue
                    image, prior = trainer.prepare_image(rgb)
                    sample, excluded = trainer.prepare_sparse(
                        image, prior, gt, valid, points, identity(row, points, args.seed + epoch))
                    batch.append((sample, gt, valid & ~excluded))
                except (ValueError, RuntimeError, OSError) as exc:
                    raise RuntimeError(f'Epoch {epoch}, image {ordinal+1}, {row["sampling_id"]}, {points} points') from exc
            if batch:
                try:
                    running_loss += update(trainer, optimizer, batch)
                except (ValueError, RuntimeError) as exc:
                    raise RuntimeError(f'Epoch {epoch}, optimizer update for images {start+1}–{processed}') from exc
            if processed >= next_checkpoint or processed == len(training):
                save_resume(epoch, processed, running_loss)
                next_checkpoint = (processed // args.checkpoint_every + 1) * args.checkpoint_every
                trained = processed - skipped
                mean_loss = f'{running_loss/trained:.6f}' if trained else 'n/a'
                print(f'Epoch {epoch}: {processed:,}/{len(training):,} images, '
                      f'loss {mean_loss}, {perf_counter()-started:.0f}s in this session, {skipped} skipped', flush=True)
        trained = len(training) - skipped
        if not trained:
            raise ValueError(f'Epoch {epoch} has no frames with enough valid Z pixels for supervision')
        metrics = validate(trainer, args.data, validation, budgets, args.seed, output/f'val_{epoch:03d}.csv')
        value = metrics[priority_points]['absrel_pct']
        gain = value < best
        record_epoch(epoch, metrics, running_loss / trained, gain)
        if gain:
            best = value
            save_state(output/'best.pth', dict(setup=setup, weights=trainer.weights(), epoch=epoch, metrics=metrics))
        cursor, running_loss, skipped = 0, 0., 0
        save_resume(epoch + 1, cursor, running_loss)
        write_csv(output/'history.csv', history)


def smoke(args, trainer, row):
    gt, valid, rgb = frame(args.data, row)
    image, prior = trainer.prepare_image(rgb)
    batch = []
    for index in range(args.batch_size):
        points = args.train_points[index % len(args.train_points)]
        sample, excluded = trainer.prepare_sparse(image, prior, gt, valid, points, identity(row, points, args.seed + index))
        batch.append((sample, gt, valid & ~excluded))

    def predict():
        samples = [sample for sample, _, _ in batch]
        return trainer.predict(samples[0]) if len(samples) == 1 else trainer.predict_batch(samples)

    with torch.no_grad():
        baseline = predict()
        if trainer.adapters:
            for layer in trainer.adapters.values():
                layer.enabled = False
            torch.testing.assert_close(predict(), baseline, rtol=0, atol=0)
            for layer in trainer.adapters.values():
                layer.enabled = True
    before = trainer.weights()
    optimizer = torch.optim.AdamW(trainer.trainable.values(), lr=args.lr, weight_decay=0)
    loss = update(trainer, optimizer, batch) / len(batch)
    if any(p.grad is None for p in trainer.trainable.values()):
        raise RuntimeError('A trainable DPT parameter did not receive a gradient')
    if not any(not torch.equal(before[name], p.detach().cpu()) for name, p in trainer.trainable.items()):
        raise RuntimeError('The optimizer did not update any DPT parameter')
    trainer.load_weights(before)
    with torch.no_grad():
        torch.testing.assert_close(predict(), baseline, rtol=0, atol=0)
    print(f'Smoke passed on {row["sampling_id"]}: batch size {len(batch)}, one optimizer step, '
          f'loss {loss:.6f}, peak reserved {torch.cuda.max_memory_reserved() / 2**20:.0f} MiB', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DESTINATION)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--mode', choices=('lora', 'full'), default='lora')
    parser.add_argument('--rank', type=int, default=64, help='Per-layer rank cap in LoRA mode (default: 64)')
    parser.add_argument('--epochs', type=int, default=1, help='Total number of epochs including completed epochs')
    parser.add_argument('--train-points', type=int, nargs='+', default=[20, 50])
    parser.add_argument('--val-per-scene', type=int, default=6)
    parser.add_argument('--batch-size', type=int, default=1,
                        help='Images per optimizer update (default: 1)')
    parser.add_argument('--resume-from', type=Path,
                        help='Continue last.pth at its saved image position into a new output directory')
    parser.add_argument('--checkpoint-every', type=int, default=500,
                        help='Save at a batch boundary after this many source images')
    parser.add_argument('--lr', type=float)
    parser.add_argument('--seed', type=int, default=42)
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument('--check-data', action='store_true', help='Check the verified manifest and split without CUDA')
    operation.add_argument('--smoke', action='store_true', help='Test one batch in memory using a downloaded frame')
    args = parser.parse_args()
    args.lr = args.lr if args.lr is not None else (1e-4 if args.mode == 'lora' else 5e-5)
    if (min(args.rank, args.epochs, args.val_per_scene, args.checkpoint_every, args.batch_size) < 1
            or not 0 <= args.seed < 2**32 or not np.isfinite(args.lr) or args.lr <= 0
            or any(not 5 <= n <= POOL for n in args.train_points)):
        parser.error('Require positive settings, a uint32 seed and measurement budgets between 5 and 5000')
    if not args.smoke:
        try:
            rows, digest = open_verified(args.data)
            training, validation = split_scenes(rows, args.seed, args.val_per_scene)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        train_scenes = {r['scene'] for r in training}
        val_scenes = sorted({r['scene'] for r in validation})
        print(f'Verified Hypersim: {len(training):,} training frames / {len(train_scenes)} scenes; '
              f'{len(validation):,} validation frames / {len(val_scenes)} scenes', flush=True)
        if args.check_data:
            return
    if not torch.cuda.is_available():
        parser.error('A CUDA device is required for the PriorDA training path')
    if args.smoke:
        row = first_downloaded_pair(args.data)
        smoke(args, Trainer(args.mode, args.rank, args.seed), row)
        return

    mode_directory = f'lora_r{args.rank}' if args.mode == 'lora' else 'dpt_full'
    if args.batch_size != 1:
        mode_directory += f'_b{args.batch_size}'
    args.output = args.output or runtime.ROOT/'results/training'/mode_directory
    print(f'Training batch size {args.batch_size}', flush=True)
    setup = dict(data_manifest_sha256=digest, validation_scenes=val_scenes,
                 training_frames=len(training), validation_frames=len(validation), val_per_scene=args.val_per_scene,
                 mode=args.mode, rank=args.rank if args.mode == 'lora' else None,
                 train_points=args.train_points, candidate_pool=POOL, seed=args.seed, learning_rate=args.lr,
                 batch_size=args.batch_size,
                 priorda_sha256=SMALL_SHA256, dav2_sha256=MONO_SHA256, torch_version=str(torch.__version__),
                 source_sha256={name: sha(runtime.ROOT/'scripts'/name) for name in (
                     'train_priorda_lora.py', 'dpt_lora.py', 'priorda_adapter.py', 'hypersim_training.py',
                     'z_data.py', 'sampling.py', 'experiment.py')})
    with claim_output(args.output):
        run_training(args, Trainer(args.mode, args.rank, args.seed), training, validation, setup)


if __name__ == '__main__':
    main()
