"""Extract raw block CLS with resumable, indexed shards."""
import argparse
import csv
import json
import random
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset
from backbone import Backbone, DINO_BACKBONES
from progress import Progress
from dataset import Images, select_images


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', default='/data/AIGI/GenImage')
    p.add_argument('--output', type=Path, default=Path('outputs/phase1'))
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--samples', type=int, default=None)
    p.add_argument('--seed', type=int, default=42)
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    (out / 'features').mkdir(exist_ok=True)
    config = dict(data_root=str(Path(args.data_root).resolve()), samples=args.samples,
                  seed=args.seed, size=512, resize='bilinear', backbone='vit-l',
                  model_id=DINO_BACKBONES['vit-l'][0], revision=DINO_BACKBONES['vit-l'][1],
                  dtype='float32', batch_size=args.batch_size, split_fraction=.4)
    manifest = out / 'manifest.csv'
    if manifest.exists():
        if json.loads((out / 'config.json').read_text()) != config:
            raise ValueError('Existing run has different configuration')
        with manifest.open(newline='', encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
    else:
        print('[Manifest] Scanning GenImage...', flush=True)
        rows = select_images(args.data_root, args.samples, args.seed)
        if args.samples is None and len(rows) != 100000:
            raise ValueError(f'Expected 100000 images, found {len(rows)}')
        groups = defaultdict(list)
        for i, row in enumerate(rows):
            groups[row['generator'], row['label']].append(i)
        rng = random.Random(args.seed)
        for ids in groups.values():
            rng.shuffle(ids)
            for j, i in enumerate(ids):
                rows[i]['split'] = 'exploration' if j < round(.4 * len(ids)) else 'validation'
        metadata_progress = Progress('Metadata', len(rows), 'images')
        for index, row in enumerate(rows, 1):
            with Image.open(row['path']) as im:
                row.update(format=im.format, width=im.width, height=im.height)
            metadata_progress.update(index)
        (out / 'config.json').write_text(json.dumps(config, indent=2))
        tmp = manifest.with_suffix('.tmp')
        with tmp.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(manifest)
    print(f"[Manifest] {len(rows):,} images", flush=True)
    pending = []
    cache_progress = Progress('Cache check', len(rows), 'images')
    for start in range(0, len(rows), args.batch_size):
        ids = np.arange(start, min(start + args.batch_size, len(rows)))
        path = out / 'features' / f'{start:06d}.npz'
        if path.exists():
            with np.load(path) as z:
                if not (np.array_equal(z['indices'], ids) and z['cls'].shape == (len(ids),24,1024)
                        and z['final'].shape == (len(ids),1024) and np.isfinite(z['cls']).all()
                        and np.isfinite(z['final']).all()):
                    raise ValueError(f'Invalid cache: {path}')
        else:
            pending.extend(ids.tolist())
        cache_progress.update(start + len(ids))
    if not pending:
        print('All features verified', flush=True)
        return
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / '.env')
    print('[Model] Loading DINOv3 ViT-L on cuda:0...', flush=True)
    model = Backbone('cuda:0', backbone='vit-l')
    print('[Model] Ready', flush=True)
    loader = DataLoader(Subset(Images(rows, 512, resample=Image.Resampling.BILINEAR), pending),
                        batch_size=args.batch_size, num_workers=args.workers, pin_memory=True)
    completed = len(rows) - len(pending)
    progress = Progress('CLS extraction', len(rows), 'images', initial=completed)
    for step, (ids, images, _) in enumerate(loader):
        normalized = (images.to('cuda:0', non_blocking=True) - model.mean) / model.std
        _, final, cls = model.forward_with_block_cls(normalized)
        cls, final = cls.cpu().numpy(), final.cpu().numpy()
        if cls.shape != (len(ids),24,1024) or final.shape != (len(ids),1024) or not np.isfinite(cls).all() or not np.isfinite(final).all():
            raise ValueError('Invalid CLS output')
        path = out / 'features' / f'{int(ids[0]):06d}.npz'
        tmp = path.with_suffix('.partial')
        with tmp.open('wb') as f:
            np.savez(f, indices=ids.numpy(), cls=cls, final=final)
        tmp.replace(path)
        completed += len(ids)
        progress.update(completed)


if __name__ == '__main__':
    main()
