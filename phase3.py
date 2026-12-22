"""Extract and evaluate the fixed Method B on Synthbuster and RAISE-1k."""
import argparse
import json
import os
from pathlib import Path
from zipfile import BadZipFile

os.environ['CUDA_VISIBLE_DEVICES'] = '0'
for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset

from backbone import Backbone, DINO_BACKBONES
from phase2b import Views, atomic_csv
from phase3_analysis import CONDITIONS, evaluate_phase3, thresholds
from progress import Progress

GENERATORS = ('dalle2', 'dalle3', 'firefly', 'glide', 'midjourney-v5',
              'stable-diffusion-1-3', 'stable-diffusion-1-4',
              'stable-diffusion-2', 'stable-diffusion-xl')
MISSING_ID = 'r0bf7f938t'
EXTENSIONS = {'.png', '.jpg', '.jpeg', '.tif', '.tiff', '.webp', '.bmp'}


def write_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    tmp.replace(path)


def manifest(root, smoke):
    groups = [('real', 'RAISE-1k', root/'orig'/'real')]
    groups += [('fake', g, root/'orig'/'fake'/g) for g in GENERATORS]
    rows = []
    for label, generator, folder in groups:
        paths = sorted(p for p in folder.iterdir()
                       if p.is_file() and p.suffix.lower() in EXTENSIONS)
        expected = 999 if label == 'real' else 1000
        if len(paths) != expected or len({p.stem.lower() for p in paths}) != expected:
            raise ValueError(f'{folder}: expected {expected} unique images, got {len(paths)}')
        for path in paths:
            rows.append(dict(path=str(path.resolve()), label=label, generator=generator,
                             image_id=path.stem.lower()))
    frame = pd.DataFrame(rows)
    real = set(frame.loc[frame.label=='real', 'image_id'])
    for generator in GENERATORS:
        fake = set(frame.loc[frame.generator==generator, 'image_id'])
        if fake != real | {MISSING_ID} or MISSING_ID in real:
            raise ValueError(f'{generator}: unexpected RAISE ID correspondence')
    if smoke:
        chosen = np.random.default_rng(42).choice(sorted(real), 32, replace=False)
        frame = frame[frame.image_id.isin(chosen)].reset_index(drop=True)
    progress = Progress('Dataset metadata', len(frame), 'images')
    metadata = []
    for i, row in enumerate(frame.itertuples(), 1):
        p = Path(row.path)
        with Image.open(p) as im:
            stat = p.stat()
            metadata.append(dict(width=im.width, height=im.height, format=im.format,
                                 mode=im.mode, bytes=stat.st_size, mtime_ns=stat.st_mtime_ns))
        progress.update(i)
    return pd.concat([frame, pd.DataFrame(metadata)], axis=1)


def read_shard(path, expected):
    with np.load(path, allow_pickle=False) as z:
        idx, cls = z['indices'], z['cls']
    if (not np.array_equal(idx, expected) or cls.shape != (len(idx), 24, 1024)
            or cls.dtype != np.float32 or not np.isfinite(cls).all()):
        raise ValueError(f'Invalid cache shard {path}')
    return cls


def extract_condition(rows, folder, condition, batch_size, workers, model):
    folder.mkdir(parents=True, exist_ok=True)
    pending = []
    progress = Progress(f'{condition} cache verification', len(rows), 'images')
    for start in range(0, len(rows), batch_size):
        ids = np.arange(start, min(start+batch_size, len(rows)))
        path = folder/f'{start:06d}.npz'
        if path.exists():
            try:
                read_shard(path, ids)
            except (OSError, ValueError, KeyError, EOFError, BadZipFile) as e:
                print(f'Recomputing {path}: {e}', flush=True)
                pending.extend(ids.tolist())
        else:
            pending.extend(ids.tolist())
        progress.update(start+len(ids))
    if not pending:
        return model
    if model is None:
        print('[Model] Loading Frozen DINOv3 ViT-L/16', flush=True)
        model = Backbone('cuda:0', backbone='vit-l')
    loader = DataLoader(Subset(Views(rows, condition), pending), batch_size=batch_size,
                        num_workers=workers, pin_memory=True)
    progress = Progress(f'{condition} CLS extraction', len(rows), 'images',
                        initial=len(rows)-len(pending))
    done = len(rows)-len(pending)
    with torch.inference_mode():
        for idx, images in loader:
            _, _, cls = model.forward_with_block_cls((images.to('cuda:0', non_blocking=True)
                                                       -model.mean)/model.std)
            ids, values = idx.numpy(), cls.cpu().numpy()
            if values.shape != (len(ids),24,1024) or not np.isfinite(values).all():
                raise ValueError('Unexpected or nonfinite CLS output')
            path = folder/f'{int(ids[0]):06d}.npz'
            tmp = path.with_suffix('.partial')
            with tmp.open('wb') as f:
                np.savez(f, indices=ids, cls=values)
            tmp.replace(path)
            done += len(ids)
            progress.update(done)
    return model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, default=Path('../Synthbuster'))
    p.add_argument('--genimage-run', type=Path, default=Path('outputs/phase1'))
    p.add_argument('--output', type=Path, default=Path('outputs/phase3'))
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--bootstrap', type=int, default=2000)
    p.add_argument('--shuffle', type=int, default=100)
    p.add_argument('--smoke', action='store_true', help='32 paired IDs, separate output directory')
    p.add_argument('--analysis-only', action='store_true', help='Re-read and validate existing CLS caches')
    args = p.parse_args()
    if min(args.batch_size, args.bootstrap, args.shuffle) < 1 or args.workers < 0:
        p.error('Positive batch size, bootstrap and shuffle counts required')
    if args.smoke and args.output == Path('outputs/phase3'):
        args.output = Path('outputs/phase3_smoke')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent/'.env')
    source = args.genimage_run
    c1 = json.loads((source.parent/(source.name+'_combinations')/'complete.json').read_text())
    c2 = json.loads((source.parent/'phase2a'/'complete.json').read_text())
    if c1['images'] != 100000 or c2['images'] != 100000:
        raise ValueError('Full GenImage calibration (100,000 images) required')
    for path in (source/'manifest.csv', source.parent/'phase2b'/'scores.csv'):
        if not path.is_file():
            raise FileNotFoundError(path)
    if not any((source/'features').glob('*.npz')):
        raise FileNotFoundError('Phase 1 CLS cache is required for 3C')
    old_manifest = pd.read_csv(source/'manifest.csv', usecols=['split','label','generator'])
    if len(old_manifest)!=100000 or (old_manifest.split=='validation').sum()!=60000:
        raise ValueError('Expected complete GenImage manifest before extraction')
    for cfg, columns in [(c1, ('angular_adj','angular_rank','unit_adj')),
                         (c2, ('drop_04_adj','drop_04_rank'))]:
        for key in columns:
            if not np.isfinite(cfg['mean'][key]) or not np.isfinite(cfg['sample_std'][key]) or cfg['sample_std'][key]<=0:
                raise ValueError(f'Invalid GenImage calibration for {key}')
    for method, values in thresholds(c1,c2).items():
        if not np.isfinite([values['0.95'],values['0.99']]).all() or values['0.95']>values['0.99']:
            raise ValueError(f'Invalid threshold for {method}')
    print('[1/8] Dataset validation', flush=True)
    rows = manifest(args.data_root, args.smoke)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    print('[2/8] Calibration validation', flush=True)
    config = dict(data_root=str(args.data_root.resolve()), genimage_run=str(source.resolve()),
                  conditions=CONDITIONS, backbone=DINO_BACKBONES['vit-l'],
                  batch_size=args.batch_size, smoke=args.smoke, dtype='float32',
                  input_size=512, resize='bilinear', jpeg_subsampling=0, seed=42,
                  images=len(rows), missing_real_id=MISSING_ID)
    config['backbone'] = list(config['backbone'])
    saved = out/'config.json'
    if saved.exists():
        if json.loads(saved.read_text()) != config:
            raise ValueError('Existing output has different extraction configuration')
        previous = pd.read_csv(out/'manifest.csv')
        if not previous.equals(rows):
            raise ValueError('Dataset metadata changed since cache creation')
    else:
        if (out/'features').exists():
            raise ValueError('Cache exists without configuration')
        atomic_csv(rows, out/'manifest.csv')
        write_json(saved, config)
    calibration = {'phase1': c1, 'phase2a': c2}
    if (out/'calibration.json').exists() and json.loads((out/'calibration.json').read_text()) != calibration:
        raise ValueError('GenImage calibration changed')
    write_json(out/'calibration.json', calibration)
    write_json(out/'dataset_validation.json', dict(counts=rows.groupby('generator').size().to_dict(),
               missing_real_id=MISSING_ID, real_source='Irma-5/Synthbuster_compressed orig/real',
               real_verification='IDs, PNG integrity and resolution; original TIFF for missing ID failed decoding',
               fake_verification='User reported successful Zenodo ZIP metadata CRC32 and size comparison'))
    # Completion marker only describes the most recent successful full run.
    (out/'complete.json').unlink(missing_ok=True)
    model = None
    if not args.analysis_only:
        print('[3/8] Original CLS extraction', flush=True)
        model = extract_condition(rows, out/'features'/'original', 'original', args.batch_size, args.workers, model)
        print('[4/8] Transformed CLS extraction', flush=True)
        for condition in CONDITIONS[1:]:
            model = extract_condition(rows, out/'features'/condition, condition, args.batch_size, args.workers, model)
    del model
    torch.cuda.empty_cache()
    def cache(condition):
        for start in range(0, len(rows), args.batch_size):
            ids = np.arange(start, min(start+args.batch_size, len(rows)))
            yield ids, read_shard(out/'features'/condition/f'{start:06d}.npz', ids)
    evaluate_phase3(rows, cache, source, out, c1, c2, args.bootstrap, args.shuffle,
                    'cuda:0', args.smoke)
    write_json(out/'complete.json', dict(images=len(rows), conditions=CONDITIONS,
               bootstrap=args.bootstrap, shuffle=args.shuffle, smoke=args.smoke))
    print(f'[Complete] {out.resolve()}', flush=True)


if __name__ == '__main__':
    main()
