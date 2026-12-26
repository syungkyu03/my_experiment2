"""Compare five fixed CLS-geometry scores on the Chameleon test set."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from backbone import Backbone, DINO_BACKBONES
from phase5a import write_csv, write_json
from phase5b import ADJ, DEVICE, measure_geometry, open_base, to_tensor
from progress import Progress


EXPECTED_COUNTS = {'real': 14863, 'fake': 11170}
LABELS = {'real': 'real', '0_real': 'real', 'fake': 'fake', '1_fake': 'fake'}
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff'}
RAW = ['angular_rank', 'angular_adj', *ADJ]
CALIBRATION_FIELDS = ['angular_rank', 'angular_adj', 'late_adj']
CACHE_ROWS = 256


def build_manifest(root):
    if not root.is_dir():
        raise ValueError(f'Chameleon directory not found: {root}')
    rows = []
    for path in sorted(root.rglob('*')):
        if path.suffix.lower() not in EXTENSIONS or not path.is_file():
            continue
        relative = path.relative_to(root)
        parts = [part.lower() for part in relative.parts]
        if '__macosx' in parts or any(part.startswith('.') for part in parts):
            continue
        labels = {LABELS[part] for part in parts[:-1] if part in LABELS}
        if len(labels) != 1:
            raise ValueError(f'Expected exactly one Real/Fake label for {relative}')
        stat = path.stat()
        rows.append((relative.as_posix(), labels.pop(), stat.st_size, stat.st_mtime_ns))
    manifest = pd.DataFrame(rows, columns=['path', 'label', 'bytes', 'mtime_ns'])
    counts = manifest.label.value_counts().to_dict()
    if counts != EXPECTED_COUNTS:
        raise ValueError(f'Chameleon counts differ from Table 1: found {counts}, expected {EXPECTED_COUNTS}')
    return manifest


def coco_calibration(score_file, split_file):
    cols = ['image_id', 'condition', 'angular_rank', 'angular_adj', *ADJ[-4:]]
    frame = pd.read_csv(score_file, usecols=cols, dtype={'image_id': str})
    originals = frame.loc[frame.condition.eq('original')].set_index('image_id').sort_index()
    if len(originals) != 5000 or not originals.index.is_unique:
        raise ValueError('Expected 5,000 distinct Phase 5B COCO originals')
    # Same string ID ordering, seed and first draw as in Phase 5C.
    positions = np.random.default_rng(42).permutation(len(originals))[:4000]
    reference = originals.iloc[positions].copy()
    if split_file is not None:
        saved = pd.read_csv(split_file, dtype={'image_id': str})
        reference_ids = saved.loc[saved.split.eq('reference'), 'image_id']
        if (len(saved) != 5000 or len(reference_ids) != 4000
                or set(saved.image_id) != set(originals.index)
                or set(reference_ids) != set(reference.index)):
            raise ValueError(f'COCO IDs differ from the Phase 5C split: {split_file}')
    reference['late_adj'] = reference[ADJ[-4:]].mean(axis=1)
    fields = reference[CALIBRATION_FIELDS]
    if not np.isfinite(reference[cols[2:]].to_numpy()).all() or (fields.std(ddof=1) <= 0).any():
        raise ValueError('Invalid COCO standardization statistics')
    return {'real_n': len(reference), 'seed': 42, 'mean': fields.mean().to_dict(),
            'sample_std': fields.std(ddof=1).to_dict()}


def validate_features(frame, manifest):
    if (not frame.path.equals(manifest.path.reset_index(drop=True))
            or not np.isfinite(frame[RAW].to_numpy()).all()
            or not np.allclose(frame.angular_adj, frame[ADJ].mean(axis=1), atol=1e-6, rtol=0)):
        raise ValueError('Cached geometry or image order differs from the current manifest')


def extract_features(args, manifest, load_pixels=open_base, progress_label='Chameleon CLS extraction'):
    from dotenv import load_dotenv

    cache = args.output / 'cache'
    cache.mkdir(exist_ok=True)
    chunks = []
    backbone = None
    progress = Progress(progress_label, len(manifest), 'images')
    with ThreadPoolExecutor(max_workers=args.workers) as pool, torch.inference_mode():
        for start in range(0, len(manifest), CACHE_ROWS):
            part = manifest.iloc[start:start + CACHE_ROWS]
            filename = cache / f'{start:06d}.csv.gz'
            if filename.is_file():
                chunk = pd.read_csv(filename, dtype={'path': str})
                validate_features(chunk, part)
                progress.update(start + len(part))
            else:
                if backbone is None:
                    if not torch.cuda.is_available():
                        raise RuntimeError('CUDA GPU 0 unavailable')
                    torch.cuda.set_device(0)
                    load_dotenv(Path(__file__).resolve().parent / '.env')
                    print('[Model] Loading DINOv3-L on cuda:0', flush=True)
                    backbone = Backbone(DEVICE, backbone='vit-l')
                batches = []
                for offset in range(0, len(part), args.batch_size):
                    batch = part.iloc[offset:offset + args.batch_size]
                    pixels = list(pool.map(load_pixels, (args.data / path for path in batch.path)))
                    geometry = measure_geometry(backbone, to_tensor(pixels, DEVICE))
                    frame = pd.DataFrame(geometry[:, :len(RAW)].cpu().numpy(), columns=RAW)
                    batches.append(frame.assign(path=batch.path.to_numpy()))
                    progress.update(start + offset + len(batch))
                chunk = pd.concat(batches, ignore_index=True)
                validate_features(chunk, part)
                write_csv(chunk, filename)
            chunks.append(chunk)
    return pd.concat(chunks, ignore_index=True)


def score_features(frame, calibration):
    frame = frame.assign(late_adj=frame[ADJ[-4:]].mean(axis=1))
    values = frame[CALIBRATION_FIELDS]
    z = (values - pd.Series(calibration['mean'])) / pd.Series(calibration['sample_std'])
    return frame.assign(
        Global=-z.angular_rank, Local=-z.angular_adj, Late_Local=-z.late_adj,
        Ensemble=-(z.angular_rank + z.angular_adj) / 2,
        Global_Late=-(z.angular_rank + z.late_adj) / 2,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('../Chameleon/data'))
    parser.add_argument('--phase5b', type=Path, default=Path('outputs/phase5b'))
    parser.add_argument('--coco-split', type=Path, help='Verify against an existing Phase 5C coco_split.csv')
    parser.add_argument('--output', type=Path, default=Path('outputs/chameleon'))
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 1:
        parser.error('Batch size and workers must be positive')

    args.data = args.data.resolve()
    manifest = build_manifest(args.data)
    print(f'[Dataset] {EXPECTED_COUNTS["real"]:,} real + {EXPECTED_COUNTS["fake"]:,} fake', flush=True)
    backbone = list(DINO_BACKBONES['vit-l'])
    phase5b_config = json.loads((args.phase5b / 'extraction_config.json').read_text(encoding='utf-8'))
    if phase5b_config.get('size') != 512 or phase5b_config.get('backbone') != backbone:
        raise ValueError('COCO scores must use the same DINOv3-L checkpoint and 512px input')
    calibration = coco_calibration(args.phase5b / 'per_image.csv.gz', args.coco_split)
    print('[Calibration] Reusing the Phase 5C COCO reference of 4,000 real photos', flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.output / 'extraction_config.json'
    manifest_path = args.output / 'manifest.csv'
    config = dict(protocol=1, data=str(args.data), backbone=backbone, size=512,
                  resize='bilinear', precision='float32', cache_rows=CACHE_ROWS)
    if config_path.is_file():
        if (json.loads(config_path.read_text(encoding='utf-8')) != config
                or not manifest.equals(pd.read_csv(manifest_path, dtype={'path': str, 'label': str}))):
            raise ValueError('Dataset or extraction settings changed. Select a new output directory.')
    else:
        write_csv(manifest, manifest_path)
        write_json(config, config_path)
    (args.output / 'complete.json').unlink(missing_ok=True)
    write_json(calibration, args.output / 'coco_calibration.json')
    features = extract_features(args, manifest).assign(label=manifest.label)
    scores = score_features(features, calibration)
    labels = scores.label.eq('fake')
    scores_by_method = [
        ('Global', 'Global'), ('Local', 'Local'), ('Late Local', 'Late_Local'),
        ('Ensemble', 'Ensemble'), ('Global+Late', 'Global_Late'),
    ]
    summary = pd.DataFrame([
        dict(method=name, auroc=roc_auc_score(labels, scores[column]),
             real_n=int((~labels).sum()), fake_n=int(labels.sum()))
        for name, column in scores_by_method
    ])
    write_csv(scores, args.output / 'per_image.csv.gz')
    write_csv(summary, args.output / 'auroc.csv')
    write_json({'counts': EXPECTED_COUNTS, 'coco_reference_n': calibration['real_n']},
               args.output / 'complete.json')
    print(summary.to_string(index=False, float_format=lambda value: f'{value:.6f}'))
    print(f'[Complete] {args.output / "auroc.csv"}', flush=True)


if __name__ == '__main__':
    main()
