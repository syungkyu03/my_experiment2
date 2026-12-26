"""Run paired Noise, Blur and Haar views reusing previous DINOv3-L outputs."""

import argparse
import io
import json
from pathlib import Path
from shutil import disk_usage
from zipfile import BadZipFile

import numpy as np
import pandas as pd
from PIL import Image, __version__ as pillow_version
import torch
from torch.utils.data import Dataset, DataLoader

from backbone import Backbone, DINO_BACKBONES
from chameleon_eval import build_manifest as chameleon_manifest
from image_views import base_view, perturb_view
from perturbation_report import ADJ, CLS_DIMS, DATASETS, METRICS_DIMS, VIEWS, summarize
from phase5a import write_csv, write_json
from phase5b import DEVICE
from progress import Progress
from spectral import normalize
from transforms import haar_attenuate, sample_seed


SEED = 42
SIZE = 512
NOISE_STD = .02
WAVELET_STRENGTH = .5
BLOCK = 256
SHARD_ERRORS = (OSError, ValueError, KeyError, EOFError, BadZipFile)


class Views(Dataset):
    def __init__(self, paths, selected, dataset, view):
        self.paths, self.selected, self.dataset, self.view = paths, selected, dataset, view

    def __len__(self):
        return len(self.selected)

    def __getitem__(self, index):
        row = int(self.selected[index])
        path = self.paths[row]
        with Image.open(path) as source:
            image = base_view(source)
            if self.view == 'blur1':
                image = perturb_view(image, self.view)
            x = torch.from_numpy(np.array(image, dtype=np.float32) / 255).permute(2, 0, 1)
        if self.view == 'noise':
            generator = torch.Generator().manual_seed(sample_seed(SEED, f'{self.dataset}/{row}', self.view))
            x = (x + NOISE_STD * torch.randn(x.shape, generator=generator)).clamp_(0, 1)
        elif self.view == 'wavelet':
            x = haar_attenuate(x.unsqueeze(0), WAVELET_STRENGTH)[0]
        return row, x


def geometry(cls):
    if cls.shape[1:] != CLS_DIMS or not torch.isfinite(cls).all():
        raise ValueError('Expected finite 24-block DINOv3-L CLS')
    delta = normalize(cls).diff(dim=1)
    norms = delta.norm(dim=-1)
    u = normalize(delta)
    g = u @ u.transpose(1, 2)
    rank = g.diagonal(dim1=1, dim2=2).sum(1) / torch.linalg.eigvalsh(g)[:, -1]
    result = torch.cat((rank[:, None], g.diagonal(1, dim1=1, dim2=2), norms), dim=1)
    if not torch.isfinite(result).all():
        raise ValueError('Invalid CLS geometry')
    return result.cpu().numpy()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_table(path):
    return pd.read_csv(path, keep_default_na=False, float_precision='round_trip')


def subset(rows, n):
    chosen = []
    rng = np.random.default_rng(SEED)
    per_label = min(n // 2, int(rows.label.value_counts().min()))
    for _, label_rows in rows.groupby('label'):
        pools = [rng.permutation(group.index.to_numpy()) for _, group in label_rows.groupby('generator')]
        # Round-robin allocation covers all generators and redelivers unused slots.
        draw = [index for level in range(min(per_label, max(map(len, pools)))) for pool in pools
                for index in pool[level:level+1]][:per_label]
        chosen.extend(draw)
    return np.sort(np.asarray(chosen, dtype=np.int64))


def checked_manifest(args, dataset):
    root = {'genimage': args.phase1, 'synthbuster': args.phase3, 'chameleon': args.chameleon}[dataset]
    old = read_table(root / 'manifest.csv')
    filename = 'extraction_config.json' if dataset == 'chameleon' else 'config.json'
    config = read_json(root / filename)
    model = list(DINO_BACKBONES['vit-l'])
    if dataset == 'genimage':
        key = [config.get('model_id'), config.get('revision')]
        check = (len(old) == 100000 and old.generator.nunique() == 8
                 and old.label.value_counts().to_dict() == {'real': 50000, 'fake': 50000}
                 and old.split.value_counts().to_dict() == {'validation': 60000, 'exploration': 40000})
    elif dataset == 'synthbuster':
        key = config.get('backbone')
        check = (old.label.value_counts().to_dict() == {'real': 999, 'fake': 9000}
                 and 'blur1' in config.get('conditions', []))
    else:
        key = config.get('backbone')
        current = chameleon_manifest(args.chameleon_data.resolve())
        columns = ['path', 'label', 'bytes']
        check = old[columns].equals(current[columns])
    if (not check or key != model or config.get('size', config.get('input_size')) != SIZE
            or config.get('dtype', config.get('precision')) != 'float32' or config.get('resize') != 'bilinear'):
        raise ValueError(f'{dataset}: cached manifest or input configuration does not match the existing 512px run')
    if not old.path.is_unique:
        raise ValueError(f'{dataset}: duplicate source paths')
    rows = old.copy()
    if dataset == 'synthbuster':
        real_ids = rows.loc[rows.label.eq('real'), 'image_id']
        rows = rows[rows.image_id.isin(real_ids)].copy()
        if not real_ids.is_unique or not rows.loc[rows.label.eq('fake')].groupby('generator').image_id.agg(
                lambda values: values.is_unique and set(values) == set(real_ids)).all() or len(rows) != 9990:
            raise ValueError('Synthbuster: invalid matching against 999 RAISE photo IDs')
    if dataset == 'chameleon':
        rows['generator'] = 'unknown'
    if 'split' not in rows:
        rows['split'] = 'test'
    rows = rows.reset_index(names='source_index')
    paths = [Path(path) if dataset != 'chameleon' else args.chameleon_data.resolve() / path for path in rows.path]
    stats = [path.stat() for path in paths]
    if 'bytes' in rows and not np.array_equal(rows.bytes, [stat.st_size for stat in stats]):
        raise ValueError(f'{dataset}: image bytes differ from source manifest')
    result = rows[['source_index', 'path', 'label', 'generator', 'split']].assign(
        bytes=[stat.st_size for stat in stats], mtime_ns=[stat.st_mtime_ns for stat in stats])
    result['cls_subset'] = False
    result.loc[subset(result, args.subset_n), 'cls_subset'] = True
    return root, old, config, result, paths


def freeze_manifest(path, rows):
    if path.is_file():
        if not read_table(path).equals(rows):
            raise ValueError(f'Manifest changed: {path}. Choose a new output directory.')
    else:
        write_csv(rows, path)


def mmap(path, shape, dtype, fill):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        tmp = path.with_suffix('.tmp')
        array = np.lib.format.open_memmap(tmp, mode='w+', dtype=dtype, shape=shape)
        array[:] = fill
        array.flush()
        del array
        tmp.replace(path)
    array = np.load(path, mmap_mode='r+', allow_pickle=False)
    if array.shape != shape or array.dtype != dtype:
        raise ValueError(f'Invalid checkpoint array {path}')
    return array


def storage_plan(output, inputs):
    plans = {}
    remaining = 0
    for dataset, (_, _, _, rows, _) in inputs.items():
        layouts = {
            'features': ((len(rows), METRICS_DIMS), np.dtype(np.float32)),
            'cls_subset': ((int(rows.cls_subset.sum()), *CLS_DIMS), np.dtype(np.float32)),
            'state': ((len(rows),), np.dtype(np.uint8)),
        }
        plans[dataset] = dict(images=len(rows), cls_images=int(rows.cls_subset.sum()))
        for folder, (shape, dtype) in layouts.items():
            with io.BytesIO() as header:
                np.lib.format.write_array_header_1_0(header, dict(
                    descr=np.lib.format.dtype_to_descr(dtype), fortran_order=False, shape=shape))
                size = header.tell() + int(np.prod(shape)) * dtype.itemsize
            plans[dataset][f'{folder}_bytes'] = len(VIEWS) * size
            for view in VIEWS:
                file = output / folder / dataset / f'{view}.npy'
                if not file.is_file():
                    remaining += size
    write_json(plans, output / 'storage_plan.json')
    free = disk_usage(output).free
    if remaining > free:
        raise OSError(f'Need {remaining / 2**30:.3f} GiB for remaining arrays; only {free / 2**30:.3f} GiB free')
    print(f'[Storage plan] Remaining arrays {remaining / 2**30:.3f} GiB', flush=True)


class Cache:
    def __init__(self, output, dataset, view, rows):
        self.slots = np.full(len(rows), -1, dtype=np.int64)
        self.subset = rows.cls_subset.to_numpy()
        self.slots[self.subset] = np.arange(self.subset.sum())
        suffix = Path(dataset) / f'{view}.npy'
        self.values = mmap(output / 'features' / suffix, (len(rows), METRICS_DIMS), np.float32, np.nan)
        self.cls = mmap(output / 'cls_subset' / suffix, (int(self.subset.sum()), *CLS_DIMS), np.float32, np.nan)
        self.state = mmap(output / 'state' / suffix, (len(rows),), np.uint8, 0)
        saved_subset = np.flatnonzero(self.state[self.subset] != 0)
        if (np.any(self.state > 3) or not np.isfinite(self.values[self.state != 0, :23]).all()
                or any(not np.isfinite(self.cls[saved_subset[start:start+64]]).all()
                       for start in range(0, len(saved_subset), 64))):
            raise ValueError(f'Incomplete checkpoint for {dataset}/{view}')
        self.progress = Progress(f'{dataset}/{view}', len(rows), 'images', int(np.count_nonzero(self.state)))
        self.pending = []
        self.count = int(np.count_nonzero(self.state))

    def put(self, indices, values, cls, source):
        self.values[indices] = values
        slots = self.slots[indices]
        if cls is not None and (slots >= 0).any():
            self.cls[slots[slots >= 0]] = cls[slots >= 0]
        self.pending.append((indices, source))
        self.count += len(indices)
        if self.count // BLOCK != (self.count - len(indices)) // BLOCK:
            self.flush()
        self.progress.update(self.count)

    def flush(self):
        if self.pending:
            self.values.flush()
            self.cls.flush()
            for indices, source in self.pending:
                self.state[indices] = source
            self.state.flush()
            self.pending.clear()


def reuse_shards(cache, folder, rows, full_n, batch):
    if not folder.is_dir():
        return
    indices = rows.source_index.to_numpy()
    missing = np.flatnonzero(cache.state == 0)
    for chunk in np.array_split(missing, max(1, (len(missing) + BLOCK - 1) // BLOCK)):
        starts = indices[chunk] // batch * batch
        locations, blocks = [], []
        for start in np.unique(starts):
            path = folder / f'{start:06d}.npz'
            if not path.is_file():
                continue
            ids = np.arange(start, min(start + batch, full_n))
            try:
                with np.load(path, allow_pickle=False) as stored:
                    cls = stored['cls']
                    if (not np.array_equal(stored['indices'], ids) or cls.dtype != np.float32
                            or cls.shape != (len(ids), *CLS_DIMS) or not np.isfinite(cls).all()):
                        raise ValueError('unexpected IDs, shape or values')
            except SHARD_ERRORS as error:
                print(f'[Cache] Re-extracting invalid shard {path}: {error}', flush=True)
                continue
            selected = chunk[starts == start]
            locations.append(selected)
            blocks.append(cls[indices[selected] - start])
        if locations:
            data = np.concatenate(blocks)
            cache.put(np.concatenate(locations), geometry(torch.from_numpy(data).to(DEVICE)), data, 1)
    cache.flush()


def reuse_geometry(cache, path, rows, dataset):
    selected = np.flatnonzero((cache.state == 0) & ~cache.subset)
    if not len(selected) or not path.is_file():
        return
    keys = ['path', 'label'] if dataset == 'chameleon' else ['image_id', 'label', 'generator']
    columns = ['angular_rank', *ADJ]
    stored = read_table(path).set_index(keys, verify_integrity=True)
    keys_wanted = pd.MultiIndex.from_frame(rows.iloc[selected][keys])
    available = keys_wanted.isin(stored.index)
    selected = selected[available]
    data = stored.loc[keys_wanted[available], columns].to_numpy(dtype=np.float32)
    if not np.isfinite(data).all():
        raise ValueError(f'Non-finite original geometry in {path}')
    for start in range(0, len(selected), BLOCK):
        part = slice(start, start+BLOCK)
        values = np.full((len(selected[part]), METRICS_DIMS), np.nan, dtype=np.float32)
        values[:, :23] = data[part]
        cache.put(selected[part], values, None, 2)
    cache.flush()


def audit_phase2b(root, phase1, old, rows, values):
    # Phase 2B retained scalar Late Local, so it can verify overlap but cannot supply depth vectors.
    config_path, manifest = root / 'config.json', root / 'manifest.csv'
    path = root / 'blur1' / 'per_image.csv.gz'
    if not all(file.is_file() for file in (config_path, manifest, path)):
        return None
    if Path(read_json(config_path)['source']).resolve() != phase1.resolve():
        return None
    metadata = read_table(manifest)
    saved = read_table(path).set_index('row', verify_integrity=True)
    indices = metadata.manifest_index.to_numpy()
    if (len(metadata) != len(saved) or len(np.unique(indices)) != len(indices)
            or np.any((indices < 0) | (indices >= len(old)))
            or not np.array_equal(metadata.path, old.iloc[indices].path)
            or not np.array_equal(saved.index, np.arange(len(metadata)))):
        raise ValueError('Phase 2B Blur audit rows differ from the Phase 1 manifest')
    scores = pd.Series(saved.late_adj.to_numpy(), index=metadata.path)
    measured = pd.Series(values[:, 19:23].astype(np.float64).mean(1), index=rows.path)
    gap = np.abs(measured.loc[scores.index] - scores)
    if not np.isfinite(gap).all():
        raise ValueError('Invalid Phase 2B Blur audit values')
    return dict(overlap_n=len(gap), mean_absolute_difference=float(gap.mean()),
                max_absolute_difference=float(gap.max()))


@torch.inference_mode()
def run_dataset(args, dataset, inputs, model):
    root, old, config, rows, paths = inputs
    for view in VIEWS:
        cache = Cache(args.output, dataset, view, rows)
        if np.any(cache.state == 0):
            if dataset == 'genimage' and view == 'original':
                reuse_shards(cache, root / 'features', rows, len(old), config['batch_size'])
            elif dataset == 'synthbuster' and view in ('original', 'blur1'):
                reuse_shards(cache, root / 'features' / view, rows, len(old), config['batch_size'])
                keys = ['image_id', 'label', 'generator']
                reuse_geometry(cache, root / 'per_image' / f'{view}.csv.gz', old.iloc[rows.source_index][keys], dataset)
            elif dataset == 'chameleon' and view == 'original':
                reuse_geometry(cache, root / 'per_image.csv.gz', rows, dataset)
            remaining = np.flatnonzero(cache.state == 0)
            if len(remaining):
                if model is None:
                    from dotenv import load_dotenv
                    load_dotenv(Path(__file__).resolve().parent / '.env')
                    model = Backbone(DEVICE, backbone='vit-l')
                data = Views(paths, remaining, dataset, view)
                loader = DataLoader(data, batch_size=args.batch_size, num_workers=args.workers, pin_memory=True)
                for indices, x in loader:
                    device_x = x.to(DEVICE, non_blocking=True)
                    cls = model.forward_with_block_cls((device_x - model.mean) / model.std)[2]
                    ids = indices.numpy()
                    payload = cls.cpu().numpy() if cache.subset[ids].any() else None
                    cache.put(ids, geometry(cls), payload, 3)
                cache.flush()
        if dataset == 'genimage' and view == 'blur1':
            audit = audit_phase2b(args.phase2b, args.phase1, old, rows, cache.values)
            if audit is not None:
                write_json(audit, args.output / 'report' / 'phase2b_blur_check.json')
        print(f'[Done] {dataset}/{view} | CLS reuse {(cache.state == 1).sum():,} | '
              f'geometry reuse {(cache.state == 2).sum():,} | forward total {(cache.state == 3).sum():,}', flush=True)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('phase1', 'phase2b', 'phase3', 'chameleon'):
        parser.add_argument(f'--{name}', type=Path, default=Path('outputs') / name)
    parser.add_argument('--chameleon-data', type=Path, default=Path('../Chameleon/data'))
    parser.add_argument('--output', type=Path, default=Path('outputs/perturbation'))
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--subset-n', type=int, default=2000)
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0 or args.subset_n < 2:
        parser.error('Expected batch size >= 1, workers >= 0, and subset size >= 2')
    if args.output.resolve() in {getattr(args, name).resolve() for name in ('phase1', 'phase2b', 'phase3', 'chameleon')}:
        parser.error('Use a separate output directory')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU 0 unavailable')
    torch.cuda.set_device(0)
    # Phase 1/3 disable TF32 explicitly. The original Chameleon run uses PyTorch defaults.
    chameleon_precision = dict(matmul=torch.get_float32_matmul_precision(),
                               cudnn_tf32=torch.backends.cudnn.allow_tf32)
    coco = read_json(args.chameleon / 'coco_calibration.json')
    for key in ('angular_rank', 'angular_adj'):
        if not np.isfinite([coco['mean'][key], coco['sample_std'][key]]).all() or coco['sample_std'][key] <= 0:
            raise ValueError('Invalid existing COCO calibration')
    config = dict(protocol=1, checkpoint=list(DINO_BACKBONES['vit-l']), size=SIZE, resize='bilinear',
                  dtype='float32', pillow=pillow_version, torch_version=str(torch.__version__),
                  chameleon_precision=chameleon_precision, views=list(VIEWS), noise_std=NOISE_STD,
                  blur_radius=1, haar_detail_retained=1-WAVELET_STRENGTH, seed=SEED, subset_n=args.subset_n,
                  coco_calibration=coco)
    for directory in ('report', 'manifests'):
        (args.output / directory).mkdir(parents=True, exist_ok=True)
    config_path = args.output / 'config.json'
    if config_path.is_file() and read_json(config_path) != config:
        raise ValueError('Extraction protocol changed. Select a new output directory.')
    inputs = {dataset: checked_manifest(args, dataset) for dataset in DATASETS}
    for dataset, (_, _, _, rows, _) in inputs.items():
        freeze_manifest(args.output / 'manifests' / f'{dataset}.csv.gz', rows)
    write_json(config, config_path)
    storage_plan(args.output, inputs)
    model = None
    for dataset, source in inputs.items():
        precision = chameleon_precision if dataset == 'chameleon' else dict(matmul='highest', cudnn_tf32=False)
        torch.set_float32_matmul_precision(precision['matmul'])
        torch.backends.cudnn.allow_tf32 = precision['cudnn_tf32']
        model = run_dataset(args, dataset, source, model)
    summarize(args.output)


if __name__ == '__main__':
    main()
