"""Analyze image statistics against the saved Phase 2B and Phase 3 scores."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from pathlib import PurePosixPath

import numpy as np
import pandas as pd
from PIL import Image
from scipy import fft, ndimage

from image_views import base_view, perturb_view
from progress import Progress


CONDITIONS = ('original', 'jpeg95', 'jpeg85', 'jpeg70', 'blur1',
              'resize256', 'resize256_jpeg85')
TARGETS = ('angular_rank', 'angular_adj')
SCORES = ('Global', 'Local', 'Ensemble')
EXTERNAL_KEYS = ['image_id', 'label', 'generator']
WINDOW = np.outer(np.hanning(512), np.hanning(512)).astype(np.float32)
RADIUS = np.hypot(2 * fft.fftfreq(512)[:, None], 2 * fft.rfftfreq(512)[None, :])
BANDS = ((RADIUS > 0) & (RADIUS < .15), (RADIUS >= .15) & (RADIUS < .5),
         (RADIUS >= .5) & (RADIUS <= 1))
SPECTRAL_SUPPORT = (RADIUS > 0) & (RADIUS <= 1)
SLOPE_EDGES = np.geomspace(.03, .8, 11)
SLOPE_CENTERS = np.log(np.sqrt(SLOPE_EDGES[:-1] * SLOPE_EDGES[1:]))
SLOPE_BANDS = tuple((RADIUS >= lo) & (RADIUS < hi) for lo, hi in zip(SLOPE_EDGES[:-1], SLOPE_EDGES[1:]))
FFT_WEIGHTS = np.ones(257, dtype=np.float32)
FFT_WEIGHTS[1:-1] = 2
CHUNK_SIZE = 128


def write_csv(frame, path):
    temporary = path.with_name(path.name + '.tmp')
    frame.to_csv(temporary, index=False, compression='gzip' if path.suffix == '.gz' else None)
    temporary.replace(path)


def write_json(data, path):
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf8')
    temporary.replace(path)


def add_scores(frame, calibration):
    rank, adj = [frame[col] for col in TARGETS]
    mean, std = calibration['mean'], calibration['sample_std']
    return frame.assign(Global=-rank, Local=-adj,
                        Ensemble=-((rank - mean[TARGETS[0]]) / std[TARGETS[0]]
                                   + (adj - mean[TARGETS[1]]) / std[TARGETS[1]]) / 2)


def panels(args):
    images = pd.read_csv(args.phase2b / 'manifest.csv', keep_default_na=False)
    images['source_row'] = np.arange(len(images))
    gen = images[(images.split == 'validation') |
                 ((images.split == 'exploration') & (images.label == 'real'))].copy()
    if args.genimage_root:
        def relocated_genimage(row):
            parts = PurePosixPath(row.path.replace('\\', '/')).parts
            return str(args.genimage_root.joinpath(*parts[parts.index(row.generator):]))

        gen['path'] = [relocated_genimage(row) for row in gen.itertuples()]
    gen['group_id'] = 'gen:' + gen.path.map(lambda path: Path(path).stem.lower())
    if gen[gen.label == 'real'].group_id.duplicated().any():
        raise ValueError('Repeated GenImage Real ID across exploration and evaluation')
    gen['dataset'] = 'GenImage'
    external_manifest = args.phase3 / 'manifest.csv'
    if not external_manifest.is_file():
        external_manifest = args.source_cross / 'external_manifest.csv'
    ext = pd.read_csv(external_manifest, keep_default_na=False)
    ids = set(ext.loc[ext.label == 'real', 'image_id'])
    ext = ext[ext.image_id.isin(ids)].copy()
    if (not len(ids) or ext.duplicated(EXTERNAL_KEYS).any()
            or not ext.groupby('image_id').label.agg(lambda labels: (labels == 'real').sum()).eq(1).all()
            or len(set(ext.loc[ext.label == 'fake', 'generator'])) != 9
            or not ext.groupby('image_id').size().eq(10).all()):
        raise ValueError('Expected one RAISE Real and nine Synthbuster Fake per shared ID')
    if args.synthbuster_root:
        ext['path'] = [str(args.synthbuster_root / 'orig' / row.label /
                           (Path(row.generator) if row.label == 'fake' else Path()) /
                           Path(row.path.replace('\\', '/')).name) for row in ext.itertuples()]
    ext['group_id'] = 'ext:' + ext.image_id
    ext['dataset'] = 'Synthbuster'
    ext['split'] = 'validation'
    frames = [gen, ext]
    coco_files = {c: args.source_cross / f'{c}_coco_scores.csv.gz' for c in CONDITIONS}
    available = {c: path for c, path in coco_files.items() if path.is_file()}
    if 'original' in available:
        coco = pd.read_csv(available['original'])
        reference = pd.read_csv(args.source_cross / 'coco_manifest.csv')
        if not coco.path.is_unique or set(coco.path) != set(reference.path):
            raise ValueError('COCO score IDs do not match the Phase 4B manifest')
        coco = reference[['path']].assign(cache_path=reference.path, dataset='COCO',
                                        split='validation', label='real', generator='COCO')
        if args.coco:
            coco['path'] = [str(args.coco / Path(path.replace('\\', '/')).name) for path in coco.path]
        coco['group_id'] = 'coco:' + coco.path.map(lambda path: Path(path).stem)
        frames.append(coco)
        print(f'[COCO] Cached conditions: {", ".join(available)}')
    else:
        available = {}
        print('[COCO] Original score cache unavailable. Continuing with GenImage and Synthbuster.')
    manifest = pd.concat(frames, ignore_index=True)
    manifest['sample_id'] = np.arange(len(manifest))
    if not manifest.path.is_unique:
        raise ValueError('Duplicate image paths in the combined manifest')
    return manifest, available


def score_table(args, manifest, available):
    gen = manifest[manifest.dataset == 'GenImage']
    ext = manifest[manifest.dataset == 'Synthbuster']
    coco = manifest[manifest.dataset == 'COCO']
    records = []
    for condition in CONDITIONS:
        gen_path = args.phase2b / condition / 'per_image.csv.gz'
        ext_path = args.phase3 / 'per_image' / f'{condition}.csv.gz'
        g = pd.read_csv(gen_path, usecols=['row', *TARGETS]).set_index('row')
        e = pd.read_csv(ext_path, usecols=[*EXTERNAL_KEYS, *TARGETS]).set_index(EXTERNAL_KEYS)
        tables = [(gen, g, gen.source_row.astype(int)), (ext, e, pd.MultiIndex.from_frame(ext[EXTERNAL_KEYS]))]
        if condition in available:
            c = pd.read_csv(available[condition], usecols=['path', *TARGETS]).set_index('path')
            if set(c.index) != set(coco.cache_path):
                raise ValueError(f'COCO {condition}: IDs differ from original condition')
            tables.append((coco, c, coco.cache_path))
        for rows, cache, keys in tables:
            if not cache.index.is_unique:
                raise ValueError(f'Duplicate cache keys for {rows.dataset.iloc[0]}, {condition}')
            if condition != 'original':
                keep = rows.split.eq('validation').to_numpy()
                rows, keys = rows[keep], keys[keep]
            try:
                scores = cache.loc[keys, list(TARGETS)].reset_index(drop=True)
            except KeyError as exc:
                raise ValueError(f'Missing score rows for {rows.dataset.iloc[0]}, {condition}') from exc
            records.append(scores.assign(sample_id=rows.sample_id.to_numpy(), condition=condition))
    scores = pd.concat(records, ignore_index=True)
    if not np.isfinite(scores[list(TARGETS)].to_numpy()).all():
        raise ValueError('Existing scores contain non-finite values')
    return scores


def pixel_statistics(image):
    rgb = np.asarray(image, dtype=np.float32) / 255
    red, green, blue = rgb.transpose(2, 0, 1)
    y = .299 * red + .587 * green + .114 * blue
    maximum = np.maximum(np.maximum(red, green), blue)
    minimum = np.minimum(np.minimum(red, green), blue)
    power = np.abs(fft.rfft2((y - y.mean()) * WINDOW)) ** 2
    power *= FFT_WEIGHTS
    energy = np.array([power[band].sum(dtype=np.float64) for band in BANDS])
    if energy.sum() > 0:
        energy /= energy.sum()
    spectrum = [power[band].mean() for band in SLOPE_BANDS]
    slope = np.polyfit(SLOPE_CENTERS, np.log(np.maximum(spectrum, 1e-20)), 1)[0]
    distribution = power[SPECTRAL_SUPPORT].astype(np.float64)
    distribution = distribution[distribution > 0]
    distribution /= max(distribution.sum(), 1e-20)
    dy, dx = np.abs(np.diff(y, axis=0)), np.abs(np.diff(y, axis=1))
    grad = np.hypot(dy[:, :-1], dx[:-1, :])
    residual = y - ndimage.gaussian_filter(y, 1)
    diagonal = (y[::2, ::2] - y[1::2, ::2] - y[::2, 1::2] + y[1::2, 1::2]) / 2
    rg, yb = red - green, (red + green) / 2 - blue
    hist = np.bincount(np.minimum((y * 256).astype(int), 255).ravel(), minlength=256) / y.size
    probability = hist[hist > 0]
    mask = np.arange(1, 512) % 8 == 0
    variance = float(np.mean(residual ** 2))
    return dict(freq_low=energy[0], freq_mid=energy[1], freq_high=energy[2],
                spectral_slope=slope, spectral_entropy=-np.sum(distribution * np.log(distribution)),
                laplacian_var=ndimage.laplace(y).var(), gradient_mean=grad.mean(),
                edge_density=(grad > .08).mean(),
                local_contrast=np.sqrt(np.maximum(ndimage.uniform_filter(y*y, 9)
                                            - ndimage.uniform_filter(y, 9)**2, 0)).mean(),
                residual_rms=np.sqrt(variance),
                wavelet_mad=np.median(np.abs(diagonal - np.median(diagonal))) / .67449,
                residual_autocorr=np.mean(residual[:, :-1] * residual[:, 1:]) / max(variance, 1e-15),
                blocking_8px=(dx[:, mask].mean() + dy[mask].mean()
                              - dx[:, ~mask].mean() - dy[~mask].mean()) / 2,
                mean_luma=y.mean(), luma_sd=y.std(), luma_entropy=-np.sum(probability * np.log2(probability)),
                saturation=(np.divide(maximum - minimum, maximum, out=np.zeros_like(maximum),
                                      where=maximum > 0)).mean(),
                colorfulness=np.hypot(rg.std(), yb.std()) + .3 * np.hypot(rg.mean(), yb.mean()))


def image_statistics(task):
    sample_id, path, expected, conditions = task
    try:
        with Image.open(path) as image:
            if expected != ('', 0, 0) and (image.format, image.width, image.height) != expected:
                raise ValueError(f'image header differs from cached manifest {expected}')
            orientation = image.getexif().get(274, 1)
            width, height = (image.size[::-1] if orientation in (5, 6, 7, 8) else image.size)
            quant = getattr(image, 'quantization', {}).get(0)
            if image.format == 'JPEG' and quant is not None:
                quant = float(np.mean(quant))
            else:
                quant = np.nan
            metadata = dict(sample_id=sample_id, original_width=width, original_height=height,
                            log_pixels=np.log2(width * height), log_aspect=np.log2(width / height),
                            log_short_side=np.log2(min(width, height)),
                            scale_x=512 / width, scale_y=512 / height, is_jpeg=int(image.format == 'JPEG'),
                            format=image.format, jpeg_luma_quant=quant,
                            bits_per_pixel=Path(path).stat().st_size * 8 / (width * height))
            original = base_view(image)
        return [dict(condition=condition, **metadata, **pixel_statistics(perturb_view(original, condition)))
                for condition in conditions]
    except Exception as exc:
        raise RuntimeError(f'Sample {sample_id} failed at {path}: {exc}') from exc


def extract(manifest, scores, output, workers):
    tasks = []
    digest = hashlib.sha256()
    for path in (Path(__file__), Path(__file__).with_name('image_views.py')):
        digest.update(path.read_bytes())
    by_id = scores.groupby('sample_id', sort=False).condition.agg(tuple)
    progress = Progress('Check image files', len(manifest), 'images')
    for row in manifest.itertuples():
        path = Path(row.path)
        if not path.is_file():
            raise FileNotFoundError(f'{path}. Check --genimage-root, --synthbuster-root or --coco.')
        stat = path.stat()
        expected = ('', 0, 0) if row.dataset == 'COCO' else (row.format, int(row.width), int(row.height))
        task = (row.sample_id, row.path, expected, by_id.loc[row.sample_id])
        tasks.append(task)
        digest.update(repr((task, stat.st_size, stat.st_mtime_ns)).encode())
        progress.update(len(tasks))
    cache = output / 'image_stats' / digest.hexdigest()[:16]
    cache.mkdir(parents=True, exist_ok=True)
    progress = Progress('Image statistics', len(tasks), 'images')
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for start in range(0, len(tasks), CHUNK_SIZE):
            chunk = tasks[start:start + CHUNK_SIZE]
            path = cache / f'{start:06d}.csv.gz'
            if not path.is_file():
                results = [record for records in pool.map(image_statistics, chunk, chunksize=2)
                           for record in records]
                write_csv(pd.DataFrame(results), path)
            progress.update(start + len(chunk))
    stats = pd.concat([pd.read_csv(path) for path in sorted(cache.glob('*.csv.gz'))], ignore_index=True)
    if len(stats) != len(scores):
        raise ValueError('Image-statistics cache row count differs from score cache')
    return stats, cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase2b', type=Path, default=Path('outputs/phase2b'))
    parser.add_argument('--phase3', type=Path, default=Path('outputs/phase3'))
    parser.add_argument('--source-cross', type=Path, default=Path('outputs/phase4b/source_cross'))
    parser.add_argument('--calibration', type=Path, help='Phase 4B Real-only calibration JSON')
    parser.add_argument('--genimage-root', type=Path, help='Directory containing the GenImage generator folders')
    parser.add_argument('--synthbuster-root', type=Path, help='Directory containing orig/real and orig/fake')
    parser.add_argument('--coco', type=Path, help='Alternate local path to COCO val2017')
    parser.add_argument('--output', type=Path, default=Path('outputs/phase5a'))
    parser.add_argument('--workers', type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument('--bootstrap', type=int, default=1000)
    args = parser.parse_args()
    if args.workers < 1 or args.bootstrap < 1:
        parser.error('--workers and --bootstrap must be positive')
    from phase5a_analysis import analyze

    calibration_path = args.calibration or args.source_cross / 'calibration.json'
    calibration = json.loads(calibration_path.read_text(encoding='utf8'))
    if calibration['real_n'] != 20000 or any(calibration['sample_std'][key] <= 0 for key in TARGETS):
        raise ValueError('Expected Phase 4B calibration from the 20,000 GenImage Real images')
    manifest, available = panels(args)
    scores = score_table(args, manifest, available)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'complete.json').unlink(missing_ok=True)
    print(f'[Input] {len(manifest):,} images and {len(scores):,} image-condition pairs')
    stats, cache = extract(manifest, scores, args.output, args.workers)
    frame = scores.merge(stats, on=['sample_id', 'condition'], validate='1:1')
    if len(frame) != len(scores):
        raise ValueError('Image-condition keys differ between feature and score caches')
    columns = ['sample_id', 'path', 'dataset', 'label', 'generator', 'split', 'group_id']
    frame = add_scores(frame.merge(manifest[columns], on='sample_id', validate='m:1'), calibration)
    write_csv(manifest[columns], args.output / 'manifest.csv')
    source_manifest = args.source_cross / 'genimage_manifest.csv'
    source_ids = None
    if source_manifest.is_file():
        source_ids = set('gen:' + pd.read_csv(source_manifest).photo_id.astype(str))
        eval_ids = set(manifest.loc[(manifest.dataset == 'GenImage') &
                                    (manifest.split == 'validation') & (manifest.label == 'real'), 'group_id'])
        if not source_ids or not source_ids.issubset(eval_ids):
            raise ValueError('Phase 4B GenImage Real ID list differs from the Phase 2B evaluation panel')
    completed = analyze(frame, args.output, args.bootstrap, calibration, source_ids)
    write_json(dict(images=len(manifest), image_conditions=len(frame), conditions=list(CONDITIONS),
                    coco_conditions=list(available), bootstrap=args.bootstrap, calibration=calibration,
                    image_stats=str(cache), analyses=completed, phase4b_real_panel=source_ids is not None),
               args.output / 'complete.json')
    print(f'[Done] {args.output}')


if __name__ == '__main__':
    main()
