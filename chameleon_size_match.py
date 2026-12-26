"""Compare original and size/JPEG-matched Late Local AUROC on full Chameleon."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps, JpegImagePlugin, __version__ as pillow_version
from sklearn.metrics import roc_auc_score

from chameleon_eval import (
    CACHE_ROWS, DINO_BACKBONES, EXPECTED_COUNTS, build_manifest, extract_features,
    score_features, write_csv, write_json,
)
from image_views import base_view
from progress import Progress


MATCH_SEED = 17


def jpeg_options(image):
    sampling = JpegImagePlugin.get_sampling(image)
    if image.mode != 'L' and (image.mode != 'RGB' or sampling not in (0, 1, 2)):
        raise ValueError(f'Unsupported JPEG mode or sampling: {image.mode}, {sampling}')
    # Match the tables used by the image components, regardless of their IDs.
    tables = [image.quantization[component[3]] for component in image.layer]
    if image.mode == 'RGB' and tables[1] != tables[2]:
        raise ValueError('Pillow cannot encode separate Cb and Cr quantization tables')
    return dict(format='JPEG', subsampling=sampling, qtables=tables[:2],
                progressive=bool(image.info.get('progressive') or image.info.get('progression')))


def read_real_layout(path):
    with Image.open(path) as image:
        orientation = image.getexif().get(274, 1)
        size = image.size[::-1] if orientation in (5, 6, 7, 8) else image.size
        if image.format == 'JPEG':
            try:
                options = jpeg_options(image)
            except (ValueError, KeyError, IndexError) as error:
                raise ValueError(f'Cannot match the JPEG encoding of {path}: {error}') from error
            mode = image.mode
        elif image.format == 'PNG':
            options, mode = dict(format='PNG'), 'RGB'
        else:
            raise ValueError(f'Unsupported Real image format {image.format} in {path}')
        profile = json.dumps(dict(mode=mode, **options), sort_keys=True)
    return size, profile


def build_matches(data, manifest, workers):
    real_paths = manifest.loc[manifest.label.eq('real'), 'path'].to_numpy()
    progress = Progress('Real size/JPEG audit', len(real_paths), 'images')
    sizes, profiles = [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for size, profile in pool.map(read_real_layout, (data / path for path in real_paths)):
            sizes.append(size)
            profiles.append(profile)
            progress.update(len(sizes))
    fake = manifest.loc[manifest.label.eq('fake')].reset_index(drop=True)
    # Draw uniformly over photos, so common real resolutions are sampled more often.
    chosen = np.random.default_rng(MATCH_SEED).integers(len(real_paths), size=len(fake))
    widths, heights = np.asarray(sizes, dtype=np.int64)[chosen].T
    unique_profiles = {profile: index for index, profile in enumerate(dict.fromkeys(profiles))}
    profile_ids = np.asarray([unique_profiles[profiles[index]] for index in chosen], dtype=np.int64)
    matching = fake.assign(reference_real=real_paths[chosen], target_width=widths,
                           target_height=heights, profile_id=profile_ids)
    encoders = [json.loads(profile) for profile in unique_profiles]
    print(f'[Matching] {len(encoders):,} Real encoding profiles', flush=True)
    return matching, encoders


def open_matched(path, targets, encoders):
    width, height, profile_id = targets[path]
    options = encoders[profile_id].copy()
    mode = options.pop('mode')
    with Image.open(path) as image:
        source = ImageOps.exif_transpose(image).convert(mode)
        matched = ImageOps.fit(source, (width, height), Image.Resampling.BICUBIC)
    # Copy the table lists because Pillow may mutate the options it receives.
    if options['format'] == 'JPEG':
        options['qtables'] = [table.copy() for table in options['qtables']]
    with io.BytesIO() as stream:
        matched.save(stream, **options)
        stream.seek(0)
        with Image.open(stream) as decoded:
            return np.array(base_view(decoded))


def load_original(folder, manifest):
    identity_columns = ['path', 'label', 'bytes']
    old_manifest = pd.read_csv(folder / 'manifest.csv', usecols=identity_columns,
                               dtype={'path': str, 'label': str})
    if not old_manifest[identity_columns].equals(manifest[identity_columns]):
        raise ValueError('Current Chameleon files differ from the original evaluation manifest')
    columns = ['path', 'label', 'Late_Local']
    scores = pd.read_csv(folder / 'per_image.csv.gz', usecols=columns, dtype={'path': str, 'label': str})
    if not scores[['path', 'label']].equals(manifest[['path', 'label']]):
        raise ValueError('Original Late Local scores do not match the complete Chameleon manifest')
    if not np.isfinite(scores.Late_Local).all():
        raise ValueError('Original Late Local scores contain invalid values')
    auroc = roc_auc_score(scores.label.eq('fake'), scores.Late_Local)
    reported = pd.read_csv(folder / 'auroc.csv').set_index('method').loc['Late Local', 'auroc']
    if not np.isclose(auroc, reported, atol=1e-12, rtol=0):
        raise ValueError(f'Recomputed original AUROC {auroc} differs from saved AUROC {reported}')
    calibration = json.loads((folder / 'coco_calibration.json').read_text(encoding='utf-8'))
    mean, std = calibration['mean']['late_adj'], calibration['sample_std']['late_adj']
    if not np.isfinite([mean, std]).all() or std <= 0:
        raise ValueError('Invalid original COCO Late Local calibration')
    return scores, auroc, calibration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('../Chameleon/data'))
    parser.add_argument('--original', type=Path, default=Path('outputs/chameleon'))
    parser.add_argument('--output', type=Path, default=Path('outputs/chameleon_size_match'))
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 1:
        parser.error('Batch size and workers must be positive')
    if args.original.resolve() == args.output.resolve():
        parser.error('Choose an output directory distinct from the original results')
    args.data = args.data.resolve()

    original_config = json.loads((args.original / 'extraction_config.json').read_text(encoding='utf-8'))
    required = dict(protocol=1, backbone=list(DINO_BACKBONES['vit-l']), size=512,
                    resize='bilinear', precision='float32')
    if any(original_config.get(key) != value for key, value in required.items()):
        raise ValueError('Original results must use the existing 512px DINOv3-L pipeline')
    manifest = build_manifest(args.data)
    original, original_auc, calibration = load_original(args.original, manifest)
    print(f'[Original] Late Local AUROC {original_auc:.8f}', flush=True)
    matching, encoders = build_matches(args.data, manifest, args.workers)

    config = dict(**required, data=str(args.data), cache_rows=CACHE_ROWS, match_seed=MATCH_SEED,
                  crop='center_bicubic', encoding_profiles=encoders, pillow=pillow_version)
    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.output / 'extraction_config.json'
    match_path = args.output / 'matching.csv'
    if config_path.is_file():
        if (json.loads(config_path.read_text(encoding='utf-8')) != config
                or not matching.equals(pd.read_csv(match_path, dtype={'path': str, 'reference_real': str}))):
            raise ValueError('Matching or settings changed. Select a new output directory.')
    else:
        write_csv(matching, match_path)
        write_json(config, config_path)

    targets = {args.data / row.path: (row.target_width, row.target_height, row.profile_id)
               for row in matching.itertuples()}
    features = extract_features(args, matching, partial(open_matched, targets=targets, encoders=encoders),
                                'Size/JPEG-matched Fake CLS extraction')
    matched_fake = score_features(features, calibration).set_index('path').Late_Local
    original = original.rename(columns={'Late_Local': 'original_late_local'})
    fake = original.label.eq('fake')
    original['matched_late_local'] = original.original_late_local
    original.loc[fake, 'matched_late_local'] = original.loc[fake, 'path'].map(matched_fake)
    if not np.isfinite(original.matched_late_local).all():
        raise ValueError('Invalid or missing Late Local scores after matching')
    matched_auc = roc_auc_score(fake, original.matched_late_local)
    summary = pd.DataFrame([dict(method='Late Local', original_auroc=original_auc,
                                 matched_auroc=matched_auc, delta_auroc=matched_auc - original_auc,
                                 delta_pp=100 * (matched_auc - original_auc),
                                 real_n=EXPECTED_COUNTS['real'], fake_n=EXPECTED_COUNTS['fake'])])
    write_csv(original, args.output / 'per_image.csv.gz')
    write_csv(summary, args.output / 'auroc.csv')
    print(summary.to_string(index=False, float_format=lambda value: f'{value:.6f}'))
    print(f'[Complete] {args.output / "auroc.csv"}', flush=True)


if __name__ == '__main__':
    main()
