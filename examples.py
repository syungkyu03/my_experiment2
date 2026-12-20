import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from dotenv import load_dotenv
from PIL import Image
from torchvision.transforms.functional import gaussian_blur

from backbone import Backbone
from dataset import Images, read_image_manifest
from experiment import extract
from transforms import haar_attenuate, rigid_transform


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--per-group', type=int, default=5)
    parser.add_argument('--disagreement-per-group', type=int, default=2)
    parser.add_argument('--gram-block', type=int, default=-1, help='1-based Patch Gram block; -1 selects the final block')
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.per_group < 1:
        parser.error('per-group must be positive')
    run = Path(args.run)
    data = run / 'data'
    config = json.loads((data / 'config.json').read_text(encoding='utf-8'))
    rows = read_image_manifest(data / 'manifest.csv')
    score = np.full(len(rows), np.nan)
    gram = np.full(len(rows), np.nan)
    for path in sorted(data.glob('shard_*.npz')):
        with np.load(path) as shard:
            score[shard['indices']] = shard['rigid_noise__final_cls']
            block = args.gram_block - 1 if args.gram_block > 0 else -1
            gram[shard['indices']] = shard['rigid_noise__gram_rmse'][:, block]
    if not np.isfinite(score).all() or not np.isfinite(gram).all():
        raise ValueError('Complete experiment shards are required')
    selected = {}
    for generator in sorted({row['generator'] for row in rows}):
        for label in ('real', 'fake'):
            group = [i for i, row in enumerate(rows) if row['generator'] == generator and row['label'] == label]
            group.sort(key=lambda i: score[i])
            for position in np.linspace(0, len(group) - 1, min(args.per_group, len(group)), dtype=int):
                selected.setdefault(group[position], set()).add('score_quantile')
        real = [i for i, row in enumerate(rows) if row['generator'] == generator and row['label'] == 'real']
        fake = [i for i, row in enumerate(rows) if row['generator'] == generator and row['label'] == 'fake']
        if real and fake:
            base_threshold = np.quantile(score[real], .99, method='higher')
            gram_threshold = np.quantile(gram[real], .99, method='higher')
            for reason, candidates in (
                ('rigid_only', [i for i in fake if score[i] > base_threshold and gram[i] <= gram_threshold]),
                ('gram_only', [i for i in fake if score[i] <= base_threshold and gram[i] > gram_threshold]),
            ):
                for index in candidates[:args.disagreement_per_group]:
                    selected.setdefault(index, set()).add(reason)
    output = run / 'report' / 'examples'
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'selection.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['index', 'path', 'generator', 'label', 'rigid_score', 'gram_rmse', 'gram_block', 'selection'])
        for index in selected:
            row = rows[index]
            writer.writerow([index, row['path'], row['generator'], row['label'], score[index], gram[index], args.gram_block,
                             ','.join(sorted(selected[index]))])
    load_dotenv(Path(__file__).resolve().parent / '.env')
    model = Backbone(args.device, backbone=config['backbone'])
    dataset = Images(rows, config['size'], resample=Image.Resampling.BILINEAR)
    with torch.inference_mode():
        for index in selected:
            _, image, _ = dataset[index]
            plt.imsave(output / f'{index:06d}_input.png', image.permute(1, 2, 0).numpy())
            images = image.unsqueeze(0).to(args.device)
            normalized = (images - model.mean) / model.std
            original = extract(model, normalized)
            layers = sorted(set([0, 1, 7, 15, original[0].shape[1] - 1]))
            layers = [i for i in layers if i < original[0].shape[1]]
            for view in config['views']:
                if view == 'rigid_noise':
                    altered, _ = rigid_transform(normalized, [rows[index]], view, config['seed'], .05, 1.)
                else:
                    if view == 'gaussian_blur':
                        sigma = config['size'] / 224
                        kernel = 2 * math.ceil(3 * sigma) + 1
                        transformed = gaussian_blur(images, [kernel, kernel], [sigma, sigma])
                    elif view == 'down_up':
                        small = round(config['size'] * .75)
                        transformed = F.interpolate(images, size=(small, small), mode='bilinear', align_corners=False, antialias=True)
                        transformed = F.interpolate(transformed, size=(config['size'], config['size']), mode='bilinear', align_corners=False, antialias=True)
                    else:
                        transformed = haar_attenuate(images, .5).clamp(0, 1)
                    altered = (transformed - model.mean) / model.std
                changed = extract(model, altered)
                side = config['size'] // model.model.config.patch_size
                reference = (side // 2) * side + side // 2
                fig, axes = plt.subplots(6, len(layers), figsize=(2.4 * len(layers), 12), squeeze=False)
                for col, layer in enumerate(layers):
                    before = (original[1][0, layer] @ original[1][0, layer, reference]).reshape(side, side).cpu().numpy()
                    after = (changed[1][0, layer] @ changed[1][0, layer, reference]).reshape(side, side).cpu().numpy()
                    for row_index, values in enumerate((before, after, after - before)):
                        limit = 2 if row_index == 2 else 1
                        axes[row_index, col].imshow(values, cmap='coolwarm', vmin=-limit, vmax=limit)
                        axes[row_index, col].axis('off')
                    before_cls = (original[1][0, layer] @ original[0][0, layer]).reshape(side, side).cpu().numpy()
                    after_cls = (changed[1][0, layer] @ changed[0][0, layer]).reshape(side, side).cpu().numpy()
                    for row_index, values in enumerate((before_cls, after_cls, after_cls - before_cls), 3):
                        limit = 2 if row_index == 5 else 1
                        axes[row_index, col].imshow(values, cmap='coolwarm', vmin=-limit, vmax=limit)
                        axes[row_index, col].axis('off')
                    axes[0, col].set_title(f'Block {layer + 1}')
                fig.suptitle(f'{rows[index]["generator"]} {rows[index]["label"]} | {view}\nPatch Gram (center reference), then CLS–Patch. Rows: original, changed, difference')
                fig.tight_layout()
                fig.savefig(output / f'{index:06d}_{view}.png', dpi=100)
                plt.close(fig)
            print(f'Example {index} complete', flush=True)


if __name__ == '__main__':
    main()
