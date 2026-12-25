"""Paired COCO reconstruction experiment with the Stable Diffusion 1.5 VAE."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn.functional as F

from backbone import Backbone, DINO_BACKBONES
from image_views import base_view, perturb_view
from phase5a import add_scores, write_csv, write_json
from phase5b_analysis import ADJ, EIGEN, analyze, load_references
from progress import Progress
from spectral import normalize


VAE_ID = 'stable-diffusion-v1-5/stable-diffusion-v1-5'
VAE_REVISION = '451f4fe16113bff5a5d2269ed5ad43b0592e9a14'
SEED = 42
CHUNK = 64
FAMILIES = {
    'jpeg': (15, 25, 35, 50, 65, 70, 75, 80, 85, 90, 95, 98, 100),
    'blur': (.25, .5, .75, 1, 1.25, 1.5, 2, 3, 4, 6, 8),
    'resize': (64, 128, 192, 256, 320, 352, 384, 416, 448, 480, 504),
    'noise': (.005, .01, .015, .02, .025, .03, .04, .05, .075, .1, .15, .22, .32),
}
FIXED = {'jpeg95': 95, 'jpeg85': 85, 'jpeg70': 70, 'blur0.5': .5, 'blur1': 1,
         'resize384': 384, 'resize256': 256, 'noise0.02': .02}
CONDITIONS = ('original', 'vae', *FIXED, *(f'matched_{family}' for family in FAMILIES))
DEVICE = 'cuda:0'


def load_vae(device):
    from diffusers import AutoencoderKL

    return AutoencoderKL.from_pretrained(
        VAE_ID, revision=VAE_REVISION, subfolder='vae', use_safetensors=True,
        torch_dtype=torch.float32,
    ).requires_grad_(False).eval().to(device)


def to_tensor(images, device):
    return torch.from_numpy(np.stack(images)).to(device).permute(0, 3, 1, 2).float().div_(255)


@torch.inference_mode()
def reconstruct(vae, base, batch_size):
    results = []
    for x in base.split(batch_size):
        latent = vae.encode(x.mul(2).sub(1)).latent_dist.mean
        pixels = vae.decode(latent).sample
        if pixels.shape != x.shape or not torch.isfinite(pixels).all():
            raise RuntimeError('VAE produced an invalid RGB reconstruction')
        results.append(pixels.add(1).mul(.5).clamp_(0, 1).mul_(255).round_()
                       .to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(results)


def mse_pixels(x, y):
    diff = x - y.astype(np.float32)
    np.square(diff, out=diff)
    return float(diff.mean() / 255**2)


def make_controls(base, target, image_id):
    image = Image.fromarray(base)
    x = base.astype(np.float32)
    target_mse = mse_pixels(x, target)
    noise = np.random.default_rng(np.random.SeedSequence([SEED, image_id])).standard_normal(
        base.shape, dtype=np.float32)
    views = {'original': (base, None), 'vae': (target, None)}
    for family, settings in FAMILIES.items():
        best = None
        for value in settings:
            name = f'{family}{value:g}'
            if family == 'noise':
                view = np.clip(np.rint(x + (255 * value) * noise), 0, 255).astype(np.uint8)
            else:
                view = np.asarray(perturb_view(image, name))
            if name in FIXED:
                views[name] = (view, value)
            # Distance in log-MSE is equivalent to absolute PSNR difference.
            distance = abs(math.log10(max(mse_pixels(x, view), 1e-12))
                           - math.log10(max(target_mse, 1e-12)))
            if best is None or distance < best[0]:
                best = distance, view, value
        views[f'matched_{family}'] = best[1:]
    return views


def measure_geometry(backbone, views):
    cls = backbone.forward_with_block_cls((views - backbone.mean) / backbone.std)[2]
    if cls.shape[1] != 24:
        raise ValueError('Expected the 24 block CLS outputs of DINOv3-L')
    u = normalize(normalize(cls).diff(dim=1))
    gram = u @ u.transpose(1, 2)
    adjacent = gram.diagonal(1, dim1=-2, dim2=-1)
    eigen = torch.linalg.eigvalsh(gram).flip(1).clamp_min(0)
    energy = eigen / eigen.sum(1, keepdim=True)
    rank = gram.diagonal(dim1=-2, dim2=-1).sum(1) / eigen[:, 0]
    return torch.cat((rank[:, None], adjacent.mean(1, keepdim=True), adjacent, energy), dim=1)


class DistortionMetrics:
    def __init__(self, size, device):
        coordinates = torch.arange(-5, 6, device=device, dtype=torch.float32)
        g = torch.exp(-coordinates.square() / (2 * 1.5**2))
        g /= g.sum()
        self.horizontal = g[None, None, None, :]
        self.vertical = g[None, None, :, None]
        window = torch.hann_window(size, periodic=False, device=device)
        self.window = torch.outer(window, window)
        radius = torch.hypot(2 * torch.fft.fftfreq(size, device=device)[:, None],
                             2 * torch.fft.rfftfreq(size, device=device)[None])
        self.band = (radius >= .5) & (radius <= 1)
        self.support = (radius > 0) & (radius <= 1)
        self.weights = torch.ones(radius.shape[1], device=device)
        self.weights[1:-1] = 2

    def luma(self, rgb):
        return .299 * rgb[:, 0] + .587 * rgb[:, 1] + .114 * rgb[:, 2]

    def __call__(self, original, views):
        mse = (original - views).square().mean(dim=(1, 2, 3))
        psnr = -10 * mse.clamp_min(1e-12).log10()
        x, y = self.luma(original), self.luma(views)
        moments = torch.cat((x, y, x*x, y*y, x*y)).unsqueeze(1)
        smooth = F.conv2d(F.conv2d(moments, self.horizontal), self.vertical)
        a, b, xx, yy, xy = smooth.chunk(5)
        var_x, var_y = (xx - a*a).clamp_min(0), (yy - b*b).clamp_min(0)
        ssim = (((2*a*b + .01**2) * (2*(xy - a*b) + .03**2)) /
                ((a*a + b*b + .01**2) * (var_x + var_y + .03**2))).mean(dim=(1, 2, 3))
        power = torch.fft.rfft2((y - y.mean(dim=(1, 2), keepdim=True)) * self.window).abs().square()
        power *= self.weights
        hf = power[:, self.band].sum(1) / power[:, self.support].sum(1).clamp_min(1e-20)
        return torch.stack((mse, psnr, ssim, hf), dim=1)


def manifest(coco, limit):
    paths = sorted(Path(coco).resolve().glob('*.jpg'))
    count = 5000 if limit is None else limit
    if (limit is None and len(paths) != count) or not 1 <= count <= len(paths):
        raise ValueError(f'Expected {count} COCO JPEGs in {coco}, found {len(paths)}')
    images = []
    for path in paths[:count]:
        stat = path.stat()
        images.append(dict(image_id=int(path.stem), path=str(path), bytes=stat.st_size,
                           mtime_ns=stat.st_mtime_ns))
    frame = pd.DataFrame(images)
    if not frame.image_id.is_unique:
        raise ValueError('Duplicate COCO image ID')
    return frame


def open_base(path):
    with Image.open(path) as image:
        return np.array(base_view(image))


GEOMETRY = ['angular_rank', 'angular_adj', *ADJ, *EIGEN]
QUALITY = ['mse', 'psnr', 'ssim_luma', 'hf_fraction']


def validate_chunk(frame, ids, path):
    wanted = pd.MultiIndex.from_product([ids, CONDITIONS], names=['image_id', 'condition'])
    actual = pd.MultiIndex.from_frame(frame[['image_id', 'condition']])
    if (not actual.is_unique or len(actual) != len(wanted) or set(wanted) != set(actual)
            or not np.isfinite(frame[GEOMETRY + QUALITY].to_numpy()).all()):
        raise ValueError(f'Invalid cached image-condition rows in {path}')


@torch.inference_mode()
def extract(photos, cache, batch_size, vae_batch, workers, device):
    vae = backbone = distortion = None
    files = [(cache / f'{start:06d}.csv.gz', photos.iloc[start:start + CHUNK])
             for start in range(0, len(photos), CHUNK)]
    total = len(photos) * len(CONDITIONS)
    completed = sum(len(part) * len(CONDITIONS) for path, part in files if path.is_file())
    progress = Progress('Phase 5B views', total, 'views', initial=completed)
    with ThreadPoolExecutor(max_workers=workers) as cpu:
        for path, part in files:
            if path.is_file():
                validate_chunk(pd.read_csv(path), part.image_id, path)
                continue
            if vae is None:
                print(f'[Model] Loading SD 1.5 VAE and DINOv3-L on {device}', flush=True)
                vae = load_vae(device)
                backbone = Backbone(device, backbone='vit-l')
                distortion = DistortionMetrics(512, device)
            chunks = []
            for start in range(0, len(part), batch_size):
                rows = part.iloc[start:start + batch_size]
                base = list(cpu.map(open_base, rows.path))
                x = to_tensor(base, device)
                targets = reconstruct(vae, x, vae_batch)
                controls = list(cpu.map(make_controls, base, targets, rows.image_id))
                for condition in CONDITIONS:
                    images, values = zip(*(variants[condition] for variants in controls))
                    views = x if condition == 'original' else to_tensor(images, device)
                    geometry = measure_geometry(backbone, views)
                    stats = distortion(x, views)
                    tensor = torch.cat((geometry, stats), dim=1).cpu().numpy()
                    chunks.append(pd.DataFrame(tensor, columns=GEOMETRY + QUALITY).assign(
                        image_id=rows.image_id.to_numpy(), condition=condition, control_parameter=values))
                    completed += len(rows)
                    progress.update(completed)
            chunk = pd.concat(chunks, ignore_index=True)
            validate_chunk(chunk, part.image_id, path)
            write_csv(chunk, path)
    return pd.concat([pd.read_csv(path) for path, _ in files], ignore_index=True)


def prepare_run(args, photos):
    args.output.mkdir(parents=True, exist_ok=True)
    config_path = args.output / 'extraction_config.json'
    manifest_path = args.output / 'manifest.csv'
    config = dict(protocol=1, seed=SEED, size=512, vae=[VAE_ID, VAE_REVISION, 'vae'],
                  backbone=list(DINO_BACKBONES['vit-l']), conditions=list(CONDITIONS),
                  family_grids={k: list(v) for k, v in FAMILIES.items()}, fixed=FIXED,
                  vae_precision='float32', reconstruction='posterior_mean_rgb8', chunk=CHUNK)
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding='utf8'))
        if previous != config or not manifest_path.is_file() or not photos.equals(pd.read_csv(manifest_path)):
            raise ValueError(f'Existing extraction configuration or COCO files differ for {args.output}')
    else:
        write_csv(photos, manifest_path)
        write_json(config, config_path)
    return config


def main():
    from dotenv import load_dotenv

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--coco', type=Path, default=Path('../COCO/val2017'))
    parser.add_argument('--phase4a', type=Path, default=Path('outputs/phase4a'))
    parser.add_argument('--calibration', type=Path, default=Path('outputs/phase4b/source_cross/calibration.json'))
    parser.add_argument('--output', type=Path, default=Path('outputs/phase5b'))
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--vae-batch-size', type=int, default=2)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--bootstrap', type=int, default=2000)
    parser.add_argument('--limit', type=int, help='Only process the first N COCO images for a smoke run')
    args = parser.parse_args()
    if min(args.batch_size, args.vae_batch_size, args.workers, args.bootstrap) < 1:
        parser.error('Batch sizes, workers and bootstrap count must be positive')
    if args.limit is not None and args.limit < 2:
        parser.error('--limit must be at least 2')
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    load_dotenv(Path(__file__).resolve().parent / '.env')
    photos = manifest(args.coco, args.limit)
    calibration = json.loads(args.calibration.read_text(encoding='utf8'))
    values = [calibration['mean'][key] for key in ('angular_rank', 'angular_adj')]
    scales = [calibration['sample_std'][key] for key in ('angular_rank', 'angular_adj')]
    if calibration['real_n'] != 20000 or not np.isfinite(values + scales).all() or min(scales) <= 0:
        raise ValueError('Expected valid Phase 4B calibration from 20,000 GenImage Real images')
    references = load_references(args.phase4a)
    config = prepare_run(args, photos)
    (args.output / 'complete.json').unlink(missing_ok=True)
    cache = args.output / 'cache'
    cache.mkdir(exist_ok=True)
    score_file = args.output / 'per_image.csv.gz'
    # Full results also serve as the extraction cache for analysis-only reruns.
    if score_file.is_file():
        stored = pd.read_csv(score_file)
        validate_chunk(stored, photos.image_id, score_file)
        print(f'[Cache] Reusing all {len(stored):,} image-condition rows', flush=True)
    else:
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA GPU 0 is unavailable')
        torch.cuda.set_device(0)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cudnn.allow_tf32 = False
        stored = extract(photos, cache, args.batch_size, args.vae_batch_size, args.workers, DEVICE)
        validate_chunk(stored, photos.image_id, cache)
    scored = add_scores(stored, calibration)
    write_csv(scored, score_file)
    for path in cache.glob('*.csv.gz'):
        path.unlink()
    analyze(scored, references, CONDITIONS, args.output, args.bootstrap, SEED)
    write_json(dict(images=len(photos), views=len(scored), bootstrap=args.bootstrap,
                    calibration=calibration, config=config), args.output / 'complete.json')
    print(f'[Done] {args.output}', flush=True)


if __name__ == '__main__':
    main()
