"""Compare four equal-weight CLS scores on the original Phase 1 splits."""
import argparse
import json
import os
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = '0'

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, roc_curve

from progress import Progress
from spectral import normalize


PAIRS = {
    'A': ('unit_adj', 'unit_rank'),
    'B': ('angular_adj', 'angular_rank'),
    'C': ('unit_adj', 'angular_rank'),
    'D': ('angular_adj', 'unit_rank'),
}
FEATURES = ['unit_adj', 'unit_rank', 'angular_adj', 'angular_rank']


@torch.inference_mode()
def measure(cls):
    columns = []
    for states in (cls, normalize(cls)):
        u = normalize(states.diff(dim=1))
        gram = u @ u.transpose(1, 2)
        # Mean of 22 signed cosines. Stable rank = trace(G) / largest eigenvalue.
        columns.append(gram.diagonal(1, 1, 2).mean(1))
        columns.append(gram.diagonal(dim1=1, dim2=2).sum(1) / torch.linalg.eigvalsh(gram)[:, -1])
    return torch.stack(columns, dim=1).cpu().numpy()


def read_cache(root, device):
    frame = pd.read_csv(root/'manifest.csv', usecols=['path', 'generator', 'label', 'split'])
    if (frame.isna().any().any() or not frame.path.is_unique
            or set(frame.split) != {'exploration', 'validation'}
            or set(frame.label) != {'real', 'fake'}):
        raise ValueError('Invalid Phase 1 manifest')
    counts = frame.groupby(['split', 'generator', 'label']).size()
    if len(counts) != 4 * frame.generator.nunique():
        raise ValueError('Each generator needs real and fake images in both splits')
    print(counts.unstack().to_string(), flush=True)
    values = np.empty((len(frame), 4), dtype=np.float64)
    seen = np.zeros(len(frame), dtype=bool)
    paths = sorted((root/'features').glob('*.npz'))
    progress = Progress('Cached CLS', len(frame), 'images')
    done = 0
    # Group the original eight-image shards without loading all CLS at once.
    for start in range(0, len(paths), 16):
        indices, batches = [], []
        for path in paths[start:start+16]:
            with np.load(path, allow_pickle=False) as data:
                idx, cls = data['indices'], data['cls']
            if (idx.ndim != 1 or idx.dtype.kind not in 'iu' or not len(idx)
                    or idx.min() < 0 or idx.max() >= len(frame)
                    or len(np.unique(idx)) != len(idx) or seen[idx].any()
                    or cls.shape != (len(idx), 24, 1024) or cls.dtype != np.float32
                    or not np.isfinite(cls).all()):
                raise ValueError(f'Invalid or duplicated CLS shard: {path}')
            seen[idx] = True
            indices.append(idx)
            batches.append(cls)
        ids = np.concatenate(indices)
        values[ids] = measure(torch.from_numpy(np.concatenate(batches)).to(device))
        done += len(ids)
        progress.update(done)
    if not seen.all():
        raise ValueError(f'Missing {len(frame)-done} CLS rows under {root}/features')
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite CLS statistics')
    frame[FEATURES] = values
    return frame


def score(frame):
    exploration = frame.split == 'exploration'
    fit = frame.loc[exploration, FEATURES]
    mu, sd = fit.mean(), fit.std(ddof=1)
    if not (sd > 0).all():
        raise ValueError('Constant exploration feature')
    z = (frame[FEATURES] - mu) / sd
    scores = pd.DataFrame({k: -(z[a] + z[b]) / 2 for k, (a, b) in PAIRS.items()})
    # Same lower-is-fake direction for each individual baseline in every group.
    for feature in FEATURES:
        scores['minus_' + feature] = -frame[feature]
    real = scores[exploration & (frame.label == 'real')]
    cuts = real.quantile([.95, .99], interpolation='higher')
    return scores, cuts, mu, sd


def evaluate(frame, scores, cuts):
    rows = []
    for split, part in frame.groupby('split'):
        for group, data in [('all', part), *part.groupby('generator')]:
            fake = (data.label == 'fake').to_numpy()
            for key in scores:
                s = scores.loc[data.index, key].to_numpy()
                row = dict(split=split, generator=group, score=key, real_n=int((~fake).sum()),
                           fake_n=int(fake.sum()), auroc=roc_auc_score(fake, s))
                for target, cut in zip(['5', '1'], cuts[key]):
                    detected = s > cut
                    row['fpr' + target] = detected[~fake].mean()
                    row['tpr' + target] = detected[fake].mean()
                rows.append(row)
    return pd.DataFrame(rows)


def paired_intervals(scores, fake, repeats):
    """Label-stratified bootstrap on validation images, with half credit for ties."""
    rng = np.random.default_rng(42)
    nr, nf = int((~fake).sum()), int(fake.sum())
    ranks = [np.unique(scores[k], return_inverse=True)[1].reshape(-1) for k in PAIRS]
    groups = [(r[~fake], r[fake]) for r in ranks]
    samples = np.empty((repeats, len(PAIRS)))
    progress = Progress('Validation bootstrap', repeats, 'repeats')
    for i in range(repeats):
        ir, jf = rng.integers(nr, size=nr), rng.integers(nf, size=nf)
        for j, (real_rank, fake_rank) in enumerate(groups):
            real_counts = np.bincount(real_rank[ir], minlength=nr+nf)
            wins = real_counts.cumsum() - .5 * real_counts
            samples[i, j] = wins[fake_rank[jf]].mean() / nr
        progress.update(i+1)
    diff = samples - samples[:, [list(PAIRS).index('C')]]
    bounds = np.quantile(np.hstack([samples, diff]), [.025, .975], axis=0).T
    return pd.DataFrame(np.hstack(np.split(bounds, 2)), index=list(PAIRS),
                        columns=['auc_lo', 'auc_hi', 'diff_C_lo', 'diff_C_hi'])


def plot(scores, fake, by_generator, path):
    fig, (ax, heat) = plt.subplots(1, 2, figsize=(13, 5.6), layout='constrained')
    for k, (a, b) in PAIRS.items():
        fpr, tpr, _ = roc_curve(fake, scores[k])
        ax.plot(fpr, tpr, label=f'{k}   {a} + {b}', lw=2)
    ax.plot([0, 1], [0, 1], '--', color='gray', lw=1)
    ax.set(xlabel='False positive rate', ylabel='True positive rate', title='Validation ROC')
    ax.legend(fontsize=9)
    grid = by_generator[list(PAIRS)]
    heat.imshow(grid, cmap='Blues', vmin=0, vmax=1, aspect='auto')
    heat.set_xticks(range(4), list(PAIRS))
    heat.set_yticks(range(len(grid)), grid.index)
    heat.set_title('Validation AUROC by generator')
    for (i, j), value in np.ndenumerate(grid.to_numpy()):
        heat.text(j, i, f'{value:.4f}', ha='center', va='center',
                  color='white' if value > .6 else 'black')
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('outputs/phase1'))
    parser.add_argument('--device', choices=['cuda:0', 'cpu'], default='cuda:0')
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    out = args.run.parent / (args.run.name + '_combinations')
    out.mkdir(parents=True, exist_ok=True)
    marker = out/'complete.json'
    marker.unlink(missing_ok=True)
    frame = read_cache(args.run, args.device)
    scores, cuts, mu, sd = score(frame)
    results = evaluate(frame, scores, cuts)
    overall = results[results.generator == 'all'].pivot(index='score', columns='split', values='auroc')
    groups = results[results.generator != 'all']
    overall['macro_validation'] = groups[groups.split == 'validation'].groupby('score').auroc.mean()
    print(overall.round(6).to_string(), flush=True)
    if len(frame) == 100000:
        if abs(overall.loc['C', 'validation'] - .9203202211) > .0001:
            raise ValueError('C differs from the original Phase 1 validation AUROC. Check cache and split.')
        print('C verified against Phase 1 (tolerance 0.0001)', flush=True)
    val = frame.split == 'validation'
    fake = (frame.loc[val, 'label'] == 'fake').to_numpy()
    summary = overall.loc[list(PAIRS)].copy()
    summary['diff_C'] = summary.validation - summary.loc['C', 'validation']
    summary = summary.join(paired_intervals(scores[val], fake, 1000))
    operating = results[(results.split == 'validation') & (results.generator == 'all')]
    summary = summary.join(operating.set_index('score')[['fpr5', 'tpr5', 'fpr1', 'tpr1']])
    summary.to_csv(out/'summary.csv')
    results.to_csv(out/'by_generator.csv', index=False)
    pd.concat([frame, scores[list(PAIRS)]], axis=1).to_csv(out/'per_image.csv', index_label='manifest_index')
    grid = groups[groups.split == 'validation'].pivot(index='generator', columns='score', values='auroc')
    plot(scores[val], fake, grid, out/'comparison.png')
    config = dict(source=str(args.run.resolve()), images=len(frame), device=args.device,
                  pairs=PAIRS, mean=mu.to_dict(), sample_std=sd.to_dict(),
                  exploration_real_thresholds=cuts.to_dict(), bootstrap=1000, seed=42)
    marker.write_text(json.dumps(config, indent=2), encoding='utf-8')
    print(summary.round(5).to_string())
    print(f'Complete: {out}')


if __name__ == '__main__':
    main()
