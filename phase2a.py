"""Analyze Angular CLS updates using the saved Phase 1 cache."""
import argparse
import json
import os
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = '0'
# Thousands of tiny eigendecompositions are faster without BLAS thread fan-out.
for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[variable] = '1'

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

from progress import Progress
from spectral import normalize


N = 23
ROWS = np.arange(N)
NEIGHBORS = np.arange(N - 1)
PAIR_I, PAIR_J = np.triu_indices(N, 1)
ABLATIONS = {f'drop_{i+1:02d}': ROWS[ROWS != i] for i in ROWS}
ABLATIONS.update({
    'drop_early': ROWS[8:], 'drop_middle': ROWS[(ROWS < 8) | (ROWS >= 16)],
    'drop_late': ROWS[:16], 'drop_last2': ROWS[:-2],
    'early_only': ROWS[:8], 'middle_only': ROWS[8:16], 'late_only': ROWS[16:],
})
PRIMARY = ['angular_adj', 'angular_rank', 'pc1_energy', 'pc1_adj',
           'residual_adj', 'pc1_flip_rate', 'pc1_negative_adj', 'adj_negative_rate',
           'pc1_gap', 'pc1_flip_rate_strong', 'pc1_strong_pair_fraction']


@torch.inference_mode()
def to_gram(updates):
    return (updates @ updates.transpose(1, 2)).cpu().numpy()


def core(g):
    """PC1 coordinates follow from G = U diag(lambda) U^T.

    All reported quantities are invariant to the global sign of PC1.
    """
    g = g.astype(np.float64, copy=False)
    eigenvalues, eigenvectors = np.linalg.eigh(g)
    eigenvalues = np.maximum(eigenvalues, 0)
    eigenvalues = eigenvalues[:, ::-1]
    eigenvectors = eigenvectors[:, :, ::-1]
    energy = eigenvalues / eigenvalues.sum(1, keepdims=True)
    a = eigenvectors[:, :, 0] * np.sqrt(eigenvalues[:, :1])
    adj = g[:, NEIGHBORS, NEIGHBORS + 1]
    pc1_adj = a[:, :-1] * a[:, 1:]
    residual_adj = adj - pc1_adj
    strong = (np.abs(a[:, :-1]) >= .1) & (np.abs(a[:, 1:]) >= .1)
    strong_count = strong.sum(1)
    stats = {
        'angular_adj': adj.mean(1),
        'angular_rank': np.trace(g, axis1=1, axis2=2) / eigenvalues[:, 0],
        'pc1_energy': energy[:, 0],
        'pc1_gap': (eigenvalues[:, 0] - eigenvalues[:, 1]) / eigenvalues[:, 0],
        'pc1_adj': pc1_adj.mean(1),
        'residual_adj': residual_adj.mean(1),
        'pc1_flip_rate': (pc1_adj < 0).mean(1),
        'pc1_negative_adj': np.minimum(pc1_adj, 0).mean(1),
        'pc1_positive_adj': np.maximum(pc1_adj, 0).mean(1),
        'pc1_flip_rate_strong': np.divide(((pc1_adj < 0) & strong).sum(1), strong_count,
                                         out=np.full(len(g), np.nan), where=strong_count > 0),
        'pc1_strong_pair_fraction': strong.mean(1),
        'adj_negative_rate': (adj < 0).mean(1),
        'adj_abs': np.abs(adj).mean(1),
        'adj_std': adj.std(1),
        'adj_min': adj.min(1),
    }
    depth = {
        'adjacent': adj, 'adjacent_absolute': np.abs(adj),
        'adjacent_negative': (adj < 0).astype(float),
        'pc1_projection_squared': a ** 2, 'pc1_adjacent': pc1_adj,
        'pc1_flip': (pc1_adj < 0).astype(float), 'residual_adjacent': residual_adj,
        'spectrum_energy': energy,
    }
    return stats, depth, eigenvalues, eigenvectors


def measure(g):
    stats, depth, eigenvalues, eigenvectors = core(g)
    for name, matrix in [('signed', g), ('absolute', np.abs(g)), ('squared', g**2)]:
        depth[f'lag_{name}'] = np.column_stack([
            matrix.diagonal(k, axis1=1, axis2=2).mean(1) for k in range(1, N)
        ])
    # Removing an eigencomponent leaves raw (not renormalized) residual rows.
    residual = depth['adjacent'].copy()
    for k in range(1, 4):
        a = eigenvectors[:, :, k - 1] * np.sqrt(eigenvalues[:, k - 1:k])
        residual -= a[:, :-1] * a[:, 1:]
        stats[f'remove_pc{k}_adj'] = residual.mean(1)
        stats[f'remove_pc{k}_rank'] = eigenvalues[:, k:].sum(1) / eigenvalues[:, k]
        depth[f'remove_pc{k}_adjacent'] = residual.copy()

    # Leave one update out of the eigenspace before projecting it onto PC1.
    # Reuse those same eigendecompositions for the single-block ablations.
    heldout = np.empty((len(g), N))
    for name, keep in ABLATIONS.items():
        sub = g[:, keep][:, :, keep].astype(np.float64)
        adjacent = np.diff(keep) == 1
        # Average only originally neighboring pairs; never bridge a removed row.
        stats[f'{name}_adj'] = sub.diagonal(1, axis1=1, axis2=2)[:, adjacent].mean(1)
        if name.startswith('drop_') and name[5:].isdigit():
            values, vectors = np.linalg.eigh(sub)
            lmax = values[:, -1]
            i = int(name[5:]) - 1
            heldout[:, i] = (g[:, i, keep] * vectors[:, :, -1]).sum(1) ** 2 / lmax
        else:
            lmax = np.linalg.eigvalsh(sub)[:, -1]
        stats[f'{name}_rank'] = np.trace(sub, axis1=1, axis2=2) / lmax
    depth['loo_pc1_projection_squared'] = heldout
    stats['loo_pc1_energy'] = heldout.mean(1)
    stats['pc1_self_inclusion_gap'] = stats['pc1_energy'] - stats['loo_pc1_energy']
    # Directly verify the decomposition on every image.
    np.testing.assert_allclose(stats['angular_adj'], stats['pc1_adj'] + stats['residual_adj'],
                               atol=1e-10)
    return stats, depth


def read_cache(root, frame, selected, device):
    """Stream CLS shards once; retain Gram matrices and only the sampled updates."""
    n = len(frame)
    grams = np.empty((n, N, N), dtype=np.float32)
    sample = np.empty((len(selected), N, 1024), dtype=np.float32)
    slots = np.full(n, -1, dtype=int)
    slots[selected] = np.arange(len(selected))
    seen = np.zeros(n, dtype=bool)
    paths = sorted((root/'features').glob('*.npz'))
    progress = Progress('CLS cache / Gram', n, 'images')
    done = 0
    for start in range(0, len(paths), 16):
        ids, chunks = [], []
        for path in paths[start:start+16]:
            with np.load(path, allow_pickle=False) as data:
                idx, cls = data['indices'], data['cls']
            if (idx.ndim != 1 or idx.dtype.kind not in 'iu' or not len(idx)
                    or idx.min() < 0 or idx.max() >= n or len(np.unique(idx)) != len(idx)
                    or seen[idx].any() or cls.shape != (len(idx), 24, 1024)
                    or cls.dtype != np.float32 or not np.isfinite(cls).all()):
                raise ValueError(f'Invalid or duplicated CLS shard: {path}')
            seen[idx] = True
            ids.append(idx)
            chunks.append(cls)
        idx = np.concatenate(ids)
        cls = torch.from_numpy(np.concatenate(chunks)).to(device)
        updates = normalize(normalize(cls).diff(dim=1))
        grams[idx] = to_gram(updates)
        local = slots[idx]
        mask = local >= 0
        if mask.any():
            sample[local[mask]] = updates[torch.as_tensor(mask, device=device)].cpu().numpy()
        done += len(idx)
        progress.update(done)
    if not seen.all():
        raise ValueError(f'Missing {n - done} CLS rows')
    if not np.isfinite(grams).all():
        raise ValueError('Nonfinite Gram matrix')
    np.testing.assert_allclose(grams.diagonal(axis1=1, axis2=2), 1, atol=2e-5)
    return grams, sample


def measure_all(grams):
    stats, depths = {}, {}
    progress = Progress('Spectral / block ablation / leave-one-out', len(grams), 'images')
    for start in range(0, len(grams), 256):
        end = min(start + 256, len(grams))
        values, positions = measure(grams[start:end])
        for store, data in [(stats, values), (depths, positions)]:
            for name, value in data.items():
                if name not in store:
                    store[name] = np.empty((len(grams), *value.shape[1:]), dtype=np.float32)
                store[name][start:end] = value
        progress.update(end)
    return pd.DataFrame(stats), depths


def groups(frame):
    for split, part in frame.groupby('split'):
        yield split, 'all', part.index.to_numpy()
        for generator, group in part.groupby('generator'):
            yield split, generator, group.index.to_numpy()


def auc_columns(real, fake):
    combined = np.concatenate([real, fake], axis=0)
    ranks = rankdata(combined, axis=0, nan_policy='omit')
    nr, nf = np.isfinite(real).sum(0), np.isfinite(fake).sum(0)
    return np.divide(np.nansum(ranks[len(real):], axis=0) - nf*(nf+1)/2, nr*nf,
                     out=np.full_like(nr, np.nan, dtype=float), where=nr*nf > 0)


def describe(real, fake):
    # NaNs are possible only for the conditioned flip rate when no strong pair exists.
    rm, fm = np.nanmean(real, axis=0), np.nanmean(fake, axis=0)
    rs, fs = np.nanstd(real, axis=0, ddof=1), np.nanstd(fake, axis=0, ddof=1)
    return np.column_stack([rm, fm, fm-rm, rs, fs, auc_columns(real, fake),
                            np.isfinite(real).sum(0), np.isfinite(fake).sum(0)])


STAT_COLUMNS = ['real_mean', 'fake_mean', 'fake_minus_real', 'real_sd', 'fake_sd',
                'raw_auroc', 'real_n', 'fake_n']


def summaries(frame, arrays, coordinates, description):
    tables = []
    progress = Progress(description, sum(1 for _ in groups(frame)), 'groups')
    pos = frame.label.to_numpy() == 'fake'
    for index, (split, generator, ids) in enumerate(groups(frame), 1):
        for name, values in arrays.items():
            # Rank small column batches to keep peak RAM bounded.
            values = values.reshape(len(frame), -1)
            for start in range(0, values.shape[1], 24):
                end = min(start + 24, values.shape[1])
                real = values[ids[~pos[ids]], start:end]
                fake = values[ids[pos[ids]], start:end]
                table = pd.DataFrame(describe(real, fake), columns=STAT_COLUMNS)
                table.insert(0, 'position', coordinates[name][start:end])
                table.insert(0, 'metric', name)
                table.insert(0, 'generator', generator)
                table.insert(0, 'split', split)
                tables.append(table)
        progress.update(index)
    return pd.concat(tables, ignore_index=True)


def score_all(frame, metrics):
    fit = metrics.loc[frame.split == 'exploration'].astype(np.float64)
    mean, sd = fit.mean(), fit.std(ddof=1)
    z = (metrics - mean) / sd.replace(0, np.nan)
    prefixes = ['angular', *ABLATIONS, 'remove_pc1', 'remove_pc2', 'remove_pc3']
    scores = pd.DataFrame({('B' if name == 'angular' else name):
                           -(z[f'{name}_adj'] + z[f'{name}_rank']) / 2
                           for name in prefixes})
    scores = scores.dropna(axis=1)
    if 'B' not in scores:
        raise ValueError('Constant Angular feature in exploration')
    scores['adj_only'] = -z.angular_adj
    scores['rank_only'] = -z.angular_rank
    thresholds = scores.loc[(frame.split == 'exploration') & (frame.label == 'real')].quantile(
        [.95, .99], interpolation='higher')
    rows = []
    for split, generator, ids in groups(frame):
        fake = frame.loc[ids, 'label'].to_numpy() == 'fake'
        values = scores.loc[ids].to_numpy()
        table = pd.DataFrame({'score': scores.columns,
                              'auroc': auc_columns(values[~fake], values[fake])})
        for target, cut in zip(['5', '1'], thresholds.to_numpy()):
            detected = values > cut
            table[f'fpr{target}'] = detected[~fake].mean(0)
            table[f'tpr{target}'] = detected[fake].mean(0)
        table['split'], table['generator'] = split, generator
        table['delta_auc_B'] = table.auroc - table.loc[table.score == 'B', 'auroc'].iloc[0]
        rows.append(table)
    return scores, pd.concat(rows, ignore_index=True), mean, sd, thresholds


def mean_intervals(frame, metrics, repeats, seed):
    """Paired image bootstrap; pooled estimates preserve each generator/label count."""
    rng = np.random.default_rng(seed)
    columns = [c for c in PRIMARY if c != 'pc1_flip_rate_strong']
    values = metrics[columns].to_numpy(dtype=float)
    records = []
    progress = Progress('Mean difference bootstrap', sum(1 for _ in groups(frame)), 'groups')
    for step, (split, generator, ids) in enumerate(groups(frame), 1):
        part = frame.loc[ids]
        chunks = [(label, sub.index.to_numpy()) for (_, label), sub in
                  part.groupby(['generator', 'label'])]
        sign = part.label.to_numpy() == 'fake'
        nr, nf = (~sign).sum(), sign.sum()
        actual = values[ids[sign]].mean(0) - values[ids[~sign]].mean(0)
        boot = np.zeros((repeats, len(columns)))
        for label, idx in chunks:
            data = values[idx]
            weight = 1/nf if label == 'fake' else -1/nr
            for j in range(repeats):
                boot[j] += weight * data[rng.integers(len(idx), size=len(idx))].sum(0)
        lo, hi = np.quantile(boot, [.025, .975], axis=0)
        records.extend(zip([split]*len(columns), [generator]*len(columns),
                           columns, actual, lo, hi))
        progress.update(step)
    return pd.DataFrame(records, columns=['split', 'generator', 'metric',
                                          'fake_minus_real', 'lo95', 'hi95'])


def shuffle_experiment(frame, selected, sample, metrics, mean, sd, repeats, seed, device):
    """Same sampled images for two distinct nulls and the original baseline.

    Order null permutes rows within each Gram. Cross-image null preserves depth
    and each label/generator/split marginal with distinct source images per row.
    B uses the original, fixed exploration standardization in all conditions.
    """
    rng = np.random.default_rng(seed)
    subset = frame.loc[selected].reset_index(drop=True)
    names = PRIMARY + ['B']
    original = metrics.loc[selected, PRIMARY].to_numpy(dtype=np.float32)
    def combine(values):
        i, j = names.index('angular_adj'), names.index('angular_rank')
        b = -((values[:, i] - mean.angular_adj)/sd.angular_adj
              + (values[:, j] - mean.angular_rank)/sd.angular_rank)/2
        return np.column_stack([values, b])
    original = combine(original)
    all_records = []
    progress = Progress('Angular shuffle (both nulls)', len(subset.groupby(
        ['split', 'generator', 'label'])) * repeats, 'group repeats')
    summary_progress = Progress('Shuffle statistics', sum(1 for _ in groups(subset)) *
                                (1 + 2*repeats), 'evaluations')
    done = 0
    summarized = 0
    for split, part in subset.groupby('split'):
        # Keep only reduced statistics for this split; discard synthetic updates/Grams.
        idx = part.index.to_numpy()
        slots = np.full(len(subset), -1, dtype=int)
        slots[idx] = np.arange(len(idx))
        null = np.empty((2, repeats, len(idx), len(names)), dtype=np.float32)
        for (generator, label), group in part.groupby(['generator', 'label']):
            ids = group.index.to_numpy()
            n = len(ids)
            updates = torch.from_numpy(sample[ids]).to(device)
            gram = to_gram(updates)
            for repeat in range(repeats):
                order = rng.random((n, N)).argsort(axis=1)
                shuffled = gram[np.arange(n)[:, None, None], order[:, :, None], order[:, None, :]]
                values, _, _, _ = core(shuffled)
                np.testing.assert_allclose(values['angular_rank'],
                                           original[ids, names.index('angular_rank')], atol=2e-5)
                null[0, repeat, slots[ids]] = combine(np.column_stack([values[k] for k in PRIMARY]))
                perm = rng.permutation(n)
                shifts = rng.choice(n, N, replace=False)
                source = perm[(np.arange(n)[:, None] + shifts) % n]
                cross_stats = []
                for start in range(0, n, 256):
                    src = torch.as_tensor(source[start:start+256], device=device)
                    synthetic = updates[src, torch.arange(N, device=device)]
                    values, _, _, _ = core(to_gram(synthetic))
                    cross_stats.append(np.column_stack([values[k] for k in PRIMARY]))
                null[1, repeat, slots[ids]] = combine(np.concatenate(cross_stats))
                done += 1
                progress.update(done)
            print(f'  Shuffle complete: {split}/{generator}/{label}', flush=True)
        for generator, group in [('all', part), *part.groupby('generator')]:
            ids = group.index.to_numpy()
            pos = group.label.to_numpy() == 'fake'
            for mode, data in [('original', original[idx][None]), ('order', null[0]),
                               ('cross_image', null[1])]:
                for repeat, values in enumerate(data):
                    values = values[slots[ids]]
                    table = pd.DataFrame(describe(values[~pos], values[pos]), columns=STAT_COLUMNS)
                    table['split'], table['generator'], table['mode'] = split, generator, mode
                    table['repeat'] = repeat
                    table['metric'] = names
                    all_records.append(table)
                    summarized += 1
                    summary_progress.update(summarized)
    records = pd.concat(all_records, ignore_index=True)
    keys = ['split', 'generator', 'metric']
    original_rows = records[records['mode'] == 'original'][keys+STAT_COLUMNS].set_index(keys)
    null_rows = records[records['mode'] != 'original']
    summary = null_rows.groupby(keys+['mode']).agg(
        shuffle_real_mean=('real_mean', 'mean'), shuffle_fake_mean=('fake_mean', 'mean'),
        shuffle_gap=('fake_minus_real', 'mean'), shuffle_gap_lo=('fake_minus_real', lambda s: s.quantile(.025)),
        shuffle_gap_hi=('fake_minus_real', lambda s: s.quantile(.975)),
        shuffle_auc=('raw_auroc', 'mean'), shuffle_auc_lo=('raw_auroc', lambda s: s.quantile(.025)),
        shuffle_auc_hi=('raw_auroc', lambda s: s.quantile(.975))).reset_index()
    summary = summary.join(original_rows, on=keys)
    summary['gap_change'] = summary.shuffle_gap - summary.fake_minus_real
    summary['auc_change'] = summary.shuffle_auc - summary.raw_auroc
    return records, summary


def plots(out, gram, depth, scores, shuffle, frame, metrics, mean, sd):
    figures = out/'figures'
    figures.mkdir(exist_ok=True)
    val = frame.split == 'validation'
    sub = frame[val]
    z = (metrics.loc[val, ['angular_adj', 'angular_rank']] -
         mean[['angular_adj', 'angular_rank']]) / sd[['angular_adj', 'angular_rank']]
    fig, ax = plt.subplots(figsize=(6.5, 5), layout='constrained')
    for label, color in [('real', 'tab:blue'), ('fake', 'tab:orange')]:
        a = z.loc[sub.label == label]
        ax.scatter(a.angular_adj, a.angular_rank, s=3, alpha=.12, label=label, color=color,
                   rasterized=True)
    ax.legend()
    ax.set(xlabel='Angular adjacent (exploration z)', ylabel='Angular stable rank (exploration z)',
           title='Validation: local vs global')
    fig.savefig(figures/'joint.png', dpi=150)
    plt.close(fig)
    # Gram differences, in original update order.
    diff = gram[(gram.split == 'validation') & (gram.generator == 'all')]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout='constrained')
    for ax, name in zip(axes, ['gram_signed', 'gram_squared']):
        matrix = np.zeros((N, N))
        matrix[PAIR_I, PAIR_J] = diff.loc[diff.metric == name, 'fake_minus_real']
        matrix += matrix.T
        vmax = max(np.abs(matrix).max(), 1e-8)
        image = ax.imshow(matrix, cmap='coolwarm', vmin=-vmax, vmax=vmax)
        ax.set(title=f'{name}: fake - real', xlabel='Update', ylabel='Update',
               xticks=[0, 7, 15, 22], xticklabels=[1, 8, 16, 23],
               yticks=[0, 7, 15, 22], yticklabels=[1, 8, 16, 23])
        fig.colorbar(image, ax=ax, shrink=.8)
    fig.savefig(figures/'gram.png', dpi=150)
    plt.close(fig)
    d = depth[(depth.split == 'validation') & (depth.generator == 'all')]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout='constrained')
    for ax, names in zip(axes.flat, [['adjacent'], ['pc1_adjacent', 'residual_adjacent'],
                                    ['pc1_projection_squared', 'loo_pc1_projection_squared'],
                                    ['pc1_flip', 'adjacent_negative']]):
        for name in names:
            part = d[d.metric == name]
            ax.plot(part.position.astype(int), part.fake_minus_real, marker='.', label=name)
        ax.axhline(0, color='gray', lw=1)
        ax.set(xlabel='Update or adjacent pair start', ylabel='Fake - Real')
        ax.legend(fontsize=8)
    fig.savefig(figures/'depth.png', dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4), layout='constrained')
    for name in ['lag_signed', 'lag_absolute', 'lag_squared']:
        part = d[d.metric == name]
        ax.plot(part.position.astype(int), part.fake_minus_real, marker='.', label=name)
    ax.axhline(0, color='gray', lw=1)
    ax.set(xlabel='Lag between updates', ylabel='Fake - Real', xticks=range(1, N))
    ax.legend()
    fig.savefig(figures/'lag.png', dpi=150)
    plt.close(fig)
    s = scores[(scores.split == 'validation') & (scores.generator == 'all')]
    drops = s[s.score.str.fullmatch('drop_[0-9]{2}')]
    baseline = s.loc[s.score == 'B', 'auroc'].iloc[0]
    fig, ax = plt.subplots(figsize=(10, 4), layout='constrained')
    ax.bar(np.arange(1, N+1), drops.set_index('score').loc[
        [f'drop_{i:02d}' for i in range(1, N+1)], 'auroc']-baseline)
    ax.axhline(0, color='gray', lw=1)
    ax.set(xlabel='Removed update', ylabel='AUROC change vs B', xticks=range(1, N+1),
           title=f'Leave-one-update-out (B = {baseline:.5f})')
    fig.savefig(figures/'ablation.png', dpi=150)
    plt.close(fig)
    sh = shuffle[(shuffle.split == 'validation') & (shuffle.generator == 'all')]
    sh = sh[sh.metric.isin(['angular_adj', 'angular_rank', 'pc1_adj', 'residual_adj', 'B'])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), layout='constrained')
    for ax, metric in zip(axes, ['fake_minus_real', 'raw_auroc']):
        original = sh[sh['mode'] == 'order'].set_index('metric')[metric]
        order = sh[sh['mode'] == 'order'].set_index('metric')[
            'shuffle_gap' if metric == 'fake_minus_real' else 'shuffle_auc']
        cross = sh[sh['mode'] == 'cross_image'].set_index('metric')[
            'shuffle_gap' if metric == 'fake_minus_real' else 'shuffle_auc']
        grid = pd.concat([original.rename('original'), order.rename('order'),
                          cross.rename('cross-image')], axis=1)
        grid.plot.bar(ax=ax, rot=25)
        ax.set(ylabel=metric, xlabel='')
        if metric == 'raw_auroc':
            ax.axhline(.5, color='gray', lw=1)
    fig.savefig(figures/'shuffle.png', dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=Path('outputs/phase1'))
    parser.add_argument('--output', type=Path, default=Path('outputs/phase2a'))
    parser.add_argument('--device', choices=['cuda:0', 'cpu'], default='cuda:0')
    parser.add_argument('--shuffle-samples', type=int, default=512,
                        help='Maximum images per split/generator/label in the paired shuffle study')
    parser.add_argument('--shuffle-repeats', type=int, default=100)
    parser.add_argument('--bootstrap', type=int, default=500)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.shuffle_samples < N or args.shuffle_repeats < 1 or args.bootstrap < 1:
        parser.error('shuffle-samples must be >=23 and repeat counts must be positive')
    if args.run.resolve() == args.output.resolve():
        parser.error('Use a separate output directory from Phase 1 cache')
    torch.set_float32_matmul_precision('highest')
    torch.set_num_threads(1)
    if args.device == 'cuda:0':
        torch.cuda.set_device(0)
        print('GPU:', torch.cuda.get_device_name(0), flush=True)
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    marker = out/'complete.json'
    marker.unlink(missing_ok=True)
    frame = pd.read_csv(args.run/'manifest.csv')
    keys = ['path', 'generator', 'label', 'split']
    if (frame[keys].isna().any().any() or not frame.path.is_unique
            or set(frame.split) != {'exploration', 'validation'}
            or set(frame.label) != {'real', 'fake'}):
        raise ValueError('Invalid Phase 1 manifest')
    counts = frame.groupby(['split', 'generator', 'label']).size()
    if len(counts) != 4*frame.generator.nunique() or counts.min() < N:
        raise ValueError('Each split/generator/label group must have >=23 images')
    print(counts.unstack().to_string(), flush=True)
    rng = np.random.default_rng(args.seed)
    selected = np.concatenate([np.sort(rng.choice(group.index.to_numpy(),
                               min(len(group), args.shuffle_samples), replace=False))
                               for _, group in frame.groupby(['split', 'generator', 'label'])])
    print(f'Shuffle sample: {len(selected):,} images; two nulls x {args.shuffle_repeats} repeats', flush=True)
    grams, sample = read_cache(args.run, frame, selected, args.device)
    metrics, depths = measure_all(grams)
    scores, score_summary, mean, sd, cuts = score_all(frame, metrics)
    # The earlier four-combination result is an optional independent cache check.
    reference_path = args.run.parent/(args.run.name + '_combinations')/'per_image.csv'
    if reference_path.exists():
        reference = pd.read_csv(reference_path, usecols=['manifest_index', *keys, 'B'])
        reference = reference.set_index('manifest_index').sort_index()
        if len(reference) == len(frame) and reference[keys].equals(frame[keys]):
            np.testing.assert_allclose(scores.B, reference.B, atol=1e-4, rtol=0)
            print('B scores verified against Phase 1 combinations.', flush=True)
        else:
            print('Phase 1 combinations manifest differs; comparison skipped.', flush=True)
    display = score_summary[(score_summary.split == 'validation') & (score_summary.generator == 'all')]
    print(display[['score', 'auroc', 'delta_auc_B']].to_string(index=False), flush=True)
    score_summary.to_csv(out/'score_summary.csv', index=False)
    core_columns = [c for c in metrics if not any(c.startswith(p+'_') for p in ABLATIONS)]
    pd.concat([frame, metrics[core_columns], scores[['B']]], axis=1).to_csv(
        out/'per_image.csv.gz', index_label='manifest_index', compression='gzip')
    scalar = summaries(frame, {'scalar': metrics.to_numpy()}, {'scalar': metrics.columns},
                       'Scalar summary')
    scalar.to_csv(out/'scalar_summary.csv', index=False)
    print(scalar.loc[(scalar.split == 'validation') & (scalar.generator == 'all') &
                     scalar.position.isin(PRIMARY), ['position', 'real_mean', 'fake_mean',
                                                     'fake_minus_real', 'raw_auroc']].to_string(index=False),
          flush=True)
    depth_summary = summaries(frame, depths, {k: np.arange(1, v.shape[1]+1) for k, v in depths.items()},
                              'Depth summary')
    depth_summary.to_csv(out/'depth_summary.csv', index=False)
    del depths
    gram_arrays = {'gram_signed': grams[:, PAIR_I, PAIR_J]}
    gram_arrays['gram_squared'] = gram_arrays['gram_signed']**2
    coordinates = [f'{i+1},{j+1}' for i, j in zip(PAIR_I, PAIR_J)]
    gram_summary = summaries(frame, gram_arrays, {k: coordinates for k in gram_arrays}, 'Gram summary')
    gram_summary.to_csv(out/'gram_summary.csv', index=False)
    del grams, gram_arrays
    mean_intervals(frame, metrics, args.bootstrap, args.seed).to_csv(out/'bootstrap.csv', index=False)
    records, shuffle_summary = shuffle_experiment(frame, selected, sample, metrics, mean, sd,
                                                  args.shuffle_repeats, args.seed+1, args.device)
    records.to_csv(out/'shuffle_repeats.csv.gz', index=False, compression='gzip')
    shuffle_summary.to_csv(out/'shuffle_summary.csv', index=False)
    print(shuffle_summary.loc[(shuffle_summary.split == 'validation') &
                              (shuffle_summary.generator == 'all') &
                              shuffle_summary.metric.isin(['B', 'angular_adj', 'angular_rank',
                                                           'pc1_adj', 'residual_adj']),
                              ['mode', 'metric', 'fake_minus_real', 'shuffle_gap',
                               'raw_auroc', 'shuffle_auc']].to_string(index=False), flush=True)
    frame.loc[selected, keys].to_csv(out/'shuffle_sample.csv', index_label='manifest_index')
    print('Saving figures and completion metadata...', flush=True)
    plots(out, gram_summary, depth_summary, score_summary, shuffle_summary, frame, metrics, mean, sd)
    config = dict(source=str(args.run.resolve()), images=len(frame), device=args.device,
                  split_counts=frame.groupby('split').size().to_dict(), seed=args.seed,
                  shuffle_sample_count=len(selected), shuffle_samples_per_group=args.shuffle_samples,
                  shuffle_repeats=args.shuffle_repeats, bootstrap=args.bootstrap,
                  baseline_B_validation_auc=float(display.loc[display.score == 'B', 'auroc'].iloc[0]),
                  pc1_strong_threshold=.1,
                  mean=mean.dropna().to_dict(), sample_std=sd.dropna().to_dict(),
                  exploration_real_thresholds=cuts.to_dict(), score_names=list(scores.columns))
    marker.write_text(json.dumps(config, indent=2, allow_nan=False), encoding='utf-8')
    print(f'Complete: {out}', flush=True)


if __name__ == '__main__':
    main()
