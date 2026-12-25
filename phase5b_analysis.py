"""Paired effect estimates, distortion checks and comparisons with Phase 4A."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from phase5a import write_csv


ADJ = [f'adj_{i:02d}' for i in range(1, 23)]
EIGEN = [f'eigen_{i:02d}' for i in range(1, 24)]
SCALARS = ['angular_rank', 'angular_adj', 'Global', 'Local', 'Ensemble']
DEPTH_METRICS = ['adjacent_early_18', 'adjacent_late_4']


def load_references(root):
    """Use the original/raw angular Gram from Phase 4A, averaged by generator."""
    references = {}
    for dataset, folder, expected in [('GenImage', 'genimage', (8, 8)),
                                      ('Synthbuster', 'original', (1, 9))]:
        path = root / folder / 'depth_spectral.csv'
        frame = pd.read_csv(path)
        raw = frame[(frame.reference == 'original') & (frame['mode'] == 'raw')]
        real, fake = [raw[raw.label == label] for label in ('real', 'fake')]
        if ((len(real), len(fake)) != expected or raw.duplicated(['label', 'generator']).any()
                or not np.isfinite(raw[ADJ].to_numpy()).all()):
            raise ValueError(f'Unexpected Phase 4A raw depth profiles in {path}')
        references[dataset] = (fake[ADJ].mean() - real[ADJ].mean()).to_numpy()
    return references


def intervals(delta, repeats, seed, extra=None):
    """Resample image IDs jointly across the columns of the supplied contrasts."""
    n = len(delta)
    if not n:
        return None
    rng = np.random.default_rng(seed)
    blocks = []
    for start in range(0, repeats, 64):
        draw = rng.multinomial(n, np.full(n, 1 / n), size=min(64, repeats - start))
        mean = draw @ delta / n
        blocks.append(mean if extra is None else np.column_stack((mean, extra(mean))))
    return np.concatenate(blocks)


def similarity(vectors, reference):
    values = np.atleast_2d(vectors)
    norm = np.linalg.norm(values, axis=1)
    norm_ref = np.linalg.norm(reference)
    dot = values @ reference
    cosine = np.divide(dot, norm * norm_ref, out=np.full(len(values), np.nan), where=norm * norm_ref > 0)
    centered = values - values.mean(axis=1, keepdims=True)
    ref_centered = reference - reference.mean()
    den = np.linalg.norm(centered, axis=1) * np.linalg.norm(ref_centered)
    pearson = np.divide(centered @ ref_centered, den, out=np.full(len(values), np.nan), where=den > 0)
    projection = dot / norm_ref**2 if norm_ref else np.full(len(values), np.nan)
    return np.column_stack((cosine, pearson, projection, norm))


def q95(values):
    values = np.asarray(values)
    if np.isfinite(values).any():
        return np.nanquantile(values, [.025, .975])
    return np.array([np.nan, np.nan])


def extract_effects(bases, references, repeats, seed):
    original = bases['original']
    summary, depth, similarities = [], [], []
    for condition, view in bases.items():
        if condition == 'original':
            continue
        diff = view[SCALARS + ADJ].to_numpy(dtype=np.float64) - original[SCALARS + ADJ].to_numpy(dtype=np.float64)
        depth_diff = diff[:, len(SCALARS):]
        scalar = np.column_stack((diff[:, :len(SCALARS)], depth_diff[:, :18].mean(1),
                                  depth_diff[:, 18:].mean(1)))
        directions = np.array([-1, -1, 1, 1, 1, -1, -1])
        wins = (scalar * directions > 0) + .5 * (scalar == 0)
        n_scalar = scalar.shape[1]
        delta = np.column_stack((scalar, wins, depth_diff))

        def similarities_for_draws(mean):
            return np.column_stack([similarity(mean[:, -22:], ref) for ref in references.values()])

        draws = intervals(delta, repeats, seed, similarities_for_draws)
        for i, key in enumerate(SCALARS + DEPTH_METRICS):
            values = scalar[:, i]
            sd = values.std(ddof=1)
            lo, hi = q95(draws[:, i])
            win_lo, win_hi = q95(draws[:, n_scalar + i])
            y = np.repeat([0, 1], len(original))
            auc = (roc_auc_score(y, directions[i] * np.r_[original[key], view[key]])
                   if key in SCALARS else np.nan)
            summary.append(dict(condition=condition, metric=key, n=len(view), mean_delta=values.mean(),
                                median_delta=np.median(values), ci_low=lo, ci_high=hi,
                                paired_dz=values.mean() / sd if sd else np.nan,
                                expected_direction_rate=wins[:, i].mean(), rate_lo=win_lo, rate_hi=win_hi,
                                original_vs_view_auroc=auc))
        for j, key in enumerate(ADJ):
            lo, hi = q95(draws[:, 2 * n_scalar + j])
            depth.append(dict(condition=condition, pair=j + 1, feature=key, delta=depth_diff[:, j].mean(),
                              lower=lo, upper=hi, original=original[key].mean(), transformed=view[key].mean(),
                              **{f'{dataset}_fake_minus_real': ref[j] for dataset, ref in references.items()}))
        for i, (dataset, ref) in enumerate(references.items()):
            values = similarity(depth_diff.mean(0), ref)[0]
            bounds = [q95(draws[:, len(delta[0]) + i*4 + j]) for j in range(4)]
            for metric, value, (lo, hi) in zip(('cosine', 'pearson', 'projection', 'l2'), values, bounds):
                similarities.append(dict(condition=condition, reference=dataset, metric=metric,
                                         estimate=value, ci_low=lo, ci_high=hi,
                                         reference_l2=np.linalg.norm(ref)))
    return pd.DataFrame(summary), pd.DataFrame(depth), pd.DataFrame(similarities)


def match_effects(bases, references, repeats, seed):
    vae = bases['vae']
    original = bases['original']
    records, balance = [], []
    for condition, control in bases.items():
        if not condition.startswith('matched_'):
            continue
        gaps = (control[['psnr', 'ssim_luma', 'hf_fraction']] -
                vae[['psnr', 'ssim_luma', 'hf_fraction']])
        psnr = gaps.psnr.abs().le(1)
        perceptual = gaps.ssim_luma.abs().le(.025)
        frequency = gaps.hf_fraction.abs().le(.005)
        for name, subset in [('all', np.ones(len(vae), bool)), ('psnr_1db', psnr),
                             ('psnr_ssim', psnr & perceptual), ('psnr_hf', psnr & frequency),
                             ('psnr_ssim_hf', psnr & perceptual & frequency)]:
            n = int(np.sum(subset))
            selected = gaps.loc[subset]
            for feature in gaps:
                values = selected[feature]
                balance.append(dict(condition=condition, subset=name, n=n, total=len(vae), metric=feature,
                                    median_signed_gap=values.median() if n else np.nan,
                                    median_absolute_gap=values.abs().median() if n else np.nan,
                                    p90_absolute_gap=values.abs().quantile(.9) if n else np.nan))
            v, c, o = vae.loc[subset], control.loc[subset], original.loc[subset]
            vae_change = v[SCALARS + ADJ].to_numpy() - o[SCALARS + ADJ].to_numpy()
            control_change = c[SCALARS + ADJ].to_numpy() - o[SCALARS + ADJ].to_numpy()
            width = len(SCALARS)

            def matched_similarity(mean):
                vd, cd = mean[:, width:width+22], mean[:, width+22:]
                return np.column_stack([similarity(vd, ref)[:, 0] - similarity(cd, ref)[:, 0]
                                        for ref in references.values()])

            stacked = np.column_stack(((vae_change - control_change)[:, :width],
                                       vae_change[:, width:], control_change[:, width:]))
            draws = intervals(stacked, repeats, seed, matched_similarity) if n >= 2 else None
            for i, key in enumerate(SCALARS):
                vmean = vae_change[:, i].mean() if n else np.nan
                cmean = control_change[:, i].mean() if n else np.nan
                lo, hi = q95(draws[:, i]) if draws is not None else (np.nan, np.nan)
                records.append(dict(condition=condition, subset=name, n=n, metric=key,
                                    vae_delta=vmean, control_delta=cmean, difference=vmean-cmean,
                                    ci_low=lo, ci_high=hi))
            for j, (dataset, reference) in enumerate(references.items()):
                vs = similarity(vae_change[:, width:].mean(0), reference)[0, 0] if n >= 2 else np.nan
                cs = similarity(control_change[:, width:].mean(0), reference)[0, 0] if n >= 2 else np.nan
                lo, hi = q95(draws[:, -len(references) + j]) if draws is not None else (np.nan, np.nan)
                records.append(dict(condition=condition, subset=name, n=n, metric=f'cosine_to_{dataset}',
                                    vae_delta=vs, control_delta=cs, difference=vs-cs, ci_low=lo, ci_high=hi))
    return pd.DataFrame(records), pd.DataFrame(balance)


def plot(effects, depth, output):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    for ax, metric in zip(axes, ('angular_adj', 'angular_rank')):
        q = effects[effects.metric == metric]
        positions = np.arange(len(q))
        lo, hi = q.ci_low.to_numpy(), q.ci_high.to_numpy()
        colors = ['#0f766e' if condition == 'vae' else '#586f85' for condition in q.condition]
        ax.axvline(0, color='#a3abb4', linestyle=':')
        ax.hlines(positions, lo, hi, colors=colors)
        ax.scatter(q.mean_delta, positions, color=colors, zorder=3)
        ax.set(yticks=positions, yticklabels=q.condition,
               xlabel='Mean change from the same original',
               title='Adjacent cosine' if metric == 'angular_adj' else 'Stable rank')
        ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(output / 'paired_effects.png', dpi=155)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 5))
    for condition, color in [('vae', '#0f766e'), ('jpeg85', '#9b4c25'), ('blur1', '#476087'),
                             ('resize256', '#845c91'), ('noise0.02', '#676b44')]:
        q = depth[depth.condition == condition]
        ax.plot(q.pair, q.delta, color=color, label=condition)
        if condition == 'vae':
            ax.fill_between(q.pair, q.lower, q.upper, alpha=.14, color=color)
    vae = depth[depth.condition == 'vae']
    for col in (c for c in vae if c.endswith('_fake_minus_real')):
        ax.plot(vae.pair, vae[col], '--', label=col.replace('_fake_minus_real', ' Fake − Real'), alpha=.8)
    ax.axhline(0, color='grey', linestyle=':')
    ax.set(xlabel='Adjacent-update pair (depth)', ylabel='Change in cosine', xticks=range(1, 23))
    ax.legend(ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(output / 'depth_profiles.png', dpi=155)
    plt.close(fig)


def analyze(frame, references, conditions, output, repeats, seed):
    bases = {c: frame[frame.condition == c].set_index('image_id').sort_index() for c in conditions}
    original = bases['original']
    if len(original) < 2 or any(not rows.index.equals(original.index) for rows in bases.values()):
        raise ValueError('Every view must have the same COCO IDs as the original')
    print('[Analysis] Image-paired effects and Phase 4A depth comparisons', flush=True)
    effects, depth, similarity_table = extract_effects(bases, references, repeats, seed)
    print('[Analysis] Distortion-matched control comparisons', flush=True)
    contrasts, balance = match_effects(bases, references, repeats, seed)
    quality_fields = ['mse', 'psnr', 'ssim_luma', 'hf_fraction']
    quality = frame[['condition', *quality_fields]].groupby('condition')[quality_fields].agg(
        ['mean', 'median', 'min', 'max'])
    quality.columns = [f'{field}_{stat}' for field, stat in quality.columns]
    for name, table in [('paired_effects', effects), ('depth_profiles', depth),
                        ('depth_similarity', similarity_table), ('matched_effects', contrasts),
                        ('matched_quality', balance), ('quality_summary', quality.reset_index())]:
        write_csv(table, output / f'{name}.csv')
    plot(effects, depth, output)
