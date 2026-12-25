"""Distribution, association, matching, paired-view and residual analyses."""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from phase5a import CONDITIONS, SCORES, TARGETS, write_csv


SEED = 42
PRIMARY = ('original', 'jpeg85')
MATCH_FEATURES = {
    'resolution': ('log_short_side', 'log_aspect'),
    'frequency': ('freq_high', 'spectral_slope'),
    'sharpness': ('laplacian_var', 'edge_density'),
    'texture': ('wavelet_mad', 'residual_autocorr'),
    'color': ('mean_luma', 'luma_sd', 'saturation'),
    'combined': ('freq_high', 'gradient_mean', 'wavelet_mad', 'residual_autocorr',
                 'mean_luma', 'luma_sd', 'saturation'),
}
PIXELS = ('freq_low', 'freq_mid', 'freq_high', 'spectral_slope', 'spectral_entropy',
          'laplacian_var', 'gradient_mean', 'edge_density', 'local_contrast',
          'residual_rms', 'wavelet_mad', 'residual_autocorr', 'blocking_8px',
          'mean_luma', 'luma_sd', 'luma_entropy', 'saturation', 'colorfulness')
METADATA = ('original_width', 'original_height', 'log_pixels', 'log_aspect',
            'log_short_side', 'scale_x', 'scale_y', 'is_jpeg', 'bits_per_pixel',
            'jpeg_luma_quant')
FEATURES = (*PIXELS, *METADATA)
OUTCOMES = (*TARGETS, *SCORES)


def groups(frame, pooled=True):
    for (dataset, condition), part in frame.groupby(['dataset', 'condition'], sort=False):
        if pooled:
            yield (dataset, condition, 'all'), part
        real = part[part.label == 'real']
        for generator, fake in part[part.label == 'fake'].groupby('generator'):
            comparison = real[real.generator == generator] if dataset == 'GenImage' else real
            yield (dataset, condition, generator), pd.concat([comparison, fake])


def context(key):
    return dict(zip(('dataset', 'condition', 'generator'), key))


def signed_auc(real, fake):
    if min(len(real), len(fake)) == 0:
        return np.nan
    return roc_auc_score(np.repeat([0, 1], [len(real), len(fake)]), np.r_[real, fake])


def pooled_sd(real, fake):
    """Pool the two group variances separately for each feature column."""
    total = len(real) + len(fake) - 2
    if min(len(real), len(fake)) < 2:
        return np.nan
    real_ss = (len(real) - 1) * real.var(axis=0, ddof=1)
    fake_ss = (len(fake) - 1) * fake.var(axis=0, ddof=1)
    return np.sqrt((real_ss + fake_ss) / total)


def distances(real, fake):
    if min(len(real), len(fake)) < 2:
        return np.full(real.shape[1:], np.nan)
    sd = pooled_sd(real, fake)
    gap = fake.mean(axis=0) - real.mean(axis=0)
    return np.divide(gap, sd, out=np.where(gap == 0, 0., np.copysign(np.inf, gap)),
                     where=sd > 1e-15)


def distributions(evaluation):
    records, comparisons = [], []
    for key, part in groups(evaluation):
        x = part[part.label == 'real']
        y = part[part.label == 'fake']
        for feature in (*FEATURES, *OUTCOMES):
            real = x[feature].dropna().to_numpy()
            fake = y[feature].dropna().to_numpy()
            for label, values in [('real', real), ('fake', fake)]:
                if not len(values):
                    continue
                q1, median, q3 = np.quantile(values, [.25, .5, .75])
                records.append(dict(**context(key), feature=feature, label=label, n=len(values),
                                    mean=values.mean(), sd=values.std(ddof=1) if len(values) > 1 else np.nan,
                                    median=median,
                                    q1=q1, q3=q3))
            if not len(real) or not len(fake):
                continue
            auc = signed_auc(real, fake)
            lo = min(real.min(), fake.min())
            hi = max(real.max(), fake.max())
            bins = np.linspace(lo, hi, 41) if hi > lo else [lo - .5, hi + .5]
            overlap = np.minimum(np.histogram(real, bins)[0] / len(real),
                                 np.histogram(fake, bins)[0] / len(fake)).sum()
            scale = pooled_sd(real, fake)
            comparisons.append(dict(**context(key), feature=feature, real_n=len(real), fake_n=len(fake),
                                    auroc=auc, unsigned_auroc=max(auc, 1 - auc), overlap=overlap,
                                    cohen_d=(fake.mean() - real.mean()) / scale if scale > 0 else np.nan))
    return pd.DataFrame(records), pd.DataFrame(comparisons)


def correlation_rows(part, inputs, outcomes):
    values = part[list(inputs) + list(outcomes)]
    valid = values.notna().to_numpy(dtype=np.int64)
    counts = valid[:, :len(inputs)].T @ valid[:, len(inputs):]
    for method in ('spearman', 'pearson'):
        corr = values.corr(method=method).to_numpy()[:len(inputs), len(inputs):]
        for i, feature in enumerate(inputs):
            for j, outcome in enumerate(outcomes):
                yield dict(feature=feature, outcome=outcome, correlation=method,
                           coefficient=corr[i, j], n=int(counts[i, j]))


def correlations(evaluation):
    records = []
    for key, part in groups(evaluation):
        scopes = [('all', part), *part.groupby('label')]
        if key[-1] == 'all' and part.label.nunique() > 1:
            values = part[[*FEATURES, *OUTCOMES]]
            centered = values - values.groupby([part.label, part.generator]).transform('mean')
            scopes.append(('within_label_generator', centered))
        for label, frame in scopes:
            records.extend(dict(**context(key), scope=label, **row)
                           for row in correlation_rows(frame, FEATURES, OUTCOMES))
    return pd.DataFrame(records)


def select_pairs(real, fake, features, shared_ids):
    if not features:
        pair_indices = []
        for encoding in sorted(set(real.format) & set(fake.format)):
            ri = np.flatnonzero(real.format == encoding)
            fi = np.flatnonzero(fake.format == encoding)
            if shared_ids:
                positions = pd.Series(ri, index=real.iloc[ri].group_id)
                matched = positions.reindex(fake.iloc[fi].group_id)
                keep = matched.notna().to_numpy()
                ri, fi = matched[keep].astype(int).to_numpy(), fi[keep]
            count = min(len(ri), len(fi))
            pair_indices.extend(zip(ri[:count], fi[:count]))
        return tuple(np.asarray(pair_indices, dtype=int).reshape(-1, 2).T)
    r, f = (part[list(features)].to_numpy() for part in (real, fake))
    sd = pooled_sd(r, f)
    if np.any(~np.isfinite(sd)):
        return np.array([], dtype=int), np.array([], dtype=int)
    scale = np.where(sd > 1e-12, sd, 1e-12)
    if shared_ids:
        by_id = pd.Series(np.arange(len(real)), index=real.group_id)
        pos = by_id.reindex(fake.group_id).to_numpy()
        fidx = np.flatnonzero(np.isfinite(pos))
        ridx = pos[fidx].astype(int)
        keep = (np.abs(r[ridx] - f[fidx]) <= .5 * scale).all(axis=1)
        return ridx[keep], fidx[keep]
    r, f = r / scale, f / scale
    candidates = cKDTree(r).query_ball_point(f, .5, p=np.inf)
    counts = np.fromiter(map(len, candidates), dtype=int)
    if not counts.sum():
        return np.array([], dtype=int), np.array([], dtype=int)
    real_indices = np.concatenate([neighbors for neighbors in candidates if len(neighbors)]).astype(int)
    fake_indices = np.repeat(np.arange(len(f)), counts)
    distance = np.linalg.norm(r[real_indices] - f[fake_indices], axis=1)
    used_r, used_f = set(), set()
    pairs = []
    for edge in np.lexsort((fake_indices, real_indices, distance)):
        ri, fi = real_indices[edge], fake_indices[edge]
        if ri not in used_r and fi not in used_f:
            pairs.append((ri, fi))
            used_r.add(ri)
            used_f.add(fi)
            if len(pairs) == min(len(r), len(f)):
                break
    return tuple(np.asarray(pairs, dtype=int).reshape(-1, 2).T)


def paired_intervals(real, fake, repeats, rng):
    """Joint pair bootstrap for AUC, paired win rate and Fake–Real mean gap."""
    n = len(real)
    result = np.full((3, 2), np.nan)
    if n < 2:
        return result
    diff = fake - real
    wins = (diff > 0) + .5 * (diff == 0)
    score = np.r_[real, fake]
    order = np.argsort(score, kind='stable')
    ties = np.r_[0, np.flatnonzero(np.diff(score[order])) + 1]
    labels = order >= n
    draws = []
    for start in range(0, repeats, 32):
        weights = rng.multinomial(n, np.full(n, 1 / n), size=min(32, repeats - start))
        sorted_weight = weights[:, order % n]
        rw = np.add.reduceat(sorted_weight * ~labels, ties, axis=1)
        fw = np.add.reduceat(sorted_weight * labels, ties, axis=1)
        auc = ((rw.cumsum(axis=1) - .5 * rw) * fw).sum(axis=1) / n**2
        draws.append(np.column_stack((auc, (weights @ wins) / n, (weights @ diff) / n)))
    return np.quantile(np.concatenate(draws), [.025, .975], axis=0).T


def matching(evaluation, repeats):
    rng = np.random.default_rng(SEED)
    metrics, balance, pairs = [], [], []
    for key, part in groups(evaluation[evaluation.condition.isin(PRIMARY)], pooled=False):
        real = part[part.label == 'real'].reset_index(drop=True)
        fake = part[part.label == 'fake'].reset_index(drop=True)
        shared = key[0] == 'Synthbuster'
        base_aucs = {score: signed_auc(real[score], fake[score]) for score in SCORES}
        schemes = {**MATCH_FEATURES, 'encoding_format': ()}
        for scheme, features in schemes.items():
            candidates_r, candidates_f = real, fake
            if scheme == 'encoding_format':
                allowed = set(real.format) & set(fake.format)
                candidates_r = real[real.format.isin(allowed)].reset_index(drop=True)
                candidates_f = fake[fake.format.isin(allowed)].reset_index(drop=True)
            ri, fi = select_pairs(candidates_r, candidates_f, features, shared)
            rr, ff = candidates_r.iloc[ri], candidates_f.iloc[fi]
            n = len(rr)
            used = (*features, 'is_jpeg') if scheme == 'encoding_format' else features
            if used and n:
                after = distances(rr[list(used)].to_numpy(), ff[list(used)].to_numpy())
            else:
                after = np.full(len(used), np.nan)
            if n:
                pairs.append(pd.DataFrame(dict(**context(key), matching=scheme,
                                               real_id=rr.sample_id.to_numpy(),
                                               fake_id=ff.sample_id.to_numpy())))
            for feature, value in zip(used, after):
                r, f = (group[feature].to_numpy() for group in (real, fake))
                balance.append(dict(**context(key), matching=scheme, feature=feature,
                                    before_smd=distances(r, f), after_smd=value,
                                    real_min=r.min(), real_max=r.max(), fake_min=f.min(), fake_max=f.max()))
            passed = bool(n >= 30 and np.isfinite(after).all() and (np.abs(after) < .1).all())
            if n:
                if shared:
                    align = real.set_index('group_id').loc[fake.group_id].reset_index()
                    random_draws = [(idx, idx) for idx in
                                    (rng.choice(len(fake), n, replace=False) for _ in range(10))]
                else:
                    align = real
                    random_draws = [(rng.choice(len(real), n, replace=False),
                                     rng.choice(len(fake), n, replace=False)) for _ in range(10)]
            for score in OUTCOMES:
                r, f = rr[score].to_numpy(), ff[score].to_numpy()
                diff = f - r
                wr = np.mean((diff > 0) + .5 * (diff == 0)) if n else np.nan
                auc_ci, wins_ci, gap_ci = paired_intervals(r, f, repeats, rng)
                random = (np.mean([signed_auc(align[score].to_numpy()[i], fake[score].to_numpy()[j])
                                   for i, j in random_draws]) if n and score in SCORES else np.nan)
                metrics.append(dict(**context(key), matching=scheme, score=score, n_pairs=n,
                                    real_n=len(real), fake_n=len(fake), retained=n / min(len(real), len(fake)),
                                    shared_image_id=shared, sufficient_balance=passed,
                                    status='ok' if passed else 'no_overlap' if n == 0 else 'limited_balance',
                                    original_auc=base_aucs.get(score, np.nan),
                                    matched_auc=signed_auc(r, f), auc_lo=auc_ci[0], auc_hi=auc_ci[1],
                                    random_subset_auc=random, paired_win=wr, win_lo=wins_ci[0],
                                    win_hi=wins_ci[1], mean_gap=diff.mean() if n else np.nan,
                                    gap_lo=gap_ci[0], gap_hi=gap_ci[1]))
    pair_table = (pd.concat(pairs, ignore_index=True) if pairs else
                  pd.DataFrame(columns=['dataset', 'condition', 'generator', 'matching', 'real_id', 'fake_id']))
    return pd.DataFrame(metrics), pd.DataFrame(balance), pair_table


def paired_transformations(evaluation):
    columns = [*PIXELS, *OUTCOMES]
    original = evaluation[evaluation.condition == 'original'].set_index('sample_id')
    tables = []
    for condition in CONDITIONS[1:]:
        changed = evaluation[evaluation.condition == condition].set_index('sample_id')
        delta = changed[columns] - original.loc[changed.index, columns]
        tables.append(pd.concat([changed[['dataset', 'condition', 'label', 'generator', 'group_id']], delta], axis=1))
    deltas = pd.concat(tables)
    responses, associations = [], []
    for key, part in groups(deltas):
        for label, subset in [('all', part), *part.groupby('label')]:
            for column in columns:
                values = subset[column]
                responses.append(dict(**context(key), label=label, variable=column, n=len(values),
                                      mean_change=values.mean(), median_change=values.median(),
                                      q1=values.quantile(.25), q3=values.quantile(.75)))
            associations.extend(dict(**context(key), scope=label, **row)
                                for row in correlation_rows(subset, PIXELS, OUTCOMES))
    blur = deltas[deltas.condition == 'blur1']
    close_responses = []
    for condition in ('jpeg95', 'jpeg85', 'jpeg70'):
        jpeg = deltas[deltas.condition == condition]
        jpeg = jpeg.loc[jpeg.index.intersection(blur.index)]
        paired = blur.loc[jpeg.index]
        close = ((jpeg.freq_high - paired.freq_high).abs() <= .005) & (jpeg.freq_high < 0) & (paired.freq_high < 0)
        v = jpeg[['dataset', 'condition', 'label', 'generator']].copy()
        v['close'] = close
        v['difference_hf'] = jpeg.freq_high - paired.freq_high
        for score in OUTCOMES:
            v[score] = jpeg[score] - paired[score]
        for key, part in groups(v):
            for label, subset in [('all', part), *part.groupby('label')]:
                kept = subset[subset.close]
                close_responses.extend(dict(**context(key), label=label, outcome=score, eligible=len(subset),
                                            kept=len(kept), median_hf_difference=kept.difference_hf.median(),
                                            mean_jpeg_minus_blur=kept[score].mean(),
                                            median_jpeg_minus_blur=kept[score].median()) for score in OUTCOMES)
    return pd.DataFrame(responses), pd.DataFrame(associations), pd.DataFrame(close_responses)


def residuals(frame, assessment):
    training = frame[(frame.split == 'exploration') & (frame.condition == 'original') &
                     (frame.dataset == 'GenImage') & (frame.label == 'real')]
    if len(training) < 30 or set(training.group_id) & set(assessment.group_id):
        raise ValueError('Residual analysis requires separate exploration Real images')
    records, predictions = [], []
    for inputs_name, features in [('pixels', PIXELS), ('pixels_resolution', (*PIXELS, *MATCH_FEATURES['resolution']))]:
        features = list(features)
        train = training[features]
        lo, hi = train.quantile(.01), train.quantile(.99)
        inside = ((assessment[features] >= lo) & (assessment[features] <= hi)).all(axis=1)
        for model_name in ('ridge', 'hist_gradient_boosting'):
            predicted = assessment.copy()
            predicted['inside_train_range'] = inside
            for target in TARGETS:
                model = (make_pipeline(StandardScaler(), Ridge(alpha=10)) if model_name == 'ridge' else
                         HistGradientBoostingRegressor(max_iter=150, max_leaf_nodes=15,
                                                       l2_regularization=1, random_state=SEED))
                model.fit(train, training[target])
                predicted[f'pred_{target}'] = model.predict(predicted[features])
                predicted[f'res_{target}'] = predicted[target] - predicted[f'pred_{target}']
            prediction_columns = ['sample_id', 'condition', 'inside_train_range']
            prediction_columns += [f'{prefix}_{target}' for target in TARGETS for prefix in ('pred', 'res')]
            predictions.append(predicted[prediction_columns].assign(model=model_name, inputs=inputs_name))
            for key, part in groups(predicted):
                for scope, subset in [('all', part), ('inside_train_range', part[part.inside_train_range])]:
                    real, fake = (subset[subset.label == label] for label in ('real', 'fake'))
                    for target in TARGETS:
                        error = f'res_{target}'
                        x, y = real[error], fake[error]
                        records.append(dict(**context(key), model=model_name, inputs=inputs_name, scope=scope,
                                            target=target, train_n=len(train), real_n=len(real), fake_n=len(fake),
                                            real_in_range=part.loc[part.label == 'real', 'inside_train_range'].mean(),
                                            fake_in_range=part.loc[part.label == 'fake', 'inside_train_range'].mean(),
                                            real_r2=r2_score(real[target], real[f'pred_{target}']) if len(real) > 1 else np.nan,
                                            real_mae=mean_absolute_error(real[target], real[f'pred_{target}']) if len(real) else np.nan,
                                            raw_auroc=signed_auc(-real[target], -fake[target]),
                                            residual_auroc=signed_auc(-x, -y), residual_mean_gap=y.mean() - x.mean()))
    return pd.DataFrame(records), pd.concat(predictions, ignore_index=True)


def real_sources(frame, calibration, source_ids=None):
    records = []
    for condition, part in frame.groupby('condition'):
        fake = part[(part.dataset == 'Synthbuster') & (part.label == 'fake')]
        real = part[part.label == 'real']
        if source_ids is not None:
            real = real[(real.dataset != 'GenImage') | real.group_id.isin(source_ids)]
        for source, subset in real.groupby('dataset'):
            for score in SCORES:
                cut1, cut5 = (calibration['thresholds'][score][q] for q in ('1', '5'))
                records.append(dict(condition=condition, real_source='RAISE' if source == 'Synthbuster' else source,
                                    score=score, real_n=len(subset), fake_n=len(fake),
                                    auroc=signed_auc(subset[score], fake[score]),
                                    fpr1=(subset[score] > cut1).mean(), fpr5=(subset[score] > cut5).mean(),
                                    tpr1=(fake[score] > cut1).mean(), tpr5=(fake[score] > cut5).mean()))
    return pd.DataFrame(records)


def figures(frame, correlation, matched, paired, residual, sources, out):
    folder = out / 'figures'
    folder.mkdir(exist_ok=True)

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(folder / f'{name}.png', dpi=160, bbox_inches='tight')
        plt.close(fig)

    original = frame[(frame.condition == 'original') & frame.dataset.isin(['GenImage', 'Synthbuster'])]
    axes_features = ('freq_high', 'wavelet_mad', 'angular_adj', 'angular_rank')
    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    for axes_row, (dataset, group) in zip(axes, original.groupby('dataset')):
        for ax, feature in zip(axes_row, axes_features):
            bins = np.histogram_bin_edges(group[feature], bins=45)
            for label, data in group.groupby('label'):
                ax.hist(data[feature], bins=bins, density=True, histtype='step', label=label, linewidth=1.5)
            ax.set_title(f'{dataset} / {feature}')
    axes[0, 0].legend()
    save(fig, 'distributions')

    fig, axes = plt.subplots(2, 2, figsize=(9, 7))
    for axes_row, (dataset, group) in zip(axes, original.groupby('dataset')):
        for ax, outcome in zip(axes_row, TARGETS):
            for label, data in group.groupby('label'):
                data = data.sample(n=min(len(data), 800), random_state=SEED)
                ax.scatter(data.freq_high, data[outcome], s=7, alpha=.25, label=label)
            ax.set(xlabel='High-frequency energy fraction', ylabel=outcome, title=dataset)
    axes[0, 0].legend()
    save(fig, 'frequency_scatter')

    fig, axes = plt.subplots(1, 2, figsize=(11, 7))
    for ax, dataset in zip(axes, ('GenImage', 'Synthbuster')):
        sub = correlation.query("condition == 'original' and generator == 'all' and "
                                "scope == 'within_label_generator' and correlation == 'spearman' and dataset == @dataset")
        mat = sub.pivot(index='feature', columns='outcome', values='coefficient').reindex(
            index=[*MATCH_FEATURES['combined'], 'log_short_side', 'log_aspect'], columns=list(OUTCOMES))
        chart = ax.imshow(mat, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
        ax.set_xticks(range(len(mat.columns)), mat.columns, rotation=45, ha='right')
        ax.set_yticks(range(len(mat)), mat.index)
        ax.set_title(dataset)
        for (i, j), value in np.ndenumerate(mat.to_numpy()):
            if np.isfinite(value):
                ax.text(j, i, f'{value:.2f}', ha='center', va='center',
                        color='white' if abs(value) > .55 else '#222222', fontsize=9)
        fig.colorbar(chart, ax=ax, shrink=.75)
    save(fig, 'within_group_correlations')

    sub = matched.query("condition == 'original' and matching == 'combined' and score == 'Local'")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (dataset, group) in zip(axes, sub.groupby('dataset')):
        ypos = np.arange(len(group))
        ax.scatter(group.original_auc, ypos, label='All samples', marker='o')
        ax.scatter(group.random_subset_auc, ypos, label='Random subset', marker='x')
        for valid, rows in group.assign(y=ypos).groupby('sufficient_balance'):
            ax.scatter(rows.matched_auc, rows.y, marker='s', label='Matched' if valid else 'Limited balance')
        ax.set_yticks(ypos, [f'{r.generator} (n={r.n_pairs})' for r in group.itertuples()])
        ax.axvline(.5, c='grey', ls=':')
        ax.set(xlim=(0, 1), xlabel='Local AUROC', title=dataset)
        ax.legend(fontsize=8)
    save(fig, 'matched_local')

    fig, axes = plt.subplots(2, 2, figsize=(12, 6))
    for axes_row, dataset in zip(axes, ('GenImage', 'Synthbuster')):
        for ax, variable in zip(axes_row, ('freq_high', 'angular_adj')):
            sub = paired[(paired.dataset == dataset) & (paired.generator == 'all') & (paired.variable == variable)]
            for label in ('real', 'fake'):
                line = sub[sub.label == label].set_index('condition').reindex(CONDITIONS[1:])
                ax.plot(CONDITIONS[1:], line.median_change, 'o-', label=label)
            ax.axhline(0, c='grey', ls=':')
            ax.tick_params(axis='x', rotation=30)
            ax.set_title(f'{dataset} / change in {variable}')
    axes[0, 0].legend()
    save(fig, 'paired_transformations')

    sub = residual.query("condition == 'original' and scope == 'all' and model == 'ridge' "
                         "and inputs == 'pixels' and generator == 'all' and dataset != 'COCO'")
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(sub))
    ax.bar(x - .18, sub.raw_auroc, width=.36, label='Raw score')
    ax.bar(x + .18, sub.residual_auroc, width=.36, label='Residual score')
    ax.set_xticks(x, [f'{r.dataset}\n{r.target}' for r in sub.itertuples()])
    ax.axhline(.5, c='grey', ls=':')
    ax.set_ylim(0, 1)
    ax.set_ylabel('AUROC')
    ax.legend()
    save(fig, 'residual_auroc')

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric in zip(axes, ('auroc', 'fpr5')):
        for source, group in sources[sources.score == 'Ensemble'].groupby('real_source'):
            curve = group.set_index('condition').reindex(CONDITIONS)
            ax.plot(CONDITIONS, curve[metric], 'o-', label=source)
        if metric == 'fpr5':
            ax.axhline(.05, c='grey', ls=':')
        ax.tick_params(axis='x', rotation=30)
        ax.set_title('Ensemble AUROC' if metric == 'auroc' else 'Ensemble fixed FPR (target 5%)')
    axes[0].legend()
    save(fig, 'real_sources')


def analyze(frame, output, repeats, calibration, source_ids=None):
    evaluation = frame[frame.split == 'validation']
    if not np.isfinite(frame[list(PIXELS)].to_numpy()).all():
        raise ValueError('Non-finite pixel statistics')
    print('[1/5] Feature distributions')
    distribution, contrast = distributions(evaluation)
    write_csv(distribution, output / 'distributions.csv')
    write_csv(contrast, output / 'feature_contrasts.csv')
    print('[2/5] Correlations')
    correlation = correlations(evaluation)
    write_csv(correlation, output / 'correlations.csv.gz')
    print('[3/5] Matched comparisons and pair bootstrap')
    matched, balance, pairs = matching(evaluation, repeats)
    write_csv(matched, output / 'matching.csv')
    write_csv(balance, output / 'matching_balance.csv')
    write_csv(pairs, output / 'matching_pairs.csv.gz')
    print('[4/5] Paired transformations')
    paired, change_correlations, jpeg_blur = paired_transformations(evaluation)
    write_csv(paired, output / 'paired_changes.csv')
    write_csv(change_correlations, output / 'paired_correlations.csv.gz')
    write_csv(jpeg_blur, output / 'jpeg_blur_comparison.csv')
    print('[5/5] Residual models fit on GenImage exploration Real')
    residual, predictions = residuals(frame, evaluation)
    write_csv(residual, output / 'residual_metrics.csv')
    write_csv(predictions, output / 'residual_predictions.csv.gz')
    sources = real_sources(evaluation, calibration, source_ids)
    write_csv(sources, output / 'real_sources.csv')
    figures(evaluation, correlation, matched, paired, residual, sources, output)
    return ['distributions', 'correlations', 'matching', 'paired_transformations', 'residuals']
