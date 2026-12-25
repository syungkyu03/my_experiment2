"""Phase 5C. Evaluate COCO-derived directions using saved per-image geometry."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

EIGEN = [f'eigen_{i:02d}' for i in range(1, 24)]
ADJ = [f'adj_{i:02d}' for i in range(1, 23)]
FEATURES = EIGEN + ADJ
BLOCKS = {'VAE Global': slice(0, 23), 'VAE Local': slice(23, 45),
          'VAE Joint': slice(0, 45)}
BASE = ['Global', 'Local', 'Ensemble', 'COCO Ensemble']


def read(path, metadata):
    frame = pd.read_csv(path, usecols=metadata + FEATURES + ['angular_rank', 'angular_adj'],
                        dtype={'image_id': str} if 'image_id' in metadata else None)
    assert np.isfinite(frame[FEATURES + ['angular_rank', 'angular_adj']]).all().all(), path
    assert np.allclose(frame[EIGEN].sum(axis=1), 1, atol=1e-5), path
    assert np.allclose(frame[ADJ].mean(axis=1), frame.angular_adj, atol=1e-6), path
    assert np.allclose(1 / frame.eigen_01, frame.angular_rank, atol=1e-4), path
    return frame


def unit(vector):
    return vector / np.linalg.norm(vector)


def curve(y, s):
    order = np.argsort(-s, kind='stable')
    ordered = s[order]
    ends = np.r_[np.flatnonzero(ordered[1:] != ordered[:-1]), len(s)-1]
    tp = np.r_[0, np.cumsum(y[order])[ends]]
    fp = np.r_[0, np.cumsum(~y[order])[ends]]
    return fp / fp[-1], tp / tp[-1]


def roc(y, s):
    fpr, tpr = curve(y, s)
    area = np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2)
    return area, *[tpr[fpr <= target].max() for target in (.01, .05)]


def auc_pair_bootstrap(y, scores, cluster, repeats, rng):
    """Resample shared source IDs, stratified by the labels present in each ID."""
    _, inv = np.unique(cluster, return_inverse=True)
    n = inv.max() + 1
    kinds = np.bincount(inv[y], minlength=n).astype(bool).astype(int)
    kinds += 2 * np.bincount(inv[~y], minlength=n).astype(bool)
    strata = [np.flatnonzero(kinds == k) for k in np.unique(kinds)]
    prepared = []
    for s in scores.T:
        order = np.argsort(s, kind='stable')
        ends = np.r_[np.flatnonzero(np.diff(s[order])), len(s)-1]
        prepared.append((inv[order], y[order], ends))
    samples = []
    for start in range(0, repeats, 16):
        size = min(16, repeats-start)
        counts = np.empty((size, n), dtype=np.int32)
        for ids in strata:
            counts[:, ids] = rng.multinomial(len(ids), np.full(len(ids), 1/len(ids)), size)
        batch = []
        for indices, labels, ends in prepared:
            w = counts[:, indices]
            neg = np.cumsum(w * ~labels, axis=1)[:, ends]
            pos = np.cumsum(w * labels, axis=1)[:, ends]
            prev_neg = np.column_stack((np.zeros(size), neg[:, :-1]))
            delta_pos = np.diff(pos, prepend=0, axis=1)
            batch.append((delta_pos * (prev_neg + neg)).sum(axis=1) /
                         (2 * pos[:, -1] * neg[:, -1]))
        samples.append(np.column_stack(batch))
    return np.concatenate(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('results'))
    parser.add_argument('--bootstrap', type=int, default=2000)
    args = parser.parse_args()
    root = args.results
    out = root / 'phase5c'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'complete.json').unlink(missing_ok=True)
    rng = np.random.default_rng(42)

    def save(name, records):
        pd.DataFrame(records).to_csv(out / f'{name}.csv', index=False, encoding='utf-8-sig')

    coco = read(root/'phase5b/per_image.csv.gz',
                ['condition', 'image_id', 'psnr', 'ssim_luma', 'hf_fraction'])
    views = {key: part.set_index('image_id').sort_index() for key, part in coco.groupby('condition')}
    original, vae = views['original'], views['vae']
    assert len(original) == 5000 and original.index.is_unique
    assert all(v.index.equals(original.index) for v in views.values())
    ref, hold = np.split(rng.permutation(len(original)), [4000])
    save('coco_split', {'image_id': original.index, 'split': np.where(
        np.isin(np.arange(len(original)), ref), 'reference', 'holdout')})
    mu = original.iloc[ref][FEATURES].mean().to_numpy()
    sd = original.iloc[ref][FEATURES].std().to_numpy()
    assert (sd > 0).all()
    delta = (vae[FEATURES].to_numpy() - original[FEATURES].to_numpy()) / sd
    direction = delta[ref].mean(axis=0)
    weights = {m: unit(direction[sl]) for m, sl in BLOCKS.items()}
    source_cal = json.loads((root/'phase5b/complete.json').read_text())['calibration']
    scalar = ['angular_rank', 'angular_adj']
    coco_mean = original.iloc[ref][scalar].mean().to_numpy()
    coco_sd = original.iloc[ref][scalar].std().to_numpy()

    def z(frame):
        return (frame[FEATURES].to_numpy() - mu) / sd

    def score(frame):
        raw = frame[scalar].to_numpy()
        return pd.DataFrame(dict(zip(BASE, [
            -raw[:, 0], -raw[:, 1],
            -((raw - [source_cal['mean'][k] for k in scalar]) /
              [source_cal['sample_std'][k] for k in scalar]).mean(axis=1),
            -((raw - coco_mean) / coco_sd).mean(axis=1)])) |
            {m: z(frame)[:, sl] @ weights[m] for m, sl in BLOCKS.items()})

    phase3 = root/'phase3/per_image'
    gen = read(phase3/'genimage_validation.csv.gz', ['label', 'generator'])
    meta = pd.read_csv(root/'phase1/validation/per_image.csv', usecols=[
        'label', 'generator', 'path', 'angular_delta/stable_rank'])
    assert gen[['label', 'generator']].equals(meta[['label', 'generator']])
    assert np.allclose(gen.angular_rank, meta['angular_delta/stable_rank'], atol=5e-5)
    gen['image_id'] = meta.path.str.replace(r'^.*/', '', regex=True).str.rsplit('.', n=1).str[0].str.lower()
    ext = read(phase3/'original.csv.gz', ['label', 'generator', 'image_id'])
    assert len(gen) == 60000 and len(ext) == 9999
    frames = {'GenImage': gen, 'Synthbuster': ext}
    hs = pd.concat([original.iloc[hold].assign(label='real'), vae.iloc[hold].assign(label='fake')])
    eval_frames = frames | {'COCO holdout': hs}
    labels = {name: f.label.eq('fake').to_numpy() for name, f in eval_frames.items()}
    matrices = {name: z(f) for name, f in eval_frames.items()}
    evaluated = {name: score(f) for name, f in eval_frames.items()}
    cuts = score(original.iloc[ref]).quantile([.99, .95], interpolation='higher')
    for m in ['Global', 'Local', 'Ensemble']:
        cuts[m] = [source_cal['thresholds'][m][str(p)] for p in [1, 5]]
    save('thresholds', cuts.rename_axis('quantile').reset_index())
    save('weights', {'feature': FEATURES, 'mean': mu, 'sd': sd, 'mean_delta_z': direction,
                     'joint_weight': weights['VAE Joint'], 'block_weight':
                     np.r_[weights['VAE Global'], weights['VAE Local']]})

    print('5C-1 Stability', flush=True)
    rows = []
    # Draw disjoint reference subsets for the independent direction comparison.
    for size in [10, 50, 100, 250, 500, 1000, 2000, 4000]:
        for repeat in range(1 if size == 4000 else 30):
            ids = rng.permutation(ref)
            a, b = ids[:size], ids[size:2*size]
            for method, sl in BLOCKS.items():
                d = unit(delta[a, sl].mean(axis=0))
                other = d @ unit(delta[b, sl].mean(axis=0)) if len(b) else np.nan
                for dataset, x in matrices.items():
                    rows.append(dict(n=size, repeat=repeat, method=method, dataset=dataset,
                                     cosine_reference=d@weights[method], cosine_independent=other,
                                     auroc=roc(labels[dataset], x[:, sl]@d)[0]))
    stability = pd.DataFrame(rows)
    save('stability', stability)
    save('stability_summary', stability.groupby(['n','method','dataset'])[
        ['auroc','cosine_reference','cosine_independent']].agg(['mean','std']).reset_index()
        .set_axis(['n','method','dataset','auc_mean','auc_sd','cos_ref_mean','cos_ref_sd',
                   'cos_independent_mean','cos_independent_sd'],axis=1))

    def metrics(dataset, condition, frame, values):
        rows = []
        real = frame.label.eq('real').to_numpy()
        fake = ~real
        for group in ['all', *sorted(frame.loc[fake, 'generator'].unique())]:
            use = np.ones(len(frame), bool) if group == 'all' else (
                fake & frame.generator.eq(group).to_numpy()) | (
                real if dataset != 'GenImage' else real & frame.generator.eq(group).to_numpy())
            y = fake[use]
            for method in values:
                s = values[method].to_numpy()[use]
                area, t1, t5 = roc(y, s)
                rates = {}
                if method in cuts:
                    for i, p in enumerate([1, 5]):
                        flags = s >= cuts[method].iloc[i]
                        rates.update({f'fixed_fpr{p}': flags[~y].mean(), f'fixed_tpr{p}': flags[y].mean()})
                rows.append(dict(dataset=dataset, condition=condition, generator=group, method=method,
                                 real_n=(~y).sum(), fake_n=y.sum(), auroc=area, tpr_at_1=t1,
                                 tpr_at_5=t5, **rates))
        return rows

    print('5C-2 Benchmark transfer', flush=True)
    bench = pd.DataFrame([r for name, f in frames.items()
                          for r in metrics(name, 'original', f, evaluated[name])])
    save('benchmark', bench)
    save('benchmark_macro_worst', bench.query("generator != 'all'").groupby(
        ['dataset','method']).auroc.agg(macro='mean',worst='min').reset_index())
    intervals = []
    for name, f in frames.items():
        active = ['Ensemble', *BLOCKS]
        ids = np.where(f.label.eq('real'), 'real:' + f.image_id, 'fake:' + f.image_id) if name == 'GenImage' else f.image_id
        samples = auc_pair_bootstrap(labels[name], evaluated[name][active].to_numpy(),
                                     ids, args.bootstrap, rng)
        point = bench.query("dataset==@name and generator=='all'").set_index('method').auroc
        for i, method in enumerate(active):
            lo, hi = np.quantile(samples[:,i], [.025,.975])
            dl, dh = np.quantile(samples[:,i] - samples[:,0], [.025,.975])
            intervals.append(dict(dataset=name, method=method, auroc=point[method], ci_low=lo,
                                  ci_high=hi, delta=point[method]-point['Ensemble'],
                                  delta_low=dl, delta_high=dh))
    save('benchmark_bootstrap', intervals)

    print('5C-3 Distortion directions', flush=True)
    controls = []
    for name, v in views.items():
        if name in ['original', 'vae']:
            continue
        dv = z(v) - z(original)
        gap = (v[['psnr','ssim_luma','hf_fraction']] - vae[['psnr','ssim_luma','hf_fraction']]).abs()
        subsets = {'all': ref} if not name.startswith('matched_') else {
            'psnr': ref[gap.psnr.to_numpy()[ref] <= 1],
            'strict': ref[((gap.psnr<=1)&(gap.ssim_luma<=.025)&(gap.hf_fraction<=.005)).to_numpy()[ref]]}
        for subset, ids in subsets.items():
            for method, sl in BLOCKS.items():
                a, b = unit(delta[ids, sl].mean(0)), unit(dv[ids, sl].mean(0))
                for dataset, x in matrices.items():
                    y = labels[dataset]
                    controls.append(dict(control=name, subset=subset, n=len(ids), method=method,
                                         dataset=dataset, cosine=a@b, vae_auc=roc(y,x[:,sl]@a)[0],
                                         control_auc=roc(y,x[:,sl]@b)[0]))
    save('distortion_directions', controls)

    print('5C-4 Postprocessing and real sources', flush=True)
    robustness, shifts = [], []
    for path in sorted(phase3.glob('*.csv.gz')):
        if path.name == 'genimage_validation.csv.gz':
            continue
        condition = path.name.removesuffix('.csv.gz')
        f = ext if condition == 'original' else read(path, ['label','generator','image_id'])
        keys = ['label','generator','image_id']
        assert f[keys].equals(ext[keys]), condition
        s, base = score(f), evaluated['Synthbuster']
        robustness.extend(metrics('Synthbuster',condition,f,s))
        for label in ['real','fake']:
            use = f.label.eq(label)
            for m in s:
                shifts.append(dict(condition=condition,label=label,method=m,
                                   mean_shift=(s.loc[use,m]-base.loc[use,m]).mean(),
                                   spearman=spearmanr(s.loc[use,m],base.loc[use,m]).statistic))
    robust = pd.DataFrame(robustness)
    robust = robust.merge(robust.query("condition == 'original'")[['generator','method','auroc']]
                          .rename(columns={'auroc':'original_auc'}),on=['generator','method'])
    save('postprocessing', robust.assign(auc_change=robust.auroc-robust.original_auc))
    save('postprocessing_shifts', shifts)
    source_rows = []
    real_sources = {'GenImage': gen.loc[gen.label.eq('real')].drop_duplicates('image_id'),
                    'RAISE': ext.loc[ext.label.eq('real')], 'COCO': original.iloc[hold]}
    for name, f in frames.items():
        fake = evaluated[name].loc[f.label.eq('fake')].to_numpy()
        for source, real in real_sources.items():
            rs = score(real)
            for repeat in range(-1, 30):
                idx = np.arange(len(real)) if repeat == -1 else rng.choice(len(real), 999, replace=False)
                combined = np.vstack([rs.to_numpy()[idx],fake])
                y = np.arange(len(combined)) >= len(idx)
                for j, m in enumerate(rs):
                    s = combined[:,j]
                    source_rows.append(dict(dataset=name,real_source=source,repeat=repeat,n_real=len(idx),
                                            n_fake=len(fake),method=m,auroc=roc(y,s)[0],
                                            fixed_fpr1=(s[~y]>=cuts[m].iloc[0]).mean(),
                                            fixed_fpr5=(s[~y]>=cuts[m].iloc[1]).mean(),
                                            fixed_tpr1=(s[y]>=cuts[m].iloc[0]).mean(),
                                            fixed_tpr5=(s[y]>=cuts[m].iloc[1]).mean()))
    save('real_source_cross', source_rows)

    print('5C-5 Contributions and complementarity', flush=True)
    contributions, complement, ablation = [], [], []
    for dataset, f in eval_frames.items():
        x, y, s = matrices[dataset], labels[dataset], evaluated[dataset]
        groups = {'all': np.ones(len(f), bool)}
        if 'generator' in f:
            for g in sorted(f.loc[y,'generator'].unique()):
                groups[g] = f.generator.eq(g).to_numpy() | (~y if dataset == 'Synthbuster' else False)
        for g, mask in groups.items():
            yy, xx = y[mask], x[mask]
            ss = s.loc[mask].reset_index(drop=True)
            gap = (xx[yy].mean(0)-xx[~yy].mean(0))*weights['VAE Joint']
            for feature, value in zip(FEATURES, gap):
                contributions.append(dict(dataset=dataset,generator=g,feature=feature,score_gap=value))
            for name, cols in {'without eigen 01': np.arange(1,45),
                               'without last four adjacencies': np.arange(41),
                               'eigen 01 only': [0], 'last four adjacencies only': np.arange(41,45)}.items():
                ablation.append(dict(dataset=dataset,generator=g,variant=name,
                                     auroc=roc(yy,xx[:,cols]@weights['VAE Joint'][cols])[0]))
            for m in BLOCKS:
                for i, p in enumerate([1,5]):
                    a = ss.Ensemble.to_numpy() >= cuts.Ensemble.iloc[i]
                    b = ss[m].to_numpy() >= cuts[m].iloc[i]
                    for label, use in [('real',~yy),('fake',yy)]:
                        ac, bc = a[use]==yy[use], b[use]==yy[use]
                        complement.append(dict(dataset=dataset,generator=g,method=m,nominal_fpr=p,label=label,
                                               n=use.sum(),ensemble_only=(ac&~bc).mean(),
                                               direction_only=(bc&~ac).mean(),both_correct=(ac&bc).mean(),
                                               both_wrong=(~ac&~bc).mean()))
                    for fixed in [False,True]:
                        use = a == fixed
                        if np.unique(yy[use]).size == 2:
                            complement.append(dict(dataset=dataset,generator=g,method=m,nominal_fpr=p,
                                                   label=f'ensemble_positive={fixed}',n=use.sum(),
                                                   conditional_auc=roc(yy[use],ss[m].to_numpy()[use])[0]))
                complement.append(dict(dataset=dataset,generator=g,method=m,label='correlation',n=len(ss),
                                       pearson=ss.Ensemble.corr(ss[m]),
                                       spearman=spearmanr(ss.Ensemble,ss[m]).statistic))
    save('feature_contributions', contributions)
    save('feature_ablations', ablation)
    save('complementarity', complement)

    fig, axes = plt.subplots(2,1,figsize=(10,6),layout='constrained')
    for ax, (name, sl), names in zip(axes, list(BLOCKS.items())[:2], [EIGEN,ADJ]):
        ax.bar(names,weights['VAE Joint'][sl],color=['#18766b' if w >= 0 else '#c06143'
                                                    for w in weights['VAE Joint'][sl]])
        ax.set_title(name)
        ax.tick_params(axis='x',rotation=45)
        ax.set_ylabel('Joint direction weight')
    fig.savefig(out/'direction_weights.png',dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1,3,figsize=(12,4),sharey=True,layout='constrained')
    for ax,dataset in zip(axes, eval_frames):
        for m in BLOCKS:
            g = stability.query('dataset==@dataset and method==@m').groupby('n').auroc
            mean, sd_plot = g.mean(),g.std().fillna(0)
            ax.plot(mean.index,mean,marker='o',label=m)
            ax.fill_between(mean.index,mean-sd_plot,mean+sd_plot,alpha=.12)
        ax.set(xscale='log',title=dataset,xlabel='COCO reference pairs')
    axes[0].set_ylabel('AUROC')
    axes[-1].legend()
    fig.savefig(out/'stability.png',dpi=160)
    plt.close(fig)
    (out/'complete.json').write_text(json.dumps(dict(
        seed=42, bootstrap=args.bootstrap, reference=len(ref), holdout=len(hold),
        datasets={name:len(f) for name,f in frames.items()}, conditions=robust.condition.unique().tolist(),
        files=sorted(p.name for p in out.iterdir() if p.name!='complete.json')),indent=2))
    print(f'Completed all five experiments. Results in {out}', flush=True)


if __name__ == '__main__':
    main()
