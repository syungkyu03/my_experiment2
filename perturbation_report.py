"""Summarize paired perturbation scores without reading the CLS cache."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from phase5a import write_csv, write_json


DATASETS = ('genimage', 'synthbuster', 'chameleon')
VIEWS = ('original', 'noise', 'blur1', 'wavelet')
DIRECT = ('Global', 'Local', 'Late Local', 'Ensemble')
ADJ = [f'adj_{i:02d}' for i in range(1, 23)]
METRICS_DIMS = 1 + 22 + 23
CLS_DIMS = (24, 1024)
SOURCES = ('pending', 'existing CLS', 'existing geometry', 'new forward')


def direct_scores(features, coco):
    rank = features[:, 0].astype(np.float64)
    adj = features[:, 1:23].astype(np.float64)
    local, late = adj.mean(axis=1), adj[:, -4:].mean(axis=1)
    rank_z = (rank - coco['mean']['angular_rank']) / coco['sample_std']['angular_rank']
    local_z = (local - coco['mean']['angular_adj']) / coco['sample_std']['angular_adj']
    return dict(zip(DIRECT, (-rank, -local, -late, -(rank_z + local_z) / 2)))


def ensemble_ll_score(features, coco):
    rank = features[:, 0].astype(np.float64)
    late = features[:, 19:23].astype(np.float64).mean(axis=1)
    rank_z = (rank - coco['mean']['angular_rank']) / coco['sample_std']['angular_rank']
    late_z = (late - coco['mean']['late_adj']) / coco['sample_std']['late_adj']
    return -(rank_z + late_z) / 2


def response(original, changed):
    return np.abs(changed[:, 19:23].astype(np.float64) - original[:, 19:23]).mean(axis=1)


def standardization(x):
    mean, std = float(x.mean()), float(x.std(ddof=1))
    if not np.isfinite([mean, std]).all() or std <= 0:
        raise ValueError('Invalid response calibration on GenImage exploration Real')
    return mean, std


def score_table(features, coco, calibration):
    original = features['original']
    base = direct_scores(original, coco)
    late_mean, late_std = calibration['late']
    out = {}
    for view, current in features.items():
        out[view] = direct_scores(current, coco)
        if view != 'original':
            mean, std = calibration[view]
            gap = response(original, current)
            out[view]['Response'] = gap
            out[view]['Late + Response'] = ((base['Late Local'] - late_mean) / late_std
                                           + (gap - mean) / std) / 2
    return out


def performance(rows, scores, dataset):
    fake = rows.label.eq('fake').to_numpy()
    valid = rows.split.eq('validation').to_numpy()
    # GenImage's full set includes the development partition used for response calibration.
    scopes = [('all', np.ones(len(rows), dtype=bool))]
    if dataset == 'genimage' and valid.any():
        scopes.append(('validation', valid))
    output = []
    for scope, keep in scopes:
        panels = [('pooled', keep)]
        for generator in sorted(set(rows.loc[keep & fake, 'generator']) - {'unknown'}):
            group = rows.generator.eq(generator).to_numpy()
            # GenImage supplies a Real group per generator. Synthbuster reuses its RAISE pool.
            real_group = group if dataset == 'genimage' else ~fake
            panels.append((generator, keep & ((fake & group) | (~fake & real_group))))
        for generator, mask in panels:
            labels = fake[mask]
            if labels.all() or not labels.any():
                continue
            baselines = {name: roc_auc_score(labels, values[mask]) for name, values in scores['original'].items()}
            for view, methods in scores.items():
                for method, values in methods.items():
                    auc = roc_auc_score(labels, values[mask])
                    fpr, tpr, _ = roc_curve(labels, values[mask], drop_intermediate=False)
                    baseline = method if method in baselines else 'Late Local'
                    output.append(dict(dataset=dataset, scope=scope, generator=generator, view=view,
                                       method=method, real_n=int((~labels).sum()), fake_n=int(labels.sum()),
                                       auroc=auc, tpr_at_fpr5=float(tpr[fpr <= .05].max()),
                                       baseline=baseline, delta_auroc=auc - baselines[baseline]))
    return output


def depth_responses(rows, features, dataset):
    records = []
    for view in VIEWS[1:]:
        for label in ('real', 'fake'):
            selected = rows.label.eq(label).to_numpy()
            for kind, first, last in [('adjacent_cosine', 1, 23), ('angular_step_norm', 23, 46)]:
                base = features['original'][selected, first:last].astype(np.float64)
                changed = features[view][selected, first:last].astype(np.float64)
                for depth, (a, b) in enumerate(zip(base.T, changed.T), 1):
                    good = np.isfinite(a) & np.isfinite(b)
                    delta = b[good] - a[good]
                    records.append(dict(dataset=dataset, view=view, label=label, metric=kind, depth=depth,
                                        n=len(delta), original_mean=a[good].mean() if len(delta) else np.nan,
                                        transformed_mean=b[good].mean() if len(delta) else np.nan,
                                        signed_change=delta.mean() if len(delta) else np.nan,
                                        absolute_change=np.abs(delta).mean() if len(delta) else np.nan))
    return records


def plot_depth(frame, path):
    fig, axes = plt.subplots(len(DATASETS), len(VIEWS) - 1, figsize=(11, 7.5), sharex=True, sharey='row')
    for row, dataset in enumerate(DATASETS):
        for col, view in enumerate(VIEWS[1:]):
            ax = axes[row, col]
            panel = frame[(frame.dataset == dataset) & (frame.view == view) & (frame.metric == 'adjacent_cosine')]
            ax.axvspan(18.5, 22.5, color='#e5edf2', alpha=.65)
            ax.axhline(0, color='#888888', linewidth=.6)
            for label, color in [('real', '#176c8a'), ('fake', '#b75525')]:
                series = panel[panel.label == label]
                ax.plot(series.depth, series.signed_change, color=color, label=label.capitalize())
            if row == 0:
                ax.set_title(view)
            if col == 0:
                ax.set_ylabel(dataset.capitalize())
    axes[0, -1].legend(frameon=False)
    fig.supxlabel('Adjacent pair index')
    fig.supylabel('Mean cosine change from original')
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_storage(root):
    sizes = {}
    for folder in ('report', 'features', 'cls_subset', 'manifests', 'state'):
        sizes[folder] = sum(file.stat().st_size for file in (root / folder).rglob('*')
                            if file.is_file() and not file.name.endswith('.tmp'))
    sizes['root_files'] = sum(file.stat().st_size for file in root.iterdir()
                              if file.is_file() and file.name not in ('storage.json', 'storage.json.tmp'))
    size_file = root / 'storage.json'
    # Include the inventory itself. Once digit widths stabilize, this is exact.
    inventory_size = 0
    while True:
        values = dict(bytes_by_folder=sizes, total_bytes=sum(sizes.values()) + inventory_size,
                      analysis_download_bytes=sizes['report'] + inventory_size)
        write_json(values, size_file)
        actual = size_file.stat().st_size
        if inventory_size == actual:
            break
        inventory_size = actual
    print(f'[Storage] server {values["total_bytes"] / 2**30:.3f} GiB | '
          f'analysis download {values["analysis_download_bytes"] / 2**20:.2f} MiB', flush=True)


def load_features(root, dataset):
    rows = pd.read_csv(root / 'manifests' / f'{dataset}.csv.gz', keep_default_na=False)
    features, sources = {}, []
    for view in VIEWS:
        state = np.load(root / 'state' / dataset / f'{view}.npy', mmap_mode='r')
        values = np.load(root / 'features' / dataset / f'{view}.npy', mmap_mode='r')
        if (state.shape != (len(rows),) or np.any((state < 1) | (state >= len(SOURCES)))
                or values.shape != (len(rows), METRICS_DIMS) or not np.isfinite(values[:, :23]).all()):
            raise ValueError(f'Incomplete or invalid features for {dataset}/{view}')
        features[view] = values
        sources.extend(dict(dataset=dataset, view=view, source=SOURCES[i], n=int((state == i).sum()))
                       for i in range(1, len(SOURCES)))
    return rows, features, sources


def response_reference(rows, features, coco):
    reference = (rows.split.eq('exploration') & rows.label.eq('real')).to_numpy()
    original = features['original']
    calibration = {'late': standardization(direct_scores(original, coco)['Late Local'][reference])}
    calibration.update({view: standardization(response(original, features[view])[reference])
                        for view in VIEWS[1:]})
    return reference, calibration


def summarize_one_forward(root):
    coco = json.loads((root / 'config.json').read_text(encoding='utf-8'))['coco_calibration']
    records = []
    for dataset in DATASETS:
        rows, features, _ = load_features(root, dataset)
        scores = {}
        for view, values in features.items():
            scores[view] = direct_scores(values, coco)
            scores[view]['Ensemble(LL)'] = ensemble_ll_score(values, coco)
        records.extend(performance(rows, scores, dataset))
    table = pd.DataFrame(records)
    path = root / 'report' / 'one_forward_scores.csv'
    path.parent.mkdir(exist_ok=True)
    write_csv(table, path)
    pooled = table[table.generator.eq('pooled') & ((table.dataset != 'genimage') | table.scope.eq('validation'))]
    print(pooled.pivot(index=['dataset', 'view'], columns='method', values='auroc').round(5).to_string(), flush=True)
    print(f'[Complete] {path}', flush=True)


def summarize(root):
    out = root / 'report'
    out.mkdir(exist_ok=True)
    config = json.loads((root / 'config.json').read_text(encoding='utf-8'))
    coco = config['coco_calibration']
    records, depths, sources = [], [], []
    calibration = None
    for dataset in DATASETS:
        rows, features, reuse = load_features(root, dataset)
        sources.extend(reuse)
        if dataset == 'genimage':
            reference, calibration = response_reference(rows, features, coco)
            write_json(dict(reference_n=int(reference.sum()), moments=calibration), out / 'response_calibration.json')
        scores = score_table(features, coco, calibration)
        records.extend(performance(rows, scores, dataset))
        depths.extend(depth_responses(rows, features, dataset))
    table = pd.DataFrame(records)
    write_csv(table, out / 'performance.csv')
    generators = table[table.generator != 'pooled']
    macro = generators.groupby(['dataset', 'scope', 'view', 'method'], as_index=False).agg(
        generators=('generator', 'size'), macro_auroc=('auroc', 'mean'), worst_auroc=('auroc', 'min'))
    write_csv(macro, out / 'generator_macro.csv')
    depth = pd.DataFrame(depths)
    write_csv(depth, out / 'depth_response.csv')
    write_csv(pd.DataFrame(sources), out / 'cache_reuse.csv')
    plot_depth(depth, out / 'depth_response.png')
    shown = table[(table.generator == 'pooled') & (table.scope == 'all')
                  & table.method.isin(['Late Local', 'Late + Response'])]
    print(shown[['dataset', 'view', 'method', 'auroc', 'delta_auroc']].to_string(index=False), flush=True)
    write_storage(root)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--one-forward', action='store_true', help='Write only the five one-forward score results')
    args = parser.parse_args()
    (summarize_one_forward if args.one_forward else summarize)(args.output)
