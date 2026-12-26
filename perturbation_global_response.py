"""Compare global, local and joint perturbation responses using cached features (CPU)."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from perturbation_ensemble import COUNTS, GROUPS, METRICS, ensemble_reference, zscore
from perturbation_report import DATASETS, VIEWS, direct_scores, load_features, performance, response, standardization
from phase5a import write_csv, write_json


TYPES = ('Global Response', 'Local Response', 'Global + Local Response')
FUSED = tuple(f'Ensemble + {name}' for name in TYPES)
BASE = 'Ensemble'


def global_response(original, transformed):
    return np.abs(transformed[:, 0].astype(np.float64) - original[:, 0])


def calibrate(root, rows, features, coco):
    reference, existing = ensemble_reference(root, rows, features, coco)
    original = features['original'][reference]
    views = {}
    for view in VIEWS[1:]:
        transformed = features[view][reference]
        g = global_response(original, transformed)
        g_stats = standardization(g)
        l_stats = existing[view]
        joint = (zscore(g, g_stats) + zscore(response(original, transformed), l_stats)) / 2
        views[view] = dict(global_response=g_stats, local_response=l_stats, joint_response=standardization(joint))
    return dict(reference_n=int(reference.sum()), ensemble=existing['ensemble'], views=views)


def scores_for_views(features, coco, calibration):
    original = features['original']
    baseline = direct_scores(original, coco)
    ensemble = zscore(baseline[BASE], calibration['ensemble'])
    # The common evaluator expects Late Local as its default baseline; this row is internal.
    scores = {'original': {BASE: baseline[BASE], 'Late Local': baseline['Late Local']}}
    for view in VIEWS[1:]:
        stats = calibration['views'][view]
        g = global_response(original, features[view])
        l = response(original, features[view])
        global_z = zscore(g, stats['global_response'])
        local_z = zscore(l, stats['local_response'])
        joint = (global_z + local_z) / 2
        joint_z = zscore(joint, stats['joint_response'])
        scores[view] = dict(zip(TYPES + FUSED,
                                (g, l, joint, (ensemble + global_z) / 2,
                                 (ensemble + local_z) / 2, (ensemble + joint_z) / 2)))
    return scores


def check_prior_scores(table, root):
    specs = [
        (root / 'report' / 'performance.csv', TYPES[1], [*METRICS], 'Response'),
        (root / 'ensemble_response' / 'comparison.csv', FUSED[1],
         [f'ensemble_response_{metric}' for metric in METRICS], None),
    ]
    checked = []
    keys = GROUPS + COUNTS + ['view']
    for path, method, columns, prior_method in specs:
        if not path.is_file():
            continue
        previous = pd.read_csv(path, float_precision='round_trip')
        if prior_method is not None:
            previous = previous[previous.method == prior_method]
        previous = previous[keys + columns].rename(columns=dict(zip(columns, METRICS)))
        current = table.loc[table.method == method, keys + METRICS]
        pairs = current.merge(previous, on=keys, how='outer', validate='one_to_one',
                              indicator=True, suffixes=('', '_prior'))
        if (not pairs['_merge'].eq('both').all() or any(not np.allclose(
                pairs[metric], pairs[f'{metric}_prior'], rtol=0, atol=1e-12) for metric in METRICS)):
            raise ValueError(f'{method} does not reproduce {path}')
        checked.append(path.relative_to(root).as_posix())
    return checked


def compare(table):
    keys = GROUPS + COUNTS
    baseline = table.loc[table.method == BASE, keys + METRICS].rename(
        columns={metric: f'{metric}_original_ensemble' for metric in METRICS})
    combined = table.merge(baseline, on=keys, how='left', validate='many_to_one')
    if combined[[f'{metric}_original_ensemble' for metric in METRICS]].isna().any().any():
        raise ValueError('Original Ensemble is missing for an evaluation group')
    combined['family'] = np.select([combined.method.isin(TYPES), combined.method.isin(FUSED)],
                                   ['response', 'ensemble_plus_response'], default='original')
    key_by_view = keys + ['view', 'family']
    local = combined.loc[combined.method.isin([TYPES[1], FUSED[1]]), key_by_view + METRICS].rename(
        columns={metric: f'{metric}_local_reference' for metric in METRICS})
    result = combined.merge(local, on=key_by_view, how='left', validate='many_to_one')
    if result.loc[result.family != 'original', 'auroc_local_reference'].isna().any():
        raise ValueError('Missing Local Response counterpart')
    for metric in METRICS:
        result[f'delta_{metric}_vs_ensemble_pp'] = 100 * (result[metric] - result[f'{metric}_original_ensemble'])
        result[f'delta_{metric}_vs_local_pp'] = 100 * (result[metric] - result[f'{metric}_local_reference'])
    return result.drop(columns=['baseline', 'delta_auroc'])


def run(root):
    coco = json.loads((root / 'config.json').read_text(encoding='utf-8'))['coco_calibration']
    records = []
    for dataset in DATASETS:
        rows, features, _ = load_features(root, dataset)
        if dataset == 'genimage':
            calibration = calibrate(root, rows, features, coco)
        records.extend(performance(rows, scores_for_views(features, coco, calibration), dataset))
    table = pd.DataFrame(records)
    table = table[table.method != 'Late Local']
    checked = check_prior_scores(table, root)
    result = compare(table)
    out = root / 'global_local_response'
    out.mkdir(exist_ok=True)
    write_csv(result, out / 'comparison.csv')
    macro = result[result.generator != 'pooled'].groupby(['dataset', 'scope', 'view', 'method'], as_index=False)
    metric_columns = [col for col in result if 'auroc' in col or 'tpr_at_fpr5' in col]
    write_csv(macro[metric_columns].mean(), out / 'generator_macro.csv')
    write_json(dict(reference='GenImage exploration Real', ddof=1, moments=calibration,
                    original_ensemble_calibration=coco, prior_scores_verified=checked,
                    global_response='absolute Stable Rank change',
                    local_response='mean absolute adjacent cosine change at indices 19-22',
                    joint_weights={'global': .5, 'local': .5},
                    ensemble_weights={'original_ensemble': .5, 'standardized_response': .5}),
               out / 'calibration.json')
    pooled = result[result.generator.eq('pooled') & ((result.dataset != 'genimage') | result.scope.eq('validation'))]
    print(pooled[['dataset', 'view', 'method', 'auroc', 'tpr_at_fpr5', 'delta_auroc_vs_ensemble_pp',
                  'delta_auroc_vs_local_pp']].to_string(index=False, float_format=lambda value: f'{value:.5f}'), flush=True)
    print(f'[Complete] {out / "comparison.csv"}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, nargs='?', default=Path('outputs/perturbation'))
    run(parser.parse_args().run)
