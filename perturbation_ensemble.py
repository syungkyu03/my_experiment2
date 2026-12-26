"""Compare Ensemble plus each perturbation response on the saved features (CPU)."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from phase5a import write_csv, write_json
from perturbation_report import (
    DATASETS, VIEWS, direct_scores, load_features, performance, response,
    response_reference, standardization,
)


METHOD = 'Ensemble + Response'
LATE_METHOD = 'Late + Response'
GROUPS = ['dataset', 'scope', 'generator']
COUNTS = ['real_n', 'fake_n']
METRICS = ['auroc', 'tpr_at_fpr5']


def zscore(values, moments):
    mean, std = moments
    return (values - mean) / std


def fusion_scores(features, coco, calibration):
    original = features['original']
    base = direct_scores(original, coco)
    ensemble = zscore(base['Ensemble'], calibration['ensemble'])
    late = zscore(base['Late Local'], calibration['late'])
    scores = {'original': {name: base[name] for name in ('Ensemble', 'Late Local')}}
    for view in VIEWS[1:]:
        reaction = zscore(response(original, features[view]), calibration[view])
        scores[view] = {LATE_METHOD: (late + reaction) / 2, METHOD: (ensemble + reaction) / 2}
    return scores


def check_baselines(table, path):
    if not path.is_file():
        return False
    keys = GROUPS + ['view', 'method']
    original = pd.read_csv(path, usecols=keys + COUNTS + METRICS, float_precision='round_trip')
    baselines = table[(table.method == LATE_METHOD) | ((table.method == 'Ensemble') & (table.view == 'original'))]
    prior = original[(original.method == LATE_METHOD) | ((original.method == 'Ensemble') & (original.view == 'original'))]
    paired = baselines[keys + COUNTS + METRICS].merge(prior, on=keys, how='outer', validate='one_to_one',
                                                    indicator=True, suffixes=('', '_prior'))
    if (not paired['_merge'].eq('both').all() or any(not paired[col].equals(paired[f'{col}_prior']) for col in COUNTS)
            or any(not np.allclose(paired[col], paired[f'{col}_prior'], atol=1e-12, rtol=0) for col in METRICS)):
        raise ValueError('Cached scores do not reproduce the previous Ensemble and Late + Response results')
    return True


def comparison_table(table):
    original = table[(table.method == 'Ensemble') & (table.view == 'original')][GROUPS + COUNTS + METRICS]
    original = original.rename(columns={metric: f'ensemble_original_{metric}' for metric in METRICS})
    by_view = GROUPS + COUNTS + ['view']
    late = table[table.method == LATE_METHOD][by_view + METRICS]
    late = late.rename(columns={metric: f'late_response_{metric}' for metric in METRICS})
    combined = table[table.method == METHOD][by_view + METRICS]
    combined = combined.rename(columns={metric: f'ensemble_response_{metric}' for metric in METRICS})
    result = combined.merge(late, on=by_view, validate='one_to_one').merge(
        original, on=GROUPS + COUNTS, validate='many_to_one')
    if len(result) != len(combined) or len(result) != len(late):
        raise ValueError('Incomplete three-way comparison')
    for metric in METRICS:
        new = result[f'ensemble_response_{metric}']
        result[f'delta_{metric}_vs_ensemble_pp'] = 100 * (new - result[f'ensemble_original_{metric}'])
        result[f'delta_{metric}_vs_late_response_pp'] = 100 * (new - result[f'late_response_{metric}'])
    return result


def ensemble_reference(root, rows, features, coco):
    reference, calibration = response_reference(rows, features, coco)
    path = root / 'report' / 'response_calibration.json'
    if path.is_file():
        previous = json.loads(path.read_text(encoding='utf-8'))
        if (int(reference.sum()) != previous['reference_n'] or any(
                not np.allclose(calibration[name], previous['moments'][name], atol=1e-12, rtol=0)
                for name in calibration)):
            raise ValueError('GenImage calibration differs from the previous perturbation run')
        calibration = previous['moments']
    original = direct_scores(features['original'], coco)['Ensemble']
    calibration['ensemble'] = standardization(original[reference])
    return reference, calibration


def run(root):
    config = json.loads((root / 'config.json').read_text(encoding='utf-8'))
    coco = config['coco_calibration']
    records = []
    for dataset in DATASETS:
        rows, features, _ = load_features(root, dataset)
        if dataset == 'genimage':
            reference, calibration = ensemble_reference(root, rows, features, coco)
            reference_n = int(reference.sum())
        records.extend(performance(rows, fusion_scores(features, coco, calibration), dataset))

    table = pd.DataFrame(records)
    checked = check_baselines(table, root / 'report' / 'performance.csv')
    result = comparison_table(table)
    out = root / 'ensemble_response'
    out.mkdir(exist_ok=True)
    write_csv(result, out / 'comparison.csv')
    columns = [col for col in result if 'auroc' in col or 'tpr_at_fpr5' in col]
    macro = result.loc[result.generator != 'pooled'].groupby(['dataset', 'scope', 'view'], as_index=False)
    write_csv(macro[columns].mean(), out / 'generator_macro.csv')
    write_json(dict(reference='GenImage exploration Real', reference_n=reference_n, ddof=1,
                    moments=calibration, original_ensemble_calibration=coco,
                    perturbation_weights={'base': .5, 'response': .5},
                    response_indices=[19, 20, 21, 22], previous_results_verified=checked),
               out / 'calibration.json')
    shown = result[result.generator.eq('pooled') & ((result.dataset != 'genimage') | result.scope.eq('validation'))]
    print(shown[['dataset', 'view', 'ensemble_original_auroc', 'late_response_auroc', 'ensemble_response_auroc',
                 'delta_auroc_vs_ensemble_pp', 'delta_auroc_vs_late_response_pp']]
          .to_string(index=False, float_format=lambda value: f'{value:.5f}'), flush=True)
    print(f'[Complete] {out / "comparison.csv"}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, nargs='?', default=Path('outputs/perturbation'))
    run(parser.parse_args().run)
