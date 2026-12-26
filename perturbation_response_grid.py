"""Evaluate every Global/Local/Late Local response subset from the cached features on CPU."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from perturbation_ensemble import COUNTS, GROUPS, METRICS, ensemble_reference, zscore
from perturbation_global_response import global_response
from perturbation_report import (
    DATASETS, VIEWS, direct_scores, ensemble_ll_score, load_features, performance, response, standardization,
)
from phase5a import write_csv, write_json


COMPONENTS = ('Global', 'Local', 'Late Local')
SUBSETS = tuple(group for size in (1, 2, 3) for group in combinations(COMPONENTS, size))
BASES = ('Ensemble', 'Ensemble(LL)')
RESPONSE_ONLY = 'Response only'
KEYS = GROUPS + COUNTS + ['view', 'method']


def response_name(group):
    return ' + '.join(group) + ' Response'


def method_name(base, group):
    name = response_name(group)
    return name if base == RESPONSE_ONLY else f'{base} + ({name})'


def components(original, transformed):
    # Pair the same image and the same cosine positions across the two views.
    local = np.abs(transformed[:, 1:23].astype(np.float64) - original[:, 1:23]).mean(axis=1)
    return {'Global': global_response(original, transformed), 'Local': local,
            'Late Local': response(original, transformed)}


def response_subsets(raw, primitive_stats):
    normalized = {name: zscore(values, primitive_stats[name]) for name, values in raw.items()}
    return {group: (raw[group[0]] if len(group) == 1 else sum(normalized[name] for name in group) / len(group))
            for group in SUBSETS}


def fit_reference(root, rows, features, coco):
    keep, previous = ensemble_reference(root, rows, features, coco)
    original = features['original'][keep]
    baselines = {BASES[0]: previous['ensemble'],
                 BASES[1]: standardization(ensemble_ll_score(original, coco))}
    perturbations = {}
    for view in VIEWS[1:]:
        raw = components(original, features[view][keep])
        primitives = {name: standardization(raw[name]) for name in COMPONENTS[:2]}
        primitives['Late Local'] = previous[view]
        reactions = response_subsets(raw, primitives)
        mixing = {response_name(group): (primitives[group[0]] if len(group) == 1 else standardization(values))
                  for group, values in reactions.items()}
        perturbations[view] = {'primitives': primitives, 'mixing': mixing}
    return dict(n=int(keep.sum()), baselines=baselines, perturbations=perturbations)


def score_views(features, coco, reference):
    original = features['original']
    raw_bases = direct_scores(original, coco)
    raw_bases['Ensemble(LL)'] = ensemble_ll_score(original, coco)
    bases = {name: zscore(raw_bases[name], reference['baselines'][name]) for name in BASES}
    # Late Local is the shared evaluator's internal reference for new method names.
    scores = {'original': {name: raw_bases[name] for name in (*BASES, 'Late Local')}}
    for view in VIEWS[1:]:
        calibration = reference['perturbations'][view]
        raw = components(original, features[view])
        reactions = response_subsets(raw, calibration['primitives'])
        scores[view] = {}
        for group, values in reactions.items():
            name = response_name(group)
            scores[view][name] = values
            reaction = zscore(values, calibration['mixing'][name])
            for base in BASES:
                scores[view][method_name(base, group)] = (bases[base] + reaction) / 2
    return scores


def verify_previous(table, root):
    old_methods = {'Ensemble': 'Ensemble'}
    for old_name, group in [('Global Response', ('Global',)), ('Local Response', ('Late Local',)),
                            ('Global + Local Response', ('Global', 'Late Local'))]:
        old_methods[old_name] = response_name(group)
        old_methods[f'Ensemble + {old_name}'] = method_name('Ensemble', group)
    expected_results = {
        'global_local_response/comparison.csv': old_methods,
        'report/one_forward_scores.csv': {name: name for name in BASES},
    }
    verified = []
    for file, mapping in expected_results.items():
        path = root / file
        if not path.is_file():
            continue
        prior = pd.read_csv(path, usecols=KEYS + METRICS, float_precision='round_trip')
        prior = prior[prior.method.isin(mapping)].copy()
        if file == 'report/one_forward_scores.csv':
            prior = prior[prior.view.eq('original')]
        prior['method'] = prior.method.map(mapping)
        found = table.loc[table.method.isin(mapping.values()), KEYS + METRICS]
        pairs = found.merge(prior, on=KEYS, how='outer', validate='one_to_one', suffixes=('', '_prior'), indicator=True)
        if not pairs['_merge'].eq('both').all() or any(not np.allclose(
                pairs[metric], pairs[f'{metric}_prior'], rtol=0, atol=1e-12) for metric in METRICS):
            raise ValueError(f'Cached scores do not reproduce {file}')
        verified.append(file)
    return verified


def comparisons(table):
    tags = {method_name(base, group): (base, response_name(group))
            for base in (RESPONSE_ONLY, *BASES) for group in SUBSETS}
    tags.update({base: (base, 'Original') for base in BASES})
    table = table.drop(columns=['baseline', 'delta_auroc']).copy()
    table['base'] = table.method.map({method: tag[0] for method, tag in tags.items()})
    table['response'] = table.method.map({method: tag[1] for method, tag in tags.items()})
    panel = GROUPS + COUNTS
    for base, tag in zip(BASES, ('ensemble', 'ensemble_ll')):
        reference = table.loc[table.response.eq('Original') & table.base.eq(base), panel + METRICS].rename(
            columns={metric: f'{metric}_original_{tag}' for metric in METRICS})
        table = table.merge(reference, on=panel, how='left', validate='many_to_one')
        if table[f'auroc_original_{tag}'].isna().any():
            raise ValueError(f'Missing original {base} for an evaluation group')
        for metric in METRICS:
            table[f'delta_{metric}_vs_{tag}_pp'] = 100 * (table[metric] - table[f'{metric}_original_{tag}'])
    by_view = panel + ['base', 'view']
    late = table.loc[table.response.eq(response_name(('Late Local',))), by_view + METRICS].rename(
        columns={metric: f'{metric}_late_only' for metric in METRICS})
    table = table.merge(late, on=by_view, how='left', validate='many_to_one')
    for metric in METRICS:
        table[f'delta_{metric}_vs_late_response_pp'] = 100 * (table[metric] - table[f'{metric}_late_only'])
    return table


def run(root):
    coco = json.loads((root / 'config.json').read_text(encoding='utf-8'))['coco_calibration']
    records = []
    for dataset in DATASETS:
        rows, features, _ = load_features(root, dataset)
        if dataset == 'genimage':
            reference = fit_reference(root, rows, features, coco)
        records.extend(performance(rows, score_views(features, coco, reference), dataset))
    table = pd.DataFrame(records)
    table = table.loc[table.method.ne('Late Local')]
    verified = verify_previous(table, root)
    result = comparisons(table)
    out = root / 'response_grid'
    out.mkdir(exist_ok=True)
    write_csv(result, out / 'comparison.csv')
    macro = result.loc[result.generator.ne('pooled')].groupby(['dataset', 'scope', 'view', 'method', 'base', 'response'],
                                                               as_index=False)
    summary_columns = [col for col in result if 'auroc' in col or 'tpr_at_fpr5' in col]
    write_csv(macro[summary_columns].mean(), out / 'generator_macro.csv')
    write_json(dict(reference='GenImage exploration Real', ddof=1, moments=reference,
                    original_calibration=coco, fusion_base_weight=.5, fusion_response_weight=.5,
                    response_components={'Global': 'abs Stable Rank change',
                                         'Local': 'mean abs adjacent cosine change at indices 1-22',
                                         'Late Local': 'mean abs adjacent cosine change at indices 19-22'},
                    prior_scores_verified=verified), out / 'calibration.json')
    shown = result[result.generator.eq('pooled') & ((result.dataset != 'genimage') | result.scope.eq('validation'))]
    changed = shown[shown.view.ne('original')]
    best = changed.loc[changed.groupby(['dataset', 'view', 'base']).auroc.idxmax()]
    print(shown.loc[shown.view.eq('original'), ['dataset', 'base', 'auroc', 'tpr_at_fpr5']].round(5).to_string(index=False))
    print('[Highest AUROC in each response and baseline group]', flush=True)
    print(best[['dataset', 'view', 'base', 'response', 'auroc', 'tpr_at_fpr5']].round(5).to_string(index=False), flush=True)
    print(f'[Complete] {out / "comparison.csv"}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, nargs='?', default=Path('outputs/perturbation'))
    run(parser.parse_args().run)
