"""Recompute model-specific B4-cluster intervals from supplied weight records."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import zipfile

import numpy as np


def verify(root):
    spec = importlib.util.spec_from_file_location('weight_audit', root / 'verify.py')
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    audit.verify(root)
    with zipfile.ZipFile(root / 'records.zip') as archive:
        read = lambda name: json.loads(archive.read(name))
        settings, plans, summary = [read(n + '.json') for n in ['SETTINGS', 'PLANS', 'SUMMARY']]
        rng = np.random.default_rng(settings['statistics_seed'])
        checked = []
        for model in settings['models']:
            calls = [json.loads(line) for line in archive.read(model + '/CALLS.jsonl').splitlines()]
            lookup = {(r['method'], a['id']): a for r in calls for a in r['outputs']}
            for dataset in settings['question_counts']:
                batches = [p for p in plans[model] if p['dataset'] == dataset]
                metrics = ['text_changes', 'token_changes', 'official_pass_changes']
                metrics += ['confirmed_correctness_changes', 'unresolved_pairs'] if dataset == 'gsm8k' else ['f1_changes']
                vectors = {m: [] for m in metrics}
                for plan in batches:
                    values = {m: [] for m in metrics}
                    for q in plan['item_ids']:
                        x, y = lookup['native_separate', q], lookup['native_fused', q]
                        values['text_changes'].append(x['text'] != y['text'])
                        values['token_changes'].append(x['ids'] != y['ids'])
                        values['official_pass_changes'].append(x['official']['correctness'] != y['official']['correctness'])
                        if dataset == 'gsm8k':
                            cx, cy = x['final_value']['correct'], y['final_value']['correct']
                            values['confirmed_correctness_changes'].append(cx is not None and cy is not None and cx != cy)
                            values['unresolved_pairs'].append(cx is None or cy is None)
                        else:
                            values['f1_changes'].append(x['official']['f1'] != y['official']['f1'])
                    for metric in metrics:
                        vectors[metric].append(sum(values[metric]) / len(values[metric]))
                samples = rng.integers(0, len(batches), (settings['bootstrap_draws'], len(batches)))
                for metric in metrics:
                    vector = np.asarray(vectors[metric])
                    replicates = vector[samples].mean(axis=1)
                    low, high = np.percentile(replicates, [2.5, 97.5])
                    expected = next(r for r in summary['intervals'] if (r['model'], r['dataset'], r['endpoint']) == (model, dataset, metric))
                    assert expected['batch_clusters'] == len(batches)
                    assert expected['questions'] == settings['question_counts'][dataset]
                    assert expected['degenerate_interval'] == bool(np.ptp(replicates) == 0)
                    for key, value in [('rate', vector.mean()), ('low', low), ('high', high)]:
                        assert math.isclose(expected[key], float(value), rel_tol=0, abs_tol=1e-15), (model, dataset, metric, key)
                    checked.append(dict(model=model, dataset=dataset, endpoint=metric))
        assert len(checked) == len(summary['intervals'])
    return dict(passed=True, numpy_version=np.__version__, intervals=len(checked),
                seed=settings['statistics_seed'], bootstrap_draws=settings['bootstrap_draws'],
                scope='Descriptive per-model/dataset B4-cluster intervals for observed endpoints. Unresolved correctness stays unknown; a zero-event bootstrap is not a population upper bound.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    print(json.dumps(verify(parser.parse_args().root), indent=2))
