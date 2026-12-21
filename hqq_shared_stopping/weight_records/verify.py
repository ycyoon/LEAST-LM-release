"""Audit supplied fresh weight records with the Python standard library only.

Reads records; does not run models or quantizers. Arithmetic is rescored; QA
labels are retained. Token IDs, EOS and padded input hashes are checked, but
decoding requires the separate original-checkpoint audit.
"""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import struct
import zipfile


def sha(data):
    return hashlib.sha256(data).hexdigest()


def tensor_hash(values):
    return sha(struct.pack('<' + 'f' * len(values), *values))


def verify(root):
    manifest = json.loads((root / 'MANIFEST.json').read_text())
    assert sha((root / 'records.zip').read_bytes()) == manifest['records_zip_sha256']
    path = root.parent / 'core_records' / 'verify.py'
    spec = importlib.util.spec_from_file_location('core_record_audit', path)
    core = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(core)
    official, numerical = core.scorers()
    with zipfile.ZipFile(root / 'records.zip') as archive:
        assert len(archive.namelist()) == len(set(archive.namelist()))
        assert set(archive.namelist()) == set(manifest['files'])
        blobs = {}
        for name in archive.namelist():
            blobs[name] = archive.read(name)
            assert sha(blobs[name]) == manifest['files'][name], name
        get = lambda name: json.loads(blobs[name])
        settings, references, catalog, plans = [get(f + '.json') for f in ['SETTINGS', 'INPUTS', 'CATALOG', 'PLANS']]
        summary = get('SUMMARY.json')
        assert len(references) == sum(settings['question_counts'].values())
        assert len({r['question_hash'] for r in references.values()}) == len(references)
        counts = Counter(); effects = {}; weight_checks = {}; results = []
        for model in settings['models']:
            info = settings['model_details'][model]
            reference_plans = {p['id']: p for p in plans[model]}
            assert len(reference_plans) == len(plans[model])
            selected = [q for p in plans[model] for q in p['item_ids']]
            assert len(selected) == len(set(selected)) == len(references)
            assert set(selected) == set(references)
            for plan in plans[model]:
                assert len(plan['item_ids']) == settings['batch_size']
                hashes = []
                for q in plan['item_ids']:
                    ids = catalog[model][q]['ids']
                    padding = plan['width'] - len(ids)
                    assert padding >= 0
                    padded = [info['pad_token_id']] * padding + ids
                    mask = [0] * padding + [1] * len(ids)
                    positions = [1] * padding + list(range(len(ids)))
                    hashes.append({k: tensor_hash(v) for k, v in [
                        ('input_ids', padded), ('attention_mask', mask), ('position_ids', positions)]})
                    assert references[q]['max_new_tokens'] == plan['max_new_tokens']
                assert hashes == plan['input_hashes'], (model, plan['id'])
            rows = [json.loads(line) for line in blobs[model + '/CALLS.jsonl'].splitlines()]
            expected = {(method, p) for method in settings['methods'] for p in reference_plans}
            assert len(rows) == len(expected)
            assert {(r['method'], r['plan']['id']) for r in rows} == expected
            lookup = {}
            for row in rows:
                plan = reference_plans[row['plan']['id']]
                assert row['model'] == model and row['plan'] == plan
                assert row['input_hashes'] == plan['input_hashes']
                assert len(row['outputs']) == settings['batch_size']
                for q, answer in zip(plan['item_ids'], row['outputs']):
                    assert q == answer['id']
                    assert (row['method'], q) not in lookup
                    ids = answer['ids']; eos = set(info['eos_ids'])
                    assert 0 < len(ids) <= plan['max_new_tokens']
                    assert not any(t in eos for t in ids[:-1])
                    assert answer['finish_reason'] == ('eos' if ids[-1] in eos else 'length')
                    if answer['finish_reason'] == 'length':
                        assert len(ids) == plan['max_new_tokens']
                    reference = references[q]
                    if reference['dataset'] == 'gsm8k':
                        actual = json.loads(json.dumps(numerical.evaluate(answer['text'], reference['answers'][0])))
                        assert actual == answer['final_value']
                        correct = bool(official['is_correct'](answer['text'], {'answer': reference['reference_completion']}))
                        extracted = official['extract_answer'](answer['text'])
                        score = dict(primary_score=float(correct), correctness=correct, em=float(correct),
                                     metric_name='official_gsm8k_exact', normalized_answer=extracted,
                                     parse_valid=extracted != official['INVALID_ANS'])
                        assert score == answer['official']
                        counts['arithmetic_answers_rescored'] += 1
                    else:
                        assert answer['final_value'] is None
                    lookup[row['method'], q] = answer
                    counts['answers'] += 1
                counts['calls'] += 1
            original = get(model + '/ORIGINAL_WEIGHTS.json')
            layers = settings['expected_layers'][model]
            assert len(original) == 7 * layers
            weights = {method: get(model + '/' + method + '_WEIGHTS.json') for method in settings['methods']}
            assert weights['full']['weights'] == {}
            qkv = {n for n in original if any(n.endswith('.' + x + '_proj') for x in ['q', 'k', 'v'])}
            assert len(qkv) == 3 * layers
            fixed_checks = 0
            for method, record in weights.items():
                if method == 'full':
                    continue
                assert set(record['weights']) == set(original)
                if method.startswith('fixed'):
                    checks = record['fixed_qkv_invariance']
                    assert len(checks) == layers
                    assert {c['layer'] for c in checks} == set(range(layers))
                    assert all(c['exact'] for c in checks)
                    fixed_checks += len(checks)
            separate = weights['native_separate']['weights']; fused = weights['native_fused']['weights']
            for n in set(original) - qkv:
                assert separate[n] == fused[n]
            changes = [n for n in qkv if separate[n]['reconstructed_bf16_sha256'] != fused[n]['reconstructed_bf16_sha256']]
            interventions = weights['native_fused']['native_qkv_causal_checks']
            assert len(interventions) == len(qkv) and {c['name'] for c in interventions} == qkv
            for c in interventions:
                assert c['bidirectional_exact']
                assert c['local_steps'] == separate[c['name']]['solver_steps'][0]
                assert c['shared_steps'] == fused[c['name']]['solver_steps'][0]
            weight_checks[model] = dict(changed_reconstructed_qkv=len(changes), qkv_matrices=len(qkv),
                                        recorded_matrix_interventions=len(interventions), recorded_fixed_layer_checks=fixed_checks)
            assert len(changes) == summary['weight_checks'][model]['changed_reconstructed_qkv']
            effect = Counter()
            for q, reference in references.items():
                x, y = lookup['native_separate', q], lookup['native_fused', q]
                ds = reference['dataset']
                effect[ds + '_questions'] += 1
                effect[ds + '_text_changes'] += x['text'] != y['text']
                effect[ds + '_token_changes'] += x['ids'] != y['ids']
                effect[ds + '_official_correctness_changes'] += x['official']['correctness'] != y['official']['correctness']
                if ds == 'gsm8k':
                    sx, sy = x['final_value'], y['final_value']; cx, cy = sx['correct'], sy['correct']
                    if cx is None or cy is None:
                        effect['gsm_unresolved_pairs'] += 1
                    else:
                        effect['gsm_resolved_pairs'] += 1
                        if cx != cy:
                            effect['gsm_content_flips'] += 1
                            effect['gsm_correct_to_wrong' if cx else 'gsm_wrong_to_correct'] += 1
                        elif sx['value'] != sy['value']:
                            effect['gsm_different_wrong_values'] += 1
                        elif cx is False:
                            effect['gsm_same_wrong_value'] += 1
            for key in set(effect) | set(summary['native_partition_effects'][model]):
                assert effect[key] == summary['native_partition_effects'][model].get(key, 0), (model, key)
            effects[model] = dict(effect)
            for method in settings['methods']:
                outputs = [(q, a) for (m, q), a in lookup.items() if m == method]
                arithmetic = [a for q, a in outputs if references[q]['dataset'] == 'gsm8k']
                qa = [a for q, a in outputs if references[q]['dataset'] == 'hotpotqa']
                assert len(arithmetic) == settings['question_counts']['gsm8k']
                assert len(qa) == settings['question_counts']['hotpotqa']
                c = Counter('unresolved' if a['final_value']['correct'] is None else 'correct' if a['final_value']['correct'] else 'wrong' for a in arithmetic)
                got = dict(model=model, method=method, gsm_correct=c['correct'], gsm_wrong=c['wrong'],
                           gsm_unresolved=c['unresolved'], gsm_official_correct=sum(a['official']['correctness'] for a in arithmetic),
                           qa_em=sum(a['official']['em'] for a in qa) / len(qa),
                           qa_f1=sum(a['official']['f1'] for a in qa) / len(qa),
                           length_limited=sum(a['finish_reason'] == 'length' for _, a in outputs),
                           gsm_accuracy_lower=c['correct'] / len(arithmetic),
                           gsm_accuracy_upper=(c['correct'] + c['unresolved']) / len(arithmetic))
                expected_row = next(r for r in summary['results'] if r['model'] == model and r['method'] == method)
                # Python versions differ by one ULP in summing QA F1 values.
                assert set(got) == set(expected_row)
                assert all(got[k] == expected_row[k] or k in {'qa_em', 'qa_f1'} and
                           math.isclose(got[k], expected_row[k], rel_tol=0, abs_tol=1e-12)
                           for k in got), (model, method, {
                    k: (got.get(k), expected_row.get(k)) for k in set(got) | set(expected_row)
                    if got.get(k) != expected_row.get(k)})
                results.append(got)
        assert counts['answers'] == summary['answers'] and counts['calls'] == summary['calls']
        return dict(passed=True, **counts, native_partition_effects=effects, weight_checks=weight_checks,
                    all_method_rows=len(results),
                    scope='Saved records and arithmetic rescoring. QA labels retained; no tokenizer decoding, GPU regeneration, numerical re-execution of matrix checks, or external replication.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    print(json.dumps(verify(parser.parse_args().root), indent=2))
