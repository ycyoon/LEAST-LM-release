"""Verify the included prospective records using Python's standard library only.

Run from any directory: python /path/to/short_paper/core_records/verify.py
No checkpoints, GPU, network, third-party package, or original repository needed.
This audits recorded hashes/tokens and reruns numerical scoring, not inference.
"""
import ast
from collections import Counter
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import zipfile

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent


def sha(data):
    return hashlib.sha256(data).hexdigest()


def indexed(rows):
    result = {(r['layer'], r['call_index']): r for r in rows}
    assert len(result) == len(rows), 'Duplicate event key'
    return result


def scorers():
    # Execute the exact upstream function ASTs without importing its torch dataset.
    tree = ast.parse((PAPER/'inspection_sources/upstream/gsm8k/dataset.py').read_text())
    names = {'extract_answer', 'is_correct'}
    constants = {'ANS_RE', 'INVALID_ANS'}
    body = [n for n in tree.body if
            isinstance(n, ast.FunctionDef) and n.name in names or
            isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in constants for t in n.targets)]
    assert {n.name for n in body if isinstance(n, ast.FunctionDef)} == names
    official = {'re': re}
    exec(compile(ast.Module(body=body, type_ignores=[]), 'pinned_gsm8k_functions', 'exec'), official)
    spec = importlib.util.spec_from_file_location('final_number', PAPER/'inspection_sources/scripts/integrity_final_value_20260917.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return official, module


def verify_case(case, records, reference, scores, plan, methods, official, numerical):
    seal = records['COMPLETE']
    assert seal['passed_validity_gates']
    assert (seal['id'], seal['model'], seal['dataset']) == (case['id'], case['model'], case['dataset'])
    assert reference['id'] == case['id'] and reference['dataset'] == case['dataset']
    assert reference['original_input_sha256'] == seal['files']['INPUT.json']
    assert plan['companion_ids'] == [c['id'] for c in reference['companions']]
    conditions = {m+'_'+w for m in methods for w in ['A','B']}
    if case['intervention_performed']:
        conditions |= {m+'_'+w for m in ['trace','own','cross','restored'] for w in ['A','B']}
    assert set(scores) == conditions
    assert set(records) == conditions | {'COMPLETE', 'PLAN'} | ({'COUNTS'} if case['intervention_performed'] else set())
    assert len({records[c]['audit']['first_target_logits_sha256'] for c in conditions}) == 1
    math_answers = 0
    for c in conditions:
        target = records[c]['target']
        assert target['generated_tokens'] == len(target['ids']) <= reference['max_new_tokens']
        assert target['finish_reason'] in ['eos', 'length']
        if case['dataset'] == 'gsm8k':
            text = target['text']
            n = json.loads(json.dumps(numerical.evaluate(text, reference['answers'][0])))
            assert n == scores[c]['final_value'], (case['id'], c, 'final_number')
            correct = bool(official['is_correct'](text, {'answer': reference['reference_completion']}))
            extracted = official['extract_answer'](text)
            o = dict(primary_score=float(correct), correctness=correct, em=float(correct),
                     metric_name='official_gsm8k_exact', normalized_answer=extracted,
                     parse_valid=extracted != official['INVALID_ANS'])
            assert o == scores[c]['official'], (case['id'], c, 'official')
            math_answers += 1
    changes = {}
    for method in methods:
        a, b = [records[method+'_'+w]['target'] for w in ['A','B']]
        changes[method] = dict(text=a['text'] != b['text'], tokens=a['ids'] != b['ids'])
        if method != 'native4':
            assert a == b
    native = [records['native4_'+w] for w in ['A','B']]
    initial = [{k: e['raw_target_sha256'] for k,e in indexed(r['cache_fingerprints']).items() if e['call_index'] < 2} for r in native]
    assert initial[0] and initial[0] == initial[1]
    assert changes['native4']['text'] == seal['native_text_changed']
    numerical_pair = None
    if case['dataset'] == 'gsm8k':
        a, b = [scores['native4_'+w] for w in ['A','B']]
        av, bv = a['final_value'], b['final_value']
        resolved = av['status'] == bv['status'] == 'resolved'
        category = 'unresolved' if not resolved else 'different' if av['value'] != bv['value'] else 'same'
        numerical_pair = dict(category=category, official_change=a['official']['correctness'] != b['official']['correctness'],
                              correctness_change=resolved and av['correct'] != bv['correct'])
    directions = []
    if case['intervention_performed']:
        fields = ['target','companion','audit','final_inventory','quantization_events',
                  'generation_steps','weight_bytes','cache_fingerprints']
        for wi, world in enumerate(['A','B']):
            stock = records['native4_'+world]
            for mode in ['trace','own','restored']:
                assert all(stock[k] == records[mode+'_'+world][k] for k in fields), (case['id'], mode)
            trace = indexed(records['trace_'+world]['optimizer_traces'])
            own = indexed(records['own_'+world]['optimizer_traces'])
            assert trace.keys() == own.keys()
            assert records['COUNTS'][wi] == {f'{k[0]}:{k[1]}': t['executed_updates'] for k,t in trace.items()}
            for key,t in own.items():
                assert t['executed_updates'] == t['forced_count'] == trace[key]['executed_updates']
                assert not t['donor_schedule_exhausted']
                assert t['final_update_retained'] and trace[key]['final_update_retained']
        for recipient, donor_world in [('A','B'),('B','A')]:
            donor, cross = records['native4_'+donor_world], records['cross_'+recipient]
            schedule = indexed(records['trace_'+donor_world]['optimizer_traces'])
            traces = indexed(cross['optimizer_traces'])
            for key,t in traces.items():
                if key in schedule:
                    assert t['executed_updates'] == t['forced_count'] == schedule[key]['executed_updates']
                else:
                    assert t['donor_schedule_exhausted']
            events = [{k:e for k,e in indexed(r['cache_fingerprints']).items()
                       if e['forward_step'] <= r['target']['generated_tokens']} for r in [donor,cross]]
            a,b = events
            exhausted = any(t['donor_schedule_exhausted'] and t['forward_step'] <= cross['target']['generated_tokens'] for t in traces.values())
            raw = sum(k in b and e['raw_target_sha256'] == b[k]['raw_target_sha256'] for k,e in a.items())
            reconstructed = sum(k in b and e['reconstructed_target_sha256'] == b[k]['reconstructed_target_sha256'] for k,e in a.items())
            token_transfer = donor['target'] == cross['target']
            full = token_transfer and a.keys() == b.keys() and not exhausted and raw == reconstructed == len(a)
            directions.append(dict(recipient=recipient, donor=donor_world, events=len(a), raw_matches=raw,
                                   reconstructed_matches=reconstructed, full_transfer=full,
                                   output_transfer=token_transfer, exhausted_before_target_end=exhausted))
    return changes, numerical_pair, directions, math_answers


def main():
    manifest = json.loads((HERE/'MANIFEST.json').read_text())
    assert sha((HERE/'records.zip').read_bytes()) == manifest['records_zip_sha256']
    official, numerical = scorers()
    coverage = {(r['model'], r['target_id']) for r in csv.DictReader((PAPER/'record_summaries/prospective_coverage.csv').open())}
    expected = {(r['model'], r['id']) for r in manifest['cases']}
    assert len(expected) == len(manifest['cases']) == 384 and expected == coverage
    totals = {m: Counter(pairs=0,text=0,tokens=0) for m in manifest['methods']}
    cross = Counter()
    correctness = math_answers = interventions = transfers = target_events = 0
    with zipfile.ZipFile(HERE/'records.zip') as z:
        assert set(z.namelist()) == set(manifest['files']) and len(z.namelist()) == len(manifest['files'])
        def get(name):
            data = z.read(name)
            assert sha(data) == manifest['files'][name], name
            return json.loads(data)
        for case in manifest['cases']:
            folder = case['folder']
            seal = get(folder+'/COMPLETE.json')
            records = {'COMPLETE': seal}
            for name, h in seal['files'].items():
                if name == 'INPUT.json':
                    continue
                assert manifest['files'][folder+'/'+name] == h
                records[Path(name).stem] = get(folder+'/'+name)
            changes, pair, directions, rescored = verify_case(case, records, get(folder+'/reference.json'),
                get(folder+'/scores.json'), records['PLAN'], manifest['methods'], official, numerical)
            math_answers += rescored
            for m,d in changes.items():
                totals[m].update(pairs=1, text=int(d['text']), tokens=int(d['tokens']))
            if pair:
                cross[pair['official_change'], pair['category']] += 1
                correctness += int(pair['correctness_change'])
            interventions += bool(directions)
            transfers += bool(directions) and all(d['full_transfer'] for d in directions)
            target_events += sum(d['events'] for d in directions)
    assert totals['native4']['text'] == 170 and interventions == transfers == 170
    assert correctness == 8 and sum(v for (p,_),v in cross.items() if p) == 16
    assert cross == Counter({(True,'same'):5,(True,'different'):6,(True,'unresolved'):5,
                             (False,'same'):232,(False,'different'):3,(False,'unresolved'):5})
    report = dict(passed=True, pairs=384, baseline_answers=384*2*len(manifest['methods']),
                  controls={m:dict(c) for m,c in totals.items()}, arithmetic_answers_rescored=math_answers,
                  native_arithmetic_cross=[dict(official_change=k[0],number_relation=k[1],count=v) for k,v in sorted(cross.items())],
                  native_final_number_correctness_changes=correctness, intervention_pairs=interventions,
                  bidirectional_transfers=transfers, transferred_target_events=target_events,
                  scope='Saved-record consistency and arithmetic rescoring only. QA scores are retained, not rescored. No token re-decoding, GPU regeneration, human assessment or external replication.')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
