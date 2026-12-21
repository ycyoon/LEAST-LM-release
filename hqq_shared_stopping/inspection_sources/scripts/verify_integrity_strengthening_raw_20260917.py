"""Reconstruct the recorded causal audit from sealed JSON, without inference.

Only the Python standard library is required. This does not rerun official
scorers or reproduce the recorded GPU execution. It verifies source hashes,
control equality, donor-count use and full recorded target mediation.
"""
import argparse
import datetime
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            value.update(chunk)
    return value.hexdigest()


def indexed(rows):
    result = {(r['layer'], r['call_index']): r for r in rows}
    assert len(result) == len(rows), 'Duplicate layer/call key'
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--analysis', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--partial', action='store_true', help='Audit a clearly labeled partial snapshot for tool preflight only')
    args = parser.parse_args()
    base = Path(args.analysis)
    marker = read(base/'COMPLETE.json')
    assert marker['passed'] and (marker['complete_study'] or args.partial)
    methods = list(read(args.config)['methods'])
    for path, digest in marker['files'].items():
        assert sha(path) == digest, path
    causal = [json.loads(s) for s in (base/'CAUSAL.jsonl').read_text().splitlines()]
    expected = {(r['model'], r['id']): r for r in causal}
    assert len(expected) == len(causal) == len(marker['case_markers']) == marker['counts']['completed_cases']
    if not args.partial:
        assert len(expected) == 400
    totals = dict(cases=0, files=0, bytes=0, interventions=0,
                  changed_interventions=0, exact_changed_interventions=0)
    checked = {}
    for path, digest in marker['case_markers'].items():
        seal_path = Path(path)
        assert sha(seal_path) == digest, path
        seal = read(path)
        assert seal['passed_validity_gates']
        root = seal_path.parent
        for name, file_digest in seal['files'].items():
            relative = Path(name)
            assert relative.name == name, name
            source = root/name
            assert sha(source) == file_digest, str(source)
            totals['files'] += 1
            totals['bytes'] += source.stat().st_size
        conditions = {f'{m}_{w}' for m in methods for w in ['A', 'B']}
        if seal['intervention_performed']:
            conditions |= {f'{m}_{w}' for m in ['trace','own','cross','restored'] for w in ['A','B']}
        actual = {Path(n).stem for n in seal['files'] if n not in ['INPUT.json','PLAN.json','COUNTS.json']}
        assert actual == conditions, str(root)
        records = {n: read(root/(n+'.json')) for n in conditions}
        assert len({r['audit']['first_target_logits_sha256'] for r in records.values()}) == 1
        for method in methods:
            if method != 'native4':
                assert records[method+'_A']['target'] == records[method+'_B']['target']
        native_a, native_b = [records['native4_'+w] for w in ['A','B']]
        initial = [{k: e['raw_target_sha256'] for k,e in indexed(r['cache_fingerprints']).items()
                    if e['call_index'] < 2} for r in [native_a,native_b]]
        assert initial[0] and initial[0] == initial[1]
        changed = native_a['target']['text'] != native_b['target']['text']
        assert changed == seal['native_text_changed']
        result = expected[(seal['model'], seal['id'])]
        assert result['native_text_changed'] == changed
        assert result['intervention_performed'] == seal['intervention_performed']
        directions = []
        if seal['intervention_performed']:
            totals['interventions'] += 1
            fields = ['target','companion','audit','final_inventory','quantization_events',
                      'generation_steps','weight_bytes','cache_fingerprints']
            for world in ['A','B']:
                stock = records['native4_'+world]
                for mode in ['trace','own','restored']:
                    assert all(stock[k] == records[mode+'_'+world][k] for k in fields)
                trace = indexed(records['trace_'+world]['optimizer_traces'])
                own = indexed(records['own_'+world]['optimizer_traces'])
                assert trace.keys() == own.keys()
                for key, item in own.items():
                    assert item['executed_updates'] == item['forced_count'] == trace[key]['executed_updates']
                    assert not item['donor_schedule_exhausted']
                    assert item['final_update_retained'] and trace[key]['final_update_retained']
            for recipient, donor_world in [('A','B'),('B','A')]:
                donor = records['native4_'+donor_world]
                cross = records['cross_'+recipient]
                schedule = indexed(records['trace_'+donor_world]['optimizer_traces'])
                for key, item in indexed(cross['optimizer_traces']).items():
                    if key in schedule:
                        assert item['executed_updates'] == item['forced_count'] == schedule[key]['executed_updates']
                    else:
                        assert item['donor_schedule_exhausted']
                events = []
                for record in [donor,cross]:
                    events.append({k:e for k,e in indexed(record['cache_fingerprints']).items()
                                   if e['forward_step'] <= record['target']['generated_tokens']})
                left, right = events
                exhausted = any(t['donor_schedule_exhausted'] and t['forward_step'] <= cross['target']['generated_tokens']
                                for t in cross['optimizer_traces'])
                counts = {field: sum(k in right and e[field] == right[k][field] for k,e in left.items())
                          for field in ['raw_target_sha256','reconstructed_target_sha256']}
                d = dict(recipient=recipient, donor=donor_world,
                         output_transfer=donor['target'] == cross['target'], target_events=len(left),
                         matched_raw=counts['raw_target_sha256'], matched_cache=counts['reconstructed_target_sha256'],
                         same_event_keys=left.keys() == right.keys(), exhausted_before_target_end=exhausted,
                         rolling_target_events=sum(e['call_index'] >= 2 for e in left.values()))
                d['full_mediation'] = (d['output_transfer'] and d['same_event_keys'] and not exhausted
                                       and d['matched_raw'] == d['matched_cache'] == len(left))
                directions.append(d)
        exact = bool(directions) and all(d['full_mediation'] for d in directions)
        assert directions == result['directions'], str(root)
        assert exact == result['bidirectional_full_mediation']
        # Failed transfers would be retained; exact transfer is not an admission gate.
        totals['changed_interventions'] += int(changed and bool(directions))
        totals['exact_changed_interventions'] += int(changed and exact)
        totals['cases'] += 1
        checked[str(seal_path)] = digest
    output = dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), passed=True,
                  complete_study=marker['complete_study'] and not args.partial,
                  totals=totals, case_markers=checked, source_sha256=sha(__file__),
                  analysis_marker_sha256=sha(base/'COMPLETE.json'),
                  scope='Independent reconstruction from sealed raw condition JSON; no inference, no rescoring, no external replication. Cache hashes include stored masked padding; full mediation is bounded by EOS or the output cap.')
    with Path(args.output).open('x') as stream:
        json.dump(output, stream, indent=2); stream.write('\n')
    print(json.dumps(totals))


if __name__ == '__main__':
    main()
