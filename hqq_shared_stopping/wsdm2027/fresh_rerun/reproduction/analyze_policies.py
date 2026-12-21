"""Audit completed policy runs and reconstruct their descriptive cost table."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def gm(values):
    return math.exp(statistics.mean(math.log(x) for x in values))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--table', type=Path)
    args = p.parse_args()
    cfg = read(Path(__file__).with_name('policy_evaluation.json'))
    groups = defaultdict(list)
    counts = dict(calls=0, measured=0, references=0)
    sources = {}
    environments = {}
    all_outputs_repeat = True
    for job in cfg['jobs']:
        folder = args.root / (job['id'] + '_cost')
        complete = read(folder / 'COMPLETE.json')
        assert not (folder / 'FAILURE.json').exists()
        recorded_cfg = read(folder / 'CONFIG.json')
        # Resource admission can change after interruption; scientific fields cannot.
        resource_floor = recorded_cfg.pop('minimum_free_mib')
        scientific_cfg = {k:v for k,v in cfg.items() if k != 'minimum_free_mib'}
        assert recorded_cfg == scientific_cfg
        assert sha(folder / 'CALLS.jsonl') == complete['calls_sha256']
        sources[job['id']] = complete['calls_sha256']
        environments[job['id']] = read(folder / 'ENVIRONMENT.json')
        assert 0 < resource_floor <= environments[job['id']]['free_bytes'] / 2**20
        environments[job['id']]['admission_minimum_free_mib'] = resource_floor
        rows = [json.loads(line) for line in (folder / 'CALLS.jsonl').read_text().splitlines()]
        expected = {(item, method, mode, rep) for item in job['input_ids']
                    for method in cfg['methods'] for mode in cfg['modes']
                    for rep in range(cfg['warmups'] + cfg['repeats'])}
        actual = [(r['item_id'],r['method'],r['mode'],r['repetition']) for r in rows]
        assert set(actual) == expected and len(actual) == len(expected)
        assert len(rows) == complete['calls'] == complete['expected_calls']
        outputs = {}
        references = {item:read(folder / (item + '_BF16.json')) for item in job['input_ids']}
        counts['references'] += len(references)
        for index, row in enumerate(rows):
            assert row['order_index'] == index
            assert row['model'] == job['model'] and row['dataset'] == job['dataset']
            assert row['measured'] == (row['repetition'] >= cfg['warmups'])
            assert math.isfinite(row['seconds']) and row['seconds'] > 0
            assert abs(row['seconds'] - (row['end'] - row['start'])) < 1e-9
            assert all(len(seq) == row['generation_steps'] for seq in row['output_ids'])
            key = (row['item_id'],row['method'],row['mode'])
            previous = outputs.setdefault(key, row['output_ids'])
            equal = previous == row['output_ids']
            assert equal == row['repeat_output_equal']
            all_outputs_repeat &= equal
            if row['mode'] == 'replay' or row['method'] == 'full':
                assert row['output_ids'] == references[row['item_id']]['output_ids']
            counts['calls'] += 1
            if row['measured']:
                counts['measured'] += 1
                groups[(job['id'],) + key].append(row)
        assert complete['outputs_repeat'] == all(r['repeat_output_equal'] and
                  r.get('bf16_reference_equal',True) for r in rows)
    medians = {}
    for key, rows in groups.items():
        assert len(rows) == cfg['repeats']
        medians[key] = statistics.median(r['seconds'] for r in rows)
    summary = []
    for job in cfg['jobs']:
        for method in cfg['methods']:
            for mode in cfg['modes']:
                times = [medians[(job['id'],item,method,mode)] for item in job['input_ids']]
                ratios = [medians[(job['id'],item,method,mode)] /
                          medians[(job['id'],item,'native4',mode)] for item in job['input_ids']]
                raw = [r for item in job['input_ids'] for r in groups[(job['id'],item,method,mode)]]
                summary.append(dict(stratum=job['id'],method=method,mode=mode,inputs=len(times),
                    seconds_gm=gm(times), seconds_per_input=times, ratio_to_native_gm=gm(ratios),
                    peak_allocated_mib=max(r['peak_allocated'] for r in raw)/2**20,
                    repeat_min_seconds=min(r['seconds'] for r in raw),
                    repeat_max_seconds=max(r['seconds'] for r in raw)))
    causal_dir = args.root / 'llama8b_gsm8k_causal'
    causal = read(causal_dir / 'COMPLETE.json')
    assert causal == read(causal_dir / 'case/COMPLETE.json')
    for name, expected_sha in causal['files'].items():
        assert sha(causal_dir / 'case' / name) == expected_sha
    records = {p.stem:read(p) for p in (causal_dir/'case').glob('*.json')
               if p.stem not in ['COMPLETE','INPUT','PLAN','COUNTS']}
    assert len(records) == 14
    assert len({r['audit']['first_target_logits_sha256'] for r in records.values()}) == 1
    for method in ['full','fixed4_steps']:
        assert records[method+'_A']['target'] == records[method+'_B']['target']
    assert records['native4_A']['target']['text'] != records['native4_B']['target']['text']
    for own, other in [('A','B'),('B','A')]:
        original, donor = records['native4_'+own], records['native4_'+other]
        for control in ['trace_','own_','restored_']:
            assert records[control+own]['target'] == original['target']
            assert records[control+own]['cache_fingerprints'] == original['cache_fingerprints']
        replay = records['cross_'+own]
        assert replay['target'] == donor['target']
        def target_events(record):
            return {(e['layer'],e['call_index']):e for e in record['cache_fingerprints']
                    if e['forward_step'] <= record['target']['generated_tokens']}
        expected_events, actual_events = target_events(donor), target_events(replay)
        assert set(expected_events) <= set(actual_events)
        for key, event in expected_events.items():
            for field in ['raw_target_sha256','reconstructed_target_sha256']:
                assert actual_events[key][field] == event[field]
        assert not any(t.get('donor_schedule_exhausted') for t in replay['optimizer_traces']
                       if t['forward_step'] <= replay['target']['generated_tokens'])
    result = dict(coverage_valid=True, all_outputs_repeat=bool(all_outputs_repeat), counts=counts,
                  strata=summary, source_hashes=sources, environments=environments, causal=causal,
                  isolated_timing=False, inference_scope=cfg['runtime_scope'])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2) + '\n')
    if args.table:
        labels = dict(full='BF16',native4='Native HQQ',none4='No optimization',
                      fixed4_steps='Fixed 4',fixed20_steps='Fixed 20',request_stop4='Request-local')
        lookup = {(r['stratum'],r['method'],r['mode']):r['seconds_gm'] for r in summary}
        lines = [r'\begin{table}[htbp]',r'\centering\small',
                 r'\begin{tabularx}{\linewidth}{Lrrrr}',r'\toprule',
                 r'Policy & Llama math & Llama QA & Qwen math & Qwen QA \\',r'\midrule']
        for method in cfg['methods']:
            cells = ['{:.2f}/{:.2f}'.format(lookup[(j['id'],method,'natural')],
                     lookup[(j['id'],method,'replay')]) for j in cfg['jobs']]
            lines.append(labels[method] + ' & ' + ' & '.join(cells) + r' \\')
        lines += [r'\bottomrule',r'\end{tabularx}',
                  r'\caption{Observed generation time in seconds, natural/token replay. Each cell',
                  r'combines two input-selected batches by the geometric mean of their median',
                  r'times from three measured repetitions. Replay uses the same BF16 tokens.',
                  r'Each stratum is collected on a Blackwell GPU with other GPU jobs present.',
                  r'These descriptive shared-device measurements are separate from the A6000 studies.}',
                  r'\label{tab:generation-cost}',r'\end{table}']
        args.table.write_text('\n'.join(lines) + '\n')
    print(json.dumps(dict(coverage_valid=True,all_outputs_repeat=bool(all_outputs_repeat),**counts)))


if __name__ == '__main__':
    main()
