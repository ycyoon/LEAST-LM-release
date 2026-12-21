"""Reconstruct review-requested cross-tabs from frozen answer records; no inference."""
import collections
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
PAPER = ROOT / 'paper/short_2026-09-20'
SOURCES = {}


def read(path, lines=False):
    p = ROOT / path
    data = p.read_bytes()
    SOURCES[path] = hashlib.sha256(data).hexdigest()
    return [json.loads(s) for s in data.splitlines()] if lines else json.loads(data)


def table(name, columns, header, rows, caption, label):
    content = '\n'.join([r'\begin{table}[htbp]', r'\centering', r'\small',
        r'\begin{tabular}{' + columns + '}', r'\toprule', header + r' \\', r'\midrule',
        *[' & '.join(map(str, row)) + r' \\' for row in rows], r'\bottomrule',
        r'\end{tabular}', r'\caption{' + caption + '}', r'\label{' + label + '}',
        r'\end{table}', ''])
    (PAPER / 'tables' / name).write_text(content)


def main():
    prefix = 'artifacts/integrity_strengthening_2026-09-17/analysis_complete/'
    seal = read(prefix + 'COMPLETE.json')
    pairs = read(prefix + 'PAIRS.jsonl', True)
    answers = read(prefix + 'SCORED_ANSWERS.jsonl', True)
    causal = read(prefix + 'CAUSAL.jsonl', True)
    for path in list(SOURCES):
        if path in seal['files']:
            assert SOURCES[path] == seal['files'][path]
    fresh = [r for r in pairs if r['phase'] == 'fresh']
    lookup = {(r['model'], r['id'], r['condition']): r for r in answers if r['phase'] == 'fresh'}
    cross = collections.Counter()
    value_detail = collections.Counter()
    controls = []
    for method, name in [('full', 'BF16'), ('native4', 'Native HQQ'), ('none4', 'No optimization'),
                         ('fixed4_steps', 'Fixed 4'), ('fixed20', 'Fixed 20'),
                         ('scheduled4', 'Request-local'), ('quanto4', 'Quanto')]:
        group = [r for r in fresh if r['method'] == method]
        assert len(group) == 384
        changed = 0
        for r in group:
            a, b = [lookup[r['model'], r['id'], method + '_' + w] for w in ['A', 'B']]
            assert r['text_changed'] == (a['target']['text'] != b['target']['text'])
            assert r['token_changed'] == (a['target']['ids'] != b['target']['ids'])
            assert r['official_pass_changed'] == (a['official']['correctness'] != b['official']['correctness'])
            changed += r['text_changed']
            if method == 'native4' and r['dataset'] == 'gsm8k':
                x, y = a['final_value'], b['final_value']
                resolved = x['status'] == y['status'] == 'resolved'
                kind = 'Unresolved' if not resolved else 'Different' if x['value'] != y['value'] else 'Same'
                cross[r['official_pass_changed'], kind] += 1
                if kind == 'Different':
                    value_detail[r['official_pass_changed'], x['correct'] != y['correct']] += 1
        controls.append([name, f'{changed}/{len(group)}'])
    transfers = [r for r in causal if r['phase'] == 'fresh' and r['native_text_changed']]
    assert len(transfers) == 170 and all(r['bidirectional_full_mediation'] for r in transfers)
    table('repair_controls.tex', 'lr', 'Method & Text changes', controls,
          'Prospective companion replacement over 384 model--question pairs per method. All compressed paths use four bits. Separately, stopping-count replay transfers both cache records and output tokens in 170/170 native text-changing pairs, in both directions.', 'tab:repair-controls')
    table('pass_value_transitions.tex', 'lrrr', 'Pass changes & Same & Different & Unresolved',
          [[label] + [cross[flag, k] for k in ['Same', 'Different', 'Unresolved']]
           for flag, label in [(True, 'Yes'), (False, 'No')]],
          'Official pass changes versus final numerical values in all 256 prospective native-HQQ arithmetic pairs. Same and Different require resolved numbers on both sides; Unresolved means at least one extraction fails. All 16 official changes occur in this arithmetic subset.', 'tab:pass-value-transitions')
    summary_path = 'artifacts/hqq_practical_fresh_scoring_v3_2026-09-19/analysis/SUMMARY.json'
    summary = read(summary_path)
    raw_path = 'artifacts/hqq_practical_fresh_scoring_v3_2026-09-19/qwen8b/CALLS.jsonl'
    raw = read(raw_path, True)
    assert SOURCES[raw_path] == next(s['sha256'] for s in summary['source_files'] if s['path'] == raw_path)
    lookup = {}
    for r in raw:
        if r['method'] in ['uniform0', 'key4_value0'] and r['plan']['dataset'] == 'gsm8k':
            for o in r['outputs']:
                key = r['method'], o['id']
                assert key not in lookup
                lookup[key] = o
    status = lambda o: 'Unresolved' if o['final_value']['correct'] is None else 'Correct' if o['final_value']['correct'] else 'Wrong'
    transitions = collections.Counter((status(lookup['uniform0', q]), status(o))
                                     for (m, q), o in lookup.items() if m == 'key4_value0')
    states = ['Correct', 'Wrong', 'Unresolved']
    matrix = [[transitions[a, b] for b in states] for a in states]
    assert sum(map(sum, matrix)) == 256
    assert sum(matrix[0]) == 232 and sum(row[0] for row in matrix) == 239
    table('practical_transitions.tex', 'lrrr', 'Baseline / Candidate & Correct & Wrong & Unresolved',
          [[state] + row for state, row in zip(states, matrix)],
          'Qwen arithmetic transitions for the 256-question practical study: no optimization (rows) to four key updates and no value updates (columns). Labels refer only to the extracted final number.', 'tab:practical-transitions')
    report = dict(passed=True, source_hashes=SOURCES, controls=controls,
        prospective_cross={str(flag): {k: cross[flag, k] for k in ['Same', 'Different', 'Unresolved']} for flag in [True, False]},
        different_value_correctness_detail={str(k): v for k, v in value_detail.items()},
        practical_states=states, practical_transition_matrix=matrix,
        prospective_transfer_pairs=len(transfers), scope='Existing saved outputs and labels; no new sampling, scoring policy, or model execution.')
    for p in ['repair_controls.tex', 'pass_value_transitions.tex', 'practical_transitions.tex']:
        report.setdefault('tables', {})[p] = hashlib.sha256((PAPER/'tables'/p).read_bytes()).hexdigest()
    (PAPER/'REVIEW_LEDGER.json').write_text(json.dumps(report, indent=2) + '\n')
    (OUT/'REAGGREGATION.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
