"""Record unmodified-HQQ update counts on the 240 timing tensors (WSDM, 2026-11-17).

Same conditions and inputs as scripts/wsdm_compression_timing_20261117.py; counts calls
to hqq optimize_weights_proximal_legacy_step during one native4 _quantize of the batch.
"""
import json, statistics, sys
from pathlib import Path
import yaml
sys.path.insert(0, 'scripts')
from wsdm_compression_timing_20261117 import conditions


def main(config):
    import torch
    from hqq.core import optimize
    from general_integrity_rebatch_20260915 import load
    from a6000_rebatch_cost_20260917 import make_layer
    from hqq_active_request_20260915 import prepare_case, tensor_digest
    cfg = yaml.safe_load(Path(config).read_text())
    study, base = load(cfg['study_config'])
    tensor_cfg = yaml.safe_load(Path(cfg['base_tensor_config']).read_text())
    dists = {d['name']: d for d in tensor_cfg['distributions']}
    original = optimize.optimize_weights_proximal_legacy_step
    out = Path(cfg['output_root']) / 'NATIVE_COUNTS.jsonl'
    timing = {}
    for p in Path(cfg['output_root']).glob('CASES_shard*.jsonl'):
        for line in p.read_text().splitlines():
            r = json.loads(line); timing[r['case']] = r['input_sha256']
    rows = []
    with out.open('w') as stream:
        for case in conditions(cfg):
            shape = dict(name='grid', heads=cfg['heads'], tokens=case['tokens'], head_dim=cfg['head_dim'])
            tensor, _ = prepare_case(tensor_cfg, shape, case['requests'], case['input_dtype'],
                                     cfg['bits'], dists[case['distribution']], case['seed'])
            digest = tensor_digest(tensor)
            assert digest == timing[case['case']], 'input differs from timing run'
            layer = make_layer('native4', cfg, study, base, tensor.dtype)
            layer.lazy_initialization(tensor, tensor)
            n = [0]
            def counted(*a, **k):
                n[0] += 1
                return original(*a, **k)
            optimize.optimize_weights_proximal_legacy_step = counted
            try:
                layer._quantize(tensor, axis=layer.axis_key)
            finally:
                optimize.optimize_weights_proximal_legacy_step = original
            row = dict(case=case['case'], requests=case['requests'], tokens=case['tokens'],
                       input_dtype=case['input_dtype'], distribution=case['distribution'],
                       input_sha256=digest, native_updates=n[0])
            stream.write(json.dumps(row) + '\n'); rows.append(row)
    counts = [r['native_updates'] for r in rows]
    by_len = {t: statistics.median([r['native_updates'] for r in rows if r['tokens'] == t]) for t in cfg['tokens']}
    summary = dict(cases=len(rows), median=statistics.median(counts), mean=statistics.mean(counts),
                   min=min(counts), max=max(counts), below_20=sum(c < 20 for c in counts), median_by_tokens=by_len)
    (Path(cfg['output_root']) / 'NATIVE_COUNTS_SUMMARY.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
