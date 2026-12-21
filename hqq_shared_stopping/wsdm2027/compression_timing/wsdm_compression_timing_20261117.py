"""Expanded synthetic KV-cache compression timing (WSDM short paper, 2026-11-17).

Reuses the method construction of scripts/a6000_rebatch_cost_20260917.py and the
input generator of scripts/hqq_active_request_20260915.py; only the condition grid
is larger. Usage: --config <yaml> --shard K (one process per GPU) | --summarize.
"""
from __future__ import annotations
import argparse, itertools, json, math, os, random, statistics, sys, time
from pathlib import Path
import yaml


def conditions(cfg):
    grid = itertools.product(cfg['requests'], cfg['tokens'], cfg['input_dtypes'],
                             cfg['distributions'], range(cfg['replicates']))
    out = []
    for index, (req, tok, dt, dist, rep) in enumerate(grid):
        out.append(dict(case=index, requests=req, tokens=tok, input_dtype=dt,
                        distribution=dist, replicate=rep, seed=cfg['seed_base'] + index))
    return out


def run_shard(cfg, shard):
    import torch
    from general_integrity_rebatch_20260915 import load
    from a6000_rebatch_cost_20260917 import make_layer
    from hqq_active_request_20260915 import prepare_case, tensor_digest
    from kv_hqq_qa_cache import storage_inventory
    study, base = load(cfg['study_config'])
    tensor_cfg = yaml.safe_load(Path(cfg['base_tensor_config']).read_text())
    dists = {d['name']: d for d in tensor_cfg['distributions']}
    torch.set_num_threads(cfg['torch_threads'])
    todo = [c for c in conditions(cfg) if c['case'] % len(cfg['gpus']) == shard]
    out_dir = Path(cfg['output_root']); out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f'CASES_shard{shard}.jsonl'
    done = set()
    if path.exists():
        done = {json.loads(l)['case'] for l in path.read_text().splitlines() if l.strip()}
    with path.open('a') as stream:
        for case in todo:
            if case['case'] in done:
                continue
            shape = dict(name='grid', heads=cfg['heads'], tokens=case['tokens'], head_dim=cfg['head_dim'])
            tensor, kwargs = prepare_case(tensor_cfg, shape, case['requests'], case['input_dtype'],
                                          cfg['bits'], dists[case['distribution']], case['seed'])
            del kwargs
            layers = {m: make_layer(m, cfg, study, base, tensor.dtype) for m in cfg['methods']}
            for layer in layers.values():
                layer.lazy_initialization(tensor, tensor)
            samples = {m: [] for m in cfg['methods']}
            quality = {}
            rng = random.Random(cfg['order_seed'] + case['case'])
            for rep in range(cfg['warmups'] + cfg['repeats']):
                order = list(cfg['methods']); rng.shuffle(order)
                for m in order:
                    layer = layers[m]
                    torch.cuda.synchronize(); t0 = time.perf_counter()
                    packet = layer._quantize(tensor, axis=layer.axis_key)
                    torch.cuda.synchronize(); ms = (time.perf_counter() - t0) * 1000
                    if rep >= cfg['warmups']:
                        samples[m].append(ms)
                    if rep == 0:
                        dec = layer._dequantize(packet)
                        assert dec.shape == tensor.shape and torch.isfinite(dec).all()
                        quality[m] = dict(payload_bytes=sum(x['bytes'] for x in storage_inventory(packet)),
                                          uncompressed_bytes=tensor.numel() * tensor.element_size(),
                                          mean_absolute_error=float((dec.float() - tensor.float()).abs().mean()))
                        del dec
                    del packet
            rec = dict(case, input_sha256=tensor_digest(tensor), gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
                       methods={m: {**quality[m], 'compression_wall_ms': samples[m],
                                    'median_compression_ms': statistics.median(samples[m])} for m in cfg['methods']})
            stream.write(json.dumps(rec) + '\n'); stream.flush()
            del tensor, layers
            torch.cuda.empty_cache()
            print(json.dumps(dict(shard=shard, case=case['case'], done=True)), flush=True)


def summarize(cfg):
    out_dir = Path(cfg['output_root'])
    recs = []
    for p in sorted(out_dir.glob('CASES_shard*.jsonl')):
        recs += [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    expected = len(conditions(cfg))
    gm = lambda xs: math.exp(sum(math.log(x) for x in xs) / len(xs))
    summary = dict(cases=len(recs), expected=expected, methods={})
    for m in cfg['methods']:
        meds = [r['methods'][m]['median_compression_ms'] for r in recs]
        summary['methods'][m] = dict(geomean_ms=gm(meds))
    nat = [r['methods']['native4']['median_compression_ms'] for r in recs]
    for m in cfg['methods']:
        if m == 'native4':
            continue
        ratio = [r['methods'][m]['median_compression_ms'] / n for r, n in zip(recs, nat)]
        summary['methods'][m].update(geomean_ratio_to_native=gm(ratio),
                                     faster_than_native=sum(x < 1 for x in ratio))
    rng = random.Random(0)
    for m in ['fixed4_steps', 'fixed20_steps', 'request_stop4']:
        ratio = [r['methods'][m]['median_compression_ms'] / n for r, n in zip(recs, nat)]
        boots = sorted(gm([rng.choice(ratio) for _ in ratio]) for _ in range(2000))
        summary['methods'][m]['ratio_95ci'] = [boots[49], boots[1949]]
    (out_dir / 'SUMMARY.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--shard', type=int)
    ap.add_argument('--summarize', action='store_true')
    a = ap.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.summarize:
        summarize(cfg)
    else:
        run_shard(cfg, a.shard)


if __name__ == '__main__':
    main()
