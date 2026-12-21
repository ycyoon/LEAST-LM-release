"""Prespecified four-bit companion intervention with rolling-cache support.

All writes are confined to new campaign outputs. Native and forced arithmetic
are inherited unchanged. Missing donor counts after donor termination are
recorded, never silently treated as successful full-schedule transfers.
"""
import argparse
from datetime import datetime, timezone
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
from types import SimpleNamespace

import torch
import yaml
from hqq.core.quantize import Quantizer
from general_integrity_collect_v2_20260915 import Collector, digest
from general_integrity_explicit_mask_20260915 import register
from general_integrity_legacy_count_20260915 import make_optimizer
from general_integrity_public_qa_causal_20260915 import fingerprint, global_bindings, stable_record
from hqq_active_request_20260915 import fixed_optimizer, native_parameters
from kv_hqq_scoped_cache_v2 import scoped_quantize


def stamp():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(2 ** 20), b''):
            value.update(chunk)
    return value.hexdigest()


def write(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write('\n')


class InterventionCollector(Collector):
    def cache(self, key):
        scheduled = self.scheduled
        if key == 'fixed4_steps':
            self.scheduled = partial(fixed_optimizer, opt_params={**native_parameters(), 'iters': 4})
        try:
            cache, events = super().cache(key)
        finally:
            self.scheduled = scheduled
        self.quantizations, self.traces = [], []
        if key != 'native4':
            return cache, events
        for li, layer in enumerate(cache.layers):
            if self.mode != 'stock':
                calls = [0]
                def quantize(tensor, li=li, calls=calls, **parameters):
                    ci = calls[0]; calls[0] += 1
                    trace = {'layer': li, 'call_index': ci, 'kv': 'K' if ci % 2 == 0 else 'V', 'forward_step': self.forward_step}
                    self.traces.append(trace)
                    forced = None
                    if self.mode == 'forced':
                        forced = self.counts.get(f'{li}:{ci}')
                        trace['donor_schedule_exhausted'] = forced is None
                    return scoped_quantize(tensor, make_optimizer(trace, forced), 'scheduled', **parameters)
                layer.quantizer = SimpleNamespace(quantize=quantize, cuda=Quantizer.cuda, dequantize=Quantizer.dequantize)
            original = layer._quantize
            calls = [0]
            def capture(tensor, axis, original=original, li=li, calls=calls):
                ci = calls[0]; calls[0] += 1
                assert axis == 1 and tensor.ndim == 4 and tensor.shape[0] == 2
                event = {'layer': li, 'call_index': ci, 'kv': 'K' if ci % 2 == 0 else 'V', 'forward_step': self.forward_step,
                         'shape': list(tensor.shape), 'raw_target_sha256': digest(tensor[0])}
                self.quantizations.append(event)
                result = original(tensor, axis)
                packed, metadata = result
                event.update(packed=fingerprint(packed), metadata=fingerprint(metadata),
                             reconstructed_target_sha256=digest(Quantizer.dequantize(packed, metadata)[0]))
                return result
            layer._quantize = capture
        return cache, events

    def generate(self, key, batch, row):
        self.forward_step = 0
        def prehook(module, args, kwargs):
            self.forward_step += 1
        handle = self.model.register_forward_pre_hook(prehook, with_kwargs=True)
        try:
            record = super().generate(key, batch, row)
        finally:
            handle.remove()
        record['cache_fingerprints'] = self.quantizations
        record['optimizer_traces'] = self.traces
        return record


def schedules(record):
    counts = {f"{x['layer']}:{x['call_index']}": x['executed_updates'] for x in record['optimizer_traces']}
    assert len(counts) == len(record['cache_fingerprints'])
    return counts


def target_events(record):
    # A cache transformation at the final prediction still belongs to target execution.
    return {(x['layer'], x['call_index']): x for x in record['cache_fingerprints']
            if x['forward_step'] <= record['target']['generated_tokens']}


def case(collector, row, out, methods, always_intervene, frozen_bindings):
    out.mkdir(exist_ok=False)
    batches, plan = collector.plan(row)
    write(out/'INPUT.json', row); write(out/'PLAN.json', plan)
    records = {}; reference = None
    def run(name, method, world, mode='stock', counts=None):
        nonlocal reference
        collector.mode, collector.counts = mode, counts
        print(json.dumps({'utc':stamp(),'event':'condition_started','case':row['id'],'condition':name}), flush=True)
        record = collector.generate(method, batches[world], row)
        write(out/(name+'.json'), record); records[name] = record
        assert global_bindings() == frozen_bindings
        current = record['audit']['first_target_logits_sha256']
        if reference is None: reference = current
        assert current == reference, 'Precompression first-logit gate failed'
        print(json.dumps({'utc':stamp(),'event':'condition_completed','case':row['id'],'condition':name,
                          'tokens':record['target']['generated_tokens'],'peak_reserved_mib':record['peak_reserved']/2**20}), flush=True)
        return record
    # Native and BF16 are run before inspecting native text, on every target.
    for method in methods:
        for w,label in enumerate(['A','B']):run(method+'_'+label, method, w)
    stock = [records['native4_'+label] for label in ['A','B']]
    assert records['full_A']['target'] == records['full_B']['target'], 'Matched BF16 target is not invariant'
    for method in methods:
        if method not in ['native4','full']:
            assert records[method+'_A']['target'] == records[method+'_B']['target'], f'Preserving control failed: {method}'
    first = [{(x['layer'],x['call_index']):x['raw_target_sha256'] for x in r['cache_fingerprints'] if x['call_index']<2} for r in stock]
    assert first[0] == first[1], 'Initial raw target KV gate failed'
    changed = stock[0]['target']['text'] != stock[1]['target']['text']
    comparisons=[]
    if always_intervene or changed:
        traced = [run('trace_'+label,'native4',w,'trace') for w,label in enumerate(['A','B'])]
        for original,traced_record in zip(stock,traced):
            assert stable_record(original)==stable_record(traced_record), 'Trace changed native scientific output'
            assert original['cache_fingerprints']==traced_record['cache_fingerprints'], 'Trace changed native packet'
        counts=list(map(schedules,traced));write(out/'COUNTS.json',counts)
        own=[run('own_'+label,'native4',w,'forced',counts[w]) for w,label in enumerate(['A','B'])]
        for original,replayed in zip(stock,own):
            assert stable_record(original)==stable_record(replayed), 'Own schedule changed native scientific output'
            assert original['cache_fingerprints']==replayed['cache_fingerprints'], 'Own schedule changed native packet'
            assert not any(x.get('donor_schedule_exhausted') for x in replayed['optimizer_traces'])
        cross=[run('cross_'+label,'native4',w,'forced',counts[1-w]) for w,label in enumerate(['A','B'])]
        restored=[run('restored_'+label,'native4',w) for w,label in enumerate(['A','B'])]
        for original,restored_record in zip(stock,restored):
            assert stable_record(original)==stable_record(restored_record), 'Native restoration failed'
            assert original['cache_fingerprints']==restored_record['cache_fingerprints']
        for w in range(2):
            donor=stock[1-w]; donor_events=target_events(donor); cross_events=target_events(cross[w])
            expected_event_keys=set(donor_events)
            matched_raw=[k in cross_events and cross_events[k]['raw_target_sha256']==v['raw_target_sha256'] for k,v in donor_events.items()]
            matched_reconstructed=[k in cross_events and cross_events[k]['reconstructed_target_sha256']==v['reconstructed_target_sha256'] for k,v in donor_events.items()]
            exhausted_before_target_end=any(x.get('donor_schedule_exhausted') and x['forward_step']<=cross[w]['target']['generated_tokens'] for x in cross[w]['optimizer_traces'])
            comparisons.append({'world':w,'target_swapped':cross[w]['target']==donor['target'],
                'same_as_own_native':cross[w]['target']==stock[w]['target'], 'donor_target_cache_events':len(donor_events),
                'matched_raw_target_events':sum(matched_raw),'matched_reconstructed_target_events':sum(matched_reconstructed),
                'all_donor_target_events_present':expected_event_keys.issubset(cross_events),
                'exhausted_before_target_end':exhausted_before_target_end})
    complete={'utc':stamp(),'passed_validity_gates':True,'id':row['id'],'model':collector.name,'dataset':row['dataset'],
              'native_text_changed':changed,'intervention_performed':bool(comparisons),'comparisons':comparisons,
              'bidirectional_target_swap':bool(comparisons) and all(c['target_swapped'] and not c['exhausted_before_target_end'] for c in comparisons),
              'source_sha256':sha(__file__),'files':{p.name:sha(p) for p in sorted(out.glob('*.json'))}}
    write(out/'COMPLETE.json',complete)
    return complete


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--job',required=True);p.add_argument('--resources',required=True);args=p.parse_args()
    cfg=json.loads(Path(args.config).read_text());jobs=json.loads(Path(cfg['jobs']).read_text());job=next(x for x in jobs if x['id']==args.job)
    freeze=json.loads(Path(cfg['freeze']).read_text())
    for name,h in freeze['files'].items():assert sha(name)==h,name
    admin=json.loads(Path(args.resources).read_text())
    resource_freeze=json.loads(Path(admin['freeze']).read_text())
    assert str(Path(args.resources)) in resource_freeze['files']
    assert __file__ in resource_freeze['files'] or str(Path(__file__).resolve()) in resource_freeze['files']
    for name,h in resource_freeze['files'].items():assert sha(name)==h,name
    resource=admin['jobs'][job['id']]
    gpu=os.environ.get('CUDA_VISIBLE_DEVICES','');assert gpu and ',' not in gpu
    free,total=torch.cuda.mem_get_info()
    if free<resource['post_cuda_minimum_free_mib']*2**20:
        print(json.dumps({'utc':stamp(),'event':'admission_deferred','reason':'Free memory changed after queue inventory','free_mib':free/2**20,'required_mib':resource['post_cuda_minimum_free_mib'],'job':job['id']}),flush=True)
        raise SystemExit(75)
    base=yaml.safe_load(Path(cfg['source_config']).read_text());base['cuda_memory_fractions']={job['model']:cfg['cuda_memory_fraction']}
    base['methods']={k:v for k,v in cfg['methods'].items()};register(base['attention'])
    out=Path(cfg['output_root'])/job['id'];out.mkdir(exist_ok=False)
    write(out/'LAUNCH.json',{'utc':stamp(),'pid':os.getpid(),'hostname':__import__('socket').gethostname(),'gpu':gpu,'gpu_name':torch.cuda.get_device_name(),'free_bytes':free,'total_bytes':total,'job':job,'config_sha256':sha(args.config),'resource_config_sha256':sha(args.resources),'resource_admission':resource})
    collector=None
    try:
        collector=InterventionCollector(base,job['model']);binding=global_bindings();finished=[]
        original_plan=collector.plan
        def checked_plan(row):
            batches,plan=original_plan(row)
            expected=resource['input_plans'][row['id']]
            assert plan['padded_width']==expected['padded_width'] and plan['original_lengths']==expected['original_lengths'], 'CPU/GPU input plan mismatch'
            if resource['short_qualified']:
                assert plan['padded_width']<=admin['short_input_cap'] and plan['max_new_tokens']<=admin['short_output_cap']
            return batches,plan
        collector.plan=checked_plan
        for item in job['items']:
            result=case(collector,item['row'],out/item['case_id'],list(cfg['methods']),job['phase']=='development_causal',binding)
            finished.append(result)
        write(out/'COMPLETE.json',{'utc':stamp(),'passed':True,'cases':finished,'job':job})
    except BaseException as exc:
        write(out/'FAILURE.json',{'utc':stamp(),'type':type(exc).__name__,'error':str(exc),'traceback':traceback.format_exc()})
        raise


if __name__=='__main__':main()
