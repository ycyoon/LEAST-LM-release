"""Bounded paired end-to-end diagnostic of qualified decode/update backends."""
import argparse
from datetime import datetime, timezone
from functools import partial
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import socket
import subprocess
import sys
import time

import yaml


def read(p): return json.loads(Path(p).read_text())
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now(): return datetime.now(timezone.utc).isoformat()
def write(p, x):
    with Path(p).open('x') as f: json.dump(x, f, indent=2)


def prepare(cfg, path):
    assert read(cfg['compiler_selection'])['selection_valid']
    for p in cfg['conformance_checks']:assert read(p)['passed'],p
    root = Path(cfg['provenance_root']); root.mkdir(parents=True, exist_ok=False)
    pilot = read(cfg['pilot_config'])
    references = {}; protected = [path, __file__, cfg['pilot_config'], cfg['protocol'], cfg['compiler_selection'], *cfg['conformance_checks']]
    plans = None
    for source_config in cfg['reference_studies']:
        study = read(source_config); protected.append(source_config)
        plan_path = Path(study['provenance_root'])/'PLAN.json'
        candidate_plans = read(plan_path); protected.append(str(plan_path))
        if plans is None: plans = candidate_plans
        else: assert plans == candidate_plans
        for src in read(Path(study['provenance_root'])/'FREEZE.json')['files']:
            assert sha(src['path']) == src['sha256'], src['path']
            protected.append(src['path'])
        for model in pilot['models']:
            source = Path(study['output_root'])/model/'CALLS.jsonl'
            complete = read(source.parent/'COMPLETE.json')
            assert sha(source) == complete['calls_sha256']
            protected += [str(source), str(source.parent/'COMPLETE.json')]
            for row in map(json.loads, source.read_text().splitlines()):
                identity = row['plan']['id'] + '/' + row['method']
                if identity in references:
                    old = references[identity]
                    assert old['input_hashes'] == row['input_hashes']
                    assert [o['ids'] for o in old['outputs']] == [o['ids'] for o in row['outputs']]
                else: references[identity] = row
    for plan in plans:
        for method, original in cfg['reference_aliases'].items():
            references[plan['id']+'/'+method] = references[plan['id']+'/'+original]
        for method in cfg['methods']: assert plan['id']+'/'+method in references
    assert len(plans)==24 and len(cfg['methods'])==6 and cfg['warmups']==1 and cfg['repeats']==2
    write(root/'PLAN.json', plans)
    write(root/'REFERENCES.json', {k:v for k,v in references.items() if k.split('/')[-1] in cfg['methods']})
    protected += [str(root/'PLAN.json'), str(root/'REFERENCES.json'), *cfg['source_files'],
        pilot['base_config'], pilot['runtime_config'], pilot['catalog_source'], pilot['data_source']]
    base = yaml.safe_load(Path(pilot['base_config']).read_text())
    protected.append(base['model_source_config'])
    protected += [str(p) for p in Path(base['hqq_root']).joinpath('hqq').rglob('*.py')]
    write(root/'FREEZE.json', dict(utc=now(), files=[dict(path=p,sha256=sha(p)) for p in sorted(set(protected))],
        scope=cfg['scope'], expected_calls=len(plans)*len(cfg['methods'])*2*(cfg['warmups']+cfg['repeats'])))
    print(json.dumps(dict(prepared=True, plans=len(plans), methods=cfg['methods'])), flush=True)


def run(cfg, model_name):
    pilot = read(cfg['pilot_config']); resource = {**cfg['resource_override'], 'cuda_memory_fraction': cfg['cuda_memory_fraction_by_model'][model_name]}
    root = Path(cfg['provenance_root'])
    for item in read(root/'FREEZE.json')['files']: assert sha(item['path']) == item['sha256'], item['path']
    from run_general_integrity_20260915 import inventory
    admission = inventory()[resource['physical_gpu']]
    assert not admission['process_memory'] and admission['total']-admission['used'] >= resource['minimum_free_mib']
    assert os.environ['CUDA_VISIBLE_DEVICES'] == str(resource['physical_gpu'])
    identity = subprocess.check_output(['nvidia-smi', f'--id={resource["physical_gpu"]}',
        '--query-gpu=uuid,name,driver_version,memory.total', '--format=csv,noheader'],text=True).strip()
    assert resource['gpu_uuid'] in identity
    out = Path(cfg['output_root'])/model_name; out.mkdir(parents=True, exist_ok=False)
    write(out/'START.json', dict(utc=now(),pid=os.getpid(),host=socket.gethostname(),gpu=identity,
        admission=admission,argv=sys.argv))
    os.environ['TRITON_CACHE_DIR']=str(Path(cfg['triton_cache_dir']).resolve())
    os.environ['TORCHINDUCTOR_COMPILE_THREADS'] = '2'
    os.environ['TORCHINDUCTOR_CACHE_DIR'] = str(Path(cfg['inductor_cache_dir']).resolve())
    import torch
    assert torch.__version__=='2.7.0+cu126'
    torch._dynamo.config.cache_size_limit = 256
    torch._dynamo.config.accumulated_cache_size_limit = 512
    from transformers import DynamicCache, QuantizedCache, LogitsProcessor
    from general_integrity_collect_v2_20260915 import Collector, digest
    from hqq_layer_budget_cache_20260919 import budget_cache
    from hqq_active_request_20260915 import fixed_optimizer, native_parameters
    from hqq_kv_iteration_cache_20260919 import kv_iteration_cache
    from hqq_append_packet_cache_20260919 import append_cache
    from kv_hqq_qa_cache import make_cache, cache_inventory
    from hqq_graph_repair_20260919 import Telemetry
    base = yaml.safe_load(Path(pilot['base_config']).read_text())
    base = {**base, 'attention':'sdpa', 'cuda_memory_fractions':{model_name:resource['cuda_memory_fraction']}}
    telemetry = Telemetry({**resource, 'telemetry_seconds':cfg['telemetry_seconds']},out/'TELEMETRY.jsonl')
    telemetry.start()
    collector = Collector(base, model_name); model,tok=collector.model,collector.tok
    catalog = read(pilot['catalog_source'])[model_name]
    plans = [p for p in read(root/'PLAN.json') if p['model']==model_name]
    plans.sort(key=lambda p: (-p['width'], p['id']))
    refs = read(root/'REFERENCES.json')

    import hqq_decode_update_20260920 as implementation
    from hqq_fixed_point_cache_v3_20260920 import fixed_point_cache
    selection=read(cfg['compiler_selection'])
    options={**torch._inductor.list_mode_options(selection['compiler_mode']), 'emulate_precision_casts':True}
    assert options==selection['compiler_options']
    compiled=torch.compile(implementation.torch_read_update,fullgraph=True,dynamic=True,options=options)
    def invoke_compiler(*args):
        outputs=compiled(*args)
        if selection.get('clone_compiler_outputs',False):
            return tuple(v.clone(memory_format=torch.contiguous_format) if v is not None else None for v in outputs)
        return outputs
    def isolated_factory(emulated):
        assert emulated is True
        return invoke_compiler if selection.get('clone_compiler_outputs',False) else compiled
    implementation.compiled_read_update=isolated_factory
    def cache_for(method):
        if method=='full':return DynamicCache(config=model.config)
        if method=='uniform4':
            return budget_cache(model.config,[4]*model.config.num_hidden_layers,base['group'],base['residual_length'])
        if method=='matched4':return fixed_point_cache(model.config,'fixed',4,base['group'],base['residual_length'])
        mode={'torch_read4':'torch_eager','compiled_read4':'compile_emulated','fused_read4':'triton_update'}[method]
        cache=QuantizedCache(backend='hqq',config=model.config,nbits=4,axis_key=1,axis_value=1,q_group_size=base['group'],residual_length=base['residual_length'])
        cache.layers=[implementation.layer_for(4,mode,nbits=4,axis_key=1,axis_value=1,q_group_size=base['group'],residual_length=base['residual_length']) for _ in cache.layers]
        return cache

    class Replay(LogitsProcessor):
        def __init__(self,tokens,width): self.tokens=tokens; self.width=width
        def __call__(self,input_ids,scores):
            step=input_ids.shape[-1]-self.width
            assert step < self.tokens.shape[1]
            scores.fill_(float('-inf'))
            return scores.scatter_(1,self.tokens[:,step:step+1],0)

    calls=0
    try:
        with (out/'CALLS.jsonl').open('x') as stream:
            for pi,plan in enumerate(plans):
                bf16=refs[plan['id']+'/full']
                batch=tok.pad({'input_ids':[catalog[q]['ids'] for q in plan['item_ids']]},padding=True,return_tensors='pt')
                positions=batch['attention_mask'].long().cumsum(-1)-1
                positions.masked_fill_(batch['attention_mask']==0,1);batch['position_ids']=positions
                batch={k:v.cuda() for k,v in batch.items()}
                hashes=[{k:digest(v[i]) for k,v in batch.items()} for i in range(pilot['batch_size'])]
                assert hashes==bf16['input_hashes']
                tokens=torch.tensor([o['ids']+[tok.pad_token_id]*(bf16['batch_steps']-len(o['ids']))
                                     for o in bf16['outputs']],device='cuda')
                rng=random.Random(cfg['order_seed']+pi)
                for repetition in range(cfg['warmups']+cfg['repeats']):
                    # Interleave both modes and all methods to limit order drift.
                    order=[(m,mode) for m in cfg['methods'] for mode in ['natural','replay']];rng.shuffle(order)
                    for method,mode in order:
                        telemetry.clean_start();gc.collect();torch.cuda.empty_cache()
                        cache=cache_for(method)
                        extra={'logits_processor':[Replay(tokens,plan['width'])]} if mode=='replay' else {}
                        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
                        start=time.perf_counter()
                        with torch.inference_mode():
                            result=model.generate(**batch,past_key_values=cache,use_cache=True,do_sample=False,
                                num_beams=1,max_new_tokens=plan['max_new_tokens'],pad_token_id=tok.pad_token_id,
                                return_dict_in_generate=True,**extra)
                        torch.cuda.synchronize();end=time.perf_counter()
                        peak=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved()
                        assert reserved <= .9 * torch.cuda.get_device_properties(0).total_memory * resource['cuda_memory_fraction']
                        post=telemetry.sample()
                        flags=[r for r in telemetry.records if start<=r['monotonic']<=end and
                               (r.get('foreign_pids') or r.get('error'))]
                        raw=result.sequences[:,plan['width']:]
                        if mode=='replay': assert torch.equal(raw,tokens), (plan['id'],method)
                        outputs=[]
                        for qid,row in zip(plan['item_ids'],raw.tolist()):
                            stop=next((i+1 for i,t in enumerate(row) if t in collector.eos),len(row))
                            outputs.append(dict(id=qid,ids=row[:stop]))
                        reference=refs[plan['id']+'/'+method] if mode=='natural' else bf16
                        assert [o['ids'] for o in outputs]==[o['ids'] for o in reference['outputs']], (plan['id'],method,mode)
                        storage=cache_inventory(cache)
                        storage_exact=(storage==reference['cache']) if mode=='natural' else None
                        record=dict(utc=now(),plan=plan,method=method,mode=mode,repetition=repetition,
                            exact_natural_cache_inventory=storage_exact,compiler_mode=selection['compiler_mode'],
                            measured=repetition>=cfg['warmups'],seconds=end-start,start=start,end=end,
                            batch_steps=raw.shape[1],outputs=outputs,input_hashes=hashes,peak_allocated=peak,
                            peak_reserved=reserved,cache=storage,foreign_during=flags,
                            foreign_after=post['foreign_pids'],exact_screen_or_replay_reference=True)
                        stream.write(json.dumps(record)+'\n');stream.flush();calls+=1
                        if mode=='natural':assert storage_exact,(plan['id'],method,'cache_inventory')
                        print(json.dumps(dict(event='TIMED',model=model_name,plan=plan['id'],method=method,
                            mode=mode,repetition=repetition,calls=calls,seconds=end-start)),flush=True)
                        del result,raw,cache
                del batch,tokens;gc.collect();torch.cuda.empty_cache()
        assert calls==len(plans)*len(cfg['methods'])*2*(cfg['warmups']+cfg['repeats'])
        write(out/'COMPLETE.json',dict(utc=now(),calls=calls,calls_sha256=sha(out/'CALLS.jsonl'),
            all_natural_and_replay_tokens_exact=True))
    except Exception:
        import traceback
        write(out/'FAILURE.json',dict(utc=now(),calls=calls,traceback=traceback.format_exc()))
        raise
    finally:
        write(out/'COMPILER_AUDIT.json',dict(utc=now(),selection=selection,one_compiler_backend_per_process=True,compiler_counters={str(k):dict(v) for k,v in torch._dynamo.utils.counters.items()}))
        telemetry.finish()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--prepare',action='store_true');p.add_argument('--model');p.add_argument('--resource');p.add_argument('--resource-sha256')
    args=p.parse_args();cfg=read(args.config)
    if args.prepare:prepare(cfg,args.config)
    else:
        assert args.resource and sha(args.resource)==args.resource_sha256
        res=read(args.resource)['resource']
        assert res['cuda_memory_fraction']==cfg['cuda_memory_fraction_by_model'][args.model]
        run({**cfg,'resource_override':res},args.model)
