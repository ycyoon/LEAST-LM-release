"""Decision-precision ablation; frozen inputs, unchanged native FP16 local updates.

Initial trajectories cover every test pair. Full generations cover an input-only,
stratified hash sample fixed before new inference. No result-dependent exclusions.
"""
import argparse, ast, copy, gc, hashlib, inspect, json, os, socket, traceback
from pathlib import Path
from types import FunctionType, SimpleNamespace
import torch, yaml
from hqq.core.quantize import Quantizer
from general_integrity_collect_v2_20260915 import Collector, digest, stamp, sha
from general_integrity_explicit_mask_20260915 import register
from general_integrity_legacy_count_20260915 import legacy_body, forced_tree
from kv_hqq_scoped_cache_v2 import scoped_quantize
from general_integrity_public_qa_causal_20260915 import fingerprint, global_bindings


def write(path, obj):
    with Path(path).open('x') as f: json.dump(obj, f, ensure_ascii=False); f.write('\n')


def count(errors):
    best = float('inf')
    for i, e in enumerate(errors):
        if not e < best: return i + 1
        best = e
    return len(errors)


def precision_tree():
    original = ast.parse(inspect.getsource(legacy_body()))
    original.body[0].decorator_list = []
    tree = copy.deepcopy(original)
    old = ast.parse('torch.abs(W_f - W_r).mean().float()', mode='eval').body
    matches = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and ast.dump(n.value) == ast.dump(old)]
    assert len(matches) == 1
    matches[0].value = ast.parse('torch.abs(W_f - W_r).mean(dtype=torch.float32)', mode='eval').body
    patched = copy.deepcopy(tree)
    matches[0].value = old
    assert ast.dump(tree) == ast.dump(original), 'More than one scalar expression changed'
    return ast.fix_missing_locations(patched)


def make_precision_optimizer(record, precision, trajectory=False, endpoints=None):
    native = legacy_body()
    native_step = native.__globals__['optimize_weights_proximal_legacy_step']
    record.update(errors16=[], errors32=[], executed_updates=0)
    if trajectory: record.update(local16=[], local32=[])
    states = []
    def observed(*args, **kwargs):
        result = native_step(*args, **kwargs)
        diff = torch.abs(args[0] - result[0])  # Subtraction/abs remain FP16.
        record['errors16'].append(float(diff.mean().float().item()))
        record['errors32'].append(float(diff.mean(dtype=torch.float32).item()))
        record['executed_updates'] += 1
        if trajectory:
            chunks = diff.chunk(record['requests'])
            record['local16'].append([float(c.mean().float().item()) for c in chunks])
            record['local32'].append([float(c.mean(dtype=torch.float32).item()) for c in chunks])
            states.append(result[2].clone())
        return result
    namespace = {**native.__globals__, 'optimize_weights_proximal_legacy_step': observed}
    if trajectory:
        namespace['_forced_count'] = 20
        tree = forced_tree()
        exec(compile(tree, '<full_twenty_step_trajectory>', 'exec'), namespace)
        function = namespace[native.__name__]
    elif precision == 'fp32':
        exec(compile(precision_tree(), '<fp32_mean_only>', 'exec'), namespace)
        function = namespace[native.__name__]
    else:
        function = FunctionType(native.__code__, namespace, native.__name__, native.__defaults__, native.__closure__)
        function.__kwdefaults__ = native.__kwdefaults__
        assert function.__code__ is native.__code__
    @torch.inference_mode()
    def optimizer(*, requests, **parameters):
        record['requests'] = requests
        result = function(**parameters)
        if trajectory:
            assert len(states) == 20 and requests == 2
            record['counts'] = {'shared16': count(record['errors16']), 'shared32': count(record['errors32']),
                'local16': [count([v[r] for v in record['local16']]) for r in range(requests)],
                'local32': [count([v[r] for v in record['local32']]) for r in range(requests)]}
            scale = result[1]
            def endpoint(j):
                zero = states[j - 1].to(parameters['tensor'].device)
                codes = (parameters['tensor'] * scale + zero).round().clamp_(*parameters['min_max'])
                return codes, scale, zero
            endpoints['fp32'] = endpoint(record['counts']['shared32'])
            result = endpoint(record['counts']['shared16'])
            states.clear()
        else:
            assert record['executed_updates'] == count(record['errors32' if precision == 'fp32' else 'errors16'])
        return result
    return optimizer


def decoded_packet(tensor, params, endpoint):
    def optimizer(**unused): return endpoint
    q, meta = scoped_quantize(tensor, optimizer, 'scheduled', **params)
    meta['compute_dtype'] = tensor.dtype
    Quantizer.cuda(q, meta=meta, device=tensor.device)
    meta['scale'] = meta['scale'].to(q.device); meta['zero'] = meta['zero'].to(q.device)
    return Quantizer.dequantize(q, meta)


class PrecisionCollector(Collector):
    def cache(self, key):
        cache, events = super().cache('native4' if key in ['fp16', 'fp32', 'diagnostic', 'stock'] else key)
        self.traces, self.fingerprints = [], []
        self.saved_tensors = {}
        if key == 'full': return cache, events
        for li, layer in enumerate(cache.layers):
            calls = [0]
            if key != 'stock':
                def quantize(tensor, li=li, calls=calls, **params):
                    ci = calls[0]; calls[0] += 1
                    rec = dict(layer=li, call_index=ci)
                    self.traces.append(rec)
                    endpoints = {}
                    packet = scoped_quantize(tensor, make_precision_optimizer(rec, key, key == 'diagnostic', endpoints),
                                             'scheduled', **params)
                    if key == 'diagnostic':
                        assert ci < 2
                        alt = decoded_packet(tensor, params, endpoints['fp32'])[0]
                        self.saved_tensors[(li,ci,'fp32')] = alt.cpu()
                    return packet
                layer.quantizer = SimpleNamespace(quantize=quantize, cuda=Quantizer.cuda, dequantize=Quantizer.dequantize)
            original = layer._quantize
            capture_calls = [0]
            def capture(tensor, axis, original=original, li=li, calls=capture_calls):
                ci = calls[0]; calls[0] += 1
                assert axis == 1 and tensor.shape[0] == 2
                packet = original(tensor, axis)
                reconstructed = Quantizer.dequantize(*packet)[0]
                rec = dict(layer=li,call_index=ci,raw=digest(tensor[0]),reconstructed=digest(reconstructed))
                if key == 'diagnostic':
                    raw = tensor[0].float()
                    denom = torch.linalg.vector_norm(raw).item()
                    assert denom > 0
                    rec['raw_norm'] = denom
                    rec['native_relative_l2_error'] = torch.linalg.vector_norm(reconstructed.float()-raw).item()/denom
                    alt = self.saved_tensors[(li,ci,'fp32')].to(tensor.device).float()
                    rec['fp32_relative_l2_error'] = torch.linalg.vector_norm(alt-raw).item()/denom
                    rec['precision_relative_l2_difference'] = torch.linalg.vector_norm(alt-reconstructed.float()).item()/denom
                    self.saved_tensors[(li,ci,'fp16')] = reconstructed.cpu()
                self.fingerprints.append(rec)
                return packet
            layer._quantize = capture
        return cache, events

    def generate(self, key, batch, row):
        result = super().generate(key, batch, row)
        result['optimizer_traces'] = self.traces
        result['cache_fingerprints'] = self.fingerprints
        return result

    @torch.inference_mode()
    def prefill(self, key, batch):
        cache, events = self.cache(key)
        torch.cuda.reset_peak_memory_stats()
        try:
            result = self.model(**batch, past_key_values=cache, use_cache=True, logits_to_keep=1)
            out = dict(first_target_logits=digest(result.logits[0,-1]), traces=self.traces,
                       fingerprints=self.fingerprints, peak_reserved=torch.cuda.max_memory_reserved(),
                       peak_allocated=torch.cuda.max_memory_allocated())
        finally:
            for layer in cache.layers: layer.__dict__.pop('_quantize',None)
        del result, cache
        return out, self.saved_tensors


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--model',required=True);args=p.parse_args()
    cfg=json.loads(Path(args.config).read_text()); root=Path(cfg['output'])/args.model;root.mkdir(parents=True,exist_ok=False)
    freeze=json.loads(Path(cfg['freeze']).read_text())
    for file,h in freeze['files'].items(): assert sha(file)==h,file
    free,total=torch.cuda.mem_get_info();assert free>=cfg['minimum_free_mib']*2**20
    write(root/'LAUNCH.json',dict(utc=stamp(),host=socket.gethostname(),pid=os.getpid(),gpu=os.environ['CUDA_VISIBLE_DEVICES'],
                               gpu_name=torch.cuda.get_device_name(),free=free,total=total,config_sha256=sha(args.config)))
    try:
        base=yaml.safe_load(Path(cfg['source_config']).read_text());base['cuda_memory_fractions']={args.model:.88}
        register(base['attention']); collector=PrecisionCollector(base,args.model); bindings=global_bindings()
        items=[x for x in cfg['items'] if x['model']==args.model]
        plans={}
        for item in items:
            batches,plan=collector.plan(item['row']);plans[item['id']]=plan;del batches
        write(root/'PLANS.json',plans)
        items.sort(key=lambda x:(-plans[x['id']]['padded_width'],x['id']))
        with (root/'INITIAL.jsonl').open('x') as f:
            for index,item in enumerate(items):
                row=item['row'];batches,plan=collector.plan(row)
                worlds=[];previous=None
                for world,batch in enumerate(batches):
                    rec,tensors=collector.prefill('diagnostic',batch);worlds.append(rec)
                    if index==0:
                        stock,_=collector.prefill('stock',batch)
                        assert stock['first_target_logits']==rec['first_target_logits']
                        assert [(v['raw'],v['reconstructed']) for v in stock['fingerprints']]==[(v['raw'],v['reconstructed']) for v in rec['fingerprints']]
                    if world==0: previous=tensors
                    else:
                        norms=[]
                        for k,t in tensors.items():
                            li,ci,precision=k
                            raw_norm=next(v['raw_norm'] for v in rec['fingerprints'] if v['layer']==li and v['call_index']==ci)
                            norms.append(dict(layer=li,call_index=ci,precision=precision,
                                relative_l2_difference=torch.linalg.vector_norm(t.float()-previous[k].float()).item()/raw_norm,
                                exact=torch.equal(t,previous[k])))
                assert worlds[0]['first_target_logits']==worlds[1]['first_target_logits']
                assert [x['raw'] for x in worlds[0]['fingerprints']]==[x['raw'] for x in worlds[1]['fingerprints']]
                # A request's scalar trajectories must remain identical across companions.
                for a,b in zip(worlds[0]['traces'],worlds[1]['traces']):
                    for name in ['local16','local32']:assert [v[0] for v in a[name]]==[v[0] for v in b[name]]
                out=dict(id=item['id'],model=args.model,dataset=row['dataset'],worlds=worlds,norms=norms,
                         raw_target_equal=True,local_trajectories_equal=True)
                f.write(json.dumps(out)+'\n');f.flush()
                print(json.dumps(dict(utc=stamp(),stage='initial',index=index+1,total=len(items),id=item['id'],peak_mib=max(x['peak_reserved'] for x in worlds)/2**20)),flush=True)
                del previous,tensors,worlds,batches;collector.saved_tensors={};gc.collect()
                assert global_bindings()==bindings
        generation=[x for x in items if x['generation']]
        for index,item in enumerate(generation):
            row=item['row'];batches,plan=collector.plan(row);folder=root/item['id'];folder.mkdir();write(folder/'INPUT.json',row)
            records={};reference=None
            methods=['fp16','fp32'] if index%2==0 else ['fp32','fp16']
            for method in methods:
                for world,batch in enumerate(batches):
                    name=f'{method}_{world}';record=collector.generate(method,batch,row);write(folder/(name+'.json'),record);records[name]=record
                    h=record['audit']['first_target_logits_sha256']
                    if reference is None:reference=h
                    assert h==reference
                    print(json.dumps(dict(utc=stamp(),stage='generation',index=index+1,total=len(generation),id=item['id'],method=name,tokens=record['target']['generated_tokens'],seconds=record['elapsed_seconds'],peak_mib=record['peak_reserved']/2**20)),flush=True)
            if index==0:
                for key in ['stock','fp32','full']:
                    worlds=range(2) if key=='full' else [0]
                    for world in worlds:
                        repeated=collector.generate(key,batches[world],row);write(folder/(f'check_{key}_{world}.json'),repeated)
                        assert repeated['audit']['first_target_logits_sha256']==reference
                        if key!='full':
                            basekey='fp16' if key=='stock' else key
                            assert repeated['target']==records[f'{basekey}_{world}']['target']
                            assert repeated['cache_fingerprints']==records[f'{basekey}_{world}']['cache_fingerprints']
                        elif world==0:full=repeated
                        else:assert full['target']==repeated['target']
            assert global_bindings()==bindings
            write(folder/'COMPLETE.json',dict(valid=True,files={p.name:sha(p) for p in folder.glob('*.json')},
                changes={k:records[k+'_0']['target']['text']!=records[k+'_1']['target']['text'] for k in ['fp16','fp32']}))
        write(root/'COMPLETE.json',dict(valid=True,initial_pairs=len(items),generation_pairs=len(generation),utc=stamp(),
            files={str(p.relative_to(root)):sha(p) for p in root.rglob('*.json*')}))
    except BaseException as e:
        write(root/'FAILURE.json',dict(utc=stamp(),type=type(e).__name__,message=str(e),traceback=traceback.format_exc()));raise

if __name__=='__main__':main()
