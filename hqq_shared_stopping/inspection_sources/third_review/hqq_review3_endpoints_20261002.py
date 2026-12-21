"""Fresh initial-cache endpoints; immutable FP16 local update trajectories."""
import argparse, gc, gzip, json, os, socket, traceback
from pathlib import Path
from types import SimpleNamespace
import torch, yaml
from hqq.core.quantize import Quantizer
from general_integrity_collect_v2_20260915 import Collector, digest, sha, stamp
from general_integrity_explicit_mask_20260915 import register
from general_integrity_legacy_count_20260915 import legacy_body, forced_tree
from general_integrity_public_qa_causal_20260915 import global_bindings
from hqq_stop_precision_review_20261002 import PrecisionCollector, count, decoded_packet, write
from kv_hqq_scoped_cache_v2 import scoped_quantize


def endpoint_optimizer(trace, endpoints):
    native=legacy_body();step=native.__globals__['optimize_weights_proximal_legacy_step'];states=[]
    trace.update(errors16=[],errors32=[])
    def observe(*args,**kwargs):
        if not states:states.append(args[2].clone())
        result=step(*args,**kwargs);states.append(result[2].clone())
        diff=(args[0]-result[0]).abs();trace['errors16'].append(diff.mean().float().item());trace['errors32'].append(diff.mean(dtype=torch.float32).item())
        return result
    ns={**native.__globals__,'optimize_weights_proximal_legacy_step':observe,'_forced_count':20}
    exec(compile(forced_tree(),'<twenty_endpoint_updates>','exec'),ns);fn=ns[native.__name__]
    @torch.inference_mode()
    def optimizer(*,requests,**parameters):
        result=fn(**parameters);assert len(states)==21
        scale=result[1];trace['native_count']=count(trace['errors16']);trace['fp32_count']=count(trace['errors32'])
        def endpoint(j):
            zero=states[j].to(parameters['tensor'].device)
            return (parameters['tensor']*scale+zero).round().clamp_(*parameters['min_max']),scale,zero
        for k in [0,2,4,8,20]:endpoints[str(k)]=endpoint(k)
        endpoints['native']=endpoint(trace['native_count']);endpoints['fp32']=endpoint(trace['fp32_count'])
        states.clear();return endpoints['native']
    return optimizer


class EndpointCollector(PrecisionCollector):
    def cache(self,key):
        cache,events=Collector.cache(self,'native4');self.traces=[];self.fingerprints=[];self.saved_tensors={}
        for li,layer in enumerate(cache.layers):
            calls=[0]
            def quantize(tensor,li=li,calls=calls,**params):
                ci=calls[0];calls[0]+=1;assert ci<2
                trace=dict(layer=li,call_index=ci);endpoints={}
                packet=scoped_quantize(tensor,endpoint_optimizer(trace,endpoints),'scheduled',**params)
                raw=tensor[0].float();denom=torch.linalg.vector_norm(raw).item();assert denom>0
                norms={}
                for label,endpoint in endpoints.items():
                    r=decoded_packet(tensor,params,endpoint)[0].float();difference=r-raw
                    norms[label]=dict(relative_l2=torch.linalg.vector_norm(difference).item()/denom,mae=difference.abs().mean().item())
                    if label=='native':native_hash=digest(r)
                trace.update(norms=norms,raw_sha256=digest(raw),native_sha256=native_hash,shape=list(tensor.shape),raw_norm=denom)
                self.traces.append(trace);self.fingerprints.append(dict(layer=li,call_index=ci,raw=trace['raw_sha256'],reconstructed=native_hash))
                return packet
            layer.quantizer=SimpleNamespace(quantize=quantize,cuda=Quantizer.cuda,dequantize=Quantizer.dequantize)
        return cache,events


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--model',required=True);a=ap.parse_args()
    cfg=json.loads(Path(a.config).read_text());out=Path(cfg['output'])/a.model;out.mkdir(parents=True,exist_ok=False)
    for n,h in json.loads(Path(cfg['freeze']).read_text())['files'].items():assert sha(n)==h,n
    free,total=torch.cuda.mem_get_info();assert free>=cfg['minimum_free_mib']*2**20
    write(out/'LAUNCH.json',dict(utc=stamp(),host=socket.gethostname(),pid=os.getpid(),gpu=os.environ['CUDA_VISIBLE_DEVICES'],free=free,total=total))
    try:
        original=json.loads(Path(cfg['original_config']).read_text());items=[x for x in original['items'] if x['model']==a.model and x['generation']];assert len(items)==32
        base=yaml.safe_load(Path(original['source_config']).read_text());base['cuda_memory_fractions']={a.model:.88};register(base['attention'])
        expected={}
        with gzip.open(cfg['initial_records'],'rt') as f:
            for line in f:
                r=json.loads(line)
                if r['model']==a.model:expected[r['id']]=[dict(first=w['first_target_logits'],fingerprints=[(x['raw'],x['reconstructed']) for x in w['fingerprints']],counts=[x['counts'] for x in w['traces']]) for w in r['worlds']]
        collector=EndpointCollector(base,a.model);bindings=global_bindings()
        with (out/'ENDPOINTS.jsonl').open('x') as f:
            for i,item in enumerate(items):
                batches,plan=collector.plan(item['row']);worlds=[]
                for w,batch in enumerate(batches):
                    r,_=collector.prefill('endpoints',batch);old=expected[item['id']][w]
                    assert r['first_target_logits']==old['first']
                    assert [(x['raw'],x['reconstructed']) for x in r['fingerprints']]==old['fingerprints']
                    assert [(x['native_count'],x['fp32_count']) for x in r['traces']]==[(x['shared16'],x['shared32']) for x in old['counts']]
                    worlds.append(r)
                for x,y in zip(worlds[0]['traces'],worlds[1]['traces']):
                    assert x['raw_sha256']==y['raw_sha256']
                    for k in ['0','2','4','8','20']:assert x['norms'][k]==y['norms'][k]
                f.write(json.dumps(dict(id=item['id'],model=a.model,dataset=item['row']['dataset'],worlds=worlds))+'\n');f.flush()
                assert global_bindings()==bindings
                print(json.dumps(dict(utc=stamp(),stage='endpoints',model=a.model,index=i+1,total=32,id=item['id'])),flush=True)
                del batches,worlds;gc.collect()
        write(out/'COMPLETE.json',dict(passed=True,pairs=32,files={p.name:sha(p) for p in out.glob('*.json*')}))
    except BaseException as e:
        write(out/'FAILURE.json',dict(type=type(e).__name__,message=str(e),traceback=traceback.format_exc()));raise

if __name__=='__main__':main()
