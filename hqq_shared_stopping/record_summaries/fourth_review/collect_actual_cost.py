"""Bounded, frozen actual initial-KV compression study; no generation timing."""
import argparse, gc, gzip, hashlib, json, os, random, socket, subprocess, time, traceback
from pathlib import Path
from types import SimpleNamespace
import torch, yaml
from transformers.cache_utils import HQQQuantizedLayer
from hqq.core.quantize import Quantizer
from hqq_stop_precision_review_20261002 import PrecisionCollector, write
from general_integrity_collect_v2_20260915 import digest, sha, stamp
from general_integrity_explicit_mask_20260915 import register
from general_integrity_legacy_count_20260915 import make_optimizer
from general_integrity_public_qa_causal_20260915 import global_bindings
from hqq_active_request_20260915 import fixed_optimizer
from kv_hqq_scoped_cache_v2 import ScopedHQQQuantizedLayer


def occupancy():
    raw = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits'],text=True)
    return [line for line in raw.splitlines() if line.split(',')[0].strip()==os.environ['CUDA_VISIBLE_DEVICES']]


class Capture(PrecisionCollector):
    def cache(self, key):
        cache, events = super().cache('stock'); self.captured=[]
        wanted={0,len(cache.layers)//2,len(cache.layers)-1}
        for li in wanted:
            layer=cache.layers[li]; old=layer._quantize; calls=[0]
            def capture(tensor,axis,old=old,li=li,calls=calls):
                ci=calls[0];calls[0]+=1
                self.captured.append((li,ci,tensor.detach().clone()))
                return old(tensor,axis)
            layer._quantize=capture
        return cache, events


@torch.inference_mode()
def benchmark(tensor, expected, cfg, seed):
    options=dict(nbits=4,axis_key=1,axis_value=1,q_group_size=64,residual_length=128)
    layers={'native':HQQQuantizedLayer(**options),
            'fixed20':ScopedHQQQuantizedLayer('scheduled',fixed_optimizer,**options),
            'noopt':ScopedHQQQuantizedLayer('none',None,**options)}
    for layer in layers.values():layer.lazy_initialization(tensor,tensor)
    controls={}; raw_hash=digest(tensor)
    for method,layer in layers.items():
        packet=layer._quantize(tensor,axis=1); decoded=Quantizer.dequantize(*packet)
        controls[method]=dict(reconstruction=digest(decoded),target_reconstruction=digest(decoded[0]),
            relative_l2=float(torch.linalg.vector_norm(decoded.float()-tensor.float())/torch.linalg.vector_norm(tensor.float())))
        if method=='native':assert digest(decoded[0])==expected['reconstructed']
        if method!='noopt':
            trace={}; checked=ScopedHQQQuantizedLayer('scheduled',make_optimizer(trace,20 if method=='fixed20' else None),**options)
            checked.lazy_initialization(tensor,tensor)
            assert digest(Quantizer.dequantize(*checked._quantize(tensor,axis=1)))==digest(decoded)
            controls[method]['updates']=trace['executed_updates']
            controls[method]['errors']=trace['errors']
            del checked,trace
        del packet,decoded
    rng=random.Random(seed); samples={m:[] for m in layers};orders=[];telemetry=[occupancy()]
    for repetition in range(cfg['warmups']+cfg['repeats']):
        order=list(layers);rng.shuffle(order);orders.append(order)
        for method in order:
            torch.cuda.synchronize();start=time.perf_counter()
            packet=layers[method]._quantize(tensor,axis=1)
            torch.cuda.synchronize();elapsed=(time.perf_counter()-start)*1000
            if repetition>=cfg['warmups']:samples[method].append(elapsed)
            if repetition==cfg['warmups']+cfg['repeats']-1:
                assert digest(Quantizer.dequantize(*packet))==controls[method]['reconstruction']
            del packet
    telemetry.append(occupancy());assert digest(tensor)==raw_hash
    return dict(shape=list(tensor.shape),input_sha256=raw_hash,target_input_sha256=digest(tensor[0]),
                controls=controls,samples_ms=samples,method_orders=orders,occupancy=telemetry)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--model',required=True);a=ap.parse_args()
    cfg=json.loads(Path(a.config).read_text());out=Path(cfg['output'])/a.model;out.mkdir(parents=True,exist_ok=False)
    for n,h in json.loads(Path(cfg['freeze']).read_text())['files'].items():assert sha(n)==h,n
    free,total=torch.cuda.mem_get_info();assert free>=cfg['minimum_free_mib']*2**20
    assert all(int(line.split(',')[1])==os.getpid() for line in occupancy()),'Timing GPU has another process'
    write(out/'LAUNCH.json',dict(utc=stamp(),host=socket.gethostname(),pid=os.getpid(),gpu=os.environ['CUDA_VISIBLE_DEVICES'],free=free,total=total))
    try:
        original=json.loads(Path(cfg['original_config']).read_text());base=yaml.safe_load(Path(original['source_config']).read_text());base['cuda_memory_fractions']={a.model:.88}
        register(base['attention']);collector=Capture(base,a.model);bindings=global_bindings()
        expected={}
        with gzip.open(cfg['initial_records'],'rt') as f:
            for line in f:
                row=json.loads(line)
                if row['model']==a.model:expected[row['id']]=row
        items=[x for x in cfg['items'] if x['model']==a.model]
        plans={}
        with (out/'CASES.jsonl').open('x') as stream:
            for item in items:
                batches,plan=collector.plan(item['row']);plans[item['id']]=plan
                for world,batch in enumerate(batches):
                    observed,_=collector.prefill('stock',batch);old=expected[item['id']]['worlds'][world]
                    assert observed['first_target_logits']==old['first_target_logits']
                    assert observed['fingerprints']==[{k:v for k,v in x.items() if k in ['layer','call_index','raw','reconstructed']} for x in old['fingerprints']]
                    for li,ci,tensor in sorted(collector.captured,key=lambda x:x[:2]):
                        prior=next(x for x in old['fingerprints'] if (x['layer'],x['call_index'])==(li,ci))
                        assert digest(tensor[0])==prior['raw']
                        key=f"{a.model}|{item['id']}|{world}|{li}|{ci}"
                        result=benchmark(tensor,prior,cfg,int(hashlib.sha256(key.encode()).hexdigest()[:8],16))
                        result.update(id=item['id'],model=a.model,dataset=item['row']['dataset'],world=world,layer=li,call_index=ci)
                        stream.write(json.dumps(result)+'\n');stream.flush()
                    collector.captured.clear();assert global_bindings()==bindings
                    print(json.dumps(dict(utc=stamp(),id=item['id'],world=world,complete=True)),flush=True)
                del batches;gc.collect()
        write(out/'PLANS.json',plans)
        write(out/'COMPLETE.json',dict(passed=True,pairs=len(items),cases=len(items)*12,peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved(),files={p.name:sha(p) for p in out.glob('*.json*')}))
    except BaseException as e:
        write(out/'FAILURE.json',dict(type=type(e).__name__,message=str(e),traceback=traceback.format_exc()));raise

if __name__=='__main__':main()
