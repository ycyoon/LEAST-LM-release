"""All-test arithmetic FP32 stopping and matched-call reconstruction diagnostics."""
import argparse, gc, gzip, json, os, socket, traceback, zipfile
from pathlib import Path
import torch, yaml
from hqq.core.quantize import Quantizer
from hqq_stop_precision_review_20261002 import PrecisionCollector, write
from general_integrity_collect_v2_20260915 import digest, sha, stamp
from general_integrity_explicit_mask_20260915 import register
from general_integrity_public_qa_causal_20260915 import global_bindings


class NormCollector(PrecisionCollector):
    def cache(self, key):
        cache, events = super().cache(key)
        self.paired_norms = []
        if not self.collect_norms: return cache, events
        for li, layer in enumerate(cache.layers):
            original = layer._quantize
            calls = [0]
            def capture(tensor, axis, original=original, li=li, calls=calls):
                ci = calls[0]; calls[0] += 1
                packet = original(tensor, axis)
                raw = tensor[0].detach().cpu()
                reconstructed = Quantizer.dequantize(*packet)[0].detach().cpu()
                k = (li, ci)
                if self.world == 0:
                    self.donor[k] = (self.forward_index, raw, reconstructed)
                elif k in self.donor:
                    step, old, old_r = self.donor[k]
                    assert step == self.forward_index
                    record = dict(layer=li, call_index=ci, forward_index=step,
                                  shape_equal=list(old.shape)==list(raw.shape))
                    if record['shape_equal']:
                        denom = torch.linalg.vector_norm(old.float()).item()
                        assert denom > 0
                        record.update(raw_equal=torch.equal(old, raw),
                            reconstructed_equal=torch.equal(old_r, reconstructed),
                            raw_relative_l2=torch.linalg.vector_norm(raw.float()-old.float()).item()/denom,
                            reconstructed_relative_l2=torch.linalg.vector_norm(reconstructed.float()-old_r.float()).item()/denom,
                            error_A=torch.linalg.vector_norm(old_r.float()-old.float()).item()/denom,
                            error_B=torch.linalg.vector_norm(reconstructed.float()-raw.float()).item()/torch.linalg.vector_norm(raw.float()).item())
                    self.paired_norms.append(record)
                return packet
            layer._quantize = capture
        return cache, events

    def generate(self, key, batch, row):
        self.forward_index = -1
        def before(*unused, **kw): self.forward_index += 1
        handle = self.model.register_forward_pre_hook(before, with_kwargs=True)
        try:
            result = super().generate(key, batch, row)
            result['paired_norms'] = self.paired_norms
            return result
        finally: handle.remove()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--model',required=True);args=ap.parse_args()
    cfg=json.loads(Path(args.config).read_text());out=Path(cfg['output'])/args.model;out.mkdir(parents=True,exist_ok=False)
    for n,h in json.loads(Path(cfg['freeze']).read_text())['files'].items():assert sha(n)==h,n
    free,total=torch.cuda.mem_get_info();assert free>=cfg['minimum_free_mib']*2**20
    write(out/'LAUNCH.json',dict(utc=stamp(),host=socket.gethostname(),pid=os.getpid(),gpu=os.environ['CUDA_VISIBLE_DEVICES'],free=free,total=total))
    try:
        original=json.loads(Path(cfg['original_config']).read_text())
        items=[x for x in original['items'] if x['model']==args.model and x['row']['dataset']=='gsm8k'];assert len(items)==128
        base=yaml.safe_load(Path(original['source_config']).read_text());base['cuda_memory_fractions']={args.model:cfg['memory_fraction']}
        register(base['attention']);collector=NormCollector(base,args.model);collector.collect_norms=False;collector.donor={};bindings=global_bindings()
        plans={}
        for x in items:
            batches,plan=collector.plan(x['row']);plans[x['id']]=plan;del batches
        write(out/'PLANS.json',plans);items.sort(key=lambda x:(-plans[x['id']]['padded_width'],x['id']))
        old={}
        with gzip.open(cfg['prior_generation'],'rt') as f:
            for line in f:
                r=json.loads(line)
                if r['model']==args.model and r['dataset']=='gsm8k':old[r['id']]=r
        core=json.loads(Path(cfg['core_manifest']).read_text());lookup={(r['model'],r['id']):r for r in core['cases']}
        with zipfile.ZipFile(cfg['core_archive']) as z:
            for index,item in enumerate(items):
                row=item['row'];folder=out/item['id'];folder.mkdir();write(folder/'INPUT.json',row)
                batches,plan=collector.plan(row);records=[];collector.donor={};collector.collect_norms=True
                for world,batch in enumerate(batches):
                    collector.world=world;r=collector.generate('fp32',batch,row);records.append(r);write(folder/f'fp32_{world}.json',r)
                    if item['id'] in old:
                        prior=old[item['id']]['records'][f'fp32_{world}']
                        assert r['target']==prior['target']
                        assert r['cache_fingerprints']==prior['cache_fingerprints']
                        assert r['optimizer_traces']==prior['optimizer_traces']
                    print(json.dumps(dict(utc=stamp(),stage='math_generation',model=args.model,index=index+1,total=128,world=world,id=item['id'],tokens=r['target']['generated_tokens'],seconds=r['elapsed_seconds'],peak_mib=r['peak_reserved']/2**20)),flush=True)
                assert records[0]['audit']['first_target_logits_sha256']==records[1]['audit']['first_target_logits_sha256']
                ff=[r['cache_fingerprints'] for r in records]
                assert [x['raw'] for x in ff[0] if x['call_index']<2]==[x['raw'] for x in ff[1] if x['call_index']<2]
                collector.collect_norms=False;collector.donor={};gc.collect()
                if index==0:
                    native=lookup[args.model,row['id']]
                    controls={}
                    for method,world in [('stock',0),('fp32',0),('full',0),('full',1)]:
                        r=collector.generate(method,batches[world],row);write(folder/f'check_{method}_{world}.json',r);controls[method,world]=r
                        assert r['audit']['first_target_logits_sha256']==records[0]['audit']['first_target_logits_sha256']
                        if method=='stock':
                            prior=json.loads(z.read(native['folder']+'/native4_A.json'))
                            assert r['target']==prior['target']
                            assert [(x['raw'],x['reconstructed']) for x in r['cache_fingerprints']]==[(x['raw_target_sha256'],x['reconstructed_target_sha256']) for x in prior['cache_fingerprints']]
                        if method=='fp32':
                            assert r['target']==records[0]['target'];assert r['cache_fingerprints']==records[0]['cache_fingerprints']
                    assert controls['full',0]['target']==controls['full',1]['target']
                assert global_bindings()==bindings
                write(folder/'COMPLETE.json',dict(valid=True,prior_subset=item['id'] in old,text_changed=records[0]['target']['text']!=records[1]['target']['text'],files={p.name:sha(p) for p in folder.glob('*.json')}))
                del batches,records;gc.collect()
        write(out/'COMPLETE.json',dict(valid=True,pairs=128,answers=256,repeated_prior_pairs=len(old),files={str(p.relative_to(out)):sha(p) for p in out.rglob('*.json')}))
    except BaseException as e:
        write(out/'FAILURE.json',dict(type=type(e).__name__,message=str(e),traceback=traceback.format_exc()));raise

if __name__=='__main__':main()
