"""Executable subset reproduction using separately acquired pinned checkpoints."""
import argparse,hashlib,json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser();p.add_argument('--check-inputs',action='store_true');p.add_argument('--model',choices=['llama8b','qwen8b']);p.add_argument('--case',type=int,default=0);p.add_argument('--gpu');p.add_argument('--output');p.add_argument('--mode',choices=['causal','precision'],default='causal');args=p.parse_args()
    for name,h in json.loads((ROOT/'MANIFEST.json').read_text()).items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,name
    items=json.loads((ROOT/'inputs.json').read_text())
    assert len(items)==384 and sum(x['generation'] for x in items)==64
    if args.check_inputs:
        print(json.dumps({'passed':True,'pairs':384,'full_precision_pairs':64,'gpu_execution':False}));return
    if not (args.model and args.gpu and args.output):p.error('--model, --gpu and --output are required for inference')
    assert ',' not in args.gpu,'Use exactly one explicitly assigned GPU'
    os.environ['CUDA_VISIBLE_DEVICES']=args.gpu
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=False)
    os.chdir(ROOT);sys.path.insert(0,str(ROOT/'scripts'))
    import torch
    from general_integrity_explicit_mask_20260915 import register
    from general_integrity_public_qa_causal_20260915 import global_bindings
    from integrity_strengthening_collect_v3_20260917 import InterventionCollector,case,write
    from hqq_stop_precision_review_20261002 import PrecisionCollector
    cfg=json.loads((ROOT/'base.json').read_text());register(cfg['attention'])
    free,total=torch.cuda.mem_get_info();assert free>=33000*2**20, 'Need at least 33000 MiB free on the selected device'
    allocation=sorted([x for x in items if x['model']==args.model],key=lambda x:x['rank'])
    assert 0<=args.case<len(allocation);item=allocation[args.case]
    write(out/'INPUT_ALLOCATION.json',item)
    write(out/'ENVIRONMENT.json',dict(torch=torch.__version__,gpu=torch.cuda.get_device_name(),free_bytes=free,total_bytes=total,mode=args.mode))
    if args.mode=='causal':
        collector=InterventionCollector(cfg,args.model)
        case(collector,item['row'],out/'case',['full','native4','fixed4_steps'],True,global_bindings())
    else:
        collector=PrecisionCollector(cfg,args.model);batches,plan=collector.plan(item['row']);write(out/'PLAN.json',plan)
        recs={}
        for key in ['stock','fp16','fp32']:
            for world,batch in enumerate(batches):
                name=f'{key}_{world}';recs[name]=collector.generate(key,batch,item['row']);write(out/(name+'.json'),recs[name])
        for w in range(2):
            assert recs[f'stock_{w}']['target']==recs[f'fp16_{w}']['target']
            assert recs[f'stock_{w}']['cache_fingerprints']==recs[f'fp16_{w}']['cache_fingerprints']
        assert len({r['audit']['first_target_logits_sha256'] for r in recs.values()})==1
        write(out/'COMPLETE.json',dict(valid=True,changes={k:recs[k+'_0']['target']['text']!=recs[k+'_1']['target']['text'] for k in ['fp16','fp32']}))
if __name__=='__main__':main()
