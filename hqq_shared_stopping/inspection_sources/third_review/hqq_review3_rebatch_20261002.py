"""Prespecified six-shuffle test replication using the original batch collector."""
import argparse, gc, json, os, random, socket, traceback
from pathlib import Path
import torch, yaml
from general_integrity_rebatch_20260915 import BatchCollector, sha, now, write_new
from general_integrity_public_qa_causal_20260915 import global_bindings


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--model',required=True);p.add_argument('--worker',required=True);a=p.parse_args()
    cfg=json.loads(Path(a.config).read_text());root=Path(cfg['output_root']);worker=root/'workers'/a.worker;worker.mkdir(parents=True,exist_ok=False)
    for n,h in json.loads(Path(cfg['freeze']).read_text())['files'].items():assert sha(n)==h,n
    free,total=torch.cuda.mem_get_info();assert free>=cfg['minimum_free_mib']*2**20
    write_new(worker/'LAUNCH.json',dict(utc=now(),host=socket.gethostname(),pid=os.getpid(),gpu=os.environ['CUDA_VISIBLE_DEVICES'],free=free,total=total))
    try:
        base=yaml.safe_load(Path(cfg['base_config']).read_text())
        plans=json.loads((root/'PLAN.json').read_text());plans={p['id']:p for p in plans if p['model']==a.model}
        jobs=[j for j in json.loads((root/'JOBS.json').read_text()) if j['model']==a.model]
        catalog=json.loads((root/'CATALOG.json').read_text())[a.model]
        collector=BatchCollector(cfg,base,a.model,catalog);bindings=global_bindings()
        selected=[max([v for v in plans.values() if v['dataset']==task],key=lambda v:(v['width'],v['id'])) for task in cfg['datasets']]
        for i,plan in enumerate(selected):
            results={}
            for method in cfg['methods']:
                r=collector.generate(plan,method);write_new(worker/f'preflight_{i}_{method}.json',r);results[method]=r
                assert r['peak_reserved']/2**20<cfg['maximum_peak_mib']
            for method,r in results.items():
                assert r['input_hashes']==results['full']['input_hashes']
                assert r['audit']['first_logits']==results['full']['audit']['first_logits']
                repeated=collector.generate(plan,method);write_new(worker/f'repeat_{i}_{method}.json',repeated)
                assert r['outputs']==repeated['outputs'];assert r['audit']==repeated['audit']
            assert global_bindings()==bindings
            print(json.dumps(dict(utc=now(),stage='preflight',worker=a.worker,dataset=plan['dataset'],width=plan['width'],passed=True)),flush=True)
        write_new(worker/'PREFLIGHT.json',dict(passed=True,files={p.name:sha(p) for p in worker.glob('*flight_*.json')}))
        random.Random(cfg['job_order_seed']).shuffle(jobs)
        completed=[]
        for job in jobs:
            folder=root/'jobs'/job['id']
            try:folder.mkdir(parents=True,exist_ok=False)
            except FileExistsError:continue
            write_new(folder/'CLAIM.json',dict(worker=a.worker,utc=now(),pid=os.getpid()))
            for pid in job['batches']:
                plan=plans[pid];order=list(cfg['methods']);random.Random(cfg['method_order_seed']+int(sha_text(pid)[:8],16)).shuffle(order)
                record=dict(plan=plan,methods={},method_order=order,started_utc=now())
                for method in order:
                    result=collector.generate(plan,method)
                    write_new(folder/(pid+'_'+method+'.json'),result)
                    record['methods'][method]=result
                    if len(record['methods'])>1:
                        ref=next(iter(record['methods'].values()))
                        assert result['input_hashes']==ref['input_hashes']
                        assert result['audit']['first_logits']==ref['audit']['first_logits']
                    assert global_bindings()==bindings
                write_new(folder/(pid+'.json'),dict(plan=plan,methods=order,passed=True))
                print(json.dumps(dict(utc=now(),stage='batch',worker=a.worker,plan=pid,answers=4*len(order),job=job['id'])),flush=True)
                del record;gc.collect()
            write_new(folder/'COMPLETE.json',dict(passed=True,files={p.name:sha(p) for p in folder.glob('*.json')}));completed.append(job['id'])
        write_new(worker/'COMPLETE.json',dict(passed=True,jobs=completed,utc=now()))
    except BaseException as e:
        write_new(worker/'FAILURE.json',dict(type=type(e).__name__,message=str(e),traceback=traceback.format_exc()));raise


def sha_text(s):
    import hashlib
    return hashlib.sha256(s.encode()).hexdigest()

if __name__=='__main__':main()
