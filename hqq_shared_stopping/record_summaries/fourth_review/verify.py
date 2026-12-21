"""Portable recorded-evidence audit, not fresh tensor regeneration."""
import gzip,hashlib,importlib.util,json,math,statistics
from pathlib import Path
HERE=Path(__file__).resolve().parent

def module(name):
    spec=importlib.util.spec_from_file_location(name,HERE/(name+'.py'))
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def main():
    for n,h in json.loads((HERE/'MANIFEST.json').read_text()).items():assert hashlib.sha256((HERE/n).read_bytes()).hexdigest()==h,n
    summary=json.loads((HERE/'COST_SUMMARY.json').read_text())
    assert json.loads(json.dumps(module('analyze_cost').analyze()))==summary
    assert module('analyze_cohorts').result==json.loads((HERE/'COHORTS.json').read_text())
    config=json.loads((HERE/'COST_CONFIG.json').read_text())
    inputs=json.loads((HERE.parents[1]/'reproduction/inputs.json').read_text())
    expected=[]
    for model in ['llama8b','qwen8b']:
        for task in ['gsm8k','hotpotqa']:
            pool=[x for x in inputs if x['model']==model and x['row']['dataset']==task]
            expected.extend(sorted(pool,key=lambda x:hashlib.sha256(('review4-cost|'+x['id']).encode()).hexdigest())[:2])
    def portable(value):
        # The original capsule removes only author-local scorer-config paths.
        if isinstance(value,dict):return {k:portable(v) for k,v in value.items() if k not in {'config_path','source_file'}}
        if isinstance(value,list):return [portable(v) for v in value]
        return value
    assert [(x['model'],x['id'],portable(x['row'])) for x in config['items']]==[(x['model'],x['id'],x['row']) for x in expected]
    old={}
    with gzip.open(HERE.parent/'second_review/precision_initial.jsonl.gz','rt') as f:
        for line in f:
            x=json.loads(line);old[x['model'],x['id']]=x
    rows=[json.loads(x) for x in (HERE/'actual_cost_records.jsonl').read_text().splitlines()]
    receipts=json.loads((HERE/'COST_RECEIPTS.json').read_text());by_key={}
    for r in rows:
        prior=old[r['model'],r['id']]['worlds'][r['world']]
        fingerprint=next(x for x in prior['fingerprints'] if (x['layer'],x['call_index'])==(r['layer'],r['call_index']))
        trace=next(x for x in prior['traces'] if (x['layer'],x['call_index'])==(r['layer'],r['call_index']))
        assert r['target_input_sha256']==fingerprint['raw']
        assert r['controls']['native']['target_reconstruction']==fingerprint['reconstructed']
        n=r['controls']['native']['updates'];assert n==trace['counts']['shared16']
        assert r['controls']['native']['errors']==trace['errors16'][:n]
        assert r['controls']['fixed20']['updates']==20
        assert r['controls']['fixed20']['errors']==trace['errors16']
        assert set(r['samples_ms'])=={'native','fixed20','noopt'}
        assert all(len(v)==9 and all(math.isfinite(x) and x>0 for x in v) for v in r['samples_ms'].values())
        assert len(r['method_orders'])==11 and all(sorted(x)==['fixed20','native','noopt'] for x in r['method_orders'])
        pid=receipts[r['model']]['launch']['pid']
        assert all(int(line.split(',')[1])==pid for snapshot in r['occupancy'] for line in snapshot)
        by_key[r['model'],r['id'],r['world'],r['layer'],r['call_index']]=r
    assert len(by_key)==96
    for r in rows:
        peer=by_key[r['model'],r['id'],1-r['world'],r['layer'],r['call_index']]
        assert r['target_input_sha256']==peer['target_input_sha256']
        for m in ['fixed20','noopt']:assert r['controls'][m]['target_reconstruction']==peer['controls'][m]['target_reconstruction']
    # Sum existing repeated-question numerical outcomes, without independent-sample inference.
    rebatch=json.loads((HERE.parent/'third_review/REBATCH_SUMMARY.json').read_text())['summary']
    counts={}
    for m in ['full','native4','fixed20_steps']:
        rr=[x for x in rebatch if x['method']==m and x['dataset']=='gsm8k' and x['layout']!='length_sorted']
        assert len(rr)==12,(m,len(rr))
        counts[m]=[sum(x['numeric_correctness_changed'] for x in rr),sum(x['numeric_resolved'] for x in rr)]
    assert counts=={'full':[17,1484],'native4':[64,1501],'fixed20_steps':[62,1496]},counts
    print(json.dumps(dict(passed=True,cells=96,timing_samples=2592,original_input_count_and_cache_matches=True,cohort_pairs=67,natural_correctness_sums=counts,gpu_execution=False)))

if __name__=='__main__':main()
