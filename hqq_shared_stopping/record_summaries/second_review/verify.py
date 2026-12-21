"""Check recorded precision controls and both-layout analyses without a GPU."""
from pathlib import Path
from statistics import median,geometric_mean
import gzip,hashlib,importlib.util,json,math,zipfile
HERE=Path(__file__).resolve().parent;PAPER=HERE.parents[1]

def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def verify():
    manifest=json.loads((HERE/'MANIFEST.json').read_text())
    for n,h in manifest.items():assert sha(HERE/n)==h,n
    with gzip.open(HERE/'precision_initial.jsonl.gz','rt') as f:initial=list(map(json.loads,f))
    with gzip.open(HERE/'precision_generation.jsonl.gz','rt') as f:generation=list(map(json.loads,f))
    items=json.loads((PAPER/'reproduction/inputs.json').read_text());allocation={x['id']:x for x in items}
    analysis=load_module('precision_analysis',HERE/'precision_analysis.py');actual=analysis.aggregate(initial,generation,items)
    expected=json.loads((HERE/'PRECISION_SUMMARY.json').read_text())
    for k,v in actual.items():assert expected[k]==v,k
    for r in initial:
        a,b=r['worlds']
        for w in r['worlds']:
            for t in w['traces']:
                assert all(math.isfinite(v) and v>=0 for name in ['errors16','errors32'] for v in t[name])
            for v in w['fingerprints']:
                for name in ['raw_norm','native_relative_l2_error','fp32_relative_l2_error','precision_relative_l2_difference']:
                    assert math.isfinite(v[name]) and v[name]>=0
                assert v['precision_relative_l2_difference']<=v['native_relative_l2_error']+v['fp32_relative_l2_error']+1e-6
        for v in r['norms']:
            assert math.isfinite(v['relative_l2_difference']) and v['relative_l2_difference']>=0
            assert v['exact']==(v['relative_l2_difference']==0)
            k=(v['layer'],v['call_index']);aa=next(x for x in a['fingerprints'] if (x['layer'],x['call_index'])==k);bb=next(x for x in b['fingerprints'] if (x['layer'],x['call_index'])==k)
            name='native_relative_l2_error' if v['precision']=='fp16' else 'fp32_relative_l2_error'
            assert v['relative_l2_difference']<=aa[name]+bb[name]+1e-6
    # Verify agreement with the original immutable native study, not just new summaries.
    core=json.loads((PAPER/'core_records/MANIFEST.json').read_text());lookup={(c['model'],c['id']):c for c in core['cases']};packets=answers=0
    with zipfile.ZipFile(PAPER/'core_records/records.zip') as z:
        for r in initial:
            c=lookup[r['model'],allocation[r['id']]['row']['id']]
            for w,label in enumerate(['A','B']):
                old=json.loads(z.read(c['folder']+'/native4_'+label+'.json'));ff=[v for v in old['cache_fingerprints'] if v['call_index']<2]
                new=r['worlds'][w]['fingerprints']
                assert [(v['raw_target_sha256'],v['reconstructed_target_sha256']) for v in ff]==[(v['raw'],v['reconstructed']) for v in new]
                packets+=len(ff)
        for r in generation:
            c=lookup[r['model'],allocation[r['id']]['row']['id']]
            for w,label in enumerate(['A','B']):
                old=json.loads(z.read(c['folder']+'/native4_'+label+'.json'))['target'];new=r['records'][f'fp16_{w}']['target']
                assert all(old[k]==new[k] for k in ['ids','text','finish_reason']);answers+=1
    assert expected['original_record_gates']==dict(original_initial_packets_exact=packets,original_native_answers_exact=answers)
    if 'migration_control' in expected:
        with gzip.open(HERE/'precision_prefix.jsonl.gz','rt') as f:prefix=list(map(json.loads,f))
        assert len(prefix)==expected['migration_control']['prefix_pairs']
        final={r['id']:r for r in initial}
        for a in prefix:
            b=final[a['id']]
            for wa,wb in zip(a['worlds'],b['worlds']):
                for k in ['first_target_logits','traces','fingerprints']:assert wa[k]==wb[k]
            assert a['norms']==b['norms']
    from collections import Counter
    plateau=Counter()
    for r in initial:
        for w in r['worlds']:
            for t in w['traces']:
                j=t['counts']['shared16'];e=t['errors16'];f=t['errors32']
                if j>1 and e[j-1]>=min(e[:j-1]):
                    plateau['native_failed_strict_test']+=1
                    if e[j-1]==min(e[:j-1]):
                        plateau['native_tie']+=1
                        plateau['fp32_mean_improves_at_native_tie']+=f[j-1]<min(f[:j-1])
                        plateau['fp32_rule_continues_past_native_tie']+=t['counts']['shared32']>j
    assert dict(plateau)==expected['plateau_diagnostic']
    samples=list(map(json.loads,(HERE/'optimizer_samples.jsonl').read_text().splitlines()));assert len(samples)==72
    costs=json.loads((HERE/'OPTIMIZER_SUMMARY.json').read_text())
    for bits in [2,4]:
        rr=[r for r in samples if r['bits']==bits];assert len(rr)==36
        for method,value in costs[str(bits)].items():
            assert all(len(r['wall_ms_samples'][method])==9 for r in rr)
            assert math.isclose(geometric_mean(median(r['wall_ms_samples'][method]) for r in rr),value)
    rebatched=load_module('rebatch_analysis',HERE/'analyze_rebatch.py').compute();assert rebatched==json.loads((HERE/'REBATCH_TASKS.json').read_text())
    smoke=json.loads((PAPER/'reproduction/SMOKE_VALIDATION.json').read_text());assert smoke['passed']
    for n,h in smoke['tested_code_and_inputs_sha256'].items():assert sha(PAPER/'reproduction'/n)==h,n
    assert sha(PAPER/'reproduction/smoke_records.zip')==smoke['archive_sha256']
    with zipfile.ZipFile(PAPER/'reproduction/smoke_records.zip') as z:
        for n,h in smoke['files'].items():assert hashlib.sha256(z.read(n)).hexdigest()==h
        c=json.loads(z.read('case/COMPLETE.json'));assert c['passed_validity_gates'] and c['bidirectional_target_swap']
        for w,label in enumerate(['A','B']):
            native=json.loads(z.read('case/native4_'+label+'.json'))
            for method in ['trace','own','restored']:
                r=json.loads(z.read(f'case/{method}_{label}.json'));assert native['target']==r['target'];assert native['cache_fingerprints']==r['cache_fingerprints']
            opposite='B' if label=='A' else 'A';donor=json.loads(z.read('case/native4_'+opposite+'.json'));cross=json.loads(z.read('case/cross_'+label+'.json'))
            assert donor['target']==cross['target']
            for a,b in zip(donor['cache_fingerprints'],cross['cache_fingerprints']):
                assert a['raw_target_sha256']==b['raw_target_sha256'];assert a['reconstructed_target_sha256']==b['reconstructed_target_sha256']
    return dict(passed=True,initial_pairs=384,matched_initial_calls=26112,generation_pairs=64,generation_answers=256,
                original_initial_packets_exact=packets,original_native_answers_exact=answers,optimizer_conditions=72,
                rebatch_outputs=10368,gpu_launcher_smoke_records_verified=True,
                scope='Saved records and norm sanity bounds. Does not freshly recompute norms/tensors or regenerate answers.')

if __name__=='__main__':print(json.dumps(verify(),indent=2))
