"""Portable third-review analyses. Recorded tensor norms are not recomputed here."""
from pathlib import Path
from collections import Counter,defaultdict
from statistics import mean,median
import ast,gzip,hashlib,importlib.util,itertools,json,math,re,string,zipfile
HERE=Path(__file__).resolve().parent;PAPER=HERE.parents[1]

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def read_gz(path):
    with gzip.open(path,'rt') as f:return [json.loads(s) for s in f]

def scorers():
    official,numeric=module('original_core',PAPER/'core_records/verify.py').scorers()
    tree=ast.parse((HERE/'hotpot_evaluate_v1.py').read_text());names={'normalize_answer','f1_score','exact_match_score'}
    ns={'re':re,'string':string,'Counter':Counter}
    functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names];assert len(functions)==3
    exec(compile(ast.Module(body=functions,type_ignores=[]),'pinned_hotpot_functions','exec'),ns)
    return official,numeric,ns

def stop(seq):
    best=float('inf')
    for i,e in enumerate(seq):
        if e>=best:return i+1
        best=e
    return len(seq)

def first_difference(a,b):return next((i for i,(x,y) in enumerate(itertools.zip_longest(a,b),1) if x!=y),None)

def value_pair(a,b,gold,numeric):
    aa=numeric.evaluate(a['text'],gold);bb=numeric.evaluate(b['text'],gold)
    resolved=aa['correct'] is not None and bb['correct'] is not None
    return dict(resolved=resolved,value_changed=resolved and aa['value']!=bb['value'],
                correctness_changed=resolved and aa['correct']!=bb['correct'],
                correct_to_wrong=resolved and aa['correct'] and not bb['correct'],
                wrong_to_correct=resolved and not aa['correct'] and bb['correct'],
                a_correct=aa['correct'],b_correct=bb['correct'])

def precision():
    records=read_gz(HERE/'precision_records.jsonl.gz');assert len(records)==256
    inputs={x['id']:x for x in json.loads((PAPER/'reproduction/inputs.json').read_text())}
    expected={x['id'] for x in inputs.values() if x['row']['dataset']=='gsm8k'}
    assert {r['id'] for r in records}==expected
    initial={}
    for r in read_gz(HERE.parent/'second_review/precision_initial.jsonl.gz'):
        if r['dataset']=='gsm8k':
            initial[r['id']]=dict(worlds=[dict(first=w['first_target_logits'],fingerprints=[(v['raw'],v['reconstructed']) for v in w['fingerprints']],counts=[t['counts'] for t in w['traces']]) for w in r['worlds']],norms=r['norms'])
    previous={r['id']:r for r in read_gz(HERE.parent/'second_review/precision_generation.jsonl.gz') if r['dataset']=='gsm8k'}
    core=json.loads((PAPER/'core_records/MANIFEST.json').read_text());lookup={(r['model'],r['id']):r for r in core['cases']}
    official,numeric,_=scorers();pairs=[];gates=Counter()
    with zipfile.ZipFile(PAPER/'core_records/records.zip') as z:
        for r in records:
            item=inputs[r['id']];row=item['row'];case=lookup[r['model'],row['id']];old=[json.loads(z.read(case['folder']+'/native4_'+w+'.json')) for w in ['A','B']]
            rr=r['records'];a,b=[rr[f'fp32_{w}'] for w in range(2)];ini=initial[r['id']]
            assert a['audit']['first_target_logits_sha256']==b['audit']['first_target_logits_sha256']==old[0]['audit']['first_target_logits_sha256']
            for w,rec in enumerate([a,b]):
                target=rec['target'];assert 0<len(target['ids'])==target['generated_tokens']<=512
                tt=[t for t in rec['optimizer_traces'] if t['call_index']<2]
                assert [t['executed_updates'] for t in tt]==[t['shared32'] for t in ini['worlds'][w]['counts']]
                for t in rec['optimizer_traces']:
                    assert len(t['errors16'])==len(t['errors32'])==t['executed_updates']<=20
                    assert stop(t['errors32'])==t['executed_updates']
                ff=[t for t in rec['cache_fingerprints'] if t['call_index']<2]
                assert [v['raw'] for v in ff]==[v[0] for v in ini['worlds'][w]['fingerprints']]
                if r['id'] in previous:
                    prior=previous[r['id']]['records'][f'fp32_{w}']
                    for k in ['target','optimizer_traces','cache_fingerprints']:assert rec[k]==prior[k]
                    gates['previous_answers_exact']+=1
            if r.get('controls'):
                c=r['controls'];assert set(c)=={'check_stock_0','check_fp32_0','check_full_0','check_full_1'}
                assert c['check_stock_0']['target']==old[0]['target']
                assert [(v['raw'],v['reconstructed']) for v in c['check_stock_0']['cache_fingerprints']]==[(v['raw_target_sha256'],v['reconstructed_target_sha256']) for v in old[0]['cache_fingerprints']]
                for k in ['target','optimizer_traces','cache_fingerprints']:assert c['check_fp32_0'][k]==a[k]
                assert c['check_full_0']['target']==c['check_full_1']['target'];gates['models_with_preflight_controls']+=1
            aa,bb=a['target'],b['target'];first=first_difference(aa['ids'],bb['ids'])
            assert first is None or first>1
            lifetime=min(aa['generated_tokens'],bb['generated_tokens'])
            norms=[x for x in b['paired_norms'] if x['forward_index']<lifetime]
            assert len({(x['layer'],x['call_index']) for x in norms})==len(norms)
            fa={(v['layer'],v['call_index']):v for v in a['cache_fingerprints']};fb={(v['layer'],v['call_index']):v for v in b['cache_fingerprints']}
            assert {(v['layer'],v['call_index']) for v in b['paired_norms']}==fa.keys()&fb.keys()
            for v in norms:
                assert v['shape_equal'];k=v['layer'],v['call_index']
                assert v['raw_equal']==(fa[k]['raw']==fb[k]['raw'])
                assert v['reconstructed_equal']==(fa[k]['reconstructed']==fb[k]['reconstructed'])
                assert v['reconstructed_equal']==(v['reconstructed_relative_l2']==0)
                assert all(math.isfinite(v[k]) and v[k]>=0 for k in ['raw_relative_l2','reconstructed_relative_l2','error_A','error_B'])
                assert v['reconstructed_relative_l2']<=v['error_A']+v['raw_relative_l2']+v['error_B']*(1+v['raw_relative_l2'])+1e-6
            changed=[v for v in norms if not v['reconstructed_equal']]
            initial_changed=[v for v in changed if v['call_index']<2];rolling=[v for v in norms if v['call_index']>=2]
            prebranch=[v for v in rolling if first is None or v['forward_index']<first]
            traces_a={(v['layer'],v['call_index']):v for v in a['optimizer_traces']};traces_b={(v['layer'],v['call_index']):v for v in b['optimizer_traces']}
            direct=[v for v in prebranch if v['raw_equal'] and not v['reconstructed_equal']]
            for v in direct:
                k=v['layer'],v['call_index'];assert traces_a[k]['executed_updates']!=traces_b[k]['executed_updates']
            if first is not None:
                assert changed and min(v['forward_index'] for v in changed)<first-1
            frozen_norms=[v for v in ini['norms'] if v['precision']=='fp32']
            assert len(initial_changed)==sum(not v['exact'] for v in frozen_norms)
            rowresult=dict(id=row['id'],input_id=r['id'],model=r['model'],native_changed=old[0]['target']['text']!=old[1]['target']['text'],fp32_changed=aa['text']!=bb['text'],first_token_difference=first,
                native_initial_changed_calls=sum(not v['exact'] for v in ini['norms'] if v['precision']=='fp16'),fp32_initial_changed_calls=len(initial_changed),
                fp32_initial_max_relative_l2=max(v['relative_l2_difference'] for v in frozen_norms),
                first_cache_change_step=min((v['forward_index'] for v in changed),default=None),
                rolling_matched_calls=len(rolling),rolling_raw_equal=sum(v['raw_equal'] for v in rolling),rolling_cache_changed=sum(not v['reconstructed_equal'] for v in rolling),
                rolling_changed_with_equal_raw=sum(v['raw_equal'] and not v['reconstructed_equal'] for v in rolling),
                prebranch_rolling_matched_calls=len(prebranch),prebranch_rolling_changed_with_equal_raw=len(direct),
                native_numeric=value_pair(old[0]['target'],old[1]['target'],row['answers'][0],numeric),fp32_numeric=value_pair(aa,bb,row['answers'][0],numeric))
            pairs.append(rowresult)
    assert gates['previous_answers_exact']==64 and gates['models_with_preflight_controls']==2
    groups=[]
    for model in ['llama8b','qwen8b']:
        rr=[x for x in pairs if x['model']==model];assert len(rr)==128
        group=dict(model=model,pairs=128,native_changes=sum(x['native_changed'] for x in rr),fp32_changes=sum(x['fp32_changed'] for x in rr),
            transitions=dict(Counter(('both' if x['fp32_changed'] else 'native_only') if x['native_changed'] else ('fp32_only' if x['fp32_changed'] else 'neither') for x in rr)),
            no_initial_cache_difference=sum(x['fp32_initial_changed_calls']==0 for x in rr),
            changed_answers_without_initial_difference=sum(x['fp32_changed'] and x['fp32_initial_changed_calls']==0 for x in rr),
            first_difference_after_token128=sum(x['first_token_difference'] is not None and x['first_token_difference']>128 for x in rr),
            rolling_cache_changed=sum(x['rolling_cache_changed'] for x in rr),rolling_matched_calls=sum(x['rolling_matched_calls'] for x in rr),
            rolling_changed_with_equal_raw=sum(x['rolling_changed_with_equal_raw'] for x in rr),
            prebranch_rolling_matched_calls=sum(x['prebranch_rolling_matched_calls'] for x in rr),prebranch_rolling_changed_with_equal_raw=sum(x['prebranch_rolling_changed_with_equal_raw'] for x in rr),
            numeric={method:{k:sum(x[method+'_numeric'][k] for x in rr) for k in ['resolved','value_changed','correctness_changed','correct_to_wrong','wrong_to_correct']} for method in ['native','fp32']})
        group['initial_call_bands']=[]
        for lo,hi in [(0,0),(1,4),(5,16),(17,1000)]:
            ss=[x for x in rr if lo<=x['fp32_initial_changed_calls']<=hi]
            group['initial_call_bands'].append(dict(low=lo,high=hi,pairs=len(ss),answers_changed=sum(x['fp32_changed'] for x in ss)))
        groups.append(group)
    assert sum(x['native_changes'] for x in groups)==169
    return dict(pairs=pairs,summary=groups,gates=dict(gates),scope='All256 original test math pairs;512 fresh FP32 answers, original native baseline. Previous32 math pairs repeated exactly and counted once. Initial/rolling norms are recorded, not recomputed by this offline analysis. Associations are descriptive, not a dose-response intervention.')

def rebatch():
    batches=read_gz(HERE/'rebatch_records.jsonl.gz');assert len(batches)==768
    rows={x['row']['id']:x['row'] for x in json.loads((PAPER/'reproduction/inputs.json').read_text())}
    off,num,hotpot=scorers();items={}
    for batch in batches:
        plan=batch['plan'];assert len(plan['item_ids'])==4
        rr=batch['methods'];assert set(rr)=={'full','native4','fixed20_steps'}
        for method,r in rr.items():
            assert r['input_hashes']==rr['full']['input_hashes'];assert r['audit']['first_logits']==rr['full']['audit']['first_logits']
            assert [v['id'] for v in r['outputs']]==plan['item_ids']
            for answer in r['outputs']:
                key=plan['model'],plan['layout'],method,answer['id'];assert key not in items
                row=rows[answer['id']];assert 0<len(answer['ids'])==answer['generated_tokens']<=row['max_new_tokens']
                if row['dataset']=='gsm8k':
                    official=bool(off['is_correct'](answer['text'],{'answer':row['scorer_metadata']['reference_completion']}));numeric=num.evaluate(answer['text'],row['answers'][0]);f1=None
                else:
                    official=bool(max(hotpot['exact_match_score'](answer['text'],v) for v in row['answers']));f1=max(hotpot['f1_score'](answer['text'],v)[0] for v in row['answers']);numeric=None
                items[key]=dict(target=answer,official=official,numeric=numeric,f1=f1,dataset=row['dataset'],first_logits=r['audit']['first_logits'][plan['item_ids'].index(answer['id'])])
    assert len(items)==9216
    pairgroups=defaultdict(list);quality=defaultdict(list)
    for (model,layout,method,identity),b in items.items():
        quality[model,layout,method,b['dataset']].append(b)
        if layout=='source_order':continue
        a=items[model,'source_order',method,identity];resolved=b['numeric'] is not None and a['numeric']['correct'] is not None and b['numeric']['correct'] is not None
        pairgroups[model,layout,method,b['dataset']].append(dict(id=identity,text_changed=a['target']['text']!=b['target']['text'],tokens_changed=a['target']['ids']!=b['target']['ids'],first_token_difference=first_difference(a['target']['ids'],b['target']['ids']),first_logits_changed=a['first_logits']!=b['first_logits'],official_changed=a['official']!=b['official'],numeric_resolved=resolved,numeric_correctness_changed=resolved and a['numeric']['correct']!=b['numeric']['correct']))
    summary=[]
    for (model,layout,method,dataset),rr in sorted(pairgroups.items()):
        assert len(rr)==({'gsm8k':128,'hotpotqa':64}[dataset]);branch=[r['first_token_difference'] for r in rr if r['first_token_difference'] is not None]
        summary.append(dict(model=model,layout=layout,method=method,dataset=dataset,pairs=len(rr),**{k:sum(r[k] for r in rr) for k in ['text_changed','tokens_changed','first_logits_changed','official_changed','numeric_resolved','numeric_correctness_changed']},median_first_token_difference=median(branch) if branch else None,items=rr))
    primary=[]
    for seed in range(6):
        layout=f'shuffle_{seed}';counts={m:sum(r['text_changed'] for r in summary if r['layout']==layout and r['method']==m) for m in ['full','native4','fixed20_steps']}
        primary.append(dict(layout=layout,pairs=384,counts=counts,native_minus_fixed20=(counts['native4']-counts['fixed20_steps'])/384))
    differences=[x['native_minus_fixed20'] for x in primary];observed=abs(mean(differences));values=[abs(mean(s*d for s,d in zip(signs,differences))) for signs in itertools.product([-1,1],repeat=6)]
    p=sum(x>=observed-1e-12 for x in values)/64
    qq=[]
    for (model,layout,method,dataset),rr in sorted(quality.items()):
        row=dict(model=model,layout=layout,method=method,dataset=dataset,answers=len(rr),official_correct=sum(x['official'] for x in rr))
        row.update(mean_generated_tokens=mean(x['target']['generated_tokens'] for x in rr),median_generated_tokens=median(x['target']['generated_tokens'] for x in rr),length_capped=sum(x['target']['finish_reason']=='length' for x in rr))
        if dataset=='gsm8k':row.update(numerical_correct=sum(x['numeric']['correct'] is True for x in rr),numerical_wrong=sum(x['numeric']['correct'] is False for x in rr),unresolved=sum(x['numeric']['correct'] is None for x in rr))
        else:row['mean_f1']=mean(x['f1'] for x in rr)
        qq.append(row)
    return dict(summary=summary,quality=qq,primary=primary,primary_mean_difference=mean(differences),primary_minmax=[min(differences),max(differences)],primary_exact_sign_flip_p=p,
        inference_scope='Sole primary six-seed sign-flip contrast assumes symmetric seed-level paired differences, conditional on the fixed test questions and these two models. It is not a question-level test or a causal isolation of shared stopping. All other metrics/layouts are descriptive.')

def endpoints():
    records=read_gz(HERE/'endpoint_records.jsonl.gz');assert len(records)==64;groups=defaultdict(list)
    for row in records:
        a,b=row['worlds'];assert a['first_target_logits']==b['first_target_logits']
        for aa,bb in zip(a['traces'],b['traces']):
            assert aa['raw_sha256']==bb['raw_sha256']
            assert aa['native_count']==stop(aa['errors16']) and aa['fp32_count']==stop(aa['errors32'])
            for k in ['0','2','4','8','20']:assert aa['norms'][k]==bb['norms'][k]
        groups[row['model'],row['dataset']].append(row)
    summary=[]
    for (model,dataset),rr in sorted(groups.items()):
        assert len(rr)==16;traces=[t for r in rr for w in r['worlds'] for t in w['traces']]
        values={k:{metric:median(t['norms'][k][metric] for t in traces) for metric in ['relative_l2','mae']} for k in ['0','2','4','8','20','native','fp32']}
        summary.append(dict(model=model,dataset=dataset,pairs=16,world_calls=len(traces),medians=values,
            fixed20_vs_fixed4={metric:dict(lower=sum(t['norms']['20'][metric]<t['norms']['4'][metric] for t in traces),equal=sum(t['norms']['20'][metric]==t['norms']['4'][metric] for t in traces),higher=sum(t['norms']['20'][metric]>t['norms']['4'][metric] for t in traces)) for metric in ['relative_l2','mae']}))
    return dict(summary=summary,scope='Actual stored BF16 initial reconstructions; medians over both companions and layers, not independent observations. Zero means FP16 optimizer initialization with zero updates, not optimize=False. Not answer quality.')

if __name__=='__main__':
    import sys
    name=sys.argv[1];result={'precision':precision,'rebatch':rebatch,'endpoints':endpoints}[name]()
    if '--write' in sys.argv:(HERE/(name.upper()+'_SUMMARY.json')).write_text(json.dumps(result,indent=2)+'\n')
    else:assert result==json.loads((HERE/(name.upper()+'_SUMMARY.json')).read_text());print(json.dumps(dict(passed=True,analysis=name)))
