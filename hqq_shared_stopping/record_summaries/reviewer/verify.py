"""Recompute the reviewer additions from packaged records, without a GPU.

Checks text-change counts, paired discordance, development quality, raw timing
medians/spread, causal-subset count distributions, strict-stop plateaus, all
eight numerical flips and the QA score coincidence. It does not rerun models,
check reasoning, or independently rescore QA.
"""
from pathlib import Path
from collections import Counter, defaultdict
from statistics import median, geometric_mean
import gzip, hashlib, importlib.util, json, math, re, zipfile

HERE=Path(__file__).resolve().parent
PAPER=HERE.parents[1]
def read(name): return json.loads((HERE/name).read_text())
def lines(name):
    with gzip.open(HERE/name,'rt',encoding='utf-8') as f:
        return [json.loads(s) for s in f]

def verify():
    for name,expected in read('MANIFEST.json').items():
        assert hashlib.sha256((HERE/name).read_bytes()).hexdigest()==expected,name
    rows=lines('rebatch_records.jsonl.gz')
    assert len(rows)==10368
    idx={(r['model'],r['id'],r['method'],r['layout']):r for r in rows}
    assert len(idx)==len(rows)
    summary=read('REBATCH.json')
    for r in summary['changes']:
        target=[k[1] for k in idx if k[0]==r['model'] and k[2]==r['method'] and k[3]=='source_order']
        assert len(target)==r['n']==192
        assert sum(idx[r['model'],q,r['method'],'source_order']['target']['text']!=
                   idx[r['model'],q,r['method'],r['layout']]['target']['text'] for q in target)==r['changed']
    for r in summary['paired']:
        targets={q for m,q,method,l in idx if m==r['model']}
        def changed(q,method):
            return idx[r['model'],q,method,'source_order']['target']['text']!=idx[r['model'],q,method,r['layout']]['target']['text']
        counts=Counter((changed(q,'native4'),changed(q,r['method'])) for q in targets)
        for name,key in [('both_stable',(False,False)),('both_changed',(True,True)),
                         ('native_only',(True,False)),('alternative_only',(False,True))]:
            assert r[name]==counts[key]
    for r in summary['quality']:
        rr=[x for x in rows if (x['model'],x['dataset'],x['method'])==(r['model'],r['dataset'],r['method'])]
        assert len(rr)==r['answers']==96
        assert math.isclose(sum(x['score']['primary_score'] for x in rr)/len(rr)*100,r['primary_percent'])
        assert math.isclose(sum(x['score']['correctness'] for x in rr)/len(rr)*100,r['official_correct_percent'])
    dev=lines('development_native_records.jsonl.gz');assert len(dev)==960
    assert len({(x['model'],x['id']) for x in dev})==960
    counts=Counter()
    for r in dev:
        for method,worlds in r['methods'].items():
            assert [w['world'] for w in worlds]==[0,1]
            counts[r['model']+':'+method]+=worlds[0]['target']['text']!=worlds[1]['target']['text']
    assert dict(counts)==read('DEVELOPMENT_EXPORT.json')['changes']
    assert sum(v for k,v in counts.items() if k.endswith(':native2'))==404
    assert sum(v for k,v in counts.items() if k.endswith(':native4'))==227

    cost=[json.loads(s) for s in (HERE/'compression_samples.jsonl').open()]
    assert len(cost)==36
    for method,summary_cost in read('COST_DISPERSION.json').items():
        meds=[];relative=[]
        for r in cost:
            times=r['methods'][method]['compression_wall_ms'];assert len(times)==9
            med=median(times);assert med==r['methods'][method]['median_compression_ms']
            meds.append(med);relative.append(100*median(abs(t-med) for t in times)/med)
        assert math.isclose(geometric_mean(meds),summary_cost['gmean_median_ms'])
        assert math.isclose(median(relative),summary_cost['median_relative_mad_percent'])

    spec=importlib.util.spec_from_file_location('core_audit',PAPER/'core_records/verify.py')
    core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
    _,extractor=core.scorers()
    manifest=json.loads((PAPER/'core_records/MANIFEST.json').read_text())
    groups=defaultdict(list);equal=defaultdict(Counter);flips={};stop_counts=Counter()
    by_layer=defaultdict(Counter)
    with zipfile.ZipFile(PAPER/'core_records/records.zip') as z:
        for c in manifest['cases']:
            def get(name): return json.loads(z.read(c['folder']+'/'+name+'.json'))
            scores=get('scores');a=get('native4_A');b=get('native4_B')
            if c['dataset']=='gsm8k':
                reference=get('reference');ref=reference['answers'][0]
                av=extractor.evaluate(a['target']['text'],ref);bv=extractor.evaluate(b['target']['text'],ref)
                assert json.loads(json.dumps(av))==scores['native4_A']['final_value']
                assert json.loads(json.dumps(bv))==scores['native4_B']['final_value']
                if av['correct'] is not None and bv['correct'] is not None and av['correct']!=bv['correct']:
                    flips[c['model'],c['id']]=(a['target'],b['target'],av,bv,reference)
            else:
                for method in manifest['methods']:
                    for w,base in [('A',a),('B',b)]:
                        target=get(method+'_'+w)['target'];d=equal[c['model']+':'+method]
                        d['answers']+=1;d['same_text']+=target['text']==base['target']['text']
                        d['same_tokens']+=target['ids']==base['target']['ids']
                        d['same_f1']+=scores[method+'_'+w]['official']['f1']==scores['native4_'+w]['official']['f1']
            if not c['intervention_performed']:continue
            streams=[]
            for w in ['A','B']:
                traces={ (t['layer'],t['call_index']):t for t in get('trace_'+w)['optimizer_traces'] if t['forward_step']==1}
                streams.append(traces)
                for t in traces.values():
                    if t['final_error_nonimproving']:
                        assert len(t['errors'])==t['executed_updates']
                        prev=min(t['errors'][:-1]);last=t['errors'][-1]
                        assert last>=prev
                        stop_counts['nonimproving']+=1;stop_counts['tie']+=last==prev
                        if last!=prev:
                            ulp=max(2**-24,2**(math.floor(math.log2(prev))-10))
                            assert (prev-last)/ulp==-1
            assert streams[0].keys()==streams[1].keys()
            for k,t in streams[0].items():
                groups[c['model'],c['dataset']].append((c['id'],t['executed_updates'],streams[1][k]['executed_updates']))
                group=f"{c['model']}:{c['dataset']}:layer{t['layer']}:{t['kv']}"
                by_layer[group][f"{t['executed_updates']},{streams[1][k]['executed_updates']}"]+=1
    assert len(flips)==8
    for e in read('CORRECTNESS_CASES.json'):
        a,b,av,bv,ref=flips[e['model'],e['id']]
        assert (a,b,ref)==(e['A'],e['B'],e['reference'])
        assert json.loads(json.dumps([av,bv]))==[e['score_A'],e['score_B']]
    assert sum(av['correct'] for a,b,av,bv,ref in flips.values())==5
    assert dict(equal)==read('QA_EQUALITY.json')
    assert dict(by_layer)==read('JOINT_COUNTS_BY_LAYER.json')
    assert stop_counts==dict(nonimproving=15016,tie=15015)
    for s in read('TRACE_SUMMARY.json'):
        rr=groups[s['model'],s['dataset']]
        assert len(rr)==s['calls'] and len({q for q,a,b in rr})==s['pairs']
        assert sum(a!=b for q,a,b in rr)==s['count_changed']
        assert median(a for q,a,b in rr)==s['median_A']
        assert median(b for q,a,b in rr)==s['median_B']
        assert max(abs(a-b) for q,a,b in rr)==s['max_abs_delta']
        assert dict(Counter(f'{a},{b}' for q,a,b in rr))==s['count_joint']
    # Recompute the automatic unresolved-output syntax categories.
    unresolved=defaultdict(Counter)
    with zipfile.ZipFile(PAPER/'weight_records/records.zip') as z:
        for model in ['llama8b','qwen8b','mistral7b']:
            for row in map(json.loads,z.read(model+'/CALLS.jsonl').splitlines()):
                if row['method'] not in ['native_separate','native_fused']:continue
                for a in row['outputs']:
                    score=a['final_value']
                    if score is None or score['correct'] is not None:continue
                    text=a['text'];key=model+':'+row['method']
                    if score['status']=='conflicting':kind='conflicting_recognized_values'
                    elif '####' in text:kind='marker_present_but_not_parsed'
                    elif r'\boxed' in text:kind='box_present_but_not_parsed'
                    elif re.search(r'(?:final\s+(?:numerical\s+)?answer|answer)\s*(?:is\s*:?|:|=)',text,re.I):kind='answer_clause_present_but_not_parsed'
                    else:kind='no_recognized_answer_syntax'
                    unresolved[key][kind]+=1;unresolved[key]['total']+=1
                    unresolved[key]['ends_at_eos']+=a['finish_reason']=='eos'
    assert dict(unresolved)==read('UNRESOLVED_TYPES.json')
    return dict(passed=True,rebatch_outputs=10368,development_native_pairs=960,
                count_pairs=sum(len(x) for x in groups.values()),numerical_flips=8,
                initial_stop_counts=dict(stop_counts),timing_samples=36*8*9,
                scope='Saved records only; no inference, hidden-state recomputation or human evaluation.')

if __name__=='__main__':
    print(json.dumps(verify(),indent=2))
