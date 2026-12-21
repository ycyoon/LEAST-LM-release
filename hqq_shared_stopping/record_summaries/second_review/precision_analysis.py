"""Portable aggregation of recorded precision traces; no fresh tensor recomputation."""
from collections import Counter, defaultdict
from statistics import median

def stop(seq):
    best=float('inf')
    for i,e in enumerate(seq):
        if not e<best:return i+1
        best=e
    return len(seq)

def aggregate(initial,generation,items):
    groups=defaultdict(list);norms=defaultdict(list);gene=defaultdict(list);gates=Counter()
    allitems={x['id']:x for x in items}
    init={r['id']:r for r in initial};assert len(init)==len(initial)==384
    assert len(generation)==64
    for r in initial:
        assert r['raw_target_equal'] and r['local_trajectories_equal']
        a,b=r['worlds'];assert a['first_target_logits']==b['first_target_logits']
        assert len(a['traces'])==len(b['traces'])==2*({'llama8b':32,'qwen8b':36}[r['model']])
        for aa,bb in zip(a['traces'],b['traces']):
            for t in [aa,bb]:
                assert len(t['errors16'])==len(t['errors32'])==20
                assert t['counts']['shared16']==stop(t['errors16'])
                assert t['counts']['shared32']==stop(t['errors32'])
                for k in ['local16','local32']:
                    assert t['counts'][k]==[stop([v[i] for v in t[k]]) for i in range(2)]
            for k in ['local16','local32']:assert [v[0] for v in aa[k]]==[v[0] for v in bb[k]]
            groups[r['model'],r['dataset']].append((r['id'],aa,bb))
        norms[r['model'],r['dataset']].extend(r['norms'])
    for r in generation:
        item=allitems[r['id']];assert item['generation']
        key=(r['model'],r['dataset']); recs=r['records']
        controls=r.get('controls',{})
        if controls:
            assert set(controls)=={'check_stock_0','check_fp32_0','check_full_0','check_full_1'}
            for label,base in [('check_stock_0','fp16_0'),('check_fp32_0','fp32_0')]:
                assert controls[label]['target']==recs[base]['target']
                assert controls[label]['cache_fingerprints']==recs[base]['cache_fingerprints']
                gates[label]+=1
            assert controls['check_full_0']['target']==controls['check_full_1']['target']
            gates['matched_bf16_control']+=1
            assert len({x['audit']['first_target_logits_sha256'] for x in list(recs.values())+list(controls.values())})==1

        assert len({x['audit']['first_target_logits_sha256'] for x in recs.values()})==1
        initial_r=init[r['id']]
        for world in range(2):
            first=initial_r['worlds'][world]
            for method,ctype in [('fp16','shared16'),('fp32','shared32')]:
                rec=recs[f'{method}_{world}'];tt=[t for t in rec['optimizer_traces'] if t['call_index']<2]
                assert [(t['layer'],t['call_index'],t['executed_updates']) for t in tt]==[(t['layer'],t['call_index'],t['counts'][ctype]) for t in first['traces']]
                ff=[v for v in rec['cache_fingerprints'] if v['call_index']<2]
                assert [x['raw'] for x in ff]==[x['raw'] for x in first['fingerprints']]
                if method=='fp16':assert [x['reconstructed'] for x in ff]==[x['reconstructed'] for x in first['fingerprints']]
                gates['initial_count_matches_generation']+=1
        s=dict(id=r['id'])
        for k in ['fp16','fp32']:
            s[k+'_text_changed']=recs[k+'_0']['target']['text']!=recs[k+'_1']['target']['text']
            s[k+'_tokens_changed']=recs[k+'_0']['target']['ids']!=recs[k+'_1']['target']['ids']
        s['precision_changed_A']=recs['fp16_0']['target']['text']!=recs['fp32_0']['target']['text']
        s['precision_changed_B']=recs['fp16_1']['target']['text']!=recs['fp32_1']['target']['text']
        gene[key].append(s)
    assert all(gates[k]==2 for k in ['check_stock_0','check_fp32_0','matched_bf16_control'])
    summary=[]
    for key,rr in sorted(groups.items()):
        n=len(rr);nr=norms[key];pp={name:[r['relative_l2_difference'] for r in nr if r['precision']==name] for name in ['fp16','fp32']}
        fp=[v for r in initial if (r['model'],r['dataset'])==key for w in r['worlds'] for v in w['fingerprints']]
        row=dict(model=key[0],dataset=key[1],pairs=len({q for q,a,b in rr}),calls=n,generation_pairs=len(gene[key]),
                 count_changed16=sum(a['counts']['shared16']!=b['counts']['shared16'] for q,a,b in rr),
                 count_changed32=sum(a['counts']['shared32']!=b['counts']['shared32'] for q,a,b in rr),
                 median_count16=median(t['counts']['shared16'] for q,a,b in rr for t in [a,b]),
                 median_count32=median(t['counts']['shared32'] for q,a,b in rr for t in [a,b]),
                 local16_target_count_changed=sum(a['counts']['local16'][0]!=b['counts']['local16'][0] for q,a,b in rr),
                 local32_target_count_changed=sum(a['counts']['local32'][0]!=b['counts']['local32'][0] for q,a,b in rr),
                 joint16=dict(Counter(f"{a['counts']['shared16']},{b['counts']['shared16']}" for q,a,b in rr)),
                 joint32=dict(Counter(f"{a['counts']['shared32']},{b['counts']['shared32']}" for q,a,b in rr)),
                 median_companion_l2={k:median(v) for k,v in pp.items()},
                 max_companion_l2={k:max(v) for k,v in pp.items()},
                 median_nonzero_companion_l2={k:median(x for x in v if x>0) if any(x>0 for x in v) else 0.0 for k,v in pp.items()},
                 mean_companion_l2={k:sum(v)/len(v) for k,v in pp.items()},
                 nonzero_companion_l2={k:sum(v!=0 for v in vv) for k,vv in pp.items()},
                 median_quantization_l2={'fp16':median(v['native_relative_l2_error'] for v in fp),
                                         'fp32':median(v['fp32_relative_l2_error'] for v in fp)},
                 generation={k:sum(x[k] for x in gene[key]) for k in gene[key][0] if k!='id'})
        summary.append(row)
    return dict(initial_pairs=384,initial_matched_calls=sum(len(x) for x in groups.values()),generation_pairs=64,
                generation_answers=256,summary=summary,generation_pairs_detail={':'.join(k):v for k,v in gene.items()},
                gates=dict(gates),scope='All original test inputs for initial trajectories; input-only hash sample of 16 questions/task reused across 2 models for complete generation. Descriptive diagnostic reuse, no timing/quality-superiority or independent-test claim.')

