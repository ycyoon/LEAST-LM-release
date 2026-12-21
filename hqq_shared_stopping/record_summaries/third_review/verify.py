"""Offline checks of complete recorded third-review evidence; no GPU regeneration."""
from pathlib import Path
from collections import Counter,defaultdict
import hashlib,importlib.util,itertools,json,math,random,struct,zipfile
HERE=Path(__file__).resolve().parent;PAPER=HERE.parents[1]
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify():
    manifest=json.loads((HERE/'MANIFEST.json').read_text())
    for name,h in manifest.items():assert sha(HERE/name)==h,name
    decoding=json.loads((HERE/'TOKEN_DECODING_CHECK.json').read_text());assert decoding['passed']
    assert decoding['counts']['arithmetic_targets']==512 and decoding['counts']['rebatch_scientific_answers']==9216
    for name,h in decoding['files'].items():assert sha(HERE/name)==h,name
    inspection=PAPER/'inspection_sources/third_review'
    for name,r in json.loads((inspection/'MANIFEST.json').read_text()).items():assert sha(inspection/name)==r['sha256']
    a=module('review3_analysis',HERE/'analyze.py')
    for name in ['precision','rebatch','endpoints']:
        actual=getattr(a,name)();assert actual==json.loads((HERE/(name.upper()+'_SUMMARY.json')).read_text()),name
    # Recompute the plateau/cap distinction directly from the previous trajectories.
    plateau=Counter();caps=Counter()
    for r in a.read_gz(HERE.parent/'second_review/precision_initial.jsonl.gz'):
        for world in r['worlds']:
            for t in world['traces']:
                j=t['counts']['shared16'];k=t['counts']['shared32'];e,f=t['errors16'],t['errors32']
                if j>1 and e[j-1]==min(e[:j-1]):
                    plateau['ties']+=1;improves=f[j-1]<min(f[:j-1])
                    label=('improves' if improves else 'not_improves')+('_later' if k>j else '_same')
                    plateau[label]+=1
                    if improves and k<=j:caps[str((j,k))]+=1
    r=json.loads((HERE/'PLATEAU_EXPLANATION.json').read_text());assert r['counts']==dict(plateau);assert r['improving_but_not_continuing_count_pairs']==dict(caps)
    # Expand every existing method using the archived per-task analysis.
    previous=json.loads((HERE.parent/'second_review/REBATCH_TASKS.json').read_text())['summary']
    development=json.loads((HERE/'DEVELOPMENT_TASKS.json').read_text());assert len(development)==9
    for r in development:
        for layout in ['seeded_shuffle','length_sorted']:
            old=[x for x in previous if x['method']==r['method'] and x['layout']==layout]
            assert len(old)==6 and sum(x['n'] for x in old)==384
            assert r[layout]['long']==sum(x['text_changed'] for x in old if x['dataset'] in ['gsm8k','ifeval'])
            assert r[layout]['short']==sum(x['text_changed'] for x in old if x['dataset'] not in ['gsm8k','ifeval'])
            gsm=next(x for x in old if x['dataset']=='gsm8k')
            assert r[layout]['math']==[{k:gsm[k] for k in ['numeric_resolved','numeric_correctness_changed','official_changed']}]
    # Independently reconstruct seeded layouts and every padded input hash.
    catalogs={x['model']:x['catalog'] for x in a.read_gz(HERE/'rebatch_catalog.jsonl.gz')}
    rows=json.loads((HERE/'REBATCH_DATA.json').read_text());assert len(rows)==192
    seeds=[int(hashlib.sha256(f'review3-rebatch|{i}'.encode()).hexdigest()[:8],16) for i in range(6)]
    settings=json.loads((HERE/'EXECUTION_SETTINGS.json').read_text())['rebatch']['settings'];assert seeds==settings['shuffle_seeds']
    plans=json.loads((HERE/'REBATCH_PLAN.json').read_text());assert len(plans)==768
    for model,catalog in catalogs.items():
        for task in ['gsm8k','hotpotqa']:
            base=sorted([r for r in rows if r['dataset']==task],key=lambda r:(r['scorer_metadata']['source_row_index'],r['id']))
            for layout in ['source_order','length_sorted']+[f'shuffle_{i}' for i in range(6)]:
                ordered=list(base)
                if layout=='length_sorted':ordered.sort(key=lambda r:(len(catalog[r['id']]['ids']),r['id']))
                elif layout.startswith('shuffle_'):random.Random(seeds[int(layout.split('_')[1])]).shuffle(ordered)
                pp=sorted([p for p in plans if p['model']==model and p['dataset']==task and p['layout']==layout],key=lambda p:p['start'])
                assert [key for p in pp for key in p['item_ids']]==[r['id'] for r in ordered]
                for p in pp:assert p['width']==max(len(catalog[key]['ids']) for key in p['item_ids'])
    core=json.loads((PAPER/'core_records/MANIFEST.json').read_text())
    with zipfile.ZipFile(PAPER/'core_records/records.zip') as z:
        for c in core['cases']:
            original=json.loads(z.read(c['folder']+'/PLAN.json'))
            assert catalogs[c['model']][c['id']]['ids']==original['target_ids']
    padding_meta=json.loads((HERE/'TOKENIZER_PADDING.json').read_text())
    for r in a.read_gz(HERE/'rebatch_records.jsonl.gz'):
        p=r['plan'];assert p in plans
        for i,key in enumerate(p['item_ids']):
            ids=catalogs[p['model']][key]['ids'];n=len(ids);pad=p['width']-n
            arrays=dict(input_ids=[padding_meta[p['model']]['pad_token_id']]*pad+ids,attention_mask=[0]*pad+[1]*n,position_ids=[1]*pad+list(range(n)))
            for field,array in arrays.items():
                digest=hashlib.sha256(struct.pack('<'+'f'*len(array),*array)).hexdigest()
                assert digest==r['methods']['full']['input_hashes'][i][field]

    # Exact, integer sign enumeration is a separate check on the floating-point analysis.
    r=json.loads((HERE/'REBATCH_SUMMARY.json').read_text());d=[x['counts']['native4']-x['counts']['fixed20_steps'] for x in r['primary']]
    exceed=sum(abs(sum(s*v for s,v in zip(signs,d)))>=abs(sum(d)) for signs in itertools.product([-1,1],repeat=6))
    assert r['primary_exact_sign_flip_p']==exceed/64
    shared_controls={};controls=a.read_gz(HERE/'rebatch_controls.jsonl.gz')
    assert len(controls)==10 and len({(x['worker'],x['condition']) for x in controls})==10
    assert Counter(x['model'] for x in controls)=={'llama8b':4,'qwen8b':6}
    for worker in {x['worker'] for x in controls}:assert {x['condition'] for x in controls if x['worker']==worker}=={0,1}
    for row in controls:
        for m,x in row['records'].items():
            y=row['repeats'][m];assert x['outputs']==y['outputs'];assert x['audit']==y['audit']
            key=row['model'],row['condition'],m
            if key in shared_controls:
                z=shared_controls[key];assert x['outputs']==z['outputs'];assert x['audit']==z['audit'];assert x['input_hashes']==z['input_hashes']
            else:shared_controls[key]=x
            assert x['input_hashes']==row['records']['full']['input_hashes'];assert x['audit']['first_logits']==row['records']['full']['audit']['first_logits']
            assert x['peak_reserved']<44000*2**20 and y['peak_reserved']<44000*2**20
    # Tensor padding: unchanged attended tensors, all paired hash/count/norm checks.
    padding=json.loads((HERE/'PADDING_RECORDS.json').read_text());assert len(padding)==256
    keys={(x['seed'],x['pattern'],x['padding'],x['method']):x for x in padding};assert len(keys)==256
    count=Counter();targetcount=Counter()
    for x in padding:
        original=keys[x['seed'],x['pattern'],0,x['method']]
        assert x['attended_sha256']==original['attended_sha256']
        changed=x['reconstructed_sha256']!=original['reconstructed_sha256']
        assert changed==x['differs_from_unpadded']==(x['relative_l2_to_unpadded']!=0)
        assert math.isfinite(x['relative_l2_error']) and x['relative_l2_error']>=0
        if x['padding']:
            count[x['method']+'_'+x['pattern']]+=changed
            targetcount[x['method']]+=x['counts'][0]!=original['counts'][0]
            if x['counts'][0]==original['counts'][0]:assert not changed
    assert dict(count)=={'request_local_zero':24,'fixed20_zero':0,'request_local_repeated_vector':34,'fixed20_repeated_vector':0}
    assert dict(targetcount)=={'request_local':58,'fixed20':0}
    for row in json.loads((HERE/'PADDING_SUMMARY.json').read_text()):
        rr=[x for x in padding if all(x[k]==row[k] for k in ['method','pattern','padding'])]
        assert len(rr)==row['pairs']==16 and sum(x['differs_from_unpadded'] for x in rr)==row['changed']
    # The exact reshape/reduction mapping of pinned Quantizer, independently using integers.
    n=2*8*128*128;half=n//2;g=64;columns=n//g
    axis0=sum(len({(row*columns+col)//half for row in range(g)})>1 for col in range(columns))
    axis1=sum(len({(row*g+col)//half for col in range(g)})>1 for row in range(columns))
    mapping=json.loads((HERE/'GROUP_MAPPING.json').read_text());assert axis0==mapping['axis0_cross_request_groups']==4096;assert axis1==mapping['axis1_cross_request_groups']==0
    # Replay endpoint gates against original initial fingerprints and trajectory counts.
    initial={x['id']:x for x in a.read_gz(HERE.parent/'second_review/precision_initial.jsonl.gz')}
    endpoints=a.read_gz(HERE/'endpoint_records.jsonl.gz')
    assert len({r['id'] for r in endpoints})==64
    assert {r['id'] for r in endpoints}=={r['id'] for r in a.read_gz(HERE.parent/'second_review/precision_generation.jsonl.gz')}
    for r in endpoints:
        for w,world in enumerate(r['worlds']):
            original=initial[r['id']]['worlds'][w];assert world['first_target_logits']==original['first_target_logits']
            assert len(world['traces'])==len(original['fingerprints'])
            for new,old,tr in zip(world['traces'],original['fingerprints'],original['traces']):
                assert new['raw_sha256']==old['raw'];assert new['native_sha256']==old['reconstructed']
                assert new['native_count']==tr['counts']['shared16'];assert new['fp32_count']==tr['counts']['shared32']
                assert math.isclose(new['norms']['native']['relative_l2'],old['native_relative_l2_error'],rel_tol=1e-6,abs_tol=1e-8)
                assert math.isclose(new['norms']['fp32']['relative_l2'],old['fp32_relative_l2_error'],rel_tol=1e-6,abs_tol=1e-8)
                for values in new['norms'].values():assert all(math.isfinite(v) and v>=0 for v in values.values())
    example=json.loads((HERE/'ILLUSTRATIVE_ROLLING_CASE.json').read_text())
    results=json.loads((HERE/'PRECISION_SUMMARY.json').read_text())['pairs']
    candidates=sorted([x for x in results if x['fp32_changed'] and x['fp32_initial_changed_calls']==0],key=lambda x:x['input_id'])
    assert len(candidates)==23 and example['case']==candidates[0]
    selected=next(x for x in a.read_gz(HERE/'precision_records.jsonl.gz') if x['id']==example['case']['input_id'])
    worlds=[selected['records'][f'fp32_{w}'] for w in range(2)]
    v=min([x for x in worlds[1]['paired_norms'] if not x['reconstructed_equal']],key=lambda x:(x['forward_index'],x['layer'],x['call_index']))
    assert v==example['first_changed_cache']
    assert example['counts']==[next(x['executed_updates'] for x in w['optimizer_traces'] if x['layer']==v['layer'] and x['call_index']==v['call_index']) for w in worlds]
    return dict(passed=True,math_fp32_pairs=256,new_math_answers=512,new_natural_rebatch_answers=9216,endpoint_pairs=64,padding_runs=256,padding_comparisons_per_method=96,scope='Checks stored records, controls and aggregations; does not independently regenerate answers or recompute cache tensors/norms.')
if __name__=='__main__':print(json.dumps(verify(),indent=2))
