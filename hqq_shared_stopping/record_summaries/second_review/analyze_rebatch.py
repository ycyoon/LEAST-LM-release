"""Describe both existing layouts per task; no additional independent seeds."""
from pathlib import Path
from collections import defaultdict
from statistics import median
import gzip,hashlib,importlib.util,json,itertools
HERE=Path(__file__).resolve().parent
PAPER=HERE.parents[1]

def compute():
    with gzip.open(HERE.parent/'reviewer/rebatch_records.jsonl.gz','rt') as f: rows=list(map(json.loads,f))
    assert len(rows)==10368
    refs=json.loads((HERE/'GSM_REFERENCES.json').read_text())
    spec=importlib.util.spec_from_file_location('core',PAPER/'core_records/verify.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    _,extractor=mod.scorers()
    idx={(x['model'],x['id'],x['method'],x['layout']):x for x in rows};groups=defaultdict(list)
    for a in rows:
        if a['layout']!='source_order':continue
        for layout in ['seeded_shuffle','length_sorted']:
            b=idx[a['model'],a['id'],a['method'],layout]
            aa,bb=a['target'],b['target'];assert a['dataset']==b['dataset']
            first=next((i for i,(u,v) in enumerate(itertools.zip_longest(aa['ids'],bb['ids']),1) if u!=v),None)
            item=dict(id=a['id'],model=a['model'],text_changed=aa['text']!=bb['text'],tokens_changed=aa['ids']!=bb['ids'],
                      first_token_difference=first,official_changed=a['score']['correctness']!=b['score']['correctness'],
                      numeric_resolved=False,numeric_changed=False,numeric_correctness_changed=False)
            if a['dataset']=='gsm8k':
                u=extractor.evaluate(aa['text'],refs[a['id']]);v=extractor.evaluate(bb['text'],refs[a['id']])
                item['numeric_resolved']=u['correct'] is not None and v['correct'] is not None
                if item['numeric_resolved']:
                    item['numeric_changed']=u['value']!=v['value'];item['numeric_correctness_changed']=u['correct']!=v['correct']
            groups[a['dataset'],a['method'],layout].append(item)
    summary=[]
    for (dataset,method,layout),rr in sorted(groups.items()):
        assert len(rr)==64
        branch=[x['first_token_difference'] for x in rr if x['first_token_difference'] is not None]
        s=dict(dataset=dataset,method=method,layout=layout,n=64,
               **{k:sum(x[k] for x in rr) for k in ['text_changed','tokens_changed','official_changed','numeric_resolved','numeric_changed','numeric_correctness_changed']},
               median_first_token_difference=median(branch) if branch else None,
               changed_at_token1=sum(x==1 for x in branch),changed_after_token64=sum(x>64 for x in branch),pairs=rr)
        summary.append(s)
    return dict(source_sha256=hashlib.sha256((HERE.parent/'reviewer/rebatch_records.jsonl.gz').read_bytes()).hexdigest(),
                units='Two models, 32 development questions per task; paired with source order. Descriptive only, one realization per layout.',summary=summary)

if __name__=='__main__':
    result=compute();path=HERE/'REBATCH_TASKS.json'
    import sys
    if '--write' in sys.argv:path.write_text(json.dumps(result,indent=2)+'\n')
    else:assert result==json.loads(path.read_text());print(json.dumps({'passed':True,'strata':len(result['summary']),'source_outputs':10368}))
