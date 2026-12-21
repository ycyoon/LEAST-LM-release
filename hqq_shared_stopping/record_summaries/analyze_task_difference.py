"""Exploratory stored-record task comparison; no GPU execution or rescoring.
Print JSON. Pass --pairs PATH to additionally save per-pair derived values.
"""
import argparse
from collections import defaultdict
import hashlib,json
from pathlib import Path
from statistics import median
import zipfile

PAPER=Path(__file__).resolve().parents[1]

def sha(b):return hashlib.sha256(b).hexdigest()

def checked_archive(folder):
 m=json.loads((folder/'MANIFEST.json').read_text())
 assert sha((folder/'records.zip').read_bytes())==m['records_zip_sha256']
 return m,zipfile.ZipFile(folder/'records.zip')

def read(z,m,name):
 b=z.read(name);assert sha(b)==m['files'][name],name
 return json.loads(b)

def pair(cohort,model,dataset,q,a,b):
 x,y=a['ids'],b['ids']
 d=next((i+1 for i,(u,v) in enumerate(zip(x,y)) if u!=v),None)
 if d is None and len(x)!=len(y):d=min(len(x),len(y))+1
 assert (d is not None)==(x!=y)
 assert all((x[:k]!=y[:k])==(d is not None and d<=k) for k in [10,32,64])
 return dict(cohort=cohort,model=model,dataset=dataset,id=q,
  lengths=[len(x),len(y)],capped=[a['finish_reason']=='length',b['finish_reason']=='length'],
  text_changed=a['text']!=b['text'],token_changed=x!=y,first_difference=d,
  prefix_changes={str(k):x[:k]!=y[:k] for k in [10,32,64]})

def analyze():
 rows=[]
 m,z=checked_archive(PAPER/'core_records')
 with z:
  for c in m['cases']:
   a,b=[read(z,m,c['folder']+'/native4_'+w+'.json') for w in ['A','B']]
   r=pair('cache',c['model'],c['dataset'],c['id'],a['target'],b['target'])
   initial=[{(e['layer'],e['call_index']):e for e in w['cache_fingerprints'] if e['forward_step']==1} for w in [a,b]]
   u,v=initial;assert u and u.keys()==v.keys()
   assert all(u[k]['raw_target_sha256']==v[k]['raw_target_sha256'] for k in u)
   r['initial_changed_matrices']=sum(u[k]['reconstructed_target_sha256']!=v[k]['reconstructed_target_sha256'] for k in u)
   r['initial_total_matrices']=len(u)
   r['compression_steps']=[len({e['forward_step'] for e in w['cache_fingerprints'] if e['forward_step']<=len(w['target']['ids'])}) for w in [a,b]]
   rows.append(r)
 m,z=checked_archive(PAPER/'weight_records')
 with z:
  settings=read(z,m,'SETTINGS.json');refs=read(z,m,'INPUTS.json')
  for model in settings['models']:
   name=model+'/CALLS.jsonl';blob=z.read(name);assert sha(blob)==m['files'][name]
   lookup={}
   for line in blob.splitlines():
    r=json.loads(line)
    if r['method'] not in ['native_separate','native_fused']:continue
    for a in r['outputs']:
     key=r['method'],a['id'];assert key not in lookup;lookup[key]=a
   for q,ref in refs.items():
    rows.append(pair('weight',model,ref['dataset'],q,lookup['native_separate',q],lookup['native_fused',q]))
 groups=defaultdict(list)
 for r in rows:groups[r['cohort'],r['model'],r['dataset']].append(r)
 summaries=[]
 for (cohort,model,task),rr in sorted(groups.items()):
  lengths=[n for r in rr for n in r['lengths']];diffs=[r['first_difference'] for r in rr if r['first_difference'] is not None]
  s=dict(cohort=cohort,model=model,dataset=task,pairs=len(rr),answers=len(lengths),
   length_median=median(lengths),length_min=min(lengths),length_max=max(lengths),
   capped_answers=sum(sum(r['capped']) for r in rr),text_changes=sum(r['text_changed'] for r in rr),
   token_changes=len(diffs),first_difference_median=median(diffs) if diffs else None,
   prefix_changes={str(k):sum(r['prefix_changes'][str(k)] for r in rr) for k in [10,32,64]},
   late_only_changes_after_64=sum(d>64 for d in diffs),
   answers_longer_than_64=sum(n>64 for n in lengths))
  assert s['token_changes']==s['prefix_changes']['64']+s['late_only_changes_after_64']
  if cohort=='cache':
   steps=[n for r in rr for n in r['compression_steps']]
   s.update(initial_cache_changed_pairs=sum(r['initial_changed_matrices']>0 for r in rr),
    initial_cache_changed_text_unchanged=sum(r['initial_changed_matrices']>0 and not r['text_changed'] for r in rr),
    compression_steps_median=median(steps),answers_with_recompression=sum(n>1 for n in steps))
  summaries.append(s)
 expected={('cache','llama8b','gsm8k'):80,('cache','qwen8b','gsm8k'):89,
 ('cache','llama8b','hotpotqa'):0,('cache','qwen8b','hotpotqa'):1,
 ('weight','llama8b','gsm8k'):162,('weight','qwen8b','gsm8k'):184,('weight','mistral7b','gsm8k'):208,
 ('weight','llama8b','hotpotqa'):7,('weight','qwen8b','hotpotqa'):6,('weight','mistral7b','hotpotqa'):14}
 assert len(summaries)==len(expected)
 assert all(s['text_changes']==expected[s['cohort'],s['model'],s['dataset']] for s in summaries)
 assert len(rows)==384+1152
 out=dict(passed=True,scope='Exploratory descriptive analysis of stored pairs. Length includes EOS; first differing token is 1-based and may be EOS. Prefixes retain original stopping and do not constitute reruns with a new generation limit. No task-effect identification, multiplicity-adjusted test, inference-time or accuracy claim.',
  archive_hashes={n:sha((PAPER/n/'records.zip').read_bytes()) for n in ['core_records','weight_records']},
  script_sha256=sha(Path(__file__).read_bytes()),summaries=summaries)
 return out,rows

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--pairs',type=Path);args=ap.parse_args()
 out,rows=analyze()
 if args.pairs:args.pairs.write_text(''.join(json.dumps(r)+'\n' for r in rows))
 print(json.dumps(out,indent=2))
