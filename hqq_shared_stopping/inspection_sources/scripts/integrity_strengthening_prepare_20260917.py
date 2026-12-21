"""Outcome-blind allocation and exact prospective job enumeration."""
import argparse,collections,hashlib,json,re
from pathlib import Path
import yaml
from general_integrity_data_20260915 import previous_exposure,raw_rows,identity,format_row,text_hash,sha


def main():
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args();cfg=json.loads(Path(a.config).read_text());root=Path(cfg['provenance_root'])
 original=yaml.safe_load(Path(cfg['data_source_config']).read_text());original['_config_path']=cfg['data_source_config']
 original['prior_exclude']=[cfg['output_root']]
 ids,qs,prior=previous_exposure(original)
 old=[json.loads(l) for l in Path(cfg['old_data']).open()];oldmap={r['id']:r for r in old}
 used_titles=set()
 for row in old:
  for x in [row]+row['companions']:
   ids.add(x['source_id']);qs.add(x['scorer_metadata']['question_hash'])
   if x['dataset']=='hotpotqa':used_titles.update(text_hash(t) for t in re.findall(r'^\[\d+\] (.+)$',x['prompt'],re.M))
 capacity=json.loads(Path(cfg['capacity_config']).read_text());fresh=[];sources={};reports=[]
 for ds,n in cfg['fresh_targets'].items():
  spec=next(x for x in capacity['source_splits'] if x['dataset']==ds and x['split']==cfg['fresh_splits'][ds]);path=spec['path'];sources[path]=sha(path)
  candidates=[];rejected=collections.Counter()
  for index,raw in raw_rows(path):
   sid,q,cluster=identity(ds,raw,path,index);hq=text_hash(q)
   if sid in ids or hq in qs:rejected['prior_question_or_id']+=1;continue
   titles={text_hash(t) for t in raw['context']['title']} if ds=='hotpotqa' else set()
   if titles & used_titles:rejected['prior_development_document_title']+=1;continue
   rank=hashlib.sha256(f"{cfg['selection_seed']}:{ds}:{sid}:{hq}".encode()).hexdigest()
   candidates.append((rank,index,sid,hq,cluster,titles,raw))
  selected=[];allocated_titles=set();allocated_q=set()
  for rank,index,sid,hq,cluster,titles,raw in sorted(candidates,key=lambda x:x[0]):
   if hq in allocated_q or titles & allocated_titles:rejected['within_allocation_question_or_document_overlap']+=1;continue
   row=format_row(original,ds,{'source_split':spec['split'],'max_new_tokens':cfg['max_new_tokens'][ds]},raw,(rank,path,index,sid,hq,cluster))
   row['id']=row['id'].replace('development-','prospective-');row['development_only']=False;row['stage']='prospective_confirmation';row['question']=raw['question'];row['document_title_hashes']=sorted(titles)
   selected.append(row);allocated_titles.update(titles);allocated_q.add(hq)
   if len(selected)==3*n:break
  assert len(selected)==3*n,(ds,len(selected),3*n)
  for i,row in enumerate(selected[:n]):row['companions']=selected[n+2*i:n+2*i+2];fresh.append(row)
  reports.append({'dataset':ds,'targets':n,'eligible_before_allocation':len(candidates),'selected_requests':len(selected),'rejected':dict(rejected),'within_allocation_unique_document_titles':len(allocated_titles)})
 (root/'FRESH_INPUTS.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in fresh))
 changes=[json.loads(l) for l in Path(cfg['old_changes']).open()];selected=[r for r in changes if r['method']=='native4' and r['flips']['correctness_flip']];assert len(selected)==16
 jobs=[]
 # All sixteen development cases; Llama's bottle case is the development trace preflight.
 selected.sort(key=lambda r:(r['id']!='development-gsm8k-train:2762',r['model'],r['id']))
 for i,c in enumerate(selected):jobs.append({'id':f'development_{i:02}_{c["model"]}','phase':'development_causal','model':c['model'],'items':[{'case_id':'case_000','row':oldmap[c['id']]}]})
 for model in cfg['fresh_models']:
  for ds in cfg['fresh_targets']:
   rows=[r for r in fresh if r['dataset']==ds]
   for start in range(0,len(rows),cfg['questions_per_job']):
    jobs.append({'id':f'fresh_{model}_{ds}_{start:03}','phase':'fresh','model':model,'items':[{'case_id':f'case_{start+j:03}','row':row} for j,row in enumerate(rows[start:start+cfg['questions_per_job']])]})
 Path(cfg['jobs']).write_text(json.dumps(jobs,ensure_ascii=False,indent=2)+'\n')
 (root/'INPUT_AUDIT.json').write_text(json.dumps({'outcome_blind':True,'source_hashes':sources,'prior_scan':prior,'old_development_questions':192,'fresh_unique_questions':len(fresh),'fresh_baseline_answers':len(fresh)*len(cfg['fresh_models'])*len(cfg['methods'])*2,'development_selected_model_question_pairs':len(selected),'selection_reports':reports,'jobs':len(jobs)},ensure_ascii=False,indent=2)+'\n')
 print(json.dumps({'fresh_questions':len(fresh),'fresh_baseline_answers':len(fresh)*len(cfg['fresh_models'])*len(cfg['methods'])*2,'jobs':len(jobs),'reports':reports}))


if __name__=='__main__':main()
