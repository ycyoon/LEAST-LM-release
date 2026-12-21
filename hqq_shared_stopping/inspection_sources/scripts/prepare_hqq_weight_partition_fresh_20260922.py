"""Outcome-blind question allocation and tokenization; no model inference."""
from collections import defaultdict
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

import yaml
from general_integrity_data_20260915 import raw_rows, identity, text_hash, format_row


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def write(p,x):
    with Path(p).open('x') as f:json.dump(x,f,indent=2,ensure_ascii=False)


def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);args=ap.parse_args();cfg=read(args.config)
    root=Path(cfg['provenance_root']);assert root.is_dir()
    ids,hashes=set(),set();scanned=[]
    pattern=re.compile(r'(/data/[^/]+\.jsonl|/(data|dataset|FRESH_INPUTS)\.jsonl|/(DATA|CATALOG|INPUTS|QUESTIONS|SELECTED|PRIOR_EXPOSURE|CONFIRMATION_EXCLUSIONS)\.json)$')
    paths=subprocess.check_output(['rg','--files','--no-ignore','artifacts','provenance'],text=True).splitlines()
    paths=sorted(p for p in paths if pattern.search(p) and '/data_sources/' not in p and
                 '/sources/' not in p and '/frozen_sources/' not in p)
    def visit(value):
        if isinstance(value,list):
            for v in value:visit(v)
        elif isinstance(value,dict):
            for k,v in value.items():
                if k in {'id','source_id','question_id','original_id','donor_source_id','hotpot_id','qid'} and isinstance(v,(str,int)):ids.add(str(v))
                elif k in {'question','public_question','original_question'} and isinstance(v,str):hashes.add(text_hash(v))
                elif k in {'question_hash','question_sha256'} and isinstance(v,str):hashes.add(v)
                elif k in {'source_ids','question_hashes'} and isinstance(v,list):(ids if k=='source_ids' else hashes).update(str(x) for x in v)
                if isinstance(v,(dict,list)):visit(v)
    for path in paths:
        before=(len(ids),len(hashes))
        if Path(path).suffix=='.jsonl':
            for line in Path(path).read_text().splitlines():
                if line.strip():visit(json.loads(line))
        else:visit(read(path))
        scanned.append(dict(path=path,sha256=sha(path),new_ids=len(ids)-before[0],new_hashes=len(hashes)-before[1]))
    write(root/'PRIOR_EXPOSURE.json',dict(scanned_files=scanned,source_ids=sorted(ids),question_hashes=sorted(hashes)))
    old_config=cfg['data_config']
    data_cfg=yaml.safe_load(Path(old_config).read_text());data_cfg['_config_path']=old_config
    specs=read(cfg['capacity_config'])['source_splits']
    seed=cfg['selection_seed'];counts=cfg['question_counts'];all_rows=[];alloc=[];pools=[]
    for dataset,wanted in counts.items():
        split='test' if dataset=='gsm8k' else 'validation_distractor'
        source=next(s for s in specs if (s['dataset'],s['split'])==(dataset,split))
        candidates=[];raw_by_index={};seen=set()
        for index,raw in raw_rows(source['path']):
            sid,question,cluster=identity(dataset,raw,source['path'],index);qh=text_hash(question)
            if sid in ids or qh in hashes:continue
            rank=hashlib.sha256(f'{seed}:{dataset}:{sid}:{qh}'.encode()).hexdigest()
            candidates.append((rank,source['path'],index,sid,qh,cluster));raw_by_index[index]=raw
        chosen=[]
        for item in sorted(candidates):
            if item[4] in seen:continue
            chosen.append(item);seen.add(item[4])
            if len(chosen)==wanted:break
        assert len(chosen)==wanted
        pools.append(dict(dataset=dataset,split=split,path=source['path'],sha256=sha(source['path']),
            available=len(candidates),selected=wanted,source_revision=source['revision']))
        for item in chosen:
            spec={**data_cfg['datasets'][dataset],'source_split':split}
            row=format_row(data_cfg,dataset,spec,raw_by_index[item[2]],item)
            row['id']=row['id'].replace('development-','weight-fresh-',1)
            row['development_only']=False
            row['allocation_scope']='Reserved before new generation; no previous source ID/question hash exposure found. Not document-disjoint.'
            assert row['source_id'] not in ids and row['scorer_metadata']['question_hash'] not in hashes
            all_rows.append(row)
            alloc.append({k:row[k] for k in ['id','dataset','source_id','source_split','cluster_id','selection_rank']} |
                         {'question_hash':row['scorer_metadata']['question_hash']})
    assert len({r['scorer_metadata']['question_hash'] for r in all_rows})==sum(counts.values())
    all_rows.sort(key=lambda r:(r['dataset'],r['scorer_metadata']['source_row_index'],r['id']))
    with (root/'FRESH_INPUTS.jsonl').open('x') as f:
        for row in all_rows:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    write(root/'CONFIRMATION_EXCLUSIONS.json',alloc)
    from transformers import AutoConfig,AutoTokenizer
    base_path=cfg['base_config']
    base=yaml.safe_load(Path(base_path).read_text());models=yaml.safe_load(Path(base['model_source_config']).read_text())['models']
    catalog={};plans=[];lengths={}
    import torch
    from general_integrity_collect_v2_20260915 import digest as input_digest
    from general_integrity_score_20260915 import score
    for row in all_rows:
        gold='#### '+row['answers'][0] if row['dataset']=='gsm8k' else row['answers'][0]
        assert score(gold,row)['em']==1,row['id']
        assert score('UNRELATED_ZZZQXX_RESPONSE_922451',row)['primary_score']==0,row['id']
    for model_name in cfg['models']:
        spec=models[model_name];tok=AutoTokenizer.from_pretrained(spec['name'],revision=spec['revision'],local_files_only=True)
        tok.padding_side=base['padding_side']
        if tok.pad_token_id is None:tok.pad_token=tok.eos_token
        mc=AutoConfig.from_pretrained(spec['name'],revision=spec['revision'],local_files_only=True)
        catalog[model_name]={}
        for row in all_rows:
            tokens=tok.apply_chat_template([{'role':'user','content':row['prompt']}],tokenize=True,return_dict=False,
                add_generation_prompt=True,date_string=base['date_string'],**spec.get('chat_kwargs',{}))
            assert isinstance(tokens,list) and tokens and isinstance(tokens[0],int)
            cap=min(base['max_prefill_tokens'],mc.max_position_embeddings-row['max_new_tokens'])
            actual=tokens if len(tokens)<=cap else tokens[:cap//2]+tokens[-(cap-cap//2):]
            catalog[model_name][row['id']]=dict(ids=actual,original_length=len(tokens),prefill_cap=cap,
                context_limit=mc.max_position_embeddings,truncated=len(actual)!=len(tokens))
        lengths[model_name]=dict(layers=mc.num_hidden_layers,max_prefill=max(len(v['ids']) for v in catalog[model_name].values()),
            truncated=sum(v['truncated'] for v in catalog[model_name].values()))
        for dataset in counts:
            rows=[r for r in all_rows if r['dataset']==dataset]
            for start in range(0,len(rows),cfg['batch_size']):
                batch=rows[start:start+cfg['batch_size']];assert len(batch)==cfg['batch_size']
                encoded=tok.pad({'input_ids':[catalog[model_name][r['id']]['ids'] for r in batch]},padding=True,return_tensors='pt')
                pos=encoded['attention_mask'].long().cumsum(-1)-1;pos.masked_fill_(encoded['attention_mask']==0,1);encoded['position_ids']=pos
                input_hashes=[{k:input_digest(v[i]) for k,v in encoded.items()} for i in range(cfg['batch_size'])]
                plans.append(dict(id=f'{model_name}-{dataset}-{start:04d}',model=model_name,dataset=dataset,
                    item_ids=[r['id'] for r in batch],max_new_tokens=batch[0]['max_new_tokens'],
                    width=max(len(catalog[model_name][r['id']]['ids']) for r in batch),input_hashes=input_hashes))
    write(root/'CATALOG.json',catalog);write(root/'PLAN.json',{m:[p for p in plans if p['model']==m] for m in cfg['models']})
    source_paths=[__file__,old_config,base_path,base['model_source_config'],'scripts/general_integrity_data_20260915.py',
        *[str(root/p) for p in ['FRESH_INPUTS.jsonl','CONFIRMATION_EXCLUSIONS.json','CATALOG.json','PLAN.json','PRIOR_EXPOSURE.json']]]
    write(root/'DATA_FREEZE.json',dict(utc=datetime.now(timezone.utc).isoformat(),seed=seed,pools=pools,lengths=lengths,
        total_questions=len(all_rows),model_batch_plans=len(plans),model_inference=False,human_evaluation=False,
        sampling_filters='Only prior source IDs and normalized question hashes; no answers, model outcomes or lengths.',
        scope='Question-independent prospective allocation only. Method/comparison/inference protocol must be sealed before inference. No document-disjointness claim.',
        files=[dict(path=p,sha256=sha(p)) for p in source_paths]))
    cfg['expected_layers']={m:v['layers'] for m,v in lengths.items()}
    Path(args.config).write_text(json.dumps(cfg,indent=2)+'\n')
    print(json.dumps(dict(questions=len(all_rows),plans=len(plans),pools=pools,lengths=lengths,model_inference=False)),flush=True)


if __name__=='__main__':main()
