"""Descriptive audit of initially equal FP32 caches; no causal model comparison."""
import gzip,json,statistics
from pathlib import Path
HERE=Path(__file__).resolve().parent
old=HERE.parent/'third_review'
pairs=json.loads((old/'PRECISION_SUMMARY.json').read_text())['pairs']
keep={(x['model'],x['input_id']):x for x in pairs if x['fp32_initial_changed_calls']==0}
rows=[]
with gzip.open(old/'precision_records.jsonl.gz','rt') as f:
 for line in f:
  x=json.loads(line);key=(x['model'],x['id'])
  if key not in keep:continue
  p=keep[key];w=x['records'];lengths=[len(w[k]['target']['ids']) for k in ['fp32_0','fp32_1']]
  rows.append(dict(model=x['model'],id=x['id'],lengths=lengths,changed=p['fp32_changed'],first_difference=p['first_token_difference'],rolling_matched_calls=p['rolling_matched_calls'],prebranch_equal_raw_changed_calls=p['prebranch_rolling_changed_with_equal_raw']))
assert len(rows)==67
summary={}
for model in ['llama8b','qwen8b']:
 r=[x for x in rows if x['model']==model]
 summary[model]=dict(pairs=len(r),changed=sum(x['changed'] for x in r),median_answer_length=statistics.median([n for x in r for n in x['lengths']]),pairs_with_rolling=sum(x['rolling_matched_calls']>0 for x in r),median_rolling_rounds=statistics.median(x['rolling_matched_calls']//(64 if model=='llama8b' else 72) for x in r),pairs_with_prebranch_equal_raw_changed_cache=sum(x['prebranch_equal_raw_changed_calls']>0 for x in r),prebranch_equal_raw_changed_calls=sum(x['prebranch_equal_raw_changed_calls'] for x in r))
result=dict(summary=summary,pairs=rows,scope='Post-hoc cohorts selected by initial-cache agreement. Different questions and models; descriptive exposure is not a controlled explanation of the model difference.')
if __name__=='__main__':
 target=HERE/'COHORTS.json'
 if target.exists():assert json.loads(target.read_text())==result
 else:target.write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(summary,indent=2))
