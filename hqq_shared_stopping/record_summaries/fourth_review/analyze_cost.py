"""Descriptive complete-compression costs; cells are not independent questions."""
import collections,json,math,statistics
from pathlib import Path
HERE=Path(__file__).resolve().parent

def analyze():
 rows=[json.loads(line) for line in (HERE/'actual_cost_records.jsonl').read_text().splitlines()]
 assert len(rows)==96
 assert len({(r['model'],r['id'],r['world'],r['layer'],r['call_index']) for r in rows})==96
 summaries=[]
 for model in ['llama8b','qwen8b','both']:
  for dataset in ['gsm8k','hotpotqa','both']:
   group=[r for r in rows if (model=='both' or r['model']==model) and (dataset=='both' or r['dataset']==dataset)]
   counts=[r['controls']['native']['updates'] for r in group]
   cells={m:[statistics.median(r['samples_ms'][m]) for r in group] for m in ['native','fixed20','noopt']}
   gm=lambda values:math.exp(statistics.mean(map(math.log,values)))
   summaries.append(dict(model=model,dataset=dataset,cells=len(group),native_counts=dict(sorted(collections.Counter(counts).items())),native_count_median=statistics.median(counts),native_count_range=[min(counts),max(counts)],native_below_cap=sum(c<20 for c in counts),geomean_ms={m:gm(v) for m,v in cells.items()},fixed20_to_native_ratio=gm([a/b for a,b in zip(cells['fixed20'],cells['native'])]),noopt_to_native_ratio=gm([a/b for a,b in zip(cells['noopt'],cells['native'])])))
 return dict(cells=len(rows),timing_samples=sum(len(v) for r in rows for v in r['samples_ms'].values()),groups=summaries,scope='Initial KV only; eight input-selected model/question pairs, two companion worlds, first/middle/last layer K/V. Geometric means of per-cell medians; shared CPU, no full-generation timing or accuracy claim.')

if __name__=='__main__':
 result=analyze();target=HERE/'COST_SUMMARY.json'
 # JSON object keys are strings after serialization.
 result=json.loads(json.dumps(result))
 if target.exists():assert json.loads(target.read_text())==result
 else:target.write_text(json.dumps(result,indent=2)+'\n')
 print(json.dumps(result,indent=2))
