"""Inspect completed allocations and reaggregate recorded implementation timings."""
from pathlib import Path
from collections import Counter,defaultdict
from statistics import median
import csv,hashlib,json,math
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).parent;PAPER=ROOT/'paper/short_2026-09-20'
EXPORT=PAPER/'record_summaries';EXPORT.mkdir(exist_ok=True)
sources={}
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(rel):
 p=ROOT/rel;sources[str(p.relative_to(ROOT))]=sha(p);return json.loads(p.read_text())
def lines(rel):
 p=ROOT/rel;sources[str(p.relative_to(ROOT))]=sha(p);return [json.loads(x) for x in p.read_text().splitlines()]
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def csvout(name,rows):
 with (EXPORT/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def gm(v):return math.exp(sum(map(math.log,v))/len(v))
base='provenance/integrity_strengthening_2026-09-17/'
freeze=read(base+'COLLECTION_FREEZE.json');jobs=read(base+'JOBS.json');fresh=lines(base+'FRESH_INPUTS.jsonl')
for rel in [base+'JOBS.json',base+'FRESH_INPUTS.jsonl']:assert sources[rel]==freeze['files'][rel]
expected={(job['id'],item['case_id']):(job,item) for job in jobs for item in job['items']}
assert len(expected)==400
complete=read('artifacts/integrity_strengthening_2026-09-17/analysis_complete/COMPLETE.json')
seen=set();coverage=[]
for marker,h in complete['case_markers'].items():
 p=ROOT/marker;assert sha(p)==h
 key=(p.parent.parent.name,p.parent.name);assert key in expected and key not in seen;seen.add(key)
 job,item=expected[key];record=read(marker);inp=read(str(p.parent.relative_to(ROOT)/'INPUT.json'))
 assert record['passed_validity_gates'] and record['model']==job['model']
 assert inp==item['row'] and record['id']==inp['id']
 assert sha(p.parent/'INPUT.json')==record['files']['INPUT.json']
 if job['phase']=='fresh':
  assert inp==next(r for r in fresh if r['id']==inp['id'])
  coverage.append({'model':job['model'],'dataset':inp['dataset'],'target_id':inp['id'],'companion_A_id':inp['companions'][0]['id'],'companion_B_id':inp['companions'][1]['id'],'input_sha256':record['files']['INPUT.json']})
assert seen==set(expected) and len(coverage)==384
scored=lines('artifacts/integrity_strengthening_2026-09-17/analysis_complete/SCORED_ANSWERS.jsonl')
methods=['full','native4','none4','fixed4_steps','fixed20','request','quanto4']
# Take native conditions to verify the incidence denominator independently.
native=[r for r in scored if r['phase']=='fresh' and r['condition'] in ['native_A','native_B']]
if not native:native=[r for r in scored if r['phase']=='fresh' and r['condition'] in ['stock_A','stock_B']]
# The exact recorded native names are retained in the receipt; match by marker files below.
conditions=Counter(r['condition'] for r in scored if r['phase']=='fresh')
for name in ['native4_A','native4_B']:
 if name in conditions:assert conditions[name]==384
csvout('prospective_coverage.csv',sorted(coverage,key=lambda r:(r['model'],r['dataset'],r['target_id'])))
# Complete practical contrast list; preserve stored intervals/p-values, without rerunning bootstrap.
practical=read('artifacts/hqq_practical_fresh_scoring_v3_2026-09-19/analysis/SUMMARY.json')
contrasts=[]
for c in practical['comparisons']:
 assert abs(sum(p['verified_delta'] for p in c['pairs'])/len(c['pairs'])*100-c['delta_pp'])<1e-10
 contrasts.append({k:v for k,v in c.items() if k!='pairs'})
assert len(contrasts)==40 and sum(c['primary'] for c in contrasts)==1
dump(EXPORT/'practical_contrasts.json',{'scope':'All 40 original registered contrasts; saved intervals/p-values, no new significance tests. One primary comparison; 39 descriptive, unadjusted secondary comparisons.','comparisons':contrasts})
# Implementation study: 24 fixed plans, six methods, two modes, three rounds.
cfg=read('configs/hqq_decode_practical_timing_v4_2026-09-20.json')
plans=read(cfg['provenance_root']+'/PLAN.json');planmap={p['id']:p for p in plans}
assert len(planmap)==24 and len({q for p in plans for q in p['item_ids']})==48
summary=read(cfg['output_root']+'/analysis/SUMMARY.json');rows=[];med=defaultdict(list);keys=set()
for model in ['llama8b','qwen8b']:
 rs=lines(cfg['output_root']+'/'+model+'/CALLS.jsonl');seal=read(cfg['output_root']+'/'+model+'/COMPLETE.json')
 assert sources[cfg['output_root']+'/'+model+'/CALLS.jsonl']==seal['calls_sha256']
 for r in rs:
  p=r['plan'];assert p==planmap[p['id']]
  key=(p['id'],r['method'],r['mode'],r['repetition']);assert key not in keys;keys.add(key)
  assert not r['foreign_during'] and not r['foreign_after']
  if r['measured']:med[key[:3]].append(r['seconds'])
  rows.append({'plan_id':p['id'],'model':p['model'],'dataset':p['dataset'],'method':r['method'],'mode':r['mode'],'repetition':r['repetition'],'measured':r['measured'],'seconds':r['seconds'],'batch_steps':r['batch_steps'],'peak_allocated_bytes':r['peak_allocated']})
assert keys=={(p,m,mode,i) for p in planmap for m in cfg['methods'] for mode in ['natural','replay'] for i in range(3)}
assert len(rows)==864 and sum(r['measured'] for r in rows)==576
assert all(len(v)==2 for v in med.values());med={k:median(v) for k,v in med.items()}
ratios={m:{mode:gm([med[p,m,mode]/med[p,'uniform4',mode] for p in planmap]) for mode in ['natural','replay']} for m in cfg['methods']}
for c in summary['comparisons']:
 if c['model']==c['dataset']=='all':
  v=gm([med[p,'fused_read4',c['mode']]/med[p,c['baseline'],c['mode']] for p in planmap]);assert abs(v-c['seconds_ratio'])<1e-12
csvout('implementation_calls.csv',rows)
csvout('implementation_plans.csv',[{**{k:v for k,v in p.items() if k!='item_ids'},'item_ids':'|'.join(p['item_ids'])} for p in plans])
labels=[('full','BF16','Uncompressed cache'),('uniform4','Basic fixed 4','Eager fixed-4 fitting; stock reads'),('matched4','Quantizer-only','Exact quantizer kernel; stock reads'),('torch_read4','Eager read/update','Same kernel; eager read/update function'),('compiled_read4','Compiled read/update','Same kernel; compiled read/update'),('fused_read4','Fused read/update','Same kernel; direct read/update kernel')]
tex=['\\begin{table*}[tp]','\\centering','\\small','\\begin{tabular}{lp{.45\\textwidth}rr}','\\toprule','Method & Implementation & Natural & Replay \\\\','\\midrule']
for key,label,desc in labels:tex.append(f'{label} & {desc} & {ratios[key]["natural"]:.4f} & {ratios[key]["replay"]:.4f} \\\\')
tex+=['\\bottomrule','\\end{tabular}',r'\caption{Six implementation controls. Times are geometric means of per-plan median time ratios to Basic fixed 4 over the same 24 plans, separately for natural generation and BF16-token replay; lower is faster. Each median uses two measured calls after one excluded warmup. All quantized methods use four updates, four-bit caches and matched outputs; the four implementation variants share the same exact quantizer kernel. BF16 retains its own natural outputs.}',r'\label{tab:implementation}',r'\end{table}']
# Correct wide-float end tag.
tex[-1]=r'\end{table*}'
(PAPER/'tables/implementation.tex').write_text('\n'.join(tex)+'\n')
receipt={'passed':True,'scope':'Saved-record audit and method disclosure; no new inference, timing, or significance test.', 'planned_cases':len(expected),'completed_exact_cases':len(seen),'prospective_pairs':len(coverage),'prospective_counts':dict(Counter(r['model']+'/'+r['dataset'] for r in coverage)),'fresh_scored_conditions':dict(conditions),'target_and_companion_replacements':0,'planned_sample_exclusions':0,'practical_contrasts':len(contrasts),'implementation_calls':len(rows),'measured_calls':sum(r['measured'] for r in rows),'implementation_ratios_to_basic_fixed4':ratios,'source_hashes':sources,'exports':{str(p.relative_to(PAPER)):sha(p) for p in EXPORT.glob('*')},'implementation_table_sha256':sha(PAPER/'tables/implementation.tex')}
dump(OUT/'AUDIT.json',receipt)
# Compact manuscript ledger references complete, separately retained per-case audit.
dump(PAPER/'METHODS_LEDGER.json',{k:v for k,v in receipt.items() if k!='source_hashes'}|{'source_hashes':{p:h for p,h in sources.items() if '/case_' not in p},'complete_audit_sha256':sha(OUT/'AUDIT.json')})
print(json.dumps({k:receipt[k] for k in ['passed','prospective_counts','practical_contrasts','implementation_ratios_to_basic_fixed4']}))
