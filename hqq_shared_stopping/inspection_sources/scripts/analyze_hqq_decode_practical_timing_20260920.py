"""Independent coverage, paired cost, memory and output audit for six methods."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import median
from hqq_practical_candidates_timing_20260919 import read, sha, write, now


def gm(values):
    return math.exp(sum(math.log(v) for v in values)/len(values))


def main(path):
    cfg=read(path);root=Path(cfg['provenance_root'])
    for f in read(root/'FREEZE.json')['files']:assert sha(f['path'])==f['sha256'],f['path']
    plans=read(root/'PLAN.json');refs=read(root/'REFERENCES.json')
    by_plan={p['id']:p for p in plans};assert len(plans)==len(by_plan)==24
    all_rows=[];sources=[]
    for model in read(cfg['pilot_config'])['models']:
        source=Path(cfg['output_root'])/model;complete=read(source/'COMPLETE.json')
        assert sha(source/'CALLS.jsonl')==complete['calls_sha256']
        rows=list(map(json.loads,(source/'CALLS.jsonl').read_text().splitlines()))
        assert len(rows)==complete['calls']==432
        all_rows.extend(rows)
        sources.extend(dict(path=str(p),sha256=sha(p)) for p in [source/'CALLS.jsonl',source/'COMPLETE.json'])
    seen=set();measured=defaultdict(list);dirty=0
    for r in all_rows:
        p=r['plan'];assert p==by_plan[p['id']]
        key=(p['id'],r['method'],r['mode'],r['repetition'])
        assert key not in seen;seen.add(key)
        assert r['measured']==(r['repetition']>=cfg['warmups'])
        ref=refs[p['id']+'/'+(r['method'] if r['mode']=='natural' else 'full')]
        assert [o['ids'] for o in r['outputs']]==[o['ids'] for o in ref['outputs']]
        assert r['input_hashes']==ref['input_hashes'] and r['batch_steps']==ref['batch_steps']
        assert r['seconds']>0 and r['peak_allocated']>0
        if r['mode']=='natural':assert r['cache']==ref['cache'] and r['exact_natural_cache_inventory']
        if r['measured']:
            measured[key[:3]].append(r)
            dirty+=bool(r['foreign_during'] or r['foreign_after'])
    expected={(p,m,mode,r) for p in by_plan for m in cfg['methods'] for mode in ['natural','replay'] for r in range(3)}
    assert seen==expected and len(seen)==864
    stats={}
    for key,rs in measured.items():
        assert len(rs)==2
        stats[key]=dict(seconds=median(r['seconds'] for r in rs),peak_allocated=max(r['peak_allocated'] for r in rs),cache_bytes=rs[0]['cache']['total_bytes'])
        assert rs[0]['cache']==rs[1]['cache']
    comparisons=[];per=[]
    baselines=['uniform4','matched4','torch_read4','compiled_read4']
    for mode in ['natural','replay']:
        for baseline in baselines:
            ratios=[]
            for pid,p in by_plan.items():
                a,b=stats[pid,'fused_read4',mode],stats[pid,baseline,mode]
                assert a['cache_bytes']==b['cache_bytes']
                row=dict(plan_id=pid,model=p['model'],dataset=p['dataset'],mode=mode,baseline=baseline,
                         seconds_ratio=a['seconds']/b['seconds'],allocated_ratio=a['peak_allocated']/b['peak_allocated'])
                per.append(row);ratios.append(row)
            comparisons.append(dict(model='all',dataset='all',mode=mode,baseline=baseline,plans=24,
                                    seconds_ratio=gm([r['seconds_ratio'] for r in ratios])))
            for model in ['llama8b','qwen8b']:
                for dataset in ['gsm8k','hotpotqa']:
                    rs=[r for r in ratios if r['model']==model and r['dataset']==dataset];assert len(rs)==6
                    comparisons.append(dict(model=model,dataset=dataset,mode=mode,baseline=baseline,plans=6,
                                            seconds_ratio=gm([r['seconds_ratio'] for r in rs])))
    memory=max(r['allocated_ratio'] for r in per if r['baseline']=='uniform4')
    overall=all(r['seconds_ratio']<=.95 for r in comparisons if r['model']=='all')
    conditions=all(r['seconds_ratio']<=1.02 for r in comparisons if r['model']!='all')
    gate=not dirty and overall and conditions and memory<=1.01
    quality=[]
    for model in ['llama8b','qwen8b']:
        for dataset in ['gsm8k','hotpotqa']:
            for method in cfg['methods']:
                rs=[refs[p['id']+'/'+method] for p in plans if p['model']==model and p['dataset']==dataset]
                outputs=[o for r in rs for o in r['outputs']];assert len(outputs)==24
                quality.append(dict(model=model,dataset=dataset,method=method,outputs=outputs,
                                    same_reference_outputs=True,same_wrong_not_improvement=True))
    out=Path(cfg['output_root'])/'analysis';out.mkdir(parents=True,exist_ok=False)
    for name,rows in [('PAIRED',per),('COMPARISONS',comparisons)]:
        with (out/(name+'.csv')).open('x') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write(out/'QUALITY_REFERENCES.json',quality)
    summary=dict(utc=now(),coverage_exact=True,calls=864,measured_calls=576,observed_contaminated_calls=dirty,
                 output_and_cache_exact=True,comparisons=comparisons,maximum_native_allocated_ratio=memory,
                 overall_cost_gate=overall,condition_cost_gate=conditions,advancement_gate=gate,sources=sources,
                 compiler_selection=read(cfg['compiler_selection']),no_new_accuracy_or_novelty_claim=True)
    write(out/'SUMMARY.json',summary)
    lines=['# 복원·갱신 실제 생성 비용','',f'864호출과576측정 호출의 전체 조건·토큰·저장량 검증을 완료했다. 관측 GPU 간섭: {dirty}호출.',
           '', '| 모델 | 데이터 | 생성 방식 | 기준 | 직접커널/기준 시간 |','|---|---|---|---|---:|']
    for r in comparisons:lines.append(f"| {r['model']} | {r['dataset']} | {r['mode']} | {r['baseline']} | {r['seconds_ratio']:.4f} |")
    lines+=['',f'사전 개발 진입 기준 통과: {gate}. 최대 할당 메모리의 native4 대비 최대비: {memory:.4f}.',
            '고정4회의 기존 답변을 보존한 개발 검사다. 다른 고정 횟수나 새 질문에서 우월함을 입증하지 않았다. 같은 오답과 잘린 출력도 그대로 유지했다. 자연 생성과 같은 토큰 replay를 따로 보고하며 첫 호출/워밍업 비용은 원자료에 남긴다. GPU 간섭을 감시했으나 CPU·버스는 공유한다.']
    (out/'REPORT_KO.md').open('x').write('\n'.join(lines)+'\n')
    print(json.dumps(dict(calls=864,advancement_gate=gate)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);main(p.parse_args().config)
