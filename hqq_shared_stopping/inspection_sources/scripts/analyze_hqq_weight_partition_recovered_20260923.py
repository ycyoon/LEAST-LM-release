from weight_recovery_records_20260923 import validate as validate_recovery, folder as recovered_folder
"""Verify every completed fresh record and report preregistered endpoints."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import numpy as np
from pathlib import Path

from general_integrity_score_20260915 import score
from integrity_final_value_20260917 import evaluate


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--recovery',required=True);ap.add_argument('--exit-root',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
    cfg=json.loads(Path(a.config).read_text());recovery=validate_recovery(a.recovery,a.config);out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    expected_questions=sum(cfg['question_counts'].values());expected_calls=expected_questions//cfg['batch_size']*len(cfg['methods'])
    all_lookup={}
    root=Path(cfg['output_root']);data={r['id']:r for r in map(json.loads,Path(cfg['data_source']).read_text().splitlines())}
    for p,h in cfg['frozen_files'].items():assert sha(p)==h,p
    plans=json.loads(Path(cfg['plans']).read_text());tables=[];effects={};examples=[];raw_hashes={};weight_checks={};resource_checks={};manifest_hashes={}
    for name in cfg['resources']:
        folder=recovered_folder(cfg,name,recovery)
        if name!=recovery['model']:
            assert json.loads((Path(a.exit_root)/(name+'_EXIT.json')).read_text())['exit_code']==0
        else:
            assert json.loads((folder/'COMPLETE.json').read_text())['assembled'] and recovery['old_exit_code'] is None
        start=json.loads((Path(a.exit_root)/(name+'_START.json')).read_text())
        assert start['config_sha256']==sha(a.config) and start['resource']==cfg['resources'][name]
        worker_start=json.loads((folder/'START.json').read_text())
        assert worker_start['pid']==start['pid'] and worker_start['config_sha256']==sha(a.config)
        complete=json.loads((folder/'COMPLETE.json').read_text());raw=folder/'CALLS.jsonl'
        assert complete['calls']==expected_calls and complete['answers']==expected_questions*len(cfg['methods']) and complete['calls_sha256']==sha(raw)
        raw_hashes[name]=sha(raw);rows=list(map(json.loads,raw.read_text().splitlines()))
        assert len(rows)==expected_calls and len({(r['method'],r['plan']['id']) for r in rows})==expected_calls
        expected={(m,p['id']) for m in cfg['methods'] for p in plans[name]}
        assert {(r['method'],r['plan']['id']) for r in rows}==expected
        lookup={};reference_plan={p['id']:p for p in plans[name]}
        for r in rows:
            assert r['plan']==reference_plan[r['plan']['id']] and r['input_hashes']==r['plan']['input_hashes']
            assert len(r['outputs'])==cfg['batch_size']
            for q,o in zip(r['plan']['item_ids'],r['outputs']):
                assert q==o['id'] and o['official']==score(o['text'],data[q])
                if data[q]['dataset']=='gsm8k':assert o['final_value']==json.loads(json.dumps(evaluate(o['text'],data[q]['answers'][0])))
                else:assert o['final_value'] is None
                assert (r['method'],q) not in lookup;lookup[r['method'],q]=o
        layers=None
        original=json.loads((folder/'ORIGINAL_WEIGHTS.json').read_text())
        manifest_hashes[name]={'original':sha(folder/'ORIGINAL_WEIGHTS.json')}
        for method in cfg['methods']:
            w=json.loads((folder/(method+'_WEIGHTS.json')).read_text())
            manifest_hashes[name][method]=sha(folder/(method+'_WEIGHTS.json'))
            if method=='full':assert not w['weights'];continue
            assert set(w['weights'])==set(original)
            n=len(w['weights'])//7
            assert n*7==len(w['weights'])
            if layers is None:layers=n
            assert layers==n
            if method.startswith('fixed'):
                assert len(w['fixed_qkv_invariance'])==layers and all(t['exact'] for t in w['fixed_qkv_invariance'])
            if method=='native_fused':
                assert len(w['native_qkv_causal_checks'])==3*layers
                assert all(t['bidirectional_exact'] for t in w['native_qkv_causal_checks'])
        assert layers==cfg['expected_layers'][name]
        telemetry=list(map(json.loads,(folder/'TELEMETRY.jsonl').read_text().splitlines()))
        resource_checks[name]={'peak_allocated_bytes':max(r['peak_allocated'] for r in rows),
            'peak_reserved_bytes':max(r['peak_reserved'] for r in rows),
            'telemetry_samples':len(telemetry),
            'observed_foreign_pids':sorted({p for t in telemetry for p in t['foreign_pids']}),
            'telemetry_sha256':sha(folder/'TELEMETRY.jsonl'),'no_timing_claim':True}
        sep=json.loads((folder/'native_separate_WEIGHTS.json').read_text())['weights']
        fused=json.loads((folder/'native_fused_WEIGHTS.json').read_text())['weights']
        changed_weights=[]
        for key in sep:
            is_qkv=any(key.endswith('.'+r+'_proj') for r in ['q','k','v'])
            if not is_qkv:assert sep[key]==fused[key]
            if sep[key]['reconstructed_bf16_sha256']!=fused[key]['reconstructed_bf16_sha256']:
                assert is_qkv;changed_weights.append(key)
        weight_checks[name]={'layers':layers,'qkv_matrices':3*layers,'changed_reconstructed_qkv':len(changed_weights),
                            'changed_names':changed_weights,'other_weights_exact':True,'all_fixed_partition_checks_exact':True,
                            'bidirectional_causal_checks':3*layers}
        for method in cfg['methods']:
            outputs=[(q,o) for (m,q),o in lookup.items() if m==method]
            gsm=[o for q,o in outputs if data[q]['dataset']=='gsm8k'];qa=[o for q,o in outputs if data[q]['dataset']=='hotpotqa']
            assert len(gsm)==cfg['question_counts']['gsm8k'] and len(qa)==cfg['question_counts']['hotpotqa']
            status=Counter('correct' if o['final_value']['correct'] is True else 'wrong' if o['final_value']['correct'] is False else 'unresolved' for o in gsm)
            tables.append({'model':name,'method':method,'gsm_correct':status['correct'],'gsm_wrong':status['wrong'],
                'gsm_unresolved':status['unresolved'],'gsm_official_correct':sum(o['official']['correctness'] for o in gsm),
                'qa_em':sum(o['official']['em'] for o in qa)/cfg['question_counts']['hotpotqa'],'qa_f1':sum(o['official']['f1'] for o in qa)/cfg['question_counts']['hotpotqa'],
                'length_limited':sum(o['finish_reason']=='length' for _,o in outputs)})
        effect=Counter()
        for q in sorted({q for m,q in lookup if m=='native_separate'}):
            x=lookup['native_separate',q];y=lookup['native_fused',q];ds=data[q]['dataset']
            effect[ds+'_questions']+=1
            effect[ds+'_text_changes']+=x['text']!=y['text']
            effect[ds+'_token_changes']+=x['ids']!=y['ids']
            effect[ds+'_official_correctness_changes']+=x['official']['correctness']!=y['official']['correctness']
            classification='same'
            if ds=='gsm8k':
                sx,sy=x['final_value'],y['final_value'];cx,cy=sx['correct'],sy['correct']
                if cx is not None and cy is not None:
                    effect['gsm_resolved_pairs']+=1
                    if cx!=cy:
                        classification='correct_to_wrong' if cx else 'wrong_to_correct'
                        effect['gsm_content_flips']+=1;effect['gsm_'+classification]+=1
                    elif sx['value']!=sy['value']:
                        classification='different_wrong_values';effect['gsm_different_wrong_values']+=1
                    elif cx is False:effect['gsm_same_wrong_value']+=1
                else:
                    classification='unresolved_pair';effect['gsm_unresolved_pairs']+=1
            elif x['official']['em']!=y['official']['em'] or x['official']['f1']!=y['official']['f1']:
                classification='qa_metric_change_not_semantic_adjudication'
            if x['text']!=y['text'] or classification in ['correct_to_wrong','wrong_to_correct']:
                examples.append({'model':name,'question_id':q,'dataset':ds,'question':data[q]['prompt'],
                    'gold':data[q]['answers'],'classification':classification,'native_separate':x,'native_fused':y})
        effect['gsm_content_flips']=effect.get('gsm_content_flips',0)
        effects[name]=dict(effect)
        all_lookup[name]=lookup
    rng=np.random.default_rng(cfg['statistics_seed']);intervals=[]
    for name in cfg['models']:
        lookup=all_lookup[name]
        for dataset in cfg['question_counts']:
            batches=[p for p in plans[name] if p['dataset']==dataset]
            metrics=['text_changes','token_changes','official_pass_changes']
            if dataset=='gsm8k':metrics += ['confirmed_correctness_changes','unresolved_pairs']
            else:metrics += ['f1_changes']
            vectors={m:[] for m in metrics}
            for plan in batches:
                values={m:[] for m in metrics}
                for q in plan['item_ids']:
                    x,y=lookup['native_separate',q],lookup['native_fused',q]
                    values['text_changes'].append(x['text']!=y['text'])
                    values['token_changes'].append(x['ids']!=y['ids'])
                    values['official_pass_changes'].append(x['official']['correctness']!=y['official']['correctness'])
                    if dataset=='gsm8k':
                        cx,cy=x['final_value']['correct'],y['final_value']['correct']
                        values['confirmed_correctness_changes'].append(cx is not None and cy is not None and cx!=cy)
                        values['unresolved_pairs'].append(cx is None or cy is None)
                    else:values['f1_changes'].append(x['official']['f1']!=y['official']['f1'])
                for metric in metrics:vectors[metric].append(float(np.mean(values[metric])))
            draws=rng.integers(0,len(batches),(cfg['bootstrap_draws'],len(batches)))
            for metric in metrics:
                vector=np.array(vectors[metric]);replicates=vector[draws].mean(axis=1)
                intervals.append({'model':name,'dataset':dataset,'endpoint':metric,
                    'rate':float(vector.mean()),'low':float(np.quantile(replicates,.025)),
                    'high':float(np.quantile(replicates,.975)),'batch_clusters':len(batches),
                    'questions':cfg['question_counts'][dataset],'degenerate_interval':bool(np.ptp(replicates)==0)})
    for row in tables:
        total=cfg['question_counts']['gsm8k']
        row['gsm_accuracy_lower']=row['gsm_correct']/total
        row['gsm_accuracy_upper']=(row['gsm_correct']+row['gsm_unresolved'])/total
    summary={'passed':True,'calls':expected_calls*len(cfg['models']),
        'answers':expected_questions*len(cfg['methods'])*len(cfg['models']),
        'unique_questions':expected_questions,'model_question_pairs':expected_questions*len(cfg['models']),
        'models_share_questions':True,'fresh_question_allocation':True,
        'raw_hashes':raw_hashes,'manifest_hashes':manifest_hashes,'resource_checks':resource_checks,
        'results':tables,'native_partition_effects':effects,'weight_checks':weight_checks,
        'intervals':intervals,'statistics':{'seed':cfg['statistics_seed'],'bootstrap_draws':cfg['bootstrap_draws'],
            'unit':'whole B4 batch, separately by model and dataset','confidence':.95,
            'scope':'Descriptive intervals for observed endpoints; zero-event bootstrap is not a population upper bound. Unresolved correctness remains unknown; models are not pooled as independent samples.'},
        'recovery':{'model':recovery['model'],'prefix_calls':recovery['prefix_calls'],'suffix_calls':recovery['suffix_calls'],'original_exit_code':None,'continuation_exit_code':0,'sentinel_tokens_text_scores_exact':True,'sentinel_excluded':True},
        'old_pilot_gate_passed':False,'extension_authorized_by_new_user_request':True,
        'actual_int4_runtime_tested':False,'speed_or_memory_superiority_tested':False,
        'human_evaluation_performed':False,'acceptance_probability_gain_established':False}
    (out/'SUMMARY.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False)+'\n')
    for filename,records in [('ALL_METHODS.csv',tables),('CHANGE_INTERVALS.csv',intervals)]:
        with (out/filename).open('w') as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    (out/'ALL_CHANGED_ANSWERS.json').write_text(json.dumps(examples,indent=2,ensure_ascii=False)+'\n')
    lines=['# HQQ 가중치 호출 단위: 신규 질문 확대 결과','',
        f"새 질문 {expected_questions}개를 {len(cfg['models'])}개 모델과 {len(cfg['methods'])}개 방법으로 평가했다. 총 {summary['answers']}답변 / {summary['calls']}호출. 같은 질문을 모델 간 재사용하며 모델·질문 비교쌍은 {summary['model_question_pairs']}개다.",
        '', '| 모델 | 수학 텍스트 변화 | 확인된 정답 여부 변화 | 수학 판별 불가 쌍 | QA 텍스트 변화 |', '|---|---:|---:|---:|---:|']
    for name,e in effects.items():
        lines.append(f"| {name} | {e.get('gsm8k_text_changes',0)}/{cfg['question_counts']['gsm8k']} | {e.get('gsm_content_flips',0)}/{cfg['question_counts']['gsm8k']} | {e.get('gsm_unresolved_pairs',0)} | {e.get('hotpotqa_text_changes',0)}/{cfg['question_counts']['hotpotqa']} |")
    lines += ['','## 모든 비교 방법','', '| 모델 | 방법 | 수학 정답/오답/판별 불가 | 수학 정확도 하한–상한 | QA EM / F1 | 길이 상한 도달 |','|---|---|---|---|---|---:|']
    for t in tables:
        lines.append(f"| {t['model']} | {t['method']} | {t['gsm_correct']}/{t['gsm_wrong']}/{t['gsm_unresolved']} | {t['gsm_accuracy_lower']:.4f}–{t['gsm_accuracy_upper']:.4f} | {t['qa_em']:.4f} / {t['qa_f1']:.4f} | {t['length_limited']} |")
    lines += ['','## 해석 범위','',
        '모든 방법은 동일한 BF16 추론 경로와 비압축 KV 캐시를 사용한다. 분리/결합 조건의 가중치 원본·그룹과 non-QKV 가중치가 같음을 검사했다. 고정 반복 방식의 분리/결합 일치와 native 반복 횟수 개입의 행렬 단위 일치는 weight_checks에 기록했다.',
        '정답 여부 전환과 단순 텍스트 변화는 다르다. 판별 불가는 변화 없음으로 취급하지 않는다. 동일 오답의 반복은 개선으로 세지 않는다. 양방향 전환·동일 오답·다른 오답은 native_partition_effects와 변경 답변 파일에 모두 남긴다.',
        '실험은 같은 HQQ 계열의 가중치 압축을 다룬다. 실제 int4 배포, 보편적 정확도 저하, 다른 압축기에서의 발생, 새 방법의 우월성을 입증하지 않는다. 과거 소규모 실험의 확대 기준 미달은 그대로 유지하며, 이번 실험은 새 사용자 요청으로 별도 시행했다.',
        '95% 구간은 고정된 B4 배치를 모델·과제별로 재표집한 관측 지표의 기술적 구간이다. 미해결 답변의 진짜 정확도를 식별하지 않으며, 0건에서 0–0 구간이 나와도 모집단 발생률이 0임을 보장하지 않는다. 같은 질문을 여러 모델에서 평가한 결과를 독립 표본으로 합치지 않는다.',
        '토큰 재디코딩과 원본 checkpoint 가중치 대조는 별도의 TOKEN_CHECKPOINT_CHECK에서 수행한다. 본 보고서의 passed는 원자료·계획·저장 점수·대조 기록 검사를 가리킨다.']
    (out/'REPORT_KO.md').write_text('\n'.join(lines)+'\n')
    check={'passed':True,'config_sha256':sha(a.config),'source_sha256':sha(__file__),
        'summary_sha256':sha(out/'SUMMARY.json'),'rows':summary['calls'],'answers':summary['answers']}
    (out/'CHECK.json').write_text(json.dumps(check,indent=2)+'\n')
    print(json.dumps({'passed':True,'effects':effects,'calls':summary['calls'],'answers':summary['answers']}))


if __name__=='__main__':main()
