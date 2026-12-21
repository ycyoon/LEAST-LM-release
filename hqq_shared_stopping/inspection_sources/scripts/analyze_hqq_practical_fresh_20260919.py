"""Frozen fresh-question endpoint, paired uncertainty, and all fixed baselines."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from verify_hqq_layer_screens_v2_20260919 import verify


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(path):
    cfg=read(path);pilot=read(cfg['pilot_config']);records,audit=verify(path)
    root=Path(cfg['output_root'])/'analysis';root.mkdir(exist_ok=False)
    with (root/'INDEPENDENT_VERIFICATION.json').open('x') as f:json.dump(audit,f,indent=2)
    grouped=defaultdict(list)
    for (model,plan,method),row in records.items():
        reference=records[(model,plan,'full')]
        assert row['input_hashes']==reference['input_hashes']
        assert [o['ids'][0] for o in row['outputs']]==[o['ids'][0] for o in reference['outputs']]
        grouped[(model,row['plan']['dataset'],method)].append(row)
    summaries=[]
    for (model,ds,method),rows in sorted(grouped.items()):
        outputs=[o for r in rows for o in r['outputs']]
        assert len({o['id'] for o in outputs})==len(outputs)==cfg['question_counts'][ds]
        result=dict(model=model,dataset=ds,method=method,questions=len(outputs),batches=len(rows),
            official_primary_score=float(np.mean([o['official']['primary_score'] for o in outputs])),
            length_capped=sum(o['finish_reason']=='length' for o in outputs),
            mean_answer_tokens=float(np.mean([len(o['ids']) for o in outputs])),
            batch_decode_steps=sum(r['batch_steps'] for r in rows),
            max_peak_allocated=max(r['peak_allocated'] for r in rows))
        if ds=='gsm8k':
            result.update(verified_numeric_correct=sum(o['final_value']['correct'] is True for o in outputs),
                resolved_numeric_wrong=sum(o['final_value']['correct'] is False for o in outputs),
                unresolved=sum(o['final_value']['status']!='resolved' for o in outputs))
        summaries.append(result)
    rng=np.random.default_rng(cfg['inference_seed']);comparisons=[];primary=None
    for model in pilot['models']:
        for ds in pilot['datasets']:
            for candidate in ['key4_value0','append20']:
                for baseline in ['uniform0','uniform2','uniform4','uniform8','uniform20']:
                    rows=sorted(grouped[(model,ds,candidate)],key=lambda r:r['plan']['id'])
                    paired=[];deltas=[];lower=[];upper=[];resolved_fixes=resolved_breaks=same_wrong=0
                    for row in rows:
                        ref=records[(model,row['plan']['id'],baseline)];diff=[];lo=[];hi=[]
                        for a,b in zip(row['outputs'],ref['outputs']):
                            assert a['id']==b['id']
                            if ds=='gsm8k':
                                av,bv=a['final_value'],b['final_value']
                                d=int(av['correct'] is True)-int(bv['correct'] is True)
                                l=int(av['correct'] is True)-int(bv['correct'] is not False)
                                u=int(av['correct'] is not False)-int(bv['correct'] is True)
                                if av['status']==bv['status']=='resolved':
                                    resolved_fixes+=int(av['correct'] and not bv['correct'])
                                    resolved_breaks+=int(bv['correct'] and not av['correct'])
                                    same_wrong+=int(not av['correct'] and not bv['correct'] and av['value']==bv['value'])
                            else:
                                d=a['official']['primary_score']-b['official']['primary_score'];l=u=d
                            diff.append(d);lo.append(l);hi.append(u)
                            paired.append(dict(question=a['id'],plan=row['plan']['id'],verified_delta=d,
                                               adversarial_delta_lower=l,adversarial_delta_upper=u))
                        deltas.append(float(np.mean(diff)));lower.append(float(np.mean(lo)));upper.append(float(np.mean(hi)))
                    d=np.asarray(deltas);lo=np.asarray(lower);hi=np.asarray(upper)
                    ix=rng.integers(0,len(d),size=(cfg['bootstrap_replicates'],len(d)))
                    draws=d[ix].mean(axis=1);lodraws=lo[ix].mean(axis=1);hidraws=hi[ix].mean(axis=1)
                    result=dict(model=model,dataset=ds,candidate=candidate,baseline=baseline,
                        endpoint='verified final-number correctness' if ds=='gsm8k' else 'official answer F1',
                        batch_clusters=len(rows),question_pairs=len(paired),delta_pp=float(d.mean()*100),
                        paired_batch_percentile95_pp=(np.quantile(draws,[.025,.975])*100).tolist(),
                        bootstrap_degenerate=bool(np.max(draws)==np.min(draws)),
                        all_observed_question_scores_tied=all(p['verified_delta']==0 for p in paired),
                        zero_discordant_batch_one_sided95_upper=(1-.05**(1/len(rows))) if all(p['verified_delta']==0 for p in paired) else None,
                        unresolved_adversarial_delta_bounds_pp=[float(lo.mean()*100),float(hi.mean()*100)],
                        unresolved_adversarial_bootstrap95_envelope_pp=[float(np.quantile(lodraws,.025)*100),float(np.quantile(hidraws,.975)*100)],
                        resolved_numeric_fixes=resolved_fixes if ds=='gsm8k' else None,
                        resolved_numeric_breaks=resolved_breaks if ds=='gsm8k' else None,
                        same_wrong_numeric_answers=same_wrong if ds=='gsm8k' else None,
                        pairs=paired,primary=False)
                    if (model,ds,candidate,baseline)==('qwen8b','gsm8k','key4_value0','uniform0'):
                        result['primary']=True
                        signs=rng.integers(0,2,size=(cfg['signflip_replicates'],len(d)),dtype=np.int8)*2-1
                        perm=(signs*d).mean(axis=1)
                        result['one_sided_batch_signflip_p']=(int(np.count_nonzero(perm>=d.mean()-1e-15))+1)/(len(perm)+1)
                        result['verified_endpoint_positive_at_0p05']=bool(d.mean()>0 and result['one_sided_batch_signflip_p']<.05)
                        result['content_accuracy_gain_robust_to_unresolved']=bool(result['unresolved_adversarial_bootstrap95_envelope_pp'][0]>0)
                        primary=result
                    comparisons.append(result)
    assert primary is not None and len(comparisons)==40
    report=dict(utc=datetime.now(timezone.utc).isoformat(),config=path,config_sha256=sha(path),source_sha256=sha(__file__),
        independent_verification=audit,summaries=summaries,comparisons=comparisons,primary_contrast=primary,
        timing_claim_allowed=False,human_evaluation=False,practical_success_automatically_declared=False,
        inference_scope='One prespecified primary contrast; other39CIs are descriptive/unadjusted, not39additionalconfirmatoryclaims. Batch4clusters; question- notdocument-disjoint. Numericendpointisextractorverifiedfinalvalue, notfullreasoning correctness. Unresolvednevercalledknownwrong. Degeneratebootstrapintervals are flagged and do not proveequivalence; zero-discordance binomialupper is supplementary underindependentbatches, notautomaticdocument-independence.',
        source_files=[dict(path=str(Path(cfg['output_root'])/m/'CALLS.jsonl'),sha256=sha(Path(cfg['output_root'])/m/'CALLS.jsonl')) for m in pilot['models']])
    with (root/'SUMMARY.json').open('x') as f:json.dump(report,f,indent=2)
    print(json.dumps(dict(summary=str(root/'SUMMARY.json'),summaries=len(summaries),contrasts=len(comparisons),
        primary_delta_pp=primary['delta_pp'],primary_p=primary['one_sided_batch_signflip_p'])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args();main(a.config)
