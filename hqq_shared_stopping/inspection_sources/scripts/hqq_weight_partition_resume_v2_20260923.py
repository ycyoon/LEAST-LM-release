"""Prospective extension of controlled QKV weight-compression partition evaluation.

All methods run the same unfused BF16 linear/SDPA inference after canonical
reconstruction of saved BF16 affine qparams. No int4 speed/memory claim.
"""
import argparse
import gc
import inspect
import json
import os
from pathlib import Path
import random
import socket
import sys
import time
import traceback

from hqq_weight_partition_probe_20260920 import load_functions, digest, sha, utc, write_json


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);ap.add_argument('--model',required=True);ap.add_argument('--preflight',action='store_true');ap.add_argument('--recovery',required=True);args=ap.parse_args()
    assert not args.preflight
    recovery=json.loads(Path(args.recovery).read_text())
    assert args.model==recovery['model'] and args.config==recovery['original_config']
    old_root=Path(recovery['original_root'])
    assert sha(old_root/'CALLS.jsonl')==recovery['prefix_sha256']
    prior_rows=list(map(json.loads,(old_root/'CALLS.jsonl').read_text().splitlines()))
    sentinel=next(r for r in prior_rows if r['method']==recovery['method'] and r['plan']['id']==recovery['sentinel_plan_id'])
    cfg=json.loads(Path(args.config).read_text());resource=cfg['resources'][args.model]
    assert os.environ['CUDA_VISIBLE_DEVICES']==resource['gpu_uuid']
    for path,h in cfg['frozen_files'].items():assert sha(path)==h,path
    check=json.loads(Path(cfg['probe_check']).read_text());assert check['passed']
    assert json.loads(Path(cfg['probe_summary']).read_text())['advance_to_model_pilot']
    if not args.preflight:
        pf=Path(cfg['preflight_root'])/args.model/'PREFLIGHT.json'
        passed=json.loads(pf.read_text());assert passed['passed'] and passed['config_sha256']==sha(args.config)
    root=Path(recovery['output_root']);root.mkdir(parents=True,exist_ok=False)
    write_json(root/'START.json',{'utc':utc(),'pid':os.getpid(),'host':socket.gethostname(),'args':sys.argv,
        'resource':resource,'config_sha256':sha(args.config)})
    import torch
    import yaml
    from transformers import DynamicCache
    from general_integrity_collect_v2_20260915 import Collector, digest as input_digest
    from general_integrity_score_20260915 import score
    from integrity_final_value_20260917 import evaluate
    from hqq_graph_repair_20260919 import Telemetry
    from run_general_integrity_20260915 import inventory
    admission=inventory()[resource['physical_gpu']]
    assert admission['total']-admission['used']>=resource['minimum_free_mib']
    assert not admission['process_memory']
    telemetry=Telemetry({**resource,'telemetry_seconds':2},root/'TELEMETRY.jsonl');telemetry.start()
    count=0
    try:
        base=yaml.safe_load(Path(cfg['base_config']).read_text())
        base={**base,'attention':'sdpa','cuda_memory_fractions':{args.model:resource['memory_fraction']}}
        collector=Collector(base,args.model);model,tok=collector.model,collector.tok
        ns,_=load_functions(cfg['source'],torch)
        quantizer=ns['_choose_qparams_and_quantize_affine_hqq'];optimizer=ns['optimize_weights_proximal_legacy']
        defaults=dict(inspect.signature(optimizer).parameters['opt_params'].default)
        opt_code=inspect.unwrap(optimizer).__code__
        modules={n:m for n,m in model.named_modules() if isinstance(m,torch.nn.Linear) and n.startswith('model.layers.')}
        originals={n:m.weight.detach().cpu() for n,m in modules.items()}
        expected_layers=model.config.num_hidden_layers
        assert len(modules)==7*expected_layers
        write_json(root/'ORIGINAL_WEIGHTS.json',{n:{'shape':list(w.shape),'dtype':str(w.dtype),'sha256':digest(w)} for n,w in originals.items()})
        assert sha(root/'ORIGINAL_WEIGHTS.json')==sha(old_root/'ORIGINAL_WEIGHTS.json'),'Original weights changed after restart'
        plans=json.loads(Path(cfg['plans']).read_text())[args.model]
        catalog=json.loads(Path(cfg['catalog_source']).read_text())[args.model]
        data={r['id']:r for r in map(json.loads,Path(cfg['data_source']).read_text().splitlines())}
        expected_questions=sum(cfg['question_counts'].values())
        assert len(plans)==expected_questions//cfg['batch_size'] and len({q for p in plans for q in p['item_ids']})==expected_questions
        assert expected_layers==cfg['expected_layers'][args.model]
        write_json(root/'ENVIRONMENT.json',{'torch':torch.__version__,'device':torch.cuda.get_device_name(0),
            'cuda_build':torch.version.cuda,'model_spec':collector.spec,'layers':expected_layers,'weight_bytes':collector.weight_bytes,
            'gpu_total_memory':torch.cuda.get_device_properties(0).total_memory})
        assert sha(root/'ENVIRONMENT.json')==sha(old_root/'ENVIRONMENT.json'),'Runtime or checkpoint environment changed'
        tail=[m for m in cfg['methods'] if m not in ['full','native_separate','native_fused']]
        random.Random(cfg['method_order_seed']).shuffle(tail)
        methods=['full','native_separate','native_fused']+tail
        assert methods==json.loads((old_root/'ORDER.json').read_text())
        methods=[recovery['method']]
        write_json(root/'ORDER.json',methods)

        def quant(w,method):
            steps=[]
            def profile(frame,event,arg):
                if event=='return' and frame.f_code is opt_code:steps.append(int(frame.f_locals['i'])+1)
            def chosen(**kwargs):
                if method!='native':
                    pars=dict(defaults);pars.update(iters=int(method[5:]),early_stop=False);kwargs['opt_params']=pars
                return optimizer(**kwargs)
            sys.setprofile(profile)
            try:
                q,s,z,shape=quantizer(w,nbits=cfg['bits'],group_size=cfg['group_size'],axis=1,
                    compute_dtype=torch.bfloat16,device='cuda',raw_output=False,
                    optimize=method!='fixed0',optimize_weights=chosen)
            finally:sys.setprofile(None)
            q=q.reshape(shape);s=s.reshape(shape[0],-1);z=z.reshape(shape[0],-1)
            assert torch.isfinite(s).all() and torch.isfinite(z).all()
            return (q,s,z),steps

        def same(a,b):
            return all(torch.equal(x.contiguous().view(torch.uint8),y.contiguous().view(torch.uint8)) for x,y in zip(a,b))

        def assign(name,packet,steps,manifest):
            q,s,z=packet
            dq=((q.reshape(-1,cfg['group_size']).float()-8)*s.reshape(-1,1).float()+z.reshape(-1,1).float())
            dq=dq.reshape(q.shape).to(torch.bfloat16)
            assert torch.isfinite(dq).all()
            modules[name].weight.copy_(dq)
            manifest[name]={'quantized_codes_sha256':digest(q),'scale_sha256':digest(s),'zero_sha256':digest(z),
                            'reconstructed_bf16_sha256':digest(dq),'solver_steps':steps,'shape':list(q.shape)}

        if args.preflight:
            checks=[]
            with torch.inference_mode():
                # Test largest quantization workspace and exact fixed-count partition control.
                torch.cuda.reset_peak_memory_stats()
                names=[f'model.layers.0.self_attn.{r}_proj' for r in ['q','k','v']]
                weights=[originals[n].cuda() for n in names]
                parts=[quant(w,'fixed20')[0] for w in weights]
                fused,_=quant(torch.cat(weights),'fixed20')
                assert same(fused,tuple(torch.cat([p[i] for p in parts]) for i in range(3)))
                del parts,fused,weights
                largest=max(originals,key=lambda n:originals[n].numel())
                for method in ['native','fixed20','fixed0']:
                    w=originals[largest].cuda();packet,steps=quant(w,method)
                    checks.append({'scope':'largest_matrix_quantization','name':largest,'method':method,
                        'shape':list(w.shape),'peak_allocated':torch.cuda.max_memory_allocated(),
                        'peak_reserved':torch.cuda.max_memory_reserved()})
                    del w,packet
                gc.collect();torch.cuda.empty_cache()
                for dataset in cfg['question_counts']:
                    plan=max((p for p in plans if p['dataset']==dataset),key=lambda p:p['width'])
                    previous=None
                    for repeat in range(cfg['preflight_repeats']):
                        batch=tok.pad({'input_ids':[catalog[q]['ids'] for q in plan['item_ids']]},padding=True,return_tensors='pt')
                        positions=batch['attention_mask'].long().cumsum(-1)-1;positions.masked_fill_(batch['attention_mask']==0,1)
                        batch['position_ids']=positions;batch={k:v.cuda() for k,v in batch.items()}
                        assert [{k:input_digest(v[i]) for k,v in batch.items()} for i in range(cfg['batch_size'])]==plan['input_hashes']
                        cache=DynamicCache(config=model.config);torch.cuda.reset_peak_memory_stats()
                        result=model.generate(**batch,past_key_values=cache,use_cache=True,do_sample=False,num_beams=1,
                            min_new_tokens=plan['max_new_tokens'],max_new_tokens=plan['max_new_tokens'],
                            pad_token_id=tok.pad_token_id,return_dict_in_generate=True)
                        torch.cuda.synchronize();tokens=result.sequences[:,plan['width']:].cpu()
                        assert tokens.shape==(cfg['batch_size'],plan['max_new_tokens'])
                        if previous is not None:assert torch.equal(tokens,previous),'BF16 stress replay changed'
                        previous=tokens
                        checks.append({'scope':'BF16_full_cap_stress','dataset':dataset,'plan':plan,'repeat':repeat,
                            'min_new_tokens_stress_only':plan['max_new_tokens'],'tokens_sha256':input_digest(tokens),
                            'peak_allocated':torch.cuda.max_memory_allocated(),'peak_reserved':torch.cuda.max_memory_reserved()})
                        del cache,result,batch;gc.collect();torch.cuda.empty_cache()
            assert max(x['peak_reserved'] for x in checks)<=.90*torch.cuda.get_device_properties(0).total_memory*resource['memory_fraction']
            write_json(root/'PREFLIGHT.json',{'passed':True,'config_sha256':sha(args.config),'checks':checks,
                'fixed20_first_layer_partition_exact':True,'repeated_BF16_tokens_exact':True,
                'stress_generation_excluded_from_results':True,'no_question_reselection':True})
            print(json.dumps({'event':'PREFLIGHT_PASSED','model':args.model,'checks':len(checks)}),flush=True)
            return

        native_other=None;native_separate_manifest=None
        with (root/'CALLS.jsonl').open('x') as stream,torch.inference_mode():
            for method in methods:
                manifest={};invariances=[];causal_checks=[]
                if method!='full':
                    quant_method='native' if method.startswith('native_') else method
                    for li in range(expected_layers):
                        names=[f'model.layers.{li}.self_attn.{r}_proj' for r in ['q','k','v']]
                        weights=[originals[n].cuda() for n in names]
                        if method=='native_fused':
                            packet,steps=quant(torch.cat(weights),quant_method)
                            offset=0
                            for name,w in zip(names,weights):
                                selected=tuple(x[offset:offset+w.shape[0]] for x in packet)
                                assign(name,selected,steps,manifest)
                                forward,_=quant(w,'fixed'+str(steps[0]))
                                assert same(selected,forward),(name,'shared-count intervention')
                                local_steps=native_separate_manifest[name]['solver_steps'][0]
                                reverse,_=quant(torch.cat(weights),'fixed'+str(local_steps))
                                reverse=tuple(x[offset:offset+w.shape[0]] for x in reverse)
                                for x,key in zip(reverse,['quantized_codes_sha256','scale_sha256','zero_sha256']):
                                    assert digest(x)==native_separate_manifest[name][key],(name,key,'local-count intervention')
                                causal_checks.append({'name':name,'shared_steps':steps[0],'local_steps':local_steps,'bidirectional_exact':True})
                                del forward,reverse,selected
                                offset+=w.shape[0]
                            del packet
                        else:
                            parts=[]
                            for name,w in zip(names,weights):
                                packet,steps=quant(w,quant_method);parts.append(packet);assign(name,packet,steps,manifest)
                            if method.startswith('fixed'):
                                fused,_=quant(torch.cat(weights),quant_method)
                                merged=tuple(torch.cat([p[i] for p in parts]) for i in range(3))
                                exact=same(fused,merged);invariances.append({'layer':li,'exact':exact})
                                assert exact,(method,li,'QKV fixed-budget partition mismatch')
                                del fused,merged
                            del parts,packet
                        del weights
                        for name in [f'model.layers.{li}.self_attn.o_proj']+[f'model.layers.{li}.mlp.{r}_proj' for r in ['gate','up','down']]:
                            w=originals[name].cuda();packet,steps=quant(w,quant_method);assign(name,packet,steps,manifest);del w,packet
                    assert set(manifest)==set(modules)
                    if method.startswith('native_'):
                        other={n:v for n,v in manifest.items() if not any(n.endswith('.'+r+'_proj') for r in ['q','k','v'])}
                        if native_other is None:native_other=other
                        else:assert other==native_other,'Non-QKV weights changed between native arms'
                    if method=='native_separate':native_separate_manifest=manifest
                write_json(root/(method+'_WEIGHTS.json'),{'method':method,'weights':manifest,'fixed_qkv_invariance':invariances,
                    'native_qkv_causal_checks':causal_checks,
                    'excluded_from_quantization':['embed_tokens','norm','lm_head'],'canonical_dequantization':'float32((uint8_codes-8)*BF16_scale+BF16_zero) -> BF16',
                    'same_unfused_bf16_runtime':True})
                assert sha(root/(method+'_WEIGHTS.json'))==sha(old_root/(method+'_WEIGHTS.json')),'Compressed weights changed after restart'
                gc.collect();torch.cuda.empty_cache()
                print(json.dumps({'utc':utc(),'model':args.model,'event':'WEIGHTS_READY','method':method}),flush=True)
                for plan in plans:
                    is_sentinel=plan['id']==recovery['sentinel_plan_id']
                    if not is_sentinel and plan['id'] not in recovery['missing_plan_ids']:continue
                    if not is_sentinel:assert (root/'CONTINUITY.json').exists()
                    batch=tok.pad({'input_ids':[catalog[q]['ids'] for q in plan['item_ids']]},padding=True,return_tensors='pt')
                    positions=batch['attention_mask'].long().cumsum(-1)-1;positions.masked_fill_(batch['attention_mask']==0,1)
                    batch['position_ids']=positions;batch={k:v.cuda() for k,v in batch.items()}
                    assert batch['input_ids'].shape==(cfg['batch_size'],plan['width'])
                    hashes=[{k:input_digest(v[i]) for k,v in batch.items()} for i in range(cfg['batch_size'])]
                    assert hashes==plan['input_hashes']
                    cache=DynamicCache(config=model.config)
                    torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
                    result=model.generate(**batch,past_key_values=cache,use_cache=True,do_sample=False,num_beams=1,
                        max_new_tokens=plan['max_new_tokens'],pad_token_id=tok.pad_token_id,return_dict_in_generate=True)
                    torch.cuda.synchronize();elapsed=time.perf_counter()-start
                    raw=result.sequences[:,plan['width']:].tolist();outputs=[]
                    for qid,ids in zip(plan['item_ids'],raw):
                        clipped=[]
                        for t in ids:
                            clipped.append(t)
                            if t in collector.eos:break
                        text=tok.decode(clipped,skip_special_tokens=True).strip();row=data[qid]
                        outputs.append({'id':qid,'ids':clipped,'text':text,'finish_reason':'eos' if clipped[-1] in collector.eos else 'length',
                            'official':score(text,row),'final_value':evaluate(text,row['answers'][0]) if row['dataset']=='gsm8k' else None})
                    row={'utc':utc(),'model':args.model,'method':method,'plan':plan,'outputs':outputs,'input_hashes':hashes,
                        'seconds':elapsed,'timing_claim_allowed':False,'batch_steps':len(raw[0]),
                        'peak_allocated':torch.cuda.max_memory_allocated(),'peak_reserved':torch.cuda.max_memory_reserved(),
                        'foreign_after':telemetry.sample()['foreign_pids'],'scope':'prospective weight-build partition evaluation; reconstructed BF16 inference'}
                    if is_sentinel:
                        row=json.loads(json.dumps(row))
                        write_json(root/'CONTINUITY_ATTEMPT.json',row)
                        assert row['outputs']==sentinel['outputs'] and row['input_hashes']==sentinel['input_hashes'],'Restart sentinel changed'
                        write_json(root/'CONTINUITY.json',{'passed':True,'row':row,'excluded_from_results':True,'source_prefix_sha256':recovery['prefix_sha256']})
                    else:
                        stream.write(json.dumps(row)+'\n');stream.flush();count+=1
                    print(json.dumps({'utc':utc(),'model':args.model,'method':method,'plan':plan['id'],'calls':count}),flush=True)
                    assert row['peak_reserved']<=.90*torch.cuda.get_device_properties(0).total_memory*resource['memory_fraction']
                    del cache,result,batch;gc.collect();torch.cuda.empty_cache()
        assert count==len(recovery['missing_plan_ids'])
        write_json(root/'COMPLETE.json',{'utc':utc(),'calls':count,'answers':count*cfg['batch_size'],
            'calls_sha256':sha(root/'CALLS.jsonl'),'no_int4_runtime_speed_or_memory_claim':True})
    except Exception:
        write_json(root/'FAILURE.json',{'utc':utc(),'calls':count,'traceback':traceback.format_exc()});raise
    finally:telemetry.finish()


if __name__=='__main__':main()
