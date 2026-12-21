"""Portable selected-input actual-KV timing; never chooses a GPU automatically."""
import argparse, hashlib, json, os, subprocess, sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
PAPER=HERE.parents[1]

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--check-inputs',action='store_true')
    ap.add_argument('--model',choices=['llama8b','qwen8b']);ap.add_argument('--gpu')
    ap.add_argument('--output');ap.add_argument('--case',type=int)
    args=ap.parse_args();sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    for n,h in json.loads((HERE/'MANIFEST.json').read_text()).items():assert sha(HERE/n)==h,n
    reproduction=PAPER/'reproduction'
    for n,h in json.loads((reproduction/'MANIFEST.json').read_text()).items():assert sha(reproduction/n)==h,n
    config=json.loads((HERE/'COST_CONFIG.json').read_text());assert len(config['items'])==8
    if args.check_inputs:
        print(json.dumps(dict(passed=True,model_question_pairs=8,cells=96,gpu_execution=False)));return
    if not(args.model and args.gpu and args.output):ap.error('--model, --gpu and --output are required')
    assert args.gpu.startswith('GPU-') and ',' not in args.gpu,'Use one explicitly assigned GPU UUID'
    output=Path(args.output).resolve();output.mkdir(parents=True,exist_ok=False)
    base=json.loads((reproduction/'base.json').read_text())
    for k in ['optimizer_source','local_optimizer_source','model_source_config']:base[k]=str(reproduction/base[k])
    (output/'base.json').write_text(json.dumps(base,indent=2)+'\n')
    (output/'original.json').write_text(json.dumps(dict(source_config=str(output/'base.json')))+'\n')
    config['items']=[x for x in config['items'] if x['model']==args.model]
    if args.case is not None:
        assert 0<=args.case<len(config['items']);config['items']=[config['items'][args.case]]
    config.update(original_config=str(output/'original.json'),initial_records=str(HERE.parent/'second_review/precision_initial.jsonl.gz'),output=str(output/'measurements'),freeze=str(output/'FREEZE.json'))
    cfg=output/'config.json';cfg.write_text(json.dumps(config,indent=2)+'\n')
    frozen=[cfg,output/'base.json',output/'original.json',HERE/'collect_actual_cost.py',HERE/'COST_CONFIG.json']
    (output/'FREEZE.json').write_text(json.dumps(dict(files={str(p):sha(p) for p in frozen}),indent=2)+'\n')
    env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=args.gpu
    env['PYTHONPATH']=str(reproduction/'scripts')+os.pathsep+env.get('PYTHONPATH','')
    subprocess.run([sys.executable,'-u',str(HERE/'collect_actual_cost.py'),'--config',str(cfg),'--model',args.model],env=env,check=True)

if __name__=='__main__':main()
