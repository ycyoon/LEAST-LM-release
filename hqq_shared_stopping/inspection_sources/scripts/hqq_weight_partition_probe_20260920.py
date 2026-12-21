"""Frozen-source numerical probe. Not an int4 deployment or speed benchmark."""
import argparse
import ast
import gc
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
from datetime import datetime, timezone
from typing import Callable, List, Tuple, Union


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def load_functions(path, torch):
    wanted = {'_Round', '_shrink_lp_op', 'optimize_weights_proximal_legacy',
              '_is_divisible', '_convert_to_affinequantized_format',
              '_choose_qparams_and_quantize_affine_hqq'}
    tree = ast.parse(Path(path).read_text())
    nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in wanted]
    assert {n.name for n in nodes} == wanted
    namespace = dict(torch=torch, math=math, Union=Union, List=List, Tuple=Tuple, Callable=Callable)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace, {n.name: hashlib.sha256(ast.dump(n, include_attributes=False).encode()).hexdigest() for n in nodes}


def digest(tensor):
    return hashlib.sha256(tensor.detach().contiguous().cpu().view(__import__('torch').uint8).numpy().tobytes()).hexdigest()


def compare(a, b):
    import torch
    out = {}
    for name, x, y in zip(['codes', 'scale', 'zero'], a, b):
        assert x.shape == y.shape and x.dtype == y.dtype
        xb, yb = x.contiguous().view(torch.uint8), y.contiguous().view(torch.uint8)
        out[name] = {'different_bytes': int((xb != yb).sum()), 'different_values': int((x != y).sum()),
                     'numel': x.numel(), 'shape': list(x.shape), 'dtype': str(x.dtype),
                     'left_sha256': digest(x), 'right_sha256': digest(y)}
    out['exact'] = all(out[k]['different_bytes'] == 0 for k in ['codes', 'scale', 'zero'])
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--config', required=True); args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    root = Path(cfg['output_root']); root.mkdir(parents=True, exist_ok=False)
    for path, expected in cfg['frozen_files'].items():
        assert sha(path) == expected, path
    import torch
    from safetensors import safe_open
    assert torch.__version__ == cfg['torch_version']
    torch.set_num_threads(cfg['torch_threads'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert os.environ['CUDA_VISIBLE_DEVICES'] == cfg['gpu_uuid']
    torch.cuda.set_per_process_memory_fraction(cfg['memory_fraction'])
    free, total = torch.cuda.mem_get_info()
    assert free >= cfg['minimum_free_mib'] * 1024**2
    ns, ast_hashes = load_functions(cfg['source'], torch)
    _, old_hashes = load_functions(cfg['reference_source'], torch)
    assert ast_hashes == old_hashes
    quantizer = ns['_choose_qparams_and_quantize_affine_hqq']
    optimizer = ns['optimize_weights_proximal_legacy']
    opt_defaults = dict(inspect.signature(optimizer).parameters['opt_params'].default)
    optimizer_code = inspect.unwrap(optimizer).__code__
    write_json(root/'ENVIRONMENT.json', {'utc':utc(), 'pid':os.getpid(), 'host':socket.gethostname(),
        'torch':torch.__version__, 'cuda':torch.version.cuda, 'gpu':torch.cuda.get_device_name(),
        'uuid':cfg['gpu_uuid'], 'free_bytes':free, 'total_bytes':total, 'ast_hashes':ast_hashes,
        'config_sha256':sha(args.config), 'internal_solver_default_dtype':'float16 on CUDA; unchanged',
        'scope':'original AST functions; not whole TorchAO package or int4 GEMM'})

    def quant(w, method, observe=True):
        traces = []
        def profiler(frame, event, arg):
            if event == 'return' and frame.f_code is optimizer_code:
                traces.append(int(frame.f_locals['i']) + 1)
        def selected_optimizer(**kwargs):
            if method != 'native':
                params = dict(opt_defaults); params.update(iters=int(method.removeprefix('fixed')), early_stop=False)
                kwargs['opt_params'] = params
            return optimizer(**kwargs)
        if observe: sys.setprofile(profiler)
        try:
            q, s, z, shape = quantizer(w, nbits=cfg['bits'], group_size=cfg['group_size'],
                axis=1, compute_dtype=torch.bfloat16, device='cuda', raw_output=False,
                optimize=method != 'fixed0', optimize_weights=selected_optimizer)
        finally:
            if observe: sys.setprofile(None)
        assert len(traces) == (0 if method == 'fixed0' or not observe else 1)
        assert all(torch.isfinite(x).all() for x in (s,z))
        return (q.reshape(shape).cpu(), s.reshape(shape[0], -1).cpu(), z.reshape(shape[0], -1).cpu()), traces

    records = []
    for model in cfg['models']:
        snapshot = Path(model['snapshot'])
        index = json.loads((snapshot/'model.safetensors.index.json').read_text())['weight_map']
        for layer in model['layers']:
            case = f"{model['id']}-layer{layer:02d}"
            directory=root/case; directory.mkdir()
            ws=[]; inputs=[]
            for role in ['q','k','v']:
                key=f'model.layers.{layer}.self_attn.{role}_proj.weight'
                with safe_open(snapshot/index[key], framework='pt', device='cpu') as f: w=f.get_tensor(key)
                assert w.dtype == torch.bfloat16 and w.shape[1] % cfg['group_size'] == 0
                inputs.append({'key':key,'file':str(snapshot/index[key]),'sha256':digest(w),'shape':list(w.shape)})
                ws.append(w.to('cuda'))
            joined = torch.cat(ws, dim=0)
            assert digest(joined) == digest(torch.cat([w.cpu() for w in ws],dim=0))
            native_parts = None; native_joined = None; counts = None
            for method in cfg['methods']:
                full, nfull = quant(joined, method)
                partial=[]; npart=[]
                for w in ws:
                    part, steps=quant(w, method); partial.append(part); npart.extend(steps)
                combined=tuple(torch.cat([part[i] for part in partial], dim=0) for i in range(3))
                row={'case':case, 'method':method, 'joined_steps':nfull, 'separate_steps':npart,
                     'comparison':compare(full,combined), 'inputs':inputs}
                if method == 'native':
                    unobserved, _=quant(joined, method, observe=False)
                    row['observer_preserves_output']=compare(full,unobserved)['exact']
                    assert row['observer_preserves_output']
                    native_joined, native_parts, counts=full, partial, (nfull[0],npart)
                packet=directory/(method+'.pt')
                torch.save({'joined':full,'separate':combined},packet)
                row['packet_path']=str(packet);row['packet_sha256']=sha(packet)
                records.append(row)
                with (root/'RESULTS.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
                print(json.dumps({'utc':utc(),'case':case,'method':method,'exact':row['comparison']['exact'],
                                  'joined_steps':nfull,'separate_steps':npart}),flush=True)
                del full, partial, combined;gc.collect()
            shared, local = counts
            forward=[]
            for w in ws: forward.append(quant(w, 'fixed'+str(shared))[0])
            forward=tuple(torch.cat([p[i] for p in forward],dim=0) for i in range(3))
            fcmp=compare(native_joined,forward)
            reverse=[]
            offset=0
            for i,(w,k) in enumerate(zip(ws,local)):
                batch,_=quant(joined,'fixed'+str(k))
                selected=tuple(t[offset:offset+w.shape[0]] for t in batch)
                reverse.append(compare(native_parts[i],selected))
                offset+=w.shape[0]
            causal={'case':case,'shared_steps':shared,'local_steps':local,'separate_with_shared_steps':fcmp,
                    'joined_with_each_local_step':reverse,'exact':fcmp['exact'] and all(x['exact'] for x in reverse)}
            write_json(directory/'CAUSAL.json',causal)
            del joined,ws,native_parts,native_joined,forward,batch;gc.collect();torch.cuda.empty_cache()
    native = [r for r in records if r['method']=='native']
    controls = [r for r in records if r['method']!='native']
    causals=[json.loads(p.read_text()) for p in root.glob('*/CAUSAL.json')]
    result={'utc':utc(),'completed':True,'cases':len(native),'method_comparisons':len(records),
            'native_different_cases':sum(not r['comparison']['exact'] for r in native),
            'all_controls_exact':all(r['comparison']['exact'] for r in controls),
            'all_bidirectional_count_interventions_exact':all(c['exact'] for c in causals),
            'max_allocated_bytes':torch.cuda.max_memory_allocated(),
            'max_reserved_bytes':torch.cuda.max_memory_reserved(),
            'advance_to_model_pilot':any(not r['comparison']['exact'] for r in native) and
                all(r['comparison']['exact'] for r in controls) and all(c['exact'] for c in causals)}
    write_json(root/'SUMMARY.json',result);print(json.dumps(result),flush=True)


if __name__ == '__main__':
    main()
