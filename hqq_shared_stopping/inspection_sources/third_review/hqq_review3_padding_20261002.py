"""Tensor-only padding sensitivity; fixed attended values, unchanged HQQ groups."""
import argparse, functools, json, os, socket, traceback
from pathlib import Path
import torch
from hqq.core.quantize import Quantizer
from hqq_active_request_20260915 import fixed_optimizer
from check_kv_hqq_current import load_optimizer
from general_integrity_collect_v2_20260915 import digest, sha, stamp
from hqq_stop_precision_review_20261002 import write
from kv_hqq_scoped_cache_v2 import scoped_quantize


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--config',required=True);a=ap.parse_args()
    cfg=json.loads(Path(a.config).read_text());out=Path(cfg['output']);out.mkdir(parents=True,exist_ok=False)
    for n,h in json.loads(Path(cfg['freeze']).read_text())['files'].items():assert sha(n)==h,n
    free,total=torch.cuda.mem_get_info();assert free>=cfg['minimum_free_mib']*2**20
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(cfg['memory_fraction'])
    write(out/'LAUNCH.json',dict(utc=stamp(),pid=os.getpid(),host=socket.gethostname(),gpu=os.environ['CUDA_VISIBLE_DEVICES'],free=free,total=total))
    try:
        local=load_optimizer(cfg['local_source']);records=[]
        for seed in cfg['seeds']:
            g=torch.Generator().manual_seed(seed)
            shape=cfg['attended_shape'];attended=torch.randn(shape,generator=g).bfloat16().cuda()
            pad_vector=torch.randn([shape[0],shape[1],1,shape[3]],generator=g).bfloat16().cuda()
            denom=torch.linalg.vector_norm(attended[0].float()).item()
            for pattern in cfg['padding_patterns']:
                anchor={}
                for length in cfg['padding_lengths']:
                    padding=pad_vector.expand(-1,-1,length,-1).contiguous()
                    if pattern=='zero':padding=padding*0
                    tensor=torch.cat([padding,attended],dim=2);assert torch.equal(tensor[:,:,-shape[2]:],attended)
                    for method in ['request_local','fixed20']:
                        counts=[]
                        fn=functools.partial(local,counts=counts) if method=='request_local' else functools.partial(fixed_optimizer,counts=counts)
                        params=dict(nbits=4,group_size=64,axis=1,device='cuda',compute_dtype=torch.bfloat16)
                        q,meta=scoped_quantize(tensor,fn,'scheduled',**params);meta['compute_dtype']=tensor.dtype
                        Quantizer.cuda(q,meta=meta,device=tensor.device)
                        meta['scale']=meta['scale'].to(q.device);meta['zero']=meta['zero'].to(q.device)
                        reconstructed=Quantizer.dequantize(q,meta)[0,:,-shape[2]:]
                        if length==0:anchor[method]=reconstructed.clone()
                        changed=not torch.equal(reconstructed,anchor[method])
                        if method=='fixed20':assert not changed
                        records.append(dict(seed=seed,pattern=pattern,padding=length,method=method,counts=counts,
                            attended_sha256=digest(attended[0]),reconstructed_sha256=digest(reconstructed),
                            differs_from_unpadded=changed,relative_l2_to_unpadded=torch.linalg.vector_norm(reconstructed.float()-anchor[method].float()).item()/denom,
                            relative_l2_error=torch.linalg.vector_norm(reconstructed.float()-attended[0].float()).item()/denom))
                        assert torch.cuda.max_memory_reserved()/2**20<cfg['maximum_peak_mib']
            print(json.dumps(dict(utc=stamp(),seed=seed,complete=True)),flush=True)
        write(out/'RECORDS.json',records)
        labels=torch.cat([torch.zeros(8*128*128,dtype=torch.int8),torch.ones(8*128*128,dtype=torch.int8)])
        axis0=labels.reshape(64,-1);axis1=labels.reshape(-1,64)
        mapping=dict(shape=[2,8,128,128],group_size=64,axis0_cross_request_groups=int((axis0.min(0).values!=axis0.max(0).values).sum()),axis0_groups=axis0.shape[1],axis1_cross_request_groups=int((axis1.min(1).values!=axis1.max(1).values).sum()),axis1_groups=axis1.shape[0])
        assert mapping['axis0_cross_request_groups']==mapping['axis0_groups'] and mapping['axis1_cross_request_groups']==0
        write(out/'GROUP_MAPPING.json',mapping)
        write(out/'COMPLETE.json',dict(passed=True,records=len(records),peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,files={p.name:sha(p) for p in out.glob('*.json')}))
    except BaseException as e:
        write(out/'FAILURE.json',dict(type=type(e).__name__,message=str(e),traceback=traceback.format_exc()));raise

if __name__=='__main__':main()
