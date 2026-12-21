"""Check policy endpoints against native calls under the additional runtime."""
import argparse
from functools import partial
import json
import os
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--gpu',required=True)
    p.add_argument('--output',type=Path,required=True)
    args = p.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    root = Path(__file__).resolve().parent
    sys.path[:0] = [str(root/'vendor'),str(root/'scripts')]
    import torch
    from hqq.core.quantize import Quantizer
    from check_kv_hqq_current import load_optimizer
    from kv_hqq_qa_extended_cache import load_local_optimizer, selected_optimizer
    from kv_hqq_scoped_cache_v2 import scoped_quantize
    from general_integrity_legacy_count_20260915 import make_optimizer
    from hqq_active_request_20260915 import fixed_optimizer, native_parameters
    cfg=json.loads((root/'policy_evaluation.json').read_text())
    request=load_optimizer(root/cfg['base']['optimizer_source'])
    local=load_local_optimizer(root/cfg['base']['local_optimizer_source'])
    torch.manual_seed(cfg['order_seed'])
    x=torch.randn(2,8,128,128,device='cuda',dtype=torch.bfloat16)
    params=dict(nbits=4,group_size=cfg['base']['group'],axis=1,
                device=str(x.device),compute_dtype=x.dtype)
    def decode(optimizer,tensor=x):
        return Quantizer.dequantize(*scoped_quantize(tensor,optimizer,'scheduled',**params))
    checks=[]
    for count in [4,20]:
        fixed=partial(fixed_optimizer,opt_params={**native_parameters(),'iters':count})
        actual=decode(fixed)
        replay=decode(make_optimizer({},count))
        assert torch.equal(actual,replay),count
        if count==20:
            original=decode(selected_optimizer(local,'fixed',x.dtype))
            assert torch.equal(actual,original)
        checks.append(dict(kind='fixed_equals_forced_native',count=count,passed=True))
    independent=decode(request)
    serial=torch.cat([Quantizer.dequantize(*Quantizer.quantize(part.contiguous(),**params))
                      for part in x.split(1)],dim=0)
    assert torch.equal(independent,serial)
    changed=x.clone();changed[1].mul_(4)
    assert torch.equal(independent[0],decode(request,changed)[0])
    checks.append(dict(kind='request_local_equals_serial_native_and_ignores_companion',passed=True))
    args.output.write_text(json.dumps(dict(passed=True,torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),shape=list(x.shape),checks=checks),indent=2)+'\n')


if __name__=='__main__':
    main()
