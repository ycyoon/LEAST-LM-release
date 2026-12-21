"""Native HQQ packets with explicit optimization-control alternatives."""
import contextlib
import torch
from transformers import Cache
from phase30_codec import PrefixCache
from hqq.core.quantize import Quantizer
import hqq.core.optimize as optimize


def local_optimizer(tensor, scale, zero, min_max, axis=1, device=None,
                    opt_params=None, mode='fixed', output_dtype=torch.float32, **kwargs):
    """Fixed native trajectory, optionally keep each group's best final decode.

    `best` evaluates the *actual* final code/FP16-inverse-scale/FP32-metadata
    reconstruction. It is no worse in groupwise L1 than any native trajectory
    endpoint among the same 20 updates. That does not imply better QA F1.
    """
    assert axis == 1 and mode in ('fixed', 'best')
    parameters = opt_params or {'lp_norm': .7, 'beta': 10., 'kappa': 1.01, 'iters': 20}
    device = tensor.device if device is None else torch.device(device)
    dtype = torch.float16 if device.type == 'cuda' else torch.float32
    target = tensor.to(device); work = tensor.to(device=device, dtype=dtype)
    scale = scale.to(device=device, dtype=dtype); zero = zero.to(device=device, dtype=dtype)
    inverse = (1 / scale).to(output_dtype)

    def final_error(candidate):
        codes = (target * scale + candidate).round().clamp(*min_max).to(output_dtype)
        reconstructed = (codes - candidate.to(output_dtype)) * inverse
        return (target - reconstructed).abs().mean(axis, keepdim=True)

    best_zero = zero.clone(); best_error = final_error(zero)
    beta = parameters['beta']
    for _ in range(parameters['iters']):
        _, _, zero, scale = optimize.optimize_weights_proximal_legacy_step(work, scale, zero,
            min_max, beta, parameters['lp_norm'], axis)
        if mode == 'best':
            error = final_error(zero)
            improved = error < best_error
            best_zero = torch.where(improved, zero, best_zero)
            best_error = torch.where(improved, error, best_error)
        beta *= parameters['kappa']
    if mode == 'best': zero = best_zero
    zero = zero.to(tensor.device); scale = scale.to(tensor.device)
    codes = (tensor * scale + zero).round().clamp(*min_max)
    return codes, scale, zero


@contextlib.contextmanager
def optimizer_policy(mode, output_dtype):
    native = Quantizer.optimize_weights
    if mode in ('fixed', 'best'):
        def repaired(**kwargs):
            return local_optimizer(**kwargs, mode=mode, output_dtype=output_dtype)
        Quantizer.optimize_weights = repaired
    else:
        assert mode in ('native', 'none')
    try:
        yield
    finally:
        Quantizer.optimize_weights = native


def packet(tensor, bits, group, mode):
    with optimizer_policy(mode, tensor.dtype):
        codes, meta = Quantizer.quantize(tensor, nbits=bits, axis=1, group_size=group,
            optimize=mode != 'none', device=str(tensor.device), compute_dtype=tensor.dtype)
    meta['compute_dtype'] = tensor.dtype
    return Quantizer.cuda(codes, meta, str(tensor.device))


def leaves(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for x in value.values(): yield from leaves(x)
    elif isinstance(value, (tuple, list)):
        for x in value: yield from leaves(x)


class HQQPrefixCache(PrefixCache):
    def __init__(self, kv, auth, bits=4, group=64, mode='native', policy='shared'):
        Cache.__init__(self)
        assert policy in ('shared', 'split')
        self.length = len(auth)
        self.groups = [auth.nonzero().flatten(), (~auth).nonzero().flatten()] if policy == 'split' else []
        self.blocks = []
        for pair in kv:
            parts = [[x[:,:,index].contiguous() for x in pair] for index in self.groups] if self.groups else [pair]
            self.blocks.append([[packet(x, bits, group, mode) for x in part] for part in parts])
        self.suffix = [[x[...,:0,:].clone() for x in pair] for pair in kv]

    def prefix(self, layer):
        pieces = [[Quantizer.dequantize(*item) for item in part] for part in self.blocks[layer]]
        if not self.groups: return pieces[0]
        output = []
        for column in range(2):
            sample = pieces[0][column]
            value = sample.new_empty((*sample.shape[:2], self.length, sample.shape[-1]))
            for index, part in zip(self.groups, pieces): value[:,:,index] = part[column]
            output.append(value)
        return output

    def resident_bytes(self):
        storage = {(str(t.device), t.untyped_storage().data_ptr()): t.untyped_storage().nbytes()
                   for t in leaves([self.groups,self.blocks,self.suffix])}
        return sum(storage.values())
