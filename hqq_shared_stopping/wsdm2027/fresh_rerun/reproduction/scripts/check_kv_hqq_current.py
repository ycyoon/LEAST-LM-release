"""Native Transformers5.17 cache-layer conformance, in an isolated environment."""
import argparse
import ast
import hashlib
import itertools
import json
from pathlib import Path

import torch
import transformers
from transformers.cache_utils import HQQQuantizedLayer
from hqq.core.quantize import Quantizer
import hqq.core.optimize as optimize
import yaml


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_optimizer(path):
    # Execute the exact frozen, dependency-independent function body. The old
    # module also imports a removed Transformers4 cache class, so cannot import
    # as a whole in Transformers5. No optimizer source is rewritten here.
    tree = ast.parse(Path(path).read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'request_optimizer')
    namespace = {'torch': torch, 'optimize': optimize}
    exec(compile(ast.Module(body=[function], type_ignores=[]), path, 'exec'), namespace)
    return namespace['request_optimizer']


class RepairedLayer(HQQQuantizedLayer):
    def __init__(self, mode, optimizer, **kwargs):
        super().__init__(**kwargs)
        self.mode, self.optimizer = mode, optimizer

    def _quantize(self, tensor, axis):
        assert axis == 1 and tensor.shape[-1] % self.q_group_size == 0
        if self.mode == 'requests':
            return [super(RepairedLayer, self)._quantize(part.contiguous(), axis)
                    for part in tensor.split(1, dim=0)]
        original = Quantizer.optimize_weights
        if self.mode == 'scheduled':
            def replacement(**kwargs):
                return self.optimizer(**kwargs, requests=tensor.shape[0])
        else:
            assert self.mode == 'none'
            def replacement(tensor, scale, zero, min_max, **kwargs):
                return (tensor*scale+zero).round().clamp_(*min_max), scale, zero
        Quantizer.optimize_weights = replacement
        try:
            return super()._quantize(tensor, axis)
        finally:
            Quantizer.optimize_weights = original

    def _dequantize(self, packet):
        if self.mode == 'requests':
            return torch.cat([super(RepairedLayer, self)._dequantize(p) for p in packet])
        return super()._dequantize(packet)


def state(layers, request=None):
    values = []
    for layer in layers:
        for prefix, residual in [(layer._quantized_keys, layer.keys), (layer._quantized_values, layer.values)]:
            value = layer._dequantize(prefix)
            if residual.numel():
                value = torch.cat([value, residual], dim=-2)
            values.append(value if request is None else value[request:request+1])
    return values


def delta(a, b):
    assert len(a) == len(b)
    assert all(bool(torch.isfinite(t).all()) for t in a+b)
    return max(float((x.float()-y.float()).abs().max()) for x, y in zip(a, b))


def bytes_used(layers):
    def leaves(value):
        if isinstance(value, torch.Tensor):
            yield value
        elif isinstance(value, dict):
            for v in value.values():
                yield from leaves(v)
        elif isinstance(value, (tuple, list)):
            for v in value:
                yield from leaves(v)
    tensors = list(leaves([[x.keys, x.values, x._quantized_keys, x._quantized_values] for x in layers]))
    return sum({(str(t.device), t.untyped_storage().data_ptr()): t.untyped_storage().nbytes() for t in tensors}.values())


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--freeze', required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    for path, digest in json.loads(Path(args.freeze).read_text())['files'].items():
        assert sha(path) == digest, path
    assert transformers.__version__ == cfg['transformers_version']
    base = yaml.safe_load(Path(cfg['base_config']).read_text())
    torch.set_num_threads(base['torch_threads'])
    if args.device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(cfg['cuda_memory_fraction'])
    optimizer = load_optimizer(cfg['optimizer_source'])
    spec = base['synthetic']
    output = Path(args.output)
    rows = []
    with output.with_suffix('.events.jsonl').open('x') as events:
        for dtype, bits, trial in itertools.product(base['dtypes'], base['bits'], range(spec['trials'])):
            generator = torch.Generator(device=args.device).manual_seed(base['seed']+trial)
            raw = [torch.randn(spec['shape'], generator=generator, device=args.device).to(getattr(torch, dtype)) for _ in range(2)]
            other = [v.clone() for v in raw]
            for tensor in other:
                tensor[1] = tensor[1]*spec['counterfactual_scale'] + torch.randn(
                    tensor[1].shape, generator=generator, device=args.device)*spec['counterfactual_noise']
            constructor = dict(nbits=bits, axis_key=1, axis_value=1, q_group_size=base['group_size'],
                               residual_length=base['residual_length'])
            caches = {}
            for mode in cfg['modes']:
                caches[mode] = []
                for inputs in [raw, other]:
                    layers = [HQQQuantizedLayer(**constructor) if mode == 'native' else
                        RepairedLayer(mode, optimizer, **constructor) for _ in range(spec['layers'])]
                    for layer in layers:
                        returned = layer.update(*[t.clone() for t in inputs])
                        assert all(torch.equal(a, b) for a, b in zip(returned, inputs))
                    caches[mode].append(layers)
            prefix = {mode: delta(*[state(layers, 0) for layers in worlds]) for mode, worlds in caches.items()}
            for world in (0, 1):
                assert delta(state(caches['requests'][world]), state(caches['scheduled'][world])) == 0
            updates = spec['updates'] if trial == spec['full_update_trial'] else 1
            for _ in range(updates):
                shape = list(spec['shape']); shape[-2] = 1
                tokens = [torch.randn(shape, generator=generator, device=args.device).to(getattr(torch, dtype)) for _ in range(2)]
                for mode, worlds in caches.items():
                    returned = []
                    for layers in worlds:
                        values = []
                        for layer in layers:
                            values.extend([v[0:1].clone() for v in layer.update(*[t.clone() for t in tokens])])
                        returned.append(values)
                    if mode != 'native':
                        assert delta(*returned) == 0
            for world in (0, 1):
                assert delta(state(caches['requests'][world]), state(caches['scheduled'][world])) == 0
            for mode, worlds in caches.items():
                after = delta(*[state(layers, 0) for layers in worlds])
                if mode != 'native':
                    assert prefix[mode] == after == 0
                storage = [bytes_used(layers) for layers in worlds]
                assert storage[0] == storage[1] == bytes_used(caches['native'][0])
                row = {'dtype': dtype, 'bits': bits, 'trial': trial, 'mode': mode,
                    'updates': updates, 'prefix_max_abs': prefix[mode], 'after_updates_max_abs': after,
                    'resident_bytes': storage, 'scheduled_exact_requests': True}
                rows.append(row); events.write(json.dumps(row)+'\n'); events.flush()
            print(dtype, bits, trial, prefix, flush=True)
    output.open('x').write(json.dumps({'passed': True, 'transformers_version': transformers.__version__,
        'device': args.device, 'config_sha256': sha(args.config), 'freeze_sha256': sha(args.freeze),
        'n': len(rows), 'cases': rows, 'events_sha256': sha(output.with_suffix('.events.jsonl'))}, indent=2)+'\n')


if __name__ == '__main__':
    main()
