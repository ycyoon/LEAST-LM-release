"""Pinned KIVI codecs in a prefix-compression adapter (not KIVI serving)."""
import hashlib
import importlib.util
from pathlib import Path
import torch
from transformers import Cache


def load_codec(cfg):
    path = Path(cfg['path'])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == cfg['sha256']
    spec = importlib.util.spec_from_file_location('phase30_pinned_kivi', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PackedTensor:
    def __init__(self, tensor, axis, bits, cfg, codec):
        self.codec, self.axis, self.bits, self.group = codec, axis, bits, cfg['group_size']
        self.length = tensor.shape[2]
        count = self.length // self.group * self.group if axis == 'key' else self.length
        self.tail = tensor[..., count:, :].clone()
        self.packed = None
        if count:
            x = tensor[..., :count, :].contiguous()
            if cfg['engine'] == 'triton':
                if axis == 'key': x = x.transpose(2, 3).contiguous()
                code, scale, minimum = codec.triton_quantize_and_pack_along_last_dim(x, self.group, bits)
                if axis == 'key':
                    code = code.transpose(2, 3).contiguous()
                    scale = scale.transpose(2, 3).unsqueeze(-2).contiguous()
                    minimum = minimum.transpose(2, 3).unsqueeze(-2).contiguous()
                else:
                    scale = scale.unsqueeze(-1); minimum = minimum.unsqueeze(-1)
            else:
                fn = codec.quant_and_pack_kcache if axis == 'key' else codec.quant_and_pack_vcache
                code, scale, minimum = fn(x, self.group, bits)
            self.packed = (code, scale, minimum)

    def materialize(self):
        if self.packed is None: return self.tail
        fn = self.codec.unpack_and_dequant_kcache if self.axis == 'key' else self.codec.unpack_and_dequant_vcache
        x = fn(*self.packed, self.group, self.bits)
        return torch.cat((x, self.tail), dim=2) if self.tail.shape[2] else x

    def tensors(self):
        return [self.tail] + (list(self.packed) if self.packed is not None else [])


class PrefixCache(Cache):
    """Store actual packed prefix; dequantize one layer per native attention call.

    A fixed policy partitions original slots before computing any statistics.
    Both partitions remain resident. All subsequent generated tokens are public
    and stay in an unquantized suffix. No repeated quantization of rounded data.
    """
    def __init__(self, legacy, auth, method, cfg, codec):
        super().__init__()
        self.length = legacy[0][0].shape[2]
        self.groups = ([auth.nonzero().flatten(), (~auth).nonzero().flatten()]
                       if method['policy'] == 'split' else [])
        self.blocks = []
        self.suffix = []
        for pair in legacy:
            parts = [[x.index_select(2, index) for x in pair] for index in self.groups] if self.groups else [pair]
            self.blocks.append([[PackedTensor(x, 'key' if j == 0 and method['policy'] != 'token' and not method.get('token_keys') else 'value',
                                              method['bits'], cfg, codec) for j, x in enumerate(part)] for part in parts])
            self.suffix.append([x[..., :0, :].clone() for x in pair])

    def prefix(self, layer):
        pieces = [[x.materialize() for x in part] for part in self.blocks[layer]]
        if not self.groups: return pieces[0]
        result = []
        for j in range(2):
            sample = pieces[0][j]
            x = sample.new_empty((*sample.shape[:2], self.length, sample.shape[3]))
            for index, part in zip(self.groups, pieces): x.index_copy_(2, index, part[j])
            result.append(x)
        return result

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        self.suffix[layer_idx] = [torch.cat((old, new), dim=2) for old, new in
                                  zip(self.suffix[layer_idx], (key_states, value_states))]
        return tuple(torch.cat((x, tail), dim=2) for x, tail in zip(self.prefix(layer_idx), self.suffix[layer_idx]))

    def get_seq_length(self, layer_idx=0):
        return self.length + self.suffix[layer_idx][0].shape[2]

    def get_max_cache_shape(self): return None

    def fork(self):
        # Immutable packed tensors are shared; mutable generated suffix is copied.
        import copy
        other = copy.copy(self)
        other.suffix = [[x.clone() for x in pair] for pair in self.suffix]
        return other

    def resident_bytes(self):
        tensors = self.groups + [x for layer in self.blocks for part in layer for block in part for x in block.tensors()]
        tensors += [x for pair in self.suffix for x in pair]
        return sum(x.numel() * x.element_size() for x in tensors)

    def permitted_metadata(self, layer, auth):
        # Diagnostic copies only: they are never fed to the frozen detector.
        result = []
        for i, part in enumerate(self.blocks[layer]):
            if self.groups and not bool(auth[self.groups[i]].any()): continue
            key = part[0]
            if key.packed is None: continue
            _, scale, minimum = key.packed
            if key.axis == 'key':
                local_auth = auth[self.groups[i]] if self.groups else auth
                count = scale.shape[2] * key.group
                selected = local_auth[:count].reshape(-1, key.group).any(-1).nonzero().flatten()
                result.extend([x.index_select(2, selected).clone() for x in (scale, minimum)])
            else:
                result.extend([x.index_select(2, auth.nonzero().flatten()).clone() for x in (scale, minimum)])
        return result
