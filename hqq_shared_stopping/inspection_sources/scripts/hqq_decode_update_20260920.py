"""Experimental read/update fusion; the fixed quantizer and flush rule stay fixed.

Scope: finite BF16, HQQ 4bit_u8, axis=1, group64, fresh dynamic caches.
This is an engineering ablation, not a claim that fused dequantization is new.
"""
from functools import lru_cache

import torch
import triton
import triton.language as tl


def torch_read_update(q, scale, zero, residual, new, shape, write_residual):
    codes = torch.cat([q >> 4, q & 15], dim=0).to(scale.dtype)
    decoded = ((codes - zero) * scale).reshape(shape)
    joined = torch.cat([decoded, residual, new], dim=-2)
    updated = torch.cat([residual, new], dim=-2) if write_residual else None
    return joined, updated


@lru_cache(None)
def compiled_read_update(emulated):
    return torch.compile(torch_read_update, fullgraph=True, dynamic=True,
                         options={'emulate_precision_casts': emulated})


@triton.jit
def _read_update(Q, Scale, Zero, R, N, Out, NewR,
                 prefix, residual, new_length, elements, half_elements,
                 rs0: tl.constexpr, rs1: tl.constexpr, rs2: tl.constexpr, rs3: tl.constexpr,
                 ns0: tl.constexpr, ns1: tl.constexpr, ns2: tl.constexpr, ns3: tl.constexpr,
                 HEADS: tl.constexpr, DIM: tl.constexpr, GROUP: tl.constexpr,
                 WRITE_RESIDUAL: tl.constexpr, BLOCK: tl.constexpr):
    ids = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = ids < elements
    width = prefix + residual + new_length
    channel = ids % DIM
    token = (ids // DIM) % width
    bh = ids // (DIM * width)
    batch, head = bh // HEADS, bh % HEADS
    old_id = (bh * prefix + token) * DIM + channel
    is_old = valid & (token < prefix)
    packed = tl.load(Q + old_id % half_elements, is_old, 0).to(tl.int32)
    code = tl.where(old_id < half_elements, packed >> 4, packed & 15).to(tl.float32)
    group = old_id // GROUP
    scale = tl.load(Scale + group, is_old, 0).to(tl.float32)
    zero = tl.load(Zero + group, is_old, 0).to(tl.float32)
    # Preserve the eager BF16 subtraction boundary before multiplication.
    decoded = ((code - zero).to(tl.bfloat16).to(tl.float32) * scale).to(tl.bfloat16)
    rt = token - prefix
    is_residual = valid & (rt >= 0) & (rt < residual)
    from_r = tl.load(R + batch * rs0 + head * rs1 + rt * rs2 + channel * rs3,
                     is_residual, 0)
    nt = rt - residual
    is_new = valid & (nt >= 0)
    from_n = tl.load(N + batch * ns0 + head * ns1 + nt * ns2 + channel * ns3,
                     is_new, 0)
    value = tl.where(token < prefix, decoded, tl.where(rt < residual, from_r, from_n))
    tl.store(Out + ids, value, valid)
    if WRITE_RESIDUAL:
        out_r_id = (bh * (residual + new_length) + rt) * DIM + channel
        tl.store(NewR + out_r_id, value, valid & (rt >= 0))


def triton_read_update(packet, residual, new, write_residual):
    q, meta = packet
    shape = tuple(meta['shape'])
    batch, heads, prefix, dim = shape
    assert meta['nbits'] == 4 and meta['group_size'] == 64 and meta['axis'] == 1
    assert meta['packing'] == '4bit_u8' and not meta['view_as_float']
    assert meta['compute_dtype'] == torch.bfloat16 and q.dtype == torch.uint8
    assert q.is_cuda and q.is_contiguous() and q.numel() * 2 == batch * heads * prefix * dim
    assert new.shape[:2] == shape[:2] and new.shape[-1] == dim and dim % 64 == 0
    assert new.dtype == residual.dtype == meta['scale'].dtype == meta['zero'].dtype == torch.bfloat16
    assert meta['scale'].is_contiguous() and meta['zero'].is_contiguous()
    assert new.device == residual.device == q.device == meta['scale'].device == meta['zero'].device
    residual_length = residual.shape[-2] if residual.ndim == 4 else 0
    assert residual.ndim == 4 or (residual.ndim == 1 and residual.numel() == 0)
    if residual.ndim == 4:
        assert residual.shape[:2] == shape[:2] and residual.shape[-1] == dim
    new_length = new.shape[-2]
    out = torch.empty((batch, heads, prefix + residual_length + new_length, dim),
                      dtype=new.dtype, device=new.device)
    updated = torch.empty((batch, heads, residual_length + new_length, dim),
                          dtype=new.dtype, device=new.device) if write_residual else None
    _read_update[(triton.cdiv(out.numel(), 256),)](
        q, meta['scale'], meta['zero'], residual, new, out,
        updated if updated is not None else out,
        prefix, residual_length, new_length, out.numel(), q.numel(),
        *(residual.stride() if residual.ndim == 4 else (0, 0, 0, 0)), *new.stride(),
        HEADS=heads, DIM=dim, GROUP=64, WRITE_RESIDUAL=write_residual,
        BLOCK=256, num_warps=4, enable_fp_fusion=False)
    return out, updated


def read_update(packet, residual, new, mode, write_residual):
    q, meta = packet
    if mode == 'triton_update':
        return triton_read_update(packet, residual, new, write_residual)
    if mode == 'triton_join':
        joined, _ = triton_read_update(packet, residual, new, False)
        updated = torch.cat([residual, new], dim=-2) if write_residual else None
        return joined, updated
    if mode == 'triton_dequant':
        empty = new[:, :, :0]
        decoded, _ = triton_read_update(packet, empty, empty, False)
        return (torch.cat([decoded, residual, new], dim=-2),
                torch.cat([residual, new], dim=-2) if write_residual else None)
    assert mode in ['torch_eager', 'compile_default', 'compile_emulated']
    fn = torch_read_update if mode == 'torch_eager' else compiled_read_update(mode == 'compile_emulated')
    return fn(q, meta['scale'], meta['zero'], residual, new, tuple(meta['shape']), write_residual)


def layer_for(iterations, mode, **kwargs):
    from hqq_fixed_point_cache_v3_20260920 import FixedPointHQQQuantizedLayer

    class DecodeUpdateLayer(FixedPointHQQQuantizedLayer):
        def update(self, key_states, value_states, *args, **kw):
            if not self.is_initialized:
                return super().update(key_states, value_states, *args, **kw)
            self.cumulative_length += key_states.shape[-2]
            # Keep the exact native rule, including its behavior for chunked updates.
            flush = self.keys.dim() == 4 and self.keys.shape[-2] + 1 >= self.residual_length
            keys, new_keys = read_update(self._quantized_keys, self.keys, key_states, mode, not flush)
            values, new_values = read_update(self._quantized_values, self.values, value_states, mode, not flush)
            if flush:
                self._quantized_keys = self._quantize(keys.contiguous(), axis=self.axis_key)
                self._quantized_values = self._quantize(values.contiguous(), axis=self.axis_value)
                self.keys = torch.tensor([], dtype=key_states.dtype, device=key_states.device)
                self.values = torch.tensor([], dtype=value_states.dtype, device=value_states.device)
            else:
                self.keys, self.values = new_keys, new_values
            return keys, values

        def reset(self):
            raise NotImplementedError('Research qualification requires a fresh cache instance')

    return DecodeUpdateLayer('fixed', iterations, **kwargs)
