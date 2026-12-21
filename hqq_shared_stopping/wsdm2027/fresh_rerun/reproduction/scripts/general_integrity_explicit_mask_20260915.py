"""Keep SDPA's explicit-mask route identical across public co-batch worlds.

The native causal/padding mask and native SDPA computation are retained. Only
the optional batch-global mask elision is disabled through the supported
Transformers attention and mask interfaces.
"""
from transformers import AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask


def explicit_mask(*args, **kwargs):
    kwargs['allow_is_causal_skip'] = False
    kwargs['allow_is_bidirectional_skip'] = False
    mask = sdpa_mask(*args, **kwargs)
    assert mask is not None
    return mask


def attention(module, query, key, value, attention_mask, **kwargs):
    assert attention_mask is not None, 'Explicit-mask control was bypassed'
    return sdpa_attention_forward(module, query, key, value, attention_mask, **kwargs)


def register(name):
    assert name not in {'sdpa', 'eager'}, 'Do not overwrite native interfaces'
    AttentionInterface.register(name, attention)
    AttentionMaskInterface.register(name, explicit_mask)
