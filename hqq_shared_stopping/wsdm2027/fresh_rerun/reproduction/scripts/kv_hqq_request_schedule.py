"""Request-local native stopping decisions with batched optimizer updates."""
import torch
from transformers import HQQQuantizedCache
from hqq.core.quantize import Quantizer
import hqq.core.optimize as optimize


def request_optimizer(tensor, scale, zero, min_max, axis=1, device=None, opt_params=None,
                      verbose=False, *, requests, counts=None):
    """Emulate separate native optimizers, including their final failing update.

    All requests run the public iteration cap. Device masks freeze each request's
    own terminal state. Error reductions retain the native single-request shape;
    no tensor-valued decision is read by Python inside the iteration loop.
    """
    assert axis == 1 and tensor.ndim == 2 and tensor.shape[0] % requests == 0
    assert not verbose
    parameters = opt_params or {'lp_norm': .7, 'beta': 10., 'kappa': 1.01, 'iters': 20}
    target_device = tensor.device if device is None else torch.device(device)
    dtype = torch.float16 if target_device.type == 'cuda' else torch.float32
    work = tensor.to(device=target_device, dtype=dtype)
    scale = scale.to(device=target_device, dtype=dtype)
    zero = zero.to(device=target_device, dtype=dtype)
    rows = tensor.shape[0] // requests
    active = torch.ones(requests, dtype=torch.bool, device=target_device)
    best = torch.full((requests,), torch.inf, dtype=torch.float32, device=target_device)
    steps = torch.zeros(requests, dtype=torch.int32, device=target_device)
    beta = parameters['beta']
    for _ in range(parameters['iters']):
        reconstructed, _, candidate, _ = optimize.optimize_weights_proximal_legacy_step(
            work, scale, zero, min_max, beta, parameters['lp_norm'], axis)
        # Individual native mean kernels preserve each request's reduction order.
        errors = (work - reconstructed).abs().reshape(requests, rows, tensor.shape[1])
        current = torch.stack([errors[index].mean().float() for index in range(requests)])
        mask = active[:, None, None]
        zero = torch.where(mask, candidate.reshape(requests, rows, 1), zero.reshape(requests, rows, 1)).reshape(-1, 1)
        steps = steps + active.to(steps.dtype)
        improved = current < best
        best = torch.where(active & improved, current, best)
        active = active & improved
        beta *= parameters['kappa']
    if counts is not None:
        counts.extend(steps.tolist())
    scale = scale.to(tensor.device)
    zero = zero.to(tensor.device)
    codes = (tensor * scale + zero).round().clamp_(*min_max)
    return codes, scale, zero


class RequestScheduledHQQCache(HQQQuantizedCache):
    """Prototype for one process; temporary optimizer binding is not thread safe."""
    def __init__(self, config, trace=True):
        super().__init__(config)
        self.trace_enabled = trace
        self.trace = []

    def _quantize(self, tensor, axis):
        assert tensor.ndim == 4 and axis == 1 and tensor.shape[-1] % self.q_group_size == 0
        original = Quantizer.optimize_weights
        counts = [] if self.trace_enabled else None
        def scheduled(**kwargs):
            return request_optimizer(**kwargs, requests=tensor.shape[0], counts=counts)
        Quantizer.optimize_weights = scheduled
        try:
            result = super()._quantize(tensor, axis)
        finally:
            Quantizer.optimize_weights = original
        if self.trace_enabled:
            self.trace.append({'shape': list(tensor.shape), 'axis': axis, 'steps': counts})
        return result
