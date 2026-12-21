"""Experimental fixed-budget shortcuts; qualification and costs are separate.

The matched fixed path retains the frozen V5 operations. A zero plateau alone
is an intentionally unsafe control. The bounded variant additionally requires
zero shrink at the final beta; no general CUDA equivalence is assumed.
"""
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _solve(X, Codes, Scale, Zero, Selected, Executed, rows,
           GROUP: tl.constexpr, ROWS: tl.constexpr, ITERATIONS: tl.constexpr,
           POLICY: tl.constexpr):
    ri = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    ci = tl.arange(0, GROUP)
    mask = ri[:, None] < rows
    target = tl.load(X + ri[:, None] * GROUP + ci[None, :], mask, 0).to(tl.float32)
    dtype: tl.constexpr = X.dtype.element_ty
    lower, upper = tl.min(target, 1), tl.max(target, 1)
    delta = upper - lower
    initial_inverse = tl.minimum(tl.where(tl.abs(delta) <= 1e-4, 1., (libdevice.div_rn(1., delta) * 15.)), 2e4)
    # Explicit sign-bit inversion retains -0: Triton unary negation may
    # otherwise lower through 0 - x and erase the sign of zero.
    neg_lower = (lower.to(tl.int32, bitcast=True) ^ -2147483648).to(tl.float32, bitcast=True)
    initial_zero = neg_lower * initial_inverse
    best_codes = tl.minimum(15., tl.maximum(0., libdevice.nearbyint(target * initial_inverse[:, None] + initial_zero[:, None])))
    best_scale = libdevice.div_rn(1., initial_inverse).to(dtype).to(tl.float32)
    best_zero = initial_zero.to(dtype).to(tl.float32)
    restored = ((best_codes - best_zero[:, None]).to(dtype).to(tl.float32) * best_scale[:, None]).to(dtype).to(tl.float32)
    error = restored.to(tl.float64) - target.to(tl.float64)
    best_error = tl.sum(error * error, 1) / GROUP
    selected = tl.full((ROWS,), 0, tl.int32)
    executed = tl.full((ROWS,), 0, tl.int32)
    active = ri < rows
    work = target.to(tl.float16).to(tl.float32)
    inverse = initial_inverse.to(tl.float16).to(tl.float32)
    zero = initial_zero.to(tl.float16).to(tl.float32)
    finite_input = (tl.max(tl.abs(work), 1) < float('inf')) & (inverse > 0.) & (inverse < float('inf'))
    for step in tl.static_range(ITERATIONS):
        # Uniform control flow is local to this CTA, never a host decision.
        if tl.sum(active.to(tl.int32), 0) > 0:
            wq = libdevice.nearbyint(((work * inverse[:, None]).to(tl.float16).to(tl.float32) + zero[:, None]).to(tl.float16).to(tl.float32))
            wq = tl.minimum(15., tl.maximum(0., wq))
            wr = libdevice.div_rn((wq - zero[:, None]).to(tl.float16).to(tl.float32), inverse[:, None]).to(tl.float16).to(tl.float32)
            difference = (work - wr).to(tl.float16).to(tl.float32)
            absolute = tl.abs(difference)
            # PyTorch 2.7 PowKernel casts the scalar exponent to FP16 first.
            power = libdevice.pow(absolute, -0.300048828125).to(tl.float16).to(tl.float32)
            penalty = (power * (1.0 / (10.0 * (1.01 ** step)))).to(tl.float16).to(tl.float32)
            shrunk = tl.maximum((absolute - penalty).to(tl.float16).to(tl.float32), 0.)
            sign = tl.where(difference > 0, 1., tl.where(difference < 0, -1., 0.))
            residual = (shrunk * sign).to(tl.float16).to(tl.float32)
            term = (wq - ((work - residual).to(tl.float16).to(tl.float32) * inverse[:, None]).to(tl.float16).to(tl.float32)).to(tl.float16).to(tl.float32)
            next_zero = (tl.sum(term, 1) / GROUP).to(tl.float16).to(tl.float32)
            if POLICY == 'fixed_certified' or POLICY == 'fixed_plateau':
                # Preserve signed zero in the fixed-point test.
                unchanged = zero.to(tl.int32, bitcast=True) == next_zero.to(tl.int32, bitcast=True)
                finite = finite_input & (tl.abs(zero) < float('inf')) & (tl.abs(next_zero) < float('inf'))
                finite &= (tl.max(absolute, 1) < float('inf'))
                stop = unchanged & finite
                if POLICY == 'fixed_certified':
                    last_penalty = (power * (1.0 / (10.0 * (1.01 ** (ITERATIONS - 1))))).to(tl.float16).to(tl.float32)
                    zero_shrink_through_last_beta = tl.sum((absolute <= last_penalty).to(tl.int32), 1) == GROUP
                    stop &= zero_shrink_through_last_beta
            if (POLICY == 'group_stop_mse' or POLICY == 'fixed_certified') or POLICY == 'fixed_plateau':
                zero = tl.where(active, next_zero, zero)
            else:
                zero = next_zero
            codes = tl.minimum(15., tl.maximum(0., libdevice.nearbyint(target * inverse[:, None] + zero[:, None])))
            scale = libdevice.div_rn(1., inverse).to(tl.float16).to(dtype).to(tl.float32)
            stored_zero = zero.to(dtype).to(tl.float32)
            restored = ((codes - stored_zero[:, None]).to(dtype).to(tl.float32) * scale[:, None]).to(dtype).to(tl.float32)
            error = restored.to(tl.float64) - target.to(tl.float64)
            mse = tl.sum(error * error, 1) / GROUP
            improve = active & (mse < best_error)
            executed += active.to(tl.int32)
            if (POLICY == 'fixed' or POLICY == 'fixed_certified') or POLICY == 'fixed_plateau':
                best_codes, best_scale, best_zero = codes, scale, stored_zero
                best_error = mse
                if POLICY == 'fixed':
                    selected = tl.full((ROWS,), step + 1, tl.int32)
                else:
                    selected = tl.full((ROWS,), ITERATIONS, tl.int32)
                    active &= ~stop
            else:
                best_codes = tl.where(improve[:, None], codes, best_codes)
                best_scale = tl.where(improve, scale, best_scale)
                best_zero = tl.where(improve, stored_zero, best_zero)
                best_error = tl.where(improve, mse, best_error)
                selected = tl.where(improve, step + 1, selected)
                if POLICY == 'group_stop_mse':
                    active &= improve
    tl.store(Codes + ri[:, None] * GROUP + ci[None, :], best_codes, mask)
    tl.store(Scale + ri, best_scale, ri < rows)
    tl.store(Zero + ri, best_zero, ri < rows)
    tl.store(Selected + ri, selected, ri < rows)
    tl.store(Executed + ri, executed, ri < rows)


def solve(tensor, policy, iterations, group=64):
    assert tensor.is_cuda and tensor.is_contiguous() and tensor.numel() % group == 0
    assert tensor.dtype in [torch.float32, torch.float16, torch.bfloat16]
    assert group == 64 and policy in ['fixed', 'group_best_mse', 'group_stop_mse', 'fixed_certified', 'fixed_plateau']
    assert 0 <= iterations <= 20
    rows = tensor.numel() // group
    codes = torch.empty((rows, group), device=tensor.device, dtype=tensor.dtype)
    scale = torch.empty((rows, 1), device=tensor.device, dtype=tensor.dtype)
    zero = torch.empty_like(scale)
    selected = torch.empty((rows, 1), device=tensor.device, dtype=torch.int32)
    executed = torch.empty_like(selected)
    beta, betas = 10., []
    for _ in range(iterations):
        betas.append(1 / beta)
        beta *= 1.01
    _solve[(triton.cdiv(rows, 4),)](tensor, codes, scale, zero, selected, executed,
        rows, GROUP=group, ROWS=4, ITERATIONS=iterations, POLICY=policy,
        enable_fp_fusion=False, num_warps=4)
    return dict(codes=codes, scale=scale, zero=zero, selected_steps=selected, executed_steps=executed)
