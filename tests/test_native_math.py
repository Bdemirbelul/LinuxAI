import math

import pytest
import torch
import torch.nn.functional as F

from linuxai.cuda_ops import NativeCudaOps, kernel_dll_path
from linuxai.native_kernels import dropout_forward
from linuxai.native_loop import continuation_schedule
from linuxai.native_optim import NativeAdamW, cosine_warmup_lr


def _ops() -> NativeCudaOps:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    if kernel_dll_path() is None:
        pytest.skip("native kernel is not built")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return NativeCudaOps()


def _close(got, ref, rtol, atol, name):
    if not torch.allclose(got, ref, rtol=rtol, atol=atol, equal_nan=True):
        diff = (got.float() - ref.float()).abs()
        raise AssertionError(f"{name} max_abs={float(diff.max())} mean_abs={float(diff.mean())}")


def _finite_difference(fn, value: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    grad = torch.empty_like(value)
    for index in range(value.numel()):
        step = torch.zeros_like(value)
        step.view(-1)[index] = eps
        plus = fn((value + step).detach())
        minus = fn((value - step).detach())
        grad.view(-1)[index] = (plus - minus) / (2 * eps)
    return grad


def test_mul_broadcast_backward_and_odd_shape():
    ops = _ops()
    left = torch.randn(3, 5, 7, device="cuda", requires_grad=True)
    right = torch.randn(7, device="cuda", requires_grad=True)
    tilted = torch.randn(9, 4, device="cuda").t()
    other = torch.randn_like(tilted)
    _close(ops.mul(tilted, other), tilted * other, 1e-6, 1e-6, "strided mul")
    left_ref = left.detach().clone().requires_grad_(True)
    right_ref = right.detach().clone().requires_grad_(True)
    ops.mul(left, right).sum().backward()
    (left_ref * right_ref).sum().backward()
    _close(left.grad, left_ref.grad, 1e-5, 1e-5, "mul left")
    _close(right.grad, right_ref.grad, 1e-5, 1e-5, "mul right")
    analytic = left.grad.detach()
    numeric = _finite_difference(lambda x: ops.mul(x, right.detach()).sum(), left.detach())
    _close(analytic, numeric, 1e-3, 1e-3, "mul finite difference")


def test_mul_rejects_unbroadcastable_shapes():
    ops = _ops()
    with pytest.raises(RuntimeError):
        ops.mul(torch.randn(2, 3, device="cuda"), torch.randn(4, device="cuda"))


def test_reductions_odd_count_empty_and_backward():
    ops = _ops()
    values = torch.randn(10007, device="cuda")
    _close(ops.reduce_sum(values), values.sum(), 1e-4, 1e-3, "sum")
    _close(ops.reduce_max(values), values.amax(), 1e-6, 1e-6, "max")
    empty = torch.empty(0, device="cuda")
    assert float(ops.reduce_sum(empty)) == 0.0
    assert math.isinf(float(ops.reduce_max(empty))) and float(ops.reduce_max(empty)) < 0
    summed = torch.randn(4, 3, device="cuda", requires_grad=True)
    ops.reduce_sum(summed).backward()
    _close(summed.grad, torch.ones_like(summed), 1e-6, 1e-6, "sum grad")
    peaked = torch.tensor([1.0, 3.0, 3.0, -2.0], device="cuda", requires_grad=True)
    ops.reduce_max(peaked).backward()
    _close(peaked.grad, torch.tensor([0.0, 0.5, 0.5, 0.0], device="cuda"), 1e-6, 1e-6, "max tie grad")
    shifted = torch.tensor([1e6, -1e6, 1e6 + 2.0], device="cuda")
    _close(ops.reduce_max(shifted), shifted.amax(), 0, 0, "max large")


def test_masked_softmax_stability_and_backward():
    ops = _ops()
    scores = torch.tensor(
        [[1000.0, 1001.0, 1000.0, -1e20], [0.0, 0.0, 0.0, 0.0], [2.0, -3.0, 0.5, 0.25]],
        device="cuda",
        requires_grad=True,
    )
    keep = torch.tensor(
        [[1, 1, 0, 1], [1, 1, 1, 1], [0, 1, 1, 0]],
        device="cuda",
        dtype=torch.bool,
    )
    ref = scores.detach().clone().requires_grad_(True)
    got = ops.masked_softmax(scores, keep, dim=-1)
    reference = torch.softmax(ref.masked_fill(~keep, float("-inf")), dim=-1)
    _close(got, reference, 1e-5, 1e-5, "masked softmax")
    got.sum().backward()
    reference.sum().backward()
    _close(scores.grad, ref.grad, 1e-4, 1e-5, "masked softmax grad")
    odd = torch.randn(3, 1, 7, device="cuda")
    odd_keep = torch.ones(3, 1, 7, device="cuda", dtype=torch.bool)
    odd_keep[:, :, 2] = False
    _close(ops.masked_softmax(odd, odd_keep, dim=1), torch.softmax(odd.masked_fill(~odd_keep, float("-inf")), dim=1), 1e-5, 1e-5, "odd dim")
    blocked = torch.randn(2, 4, device="cuda")
    dead = torch.zeros(2, 4, device="cuda", dtype=torch.bool)
    assert torch.isnan(ops.masked_softmax(blocked, dead)).all()


def test_dropout_mask_is_deterministic_and_scales():
    ops = _ops()
    values = torch.randn(10000, device="cuda")
    first, first_mask = dropout_forward(values, 0.25, seed=1234, training=True)
    second, second_mask = dropout_forward(values, 0.25, seed=1234, training=True)
    _close(first_mask, second_mask, 0, 0, "dropout seed")
    kept = first_mask != 0
    _close(first[kept], values[kept] / 0.75, 1e-5, 1e-5, "dropout scale")
    assert abs(float((~kept).float().mean()) - 0.25) < 0.02
    grad = torch.randn_like(values)
    _, mask = dropout_forward(values, 0.4, seed=9, training=True)
    from linuxai.native_kernels import dropout_backward

    _close(dropout_backward(grad, mask), grad * mask, 1e-6, 1e-6, "dropout backward")
    assert torch.equal(ops.dropout(values, 0.5, training=False), values)
    with pytest.raises(RuntimeError):
        ops.dropout(values, 1.0, training=True)
    with pytest.raises(RuntimeError):
        ops.dropout(values, -0.1, training=True)


def test_layernorm_odd_width_finite_difference():
    ops = _ops()
    rows = torch.randn(4, 7, device="cuda", requires_grad=True)
    weight = torch.randn(7, device="cuda", requires_grad=True)
    bias = torch.randn(7, device="cuda", requires_grad=True)
    ref_x = rows.detach().clone().requires_grad_(True)
    ref_w = weight.detach().clone().requires_grad_(True)
    ref_b = bias.detach().clone().requires_grad_(True)
    got = ops.layer_norm(rows, weight, bias, 1e-5)
    reference = F.layer_norm(ref_x, (7,), ref_w, ref_b, 1e-5)
    _close(got, reference, 1e-5, 1e-5, "odd layernorm")
    got.sum().backward()
    reference.sum().backward()
    _close(rows.grad, ref_x.grad, 1e-4, 1e-5, "odd layernorm dx")
    numeric = _finite_difference(lambda x: ops.layer_norm(x, weight.detach(), bias.detach(), 1e-5).sum(), rows.detach())
    _close(rows.grad, numeric, 1e-3, 2e-3, "layernorm finite difference")


def test_gelu_finite_difference_and_large_input():
    ops = _ops()
    values = torch.tensor([-4.0, -0.2, 0.0, 0.7, 8.0], device="cuda", requires_grad=True)
    got = ops.gelu(values)
    _close(got, F.gelu(values.detach()), 1e-5, 1e-5, "gelu fd forward")
    got.sum().backward()
    numeric = _finite_difference(lambda x: ops.gelu(x).sum(), values.detach(), eps=1e-3)
    _close(values.grad, numeric, 1e-3, 2e-3, "gelu finite difference")
    assert torch.isfinite(got).all()


def test_cosine_schedule_and_three_adamw_steps():
    ops = _ops()
    assert cosine_warmup_lr(0, 6, 2, 1e-3) == pytest.approx(5e-4)
    assert cosine_warmup_lr(1, 6, 2, 1e-3) == pytest.approx(1e-3)
    assert cosine_warmup_lr(2, 6, 2, 1e-3) == pytest.approx(1e-3)
    assert cosine_warmup_lr(5, 6, 2, 1e-3) < cosine_warmup_lr(3, 6, 2, 1e-3)
    left = torch.nn.Parameter(torch.randn(16, device="cuda"))
    right = torch.nn.Parameter(left.detach().clone())
    gradient = torch.randn(16, device="cuda")
    native = NativeAdamW([left], lr=1e-3, weight_decay=0.0, ops=ops)
    reference = torch.optim.AdamW([right], lr=1e-3, weight_decay=0.0)
    for lr in (1e-3, 5e-4, 2e-4):
        native.lr = lr
        reference.param_groups[0]["lr"] = lr
        left.grad = gradient.clone()
        right.grad = gradient.clone()
        native.step()
        reference.step()
    _close(left, right, 1e-5, 1e-6, "scheduled adamw")
    restored = NativeAdamW([left], ops=ops)
    blob = native.state_dict()
    restored.load_state_dict(blob)
    assert restored.state[id(left)]["step"] == 3


def test_continuation_schedule_keeps_a_finished_budget_and_extends_a_longer_one():
    assert continuation_schedule(1000, 1711, 2, 3422, 0, 0) == (0, 3422, 3422)
    assert continuation_schedule(3422, 1711, 20, 3422, 0, 0) == (3422, 30798, 34220)
    assert continuation_schedule(4000, 1711, 20, 30798, 3422, 34220) == (3422, 30798, 34220)
