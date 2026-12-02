import math

import pytest
import torch
import torch.nn.functional as F

from linuxai.config import ModelConfig
from linuxai.cuda_ops import NativeCudaOps, kernel_dll_path
from linuxai.model import Transformer
from linuxai.native_optim import NativeAdamW


def _ops() -> NativeCudaOps:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    if kernel_dll_path() is None:
        pytest.skip("native kernel is not built")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return NativeCudaOps()


def _close(got, ref, rtol, atol, name):
    if torch.isnan(ref).all():
        assert torch.isnan(got).all(), name
        return
    if not torch.allclose(got, ref, rtol=rtol, atol=atol, equal_nan=True):
        diff = (got.float() - ref.float()).abs()
        raise AssertionError(f"{name} max_abs={float(diff.max())} mean_abs={float(diff.mean())}")


def test_add_bias_and_backward():
    ops = _ops()
    left = torch.randn(4, 6, device="cuda", requires_grad=True)
    bias = torch.randn(6, device="cuda", requires_grad=True)
    left_ref = left.detach().clone().requires_grad_(True)
    bias_ref = bias.detach().clone().requires_grad_(True)
    ops.add(left, bias).sum().backward()
    (left_ref + bias_ref).sum().backward()
    _close(left.grad, left_ref.grad, 1e-5, 1e-5, "add left grad")
    _close(bias.grad, bias_ref.grad, 1e-5, 1e-5, "add bias grad")


def test_add_empty():
    ops = _ops()
    left = torch.empty(0, 4, device="cuda")
    right = torch.empty(0, 4, device="cuda")
    assert ops.add(left, right).shape == (0, 4)


def test_gelu_and_backward():
    ops = _ops()
    values = torch.tensor([-2.0, -0.5, 0.0, 0.3, 1.5], device="cuda", requires_grad=True)
    ref = values.detach().clone().requires_grad_(True)
    got = ops.gelu(values)
    _close(got, F.gelu(ref), 1e-5, 1e-5, "gelu")
    got.sum().backward()
    F.gelu(ref).sum().backward()
    _close(values.grad, ref.grad, 1e-5, 1e-5, "gelu grad")


def test_softmax_masked_and_backward():
    ops = _ops()
    scores = torch.randn(2, 3, 5, device="cuda", requires_grad=True)
    keep = torch.ones(2, 3, 5, device="cuda", dtype=torch.bool)
    keep[:, :, -1] = False
    ref = scores.detach().clone().requires_grad_(True)
    got = ops.softmax(ops.masked_fill_kept(scores, keep, -1.0e9), dim=-1)
    reference = torch.softmax(ref.masked_fill(~keep, -1.0e9), dim=-1)
    _close(got, reference, 1e-5, 1e-5, "softmax")
    got.sum().backward()
    reference.sum().backward()
    _close(scores.grad, ref.grad, 1e-4, 1e-5, "softmax grad")


def test_softmax_single_column():
    ops = _ops()
    values = torch.randn(4, 1, device="cuda")
    _close(ops.softmax(values), torch.softmax(values, dim=-1), 1e-6, 1e-6, "softmax k=1")


def test_layernorm_and_backward():
    ops = _ops()
    rows = torch.randn(5, 8, device="cuda", requires_grad=True)
    weight = torch.randn(8, device="cuda", requires_grad=True)
    bias = torch.randn(8, device="cuda", requires_grad=True)
    ref_x = rows.detach().clone().requires_grad_(True)
    ref_w = weight.detach().clone().requires_grad_(True)
    ref_b = bias.detach().clone().requires_grad_(True)
    got = ops.layer_norm(rows, weight, bias, 1e-5)
    reference = F.layer_norm(ref_x, (8,), ref_w, ref_b, 1e-5)
    _close(got, reference, 1e-5, 1e-5, "layernorm")
    got.sum().backward()
    reference.sum().backward()
    _close(rows.grad, ref_x.grad, 1e-4, 1e-5, "layernorm dx")
    _close(weight.grad, ref_w.grad, 1e-4, 1e-5, "layernorm dw")
    _close(bias.grad, ref_b.grad, 1e-4, 1e-5, "layernorm db")


def test_layernorm_zero_variance():
    ops = _ops()
    rows = torch.ones(3, 4, device="cuda")
    weight = torch.ones(4, device="cuda")
    bias = torch.zeros(4, device="cuda")
    _close(ops.layer_norm(rows, weight, bias, 1e-5), F.layer_norm(rows, (4,), weight, bias, 1e-5), 1e-5, 1e-5, "layernorm constant")


def test_embedding_padding_gradient():
    ops = _ops()
    weight = torch.randn(6, 4, device="cuda", requires_grad=True)
    tokens = torch.tensor([[1, 0, 2], [0, 3, 3]], device="cuda")
    ref = weight.detach().clone().requires_grad_(True)
    ops.embedding(tokens, weight, 0).sum().backward()
    F.embedding(tokens, ref, padding_idx=0).sum().backward()
    assert float(weight.grad[0].abs().sum()) == 0.0
    _close(weight.grad, ref.grad, 1e-5, 1e-5, "embedding grad")


def test_cross_entropy_ignore_and_backward():
    ops = _ops()
    logits = torch.randn(4, 7, device="cuda", requires_grad=True)
    target = torch.tensor([1, 0, 3, 2], device="cuda")
    ref = logits.detach().clone().requires_grad_(True)
    got = ops.cross_entropy(logits, target, 0)
    reference = F.cross_entropy(ref, target, ignore_index=0)
    _close(got, reference, 1e-5, 1e-5, "cross entropy")
    got.backward()
    reference.backward()
    _close(logits.grad, ref.grad, 1e-5, 1e-5, "cross entropy grad")


def test_cross_entropy_all_ignored_is_nan():
    ops = _ops()
    logits = torch.randn(3, 4, device="cuda")
    target = torch.full((3,), -100, device="cuda", dtype=torch.long)
    got = ops.cross_entropy(logits, target, -100)
    reference = F.cross_entropy(logits, target, ignore_index=-100)
    assert torch.isnan(got) and torch.isnan(reference)


def test_adamw_matches_pytorch_and_resumes():
    ops = _ops()
    left = torch.nn.Parameter(torch.randn(40, device="cuda"))
    right = torch.nn.Parameter(left.detach().clone())
    gradient = torch.randn(40, device="cuda")
    left.grad = gradient.clone()
    right.grad = gradient.clone()
    native = NativeAdamW([left], lr=1e-3, weight_decay=0.01, ops=ops)
    reference = torch.optim.AdamW([right], lr=1e-3, weight_decay=0.01)
    native.step()
    reference.step()
    _close(left, right, 1e-5, 1e-6, "adamw step")
    resumed = NativeAdamW([left], lr=1e-3, weight_decay=0.01, ops=ops)
    resumed.load_state_dict(native.state_dict())
    continued = NativeAdamW([right], lr=1e-3, weight_decay=0.01, ops=ops)
    continued.load_state_dict(
        {
            "lr": 1e-3,
            "betas": (0.9, 0.999),
            "eps": 1e-8,
            "weight_decay": 0.01,
            "param_states": [
                {
                    "step": 1,
                    "exp_avg": reference.state[right]["exp_avg"].detach().cpu().clone(),
                    "exp_avg_sq": reference.state[right]["exp_avg_sq"].detach().cpu().clone(),
                }
            ],
        }
    )
    left.grad = gradient
    right.grad = gradient
    resumed.step()
    continued.step()
    _close(left, right, 1e-5, 1e-6, "adamw resume")


def test_clip_and_accumulate():
    ops = _ops()
    parameter = torch.nn.Parameter(torch.randn(64, device="cuda"))
    parameter.grad = torch.randn(64, device="cuda") * 8
    other = torch.nn.Parameter(parameter.detach().clone())
    other.grad = parameter.grad.detach().clone()
    ops.clip_grad_norm([parameter], 1.0)
    torch.nn.utils.clip_grad_norm_([other], 1.0)
    _close(parameter.grad, other.grad, 1e-4, 1e-5, "clip")
    base = torch.randn(16, device="cuda")
    extra = torch.randn(16, device="cuda")
    acc = base.clone()
    ops.accumulate_(acc, extra)
    _close(acc, base + extra, 1e-6, 1e-6, "accumulate")


def test_native_forward_matches_reference_model():
    ops = _ops()
    torch.manual_seed(2)
    config = ModelConfig(vocab_size=40, d_model=32, n_heads=4, n_encoder_layers=1, n_decoder_layers=1, d_ff=64, dropout=0.0, max_len=8)
    model = Transformer(config).cuda().eval()
    source = torch.randint(1, 40, (2, 5), device="cuda")
    target = torch.randint(1, 40, (2, 4), device="cuda")
    with torch.no_grad():
        reference = model(source, target)
        model.set_ops(ops)
        native = model(source, target)
    _close(native, reference, 1e-4, 1e-4, "native model")


def test_tiny_overfit_loss_decreases():
    ops = _ops()
    torch.manual_seed(0)
    config = ModelConfig(vocab_size=30, d_model=32, n_heads=4, n_encoder_layers=1, n_decoder_layers=1, d_ff=64, dropout=0.0, max_len=8)
    model = Transformer(config).cuda().train()
    model.set_ops(ops)
    optimizer = NativeAdamW(model.parameters(), lr=0.02, weight_decay=0.0, ops=ops)
    source = torch.randint(1, 30, (8, 5), device="cuda")
    target = torch.randint(1, 30, (8, 5), device="cuda")
    losses = []
    for _ in range(25):
        optimizer.zero_grad(set_to_none=True)
        logits = model(source, target[:, :-1])
        loss = model.ops.cross_entropy(logits, target[:, 1:], 0)
        loss.backward()
        model.ops.clip_grad_norm(list(model.parameters()), 1.0)
        optimizer.step()
        losses.append(float(loss.detach().item()))
    assert math.isfinite(losses[0]) and math.isfinite(losses[-1])
    assert losses[-1] < losses[0], losses
