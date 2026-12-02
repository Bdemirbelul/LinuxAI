import pytest
import torch

from linuxai.config import ModelConfig
from linuxai.cuda_ops import NativeCudaOps, kernel_dll_path
from linuxai.model import Transformer


def _require_native() -> NativeCudaOps:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    if kernel_dll_path() is None:
        pytest.skip("native kernel is not built")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return NativeCudaOps()


def test_square_matches_pytorch():
    ops = _require_native()
    left = torch.randn(64, 32, device="cuda")
    right = torch.randn(32, 48, device="cuda")
    got = ops.matmul(left, right)
    ref = torch.matmul(left, right)
    assert torch.allclose(got, ref, rtol=1e-4, atol=1e-4)


def test_batched_and_broadcast_matches_pytorch():
    ops = _require_native()
    left = torch.randn(2, 4, 16, 32, device="cuda")
    right = torch.randn(32, 18, device="cuda")
    got = ops.matmul(left, right)
    ref = torch.matmul(left, right)
    assert got.shape == ref.shape
    assert torch.allclose(got, ref, rtol=1e-4, atol=1e-4)


def test_transposed_operands_match_pytorch():
    ops = _require_native()
    left = torch.randn(24, 40, device="cuda").transpose(0, 1)
    right = torch.randn(16, 24, device="cuda").transpose(0, 1)
    assert not left.is_contiguous()
    assert not right.is_contiguous()
    got = ops.matmul(left, right)
    ref = torch.matmul(left, right)
    assert torch.allclose(got, ref, rtol=1e-4, atol=1e-4)


def test_vector_products_match_pytorch():
    ops = _require_native()
    vector = torch.randn(12, device="cuda")
    other = torch.randn(12, device="cuda")
    matrix = torch.randn(12, 7, device="cuda")
    wide = torch.randn(5, 12, device="cuda")
    pairs = [
        (vector, other),
        (vector, matrix),
        (wide, vector),
        (torch.randn(3, 12, device="cuda"), vector),
    ]
    for left, right in pairs:
        got = ops.matmul(left, right)
        ref = torch.matmul(left, right)
        assert got.shape == ref.shape
        assert torch.allclose(got, ref, rtol=1e-4, atol=1e-4)


def test_bfloat16_matches_pytorch():
    ops = _require_native()
    left = torch.randn(8, 64, 256, device="cuda", dtype=torch.bfloat16)
    right = torch.randn(256, 128, device="cuda", dtype=torch.bfloat16)
    got = ops.matmul(left, right)
    ref = torch.matmul(left, right)
    assert got.dtype == torch.bfloat16
    assert torch.allclose(got.float(), ref.float(), rtol=2e-2, atol=2e-2)


def test_backward_matches_pytorch():
    ops = _require_native()
    left = torch.randn(2, 6, 8, device="cuda", requires_grad=True)
    right = torch.randn(1, 8, 5, device="cuda", requires_grad=True)
    left_ref = left.detach().clone().requires_grad_(True)
    right_ref = right.detach().clone().requires_grad_(True)
    ops.matmul(left, right).sum().backward()
    torch.matmul(left_ref, right_ref).sum().backward()
    assert torch.allclose(left.grad, left_ref.grad, rtol=1e-4, atol=1e-4)
    assert torch.allclose(right.grad, right_ref.grad, rtol=1e-4, atol=1e-4)


def test_model_forward_matches_pytorch():
    ops = _require_native()
    torch.manual_seed(0)
    config = ModelConfig(
        vocab_size=50,
        d_model=32,
        n_heads=4,
        n_encoder_layers=2,
        n_decoder_layers=2,
        d_ff=64,
        dropout=0.0,
        max_len=16,
    )
    model = Transformer(config).cuda().eval()
    source = torch.randint(1, 50, (2, 6), device="cuda")
    target = torch.randint(1, 50, (2, 5), device="cuda")
    with torch.no_grad():
        reference = model(source, target)
        model.set_ops(ops)
        native = model(source, target)
    assert native.shape == reference.shape
    assert torch.allclose(native, reference, rtol=1e-4, atol=1e-4)


def test_real_width_forward_matches_pytorch():
    ops = _require_native()
    torch.manual_seed(1)
    config = ModelConfig(
        vocab_size=128,
        d_model=256,
        n_heads=8,
        n_encoder_layers=1,
        n_decoder_layers=1,
        d_ff=1024,
        dropout=0.0,
        max_len=32,
    )
    model = Transformer(config).cuda().eval()
    source = torch.randint(1, 128, (2, 16), device="cuda")
    target = torch.randint(1, 128, (2, 12), device="cuda")
    with torch.no_grad():
        reference = model(source, target)
        model.set_ops(ops)
        native = model(source, target)
    assert torch.allclose(native, reference, rtol=1e-3, atol=1e-3)


def test_project_shapes_match_pytorch():
    ops = _require_native()
    hidden = torch.randn(4, 16, 256, device="cuda")
    weight = torch.randn(1024, 256, device="cuda")
    query = torch.randn(4, 8, 16, 32, device="cuda")
    key = torch.randn(4, 8, 16, 32, device="cuda")
    got_ff = ops.matmul(hidden, weight.transpose(0, 1))
    ref_ff = torch.matmul(hidden, weight.transpose(0, 1))
    got_scores = ops.matmul(query, key.transpose(-2, -1))
    ref_scores = torch.matmul(query, key.transpose(-2, -1))
    assert torch.allclose(got_ff, ref_ff, rtol=1e-4, atol=1e-4)
    assert torch.allclose(got_scores, ref_scores, rtol=1e-4, atol=1e-4)
