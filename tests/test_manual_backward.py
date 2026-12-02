import pytest
import torch

from linuxai.config import ModelConfig
from linuxai.cuda_ops import NativeCudaOps, kernel_dll_path
from linuxai.manual_backward import manual_gradients, run_learning_probe
from linuxai.model import Transformer
from linuxai.paths import METRICS_DIR


def _model():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    if kernel_dll_path() is None:
        pytest.skip("native kernel is not built")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(3)
    config = ModelConfig(vocab_size=24, d_model=16, n_heads=2, n_encoder_layers=1, n_decoder_layers=1, d_ff=32, dropout=0.0, max_len=8)
    model = Transformer(config).cuda().train()
    model.set_ops(NativeCudaOps())
    src = torch.randint(1, config.vocab_size, (2, 5), device="cuda")
    tgt = torch.randint(1, config.vocab_size, (2, 5), device="cuda")
    src[:, -1] = config.pad_id
    tgt[:, -1] = config.pad_id
    return model, src, tgt[:, :-1], tgt[:, 1:]


def _worst(grads, model):
    worst_name = ""
    worst = 0.0
    for name, param in model.named_parameters():
        diff = float((grads[name] - param.grad).abs().max())
        if diff > worst:
            worst = diff
            worst_name = name
    return worst_name, worst


def test_manual_loss_and_grads_match_native_autograd():
    model, src, tgt_in, tgt_out = _model()
    loss, grads, logits = manual_gradients(model, src, tgt_in, tgt_out)
    with torch.no_grad():
        reference_logits = model(src, tgt_in)
        reference_loss = model.ops.cross_entropy(reference_logits, tgt_out, model.config.pad_id)
    assert torch.allclose(logits, reference_logits, rtol=1e-4, atol=1e-4)
    assert loss == pytest.approx(float(reference_loss), rel=1e-5, abs=1e-5)
    model.zero_grad(set_to_none=True)
    logits = model(src, tgt_in)
    autograd_loss = model.ops.cross_entropy(logits, tgt_out, model.config.pad_id)
    autograd_loss.backward()
    name, worst = _worst(grads, model)
    assert worst < 1e-4, f"{name} max_abs={worst}"
    for param in model.parameters():
        assert torch.isfinite(param.grad).all()


def test_manual_grads_match_pytorch_reference():
    model, src, tgt_in, tgt_out = _model()
    _, native_grads, _logits = manual_gradients(model, src, tgt_in, tgt_out)
    reference = Transformer(model.config).cuda().train()
    reference.load_state_dict({key: value.detach().clone() for key, value in model.state_dict().items()})
    logits = reference(src, tgt_in)
    torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1), ignore_index=model.config.pad_id).backward()
    worst = 0.0
    worst_name = ""
    for name, param in reference.named_parameters():
        diff = float((native_grads[name] - param.grad).abs().max())
        if diff > worst:
            worst = diff
            worst_name = name
    assert worst < 5e-3, f"{worst_name} max_abs={worst}"


def test_one_parameter_matches_finite_difference():
    model, src, tgt_in, tgt_out = _model()
    _, grads, _logits = manual_gradients(model, src, tgt_in, tgt_out)
    name = "encoder_layers.0.ff.fc1.weight"
    param = model.get_parameter(name)
    eps = 1e-3
    index = (0, 0)
    with torch.no_grad():
        param[index] += eps
        plus, _grads, _logits = manual_gradients(model, src, tgt_in, tgt_out)
        param[index] -= 2 * eps
        minus, _grads, _logits = manual_gradients(model, src, tgt_in, tgt_out)
        param[index] += eps
    numeric = (plus - minus) / (2 * eps)
    assert numeric == pytest.approx(float(grads[name][index]), rel=1e-2, abs=1e-3)


def test_parameter_families_and_position_match_finite_difference():
    model, src, tgt_in, tgt_out = _model()
    _, grads, _logits = manual_gradients(model, src, tgt_in, tgt_out)
    names = [
        "embed.weight",
        "encoder_layers.0.self_attn.q_proj.weight",
        "encoder_layers.0.self_attn.k_proj.weight",
        "encoder_layers.0.self_attn.v_proj.weight",
        "encoder_layers.0.self_attn.out_proj.weight",
        "encoder_layers.0.ff.fc1.weight",
        "encoder_layers.0.ff.fc2.bias",
        "encoder_layers.0.norm1.weight",
        "encoder_layers.0.norm2.bias",
        "decoder_layers.0.cross_attn.q_proj.weight",
        "decoder_norm.weight",
    ]
    eps = 1e-3
    for name in names:
        param = model.get_parameter(name)
        index = (0, 0) if param.ndim == 2 else (0,)
        with torch.no_grad():
            param[index] += eps
            plus, _grads, _logits = manual_gradients(model, src, tgt_in, tgt_out)
            param[index] -= 2 * eps
            minus, _grads, _logits = manual_gradients(model, src, tgt_in, tgt_out)
            param[index] += eps
        numeric = (plus - minus) / (2 * eps)
        assert numeric == pytest.approx(float(grads[name][index]), rel=1e-2, abs=1e-3), name
    pe = model.position.pe
    with torch.no_grad():
        pe[0, 0, 0] += eps
        plus, _grads, _logits = manual_gradients(model, src, tgt_in, tgt_out)
        pe[0, 0, 0] -= 2 * eps
        minus, _grads, _logits = manual_gradients(model, src, tgt_in, tgt_out)
        pe[0, 0, 0] += eps
    numeric = (plus - minus) / (2 * eps)
    assert numeric == pytest.approx(float(grads["position.pe"][0, 0, 0]), rel=2e-2, abs=2e-3)


def test_odd_width_manual_grads_match_native_autograd():
    if not torch.cuda.is_available() or kernel_dll_path() is None:
        pytest.skip("native CUDA kernel is not available")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(5)
    config = ModelConfig(vocab_size=18, d_model=12, n_heads=3, n_encoder_layers=1, n_decoder_layers=1, d_ff=18, dropout=0.0, max_len=6)
    model = Transformer(config).cuda().train()
    model.set_ops(NativeCudaOps())
    src = torch.randint(1, config.vocab_size, (2, 5), device="cuda")
    tgt = torch.randint(1, config.vocab_size, (2, 4), device="cuda")
    src[:, -1] = config.pad_id
    _, grads, logits = manual_gradients(model, src, tgt[:, :-1], tgt[:, 1:])
    model.zero_grad(set_to_none=True)
    autograd_loss = model.ops.cross_entropy(model(src, tgt[:, :-1]), tgt[:, 1:], config.pad_id)
    autograd_loss.backward()
    name, worst = _worst(grads, model)
    assert worst < 1e-4, f"{name} max_abs={worst}"
    assert torch.isfinite(logits).all()


def test_controlled_learning_probe(tmp_path):
    if not torch.cuda.is_available() or kernel_dll_path() is None:
        pytest.skip("native CUDA kernel is not available")
    report = run_learning_probe(METRICS_DIR / "native_manual_learn.json", steps=12)
    assert report["grads_finite"]
    assert report["parameters_changed"]
    assert report["native_loss_decreased"], report["native_losses"]
    assert report["reference_loss_decreased"], report["reference_losses"]
    assert report["checkpoint_recovery_max_abs"] < 1e-4
    assert all(map(lambda value: value == value, report["native_losses"]))
