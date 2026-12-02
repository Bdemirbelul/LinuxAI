import json
import subprocess
import sys

import pytest
import torch

from linuxai.config import ModelConfig
from linuxai.cuda_ops import NativeCudaOps, kernel_dll_path
from linuxai.manual_backward import manual_gradients
from linuxai.model import Transformer
from linuxai.native_loop import apply_grads, forbid_autograd, scheduled_lr
from linuxai.native_optim import NativeAdamW
from linuxai.paths import ROOT


def _ready():
    if not torch.cuda.is_available() or kernel_dll_path() is None:
        pytest.skip("native CUDA kernel is not available")
    torch.backends.cuda.matmul.allow_tf32 = False


def test_native_step_rejects_autograd_and_still_runs():
    _ready()
    torch.manual_seed(1)
    config = ModelConfig(vocab_size=20, d_model=16, n_heads=2, n_encoder_layers=1, n_decoder_layers=1, d_ff=32, dropout=0.0, max_len=6)
    model = Transformer(config).cuda().train()
    ops = NativeCudaOps()
    model.set_ops(ops)
    opt = NativeAdamW(model.parameters(), lr=1e-3, weight_decay=0.0, ops=ops)
    src = torch.randint(1, 20, (2, 4), device="cuda")
    tgt = torch.randint(1, 20, (2, 4), device="cuda")
    before = {name: value.detach().clone() for name, value in model.named_parameters()}
    opt.zero_grad(set_to_none=True)
    with forbid_autograd():
        loss, grads, _logits = manual_gradients(model, src, tgt[:, :-1], tgt[:, 1:])
        apply_grads(model, grads, 1.0)
        ops.clip_grad_norm(model.parameters(), 1.0)
        opt.step()
    assert loss == loss
    assert any(float((value.detach() - before[name]).abs().max()) > 0 for name, value in model.named_parameters())
    with forbid_autograd():
        with pytest.raises(RuntimeError, match="autograd"):
            torch.tensor(1.0, device="cuda", requires_grad=True).backward()


def test_three_native_steps_stay_near_the_reference():
    _ready()
    torch.manual_seed(4)
    config = ModelConfig(vocab_size=20, d_model=16, n_heads=2, n_encoder_layers=1, n_decoder_layers=1, d_ff=32, dropout=0.0, max_len=6)
    native = Transformer(config).cuda().train()
    ops = NativeCudaOps()
    native.set_ops(ops)
    reference = Transformer(config).cuda().train()
    reference.load_state_dict({key: value.detach().clone() for key, value in native.state_dict().items()})
    src = torch.randint(1, 20, (2, 4), device="cuda")
    tgt = torch.randint(1, 20, (2, 4), device="cuda")
    tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]
    native_opt = NativeAdamW(native.parameters(), lr=1e-3, weight_decay=0.0, ops=ops)
    ref_opt = torch.optim.AdamW(reference.parameters(), lr=1e-3, weight_decay=0.0)
    for step in range(3):
        native_opt.lr = scheduled_lr(step, 3, 1, 1e-3)
        ref_opt.param_groups[0]["lr"] = native_opt.lr
        native_opt.zero_grad(set_to_none=True)
        with forbid_autograd():
            _loss, grads, _logits = manual_gradients(native, src, tgt_in, tgt_out)
            apply_grads(native, grads, 1.0)
            ops.clip_grad_norm(native.parameters(), 1.0)
            native_opt.step()
        ref_opt.zero_grad(set_to_none=True)
        logits = reference(src, tgt_in)
        loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1), ignore_index=0)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
        ref_opt.step()
    worst = 0.0
    worst_name = ""
    for name, param in reference.named_parameters():
        diff = float((native.get_parameter(name).detach() - param.detach()).abs().max())
        if diff > worst:
            worst = diff
            worst_name = name
    assert worst < 5e-3, f"{worst_name} max_abs={worst}"


def test_native_allocator_owns_a_training_step():
    _ready()
    completed = subprocess.run(
        [sys.executable, "-m", "linuxai.native_alloc_check"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if completed.returncode != 0:
        raise AssertionError(completed.stdout + "\n" + completed.stderr)
    report = json.loads(completed.stdout.strip().splitlines()[-1])
    assert report["errors"] == 0
    assert report["alloc_calls"] > 0
    assert report["reserved_stable"], report["reserved"]
    assert report["live_stable"], report["live"]
