import pytest
import torch

from linuxai.config import ModelConfig
from linuxai.cuda_ops import NativeCudaOps, kernel_dll_path
from linuxai.manual_backward import manual_gradients
from linuxai.model import Transformer


class _ReplayOps(NativeCudaOps):
    def __init__(self, masks):
        super().__init__()
        self.masks = masks
        self.index = 0

    def dropout(self, tensor, p, training):
        if (not training) or p == 0.0:
            return tensor
        mask = self.masks[self.index]
        self.index += 1
        return tensor * mask.to(dtype=tensor.dtype)


def _pair(probability: float):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    if kernel_dll_path() is None:
        pytest.skip("native kernel is not built")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(3)
    config = ModelConfig(
        vocab_size=24,
        d_model=16,
        n_heads=2,
        n_encoder_layers=1,
        n_decoder_layers=1,
        d_ff=32,
        dropout=probability,
        max_len=8,
    )
    model = Transformer(config).cuda().train()
    model.set_ops(NativeCudaOps())
    model.dropout_seed = 11
    src = torch.randint(1, config.vocab_size, (2, 5), device="cuda")
    tgt = torch.randint(1, config.vocab_size, (2, 5), device="cuda")
    src[:, -1] = config.pad_id
    tgt[:, -1] = config.pad_id
    return model, src, tgt[:, :-1], tgt[:, 1:]


@pytest.mark.parametrize("probability", [0.0, 0.05, 0.1, 0.2])
def test_manual_dropout_matches_the_stored_mask_reference(probability):
    model, src, tgt_in, tgt_out = _pair(probability)
    masks = []
    loss, grads, logits = manual_gradients(model, src, tgt_in, tgt_out, mask_log=masks)
    assert model.dropout_seed == 11 + len(masks)
    model.dropout_seed = 11
    replay = Transformer(model.config).cuda().train()
    replay.load_state_dict({key: value.detach().clone() for key, value in model.state_dict().items()})
    replay.set_ops(_ReplayOps(masks))
    replay_logits = replay(src, tgt_in)
    replay_loss = torch.nn.functional.cross_entropy(
        replay_logits.reshape(-1, replay_logits.size(-1)), tgt_out.reshape(-1), ignore_index=model.config.pad_id
    )
    assert torch.allclose(logits, replay_logits, rtol=1e-4, atol=1e-4)
    assert loss == pytest.approx(float(replay_loss.detach()), rel=1e-5, abs=1e-5)
    replay_loss.backward()
    assert replay.ops.index == len(masks)
    worst = 0.0
    worst_name = ""
    for name, param in replay.named_parameters():
        diff = float((grads[name] - param.grad).abs().max())
        if diff > worst:
            worst = diff
            worst_name = name
    assert worst < 1e-4, f"{worst_name} max_abs={worst} p={probability}"


def test_dropout_backward_reuses_the_forward_mask_and_eval_draws_none():
    model, src, tgt_in, tgt_out = _pair(0.1)
    first = []
    manual_gradients(model, src, tgt_in, tgt_out, mask_log=first)
    drawn = model.dropout_seed
    model.dropout_seed = 11
    second = []
    _, _, logits = manual_gradients(model, src, tgt_in, tgt_out, backward=False, mask_log=second)
    assert len(first) == len(second) > 0
    for left, right in zip(first, second):
        assert torch.equal(left, right)
    model.eval()
    seed_before = model.dropout_seed
    empty = []
    _, _, eval_logits = manual_gradients(model, src, tgt_in, tgt_out, backward=False, mask_log=empty)
    assert empty == []
    assert model.dropout_seed == seed_before
    assert not torch.allclose(logits, eval_logits)


def test_dropout_finite_difference_uses_the_same_mask():
    model, src, tgt_in, tgt_out = _pair(0.1)
    name = "encoder_layers.0.ff.fc1.weight"
    param = model.get_parameter(name)
    model.dropout_seed = 11
    _, grads, _ = manual_gradients(model, src, tgt_in, tgt_out)
    eps = 1e-3
    flat = param.detach().reshape(-1)
    index = int(flat.abs().argmax())

    def loss_at(delta: float) -> float:
        model.dropout_seed = 11
        with torch.no_grad():
            flat_param = param.reshape(-1)
            flat_param[index] += delta
        loss, _, _ = manual_gradients(model, src, tgt_in, tgt_out, backward=False)
        with torch.no_grad():
            param.reshape(-1)[index] -= delta
        return loss

    numeric = (loss_at(eps) - loss_at(-eps)) / (2 * eps)
    assert numeric == pytest.approx(float(grads[name].reshape(-1)[index]), rel=1e-2, abs=1e-3)


def test_three_dropout_steps_match_a_second_run_with_the_same_seed():
    from linuxai.native_optim import NativeAdamW

    model, src, tgt_in, tgt_out = _pair(0.1)
    other = Transformer(model.config).cuda().train()
    other.load_state_dict({key: value.detach().clone() for key, value in model.state_dict().items()})
    other.set_ops(NativeCudaOps())
    other.dropout_seed = model.dropout_seed
    left = NativeAdamW(model.parameters(), lr=0.01, weight_decay=0.0, ops=model.ops)
    right = NativeAdamW(other.parameters(), lr=0.01, weight_decay=0.0, ops=other.ops)
    for _ in range(3):
        left.zero_grad(set_to_none=True)
        right.zero_grad(set_to_none=True)
        loss_left, grads_left, _ = manual_gradients(model, src, tgt_in, tgt_out)
        loss_right, grads_right, _ = manual_gradients(other, src, tgt_in, tgt_out)
        assert loss_left == pytest.approx(loss_right, rel=1e-5, abs=1e-5)
        for name, param in model.named_parameters():
            param.grad = grads_left[name]
            other.get_parameter(name).grad = grads_right[name]
            assert torch.allclose(grads_left[name], grads_right[name], rtol=1e-4, atol=1e-4)
        left.step()
        right.step()
    for name, param in model.named_parameters():
        assert torch.allclose(param, other.get_parameter(name), rtol=1e-4, atol=1e-4)
    assert model.dropout_seed == other.dropout_seed
