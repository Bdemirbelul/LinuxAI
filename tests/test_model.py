import torch

from linuxai.config import ModelConfig
from linuxai.masks import causal_allow, decoder_self_allow
from linuxai.model import Transformer, sequence_cross_entropy
from linuxai.ops import ComputeOps


class CountingOps(ComputeOps):
    def __init__(self) -> None:
        self.calls = 0

    def matmul(self, left, right):
        self.calls += 1
        return torch.matmul(left, right)


def _tiny() -> ModelConfig:
    return ModelConfig(
        vocab_size=50,
        d_model=32,
        n_heads=4,
        n_encoder_layers=1,
        n_decoder_layers=1,
        d_ff=64,
        dropout=0.0,
        max_len=16,
    )


def test_causal_mask_blocks_future_keys():
    mask = causal_allow(4, torch.device("cpu"))
    assert mask.shape == (1, 1, 4, 4)
    assert bool(mask[0, 0, 0, 1]) is False
    assert bool(mask[0, 0, 2, 2]) is True
    assert bool(mask[0, 0, 2, 1]) is True


def test_forward_uses_modular_matmul():
    ops = CountingOps()
    model = Transformer(_tiny(), ops=ops)
    source = torch.randint(1, 50, (2, 6))
    target = torch.randint(1, 50, (2, 5))
    logits = model(source, target)
    assert logits.shape == (2, 5, 50)
    assert ops.calls > 0


def test_decoder_is_causal():
    torch.manual_seed(0)
    model = Transformer(_tiny()).eval()
    source = torch.randint(1, 50, (1, 4))
    left = torch.tensor([[1, 5, 6, 7]])
    right = torch.tensor([[1, 5, 6, 9]])
    out_left = model(source, left)
    out_right = model(source, right)
    assert torch.allclose(out_left[0, 0], out_right[0, 0])
    assert torch.allclose(out_left[0, 1], out_right[0, 1])
    assert torch.allclose(out_left[0, 2], out_right[0, 2])


def test_padding_positions_do_not_change_loss():
    logits = torch.zeros(1, 2, 5)
    logits[0, 0, 1] = 4
    logits[0, 1, 2] = 4
    target = torch.tensor([[1, 0]])
    changed = logits.clone()
    changed[0, 1, 3] = 50
    loss_a = sequence_cross_entropy(logits, target, pad_id=0)
    loss_b = sequence_cross_entropy(changed, target, pad_id=0)
    assert torch.allclose(loss_a, loss_b)


def test_greedy_decode_stops_and_restores_train_mode():
    model = Transformer(_tiny()).train()
    source = torch.randint(1, 50, (2, 4))
    output = model.generate(source, max_len=6, bos_id=1, eos_id=2, pad_id=0)
    assert output.shape[0] == 2
    assert output.shape[1] <= 6
    assert int(output[0, 0]) == 1
    assert model.training


def test_padding_mask_blocks_pad_keys():
    tokens = torch.tensor([[5, 6, 0]])
    mask = decoder_self_allow(tokens, pad_id=0)
    assert bool(mask[0, 0, 0, 2]) is False
    assert bool(mask[0, 0, 1, 0]) is True


def test_set_ops_replaces_kernel():
    model = Transformer(_tiny())
    ops = CountingOps()
    model.set_ops(ops)
    source = torch.randint(1, 50, (1, 4))
    target = torch.randint(1, 50, (1, 3))
    model(source, target)
    assert ops.calls > 0
