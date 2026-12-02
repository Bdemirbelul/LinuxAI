"""Compare two identical native steps started from the same weights."""

import torch

from linuxai.config import ModelConfig
from linuxai.cuda_ops import NativeCudaOps
from linuxai.manual_backward import manual_gradients
from linuxai.model import Transformer
from linuxai.native_allocator import install_native_allocator
from linuxai.native_loop import apply_grads, forbid_autograd
from linuxai.native_optim import NativeAdamW


def step(model, opt, src, tgt):
    opt.zero_grad(set_to_none=True)
    with forbid_autograd():
        _loss, grads, _logits = manual_gradients(model, src, tgt[:, :-1], tgt[:, 1:])
        apply_grads(model, grads, 1.0)
        model.ops.clip_grad_norm(model.parameters(), 1.0)
        opt.step()


def main():
    install_native_allocator()
    torch.manual_seed(0)
    from linuxai.tokenizer import CommandTokenizer
    from memorize_native import batch_from, select_rows

    tokenizer = CommandTokenizer.load("data/tokenizer.json")
    rows = select_rows(tokenizer)
    config = ModelConfig(
        vocab_size=tokenizer.vocab_size, pad_id=tokenizer.pad_id, bos_id=tokenizer.bos_id, eos_id=tokenizer.eos_id,
        d_model=64, n_heads=4, n_encoder_layers=2, n_decoder_layers=2, d_ff=128, dropout=0.0, max_len=48,
    )
    left = Transformer(config).cuda().train()
    ops = NativeCudaOps()
    left.set_ops(ops)
    source, target = batch_from(rows, tokenizer, "cuda")
    source, target = source.cuda(), target.cuda()
    opt = NativeAdamW(left.parameters(), lr=0.01, weight_decay=0.0, ops=ops)
    for _ in range(2):
        step(left, opt, source, target)
    snapshot_model = {key: value.detach().cpu().clone() for key, value in left.state_dict().items()}
    snapshot_opt = opt.state_dict()
    for _ in range(2):
        step(left, opt, source, target)
    live = {key: value.detach().cpu().clone() for key, value in left.state_dict().items()}
    noise = torch.empty(4_000_000, device="cuda")
    noise.fill_(1)
    del noise
    right = Transformer(config).cuda().train()
    right.set_ops(ops)
    right.load_state_dict(snapshot_model)
    right_opt = NativeAdamW(right.parameters(), lr=0.01, weight_decay=0.0, ops=ops)
    right_opt.load_state_dict(snapshot_opt)
    for _ in range(2):
        step(right, right_opt, source, target)
    worst = 0.0
    name = ""
    for key, value in right.state_dict().items():
        diff = float((value.cpu() - live[key]).abs().max())
        if diff > worst:
            worst = diff
            name = key
    print({"worst": worst, "name": name})


if __name__ == "__main__":
    main()
