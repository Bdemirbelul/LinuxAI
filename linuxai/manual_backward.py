"""Backward schedule that calls native kernels directly.

Dropout draws one mask in the forward pass, stores it on the tape, and multiplies
by that same mask in the backward pass. The mask already contains the inverted
scale ``1/(1-p)``. Evaluation and probability 0 skip the draw. PyTorch autograd
is not used to order these gradients. When the process has installed
``linuxai.native_allocator``, the tensors created here are views over that
allocator. Otherwise they use the PyTorch caching allocator.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from linuxai.config import ModelConfig
from linuxai.cuda_ops import NativeCudaOps, _native_matmul
from linuxai.masks import decoder_self_allow, key_padding_allow
from linuxai.model import Transformer
from linuxai.native_kernels import (
    add_inplace,
    broadcast_add,
    cross_entropy_backward,
    cross_entropy_forward,
    embedding,
    embedding_backward,
    fill,
    dropout_backward,
    dropout_forward,
    gelu,
    gelu_backward,
    layernorm,
    layernorm_backward,
    masked_softmax_last,
    scale,
    softmax_backward,
    softmax_last,
    sum_columns,
)
from linuxai.native_optim import NativeAdamW


def _mm(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return _native_matmul(left, right)


def _rows_sum(matrix: torch.Tensor) -> torch.Tensor:
    flat = matrix.reshape(-1, matrix.shape[-1]).contiguous()
    out = torch.empty(flat.shape[1], device=flat.device, dtype=torch.float32)
    sum_columns(flat, out)
    return out


def _split(x: torch.Tensor, heads: int) -> torch.Tensor:
    batch, time, width = x.shape
    return x.view(batch, time, heads, width // heads).transpose(1, 2)


def _merge(x: torch.Tensor) -> torch.Tensor:
    batch, heads, time, width = x.shape
    return x.transpose(1, 2).contiguous().view(batch, time, heads * width)


def _zero(tensor: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(tensor)
    if out.is_cuda and out.dtype == torch.float32 and out.is_contiguous() and out.numel():
        fill(out, 0.0)
        return out
    out.zero_()
    return out


def _acc(grads: dict[str, torch.Tensor], name: str, grad: torch.Tensor) -> None:
    dest = grads[name]
    src = grad if grad.shape == dest.shape else grad.reshape(dest.shape)
    if dest.is_cuda and src.is_cuda and dest.dtype == torch.float32 and dest.is_contiguous() and src.is_contiguous():
        add_inplace(dest, src)
        return
    dest.add_(src)


def _sum_batch(tensor: torch.Tensor) -> torch.Tensor:
    batch = tensor.shape[0]
    reduced = _rows_sum(tensor.reshape(batch, -1))
    return reduced.reshape(1, *tensor.shape[1:])


def _bwd_linear(prefix, x, weight, bias, grad_y, grads):
    grad_x = _mm(grad_y, weight)
    gy = grad_y.reshape(-1, weight.shape[0])
    xx = x.reshape(-1, weight.shape[1])
    _acc(grads, prefix + ".weight", _mm(gy.transpose(0, 1), xx))
    if bias is not None:
        _acc(grads, prefix + ".bias", _rows_sum(gy))
    return grad_x


def _bwd_ln(grad, x, weight, mean, rstd):
    flat = x.reshape(-1, x.shape[-1]).contiguous()
    grad_x, grad_w, grad_b = layernorm_backward(grad, flat, weight, mean, rstd)
    return grad_x.reshape(x.shape), grad_w, grad_b


def _fwd_linear(x, weight, bias):
    y = _mm(x, weight.transpose(0, 1))
    if bias is not None:
        y = broadcast_add(y, bias)
    return y


def _apply_dropout(tensor, probability, training, seeds, mask_log):
    if (not training) or probability == 0.0:
        return tensor, None
    seed = int(seeds[0]) & 0xFFFFFFFF
    seeds[0] = (seed + 1) & 0xFFFFFFFF
    dropped, mask = dropout_forward(tensor, float(probability), seed, True)
    if mask_log is not None:
        mask_log.append(mask)
    return dropped, mask


def _replay_dropout(grad, mask):
    if mask is None:
        return grad
    return dropout_backward(grad, mask)


def _fwd_mha(module, query, key, value, allow, training, seeds, mask_log):
    q_lin = _fwd_linear(query, module.q_proj.weight, module.q_proj.bias)
    k_lin = _fwd_linear(key, module.k_proj.weight, module.k_proj.bias)
    v_lin = _fwd_linear(value, module.v_proj.weight, module.v_proj.bias)
    q = _split(q_lin, module.n_heads)
    k = _split(k_lin, module.n_heads)
    v = _split(v_lin, module.n_heads)
    scores = scale(_mm(q, k.transpose(-2, -1)), module.scale)
    raw_probs = masked_softmax_last(scores, allow) if allow is not None else softmax_last(scores)
    probs, prob_mask = _apply_dropout(raw_probs, module.dropout_p, training, seeds, mask_log)
    mixed = _mm(probs, v)
    merged = _merge(mixed)
    out = _fwd_linear(merged, module.out_proj.weight, module.out_proj.bias)
    return out, {
        "q_in": query,
        "k_in": key,
        "v_in": value,
        "q": q,
        "k": k,
        "v": v,
        "raw_probs": raw_probs,
        "probs": probs,
        "prob_mask": prob_mask,
        "merged": merged,
    }


def _bwd_mha(module, prefix, saved, grad_out, grads):
    grad_merged = _bwd_linear(prefix + ".out_proj", saved["merged"], module.out_proj.weight, module.out_proj.bias, grad_out, grads)
    grad_mixed = _split(grad_merged, module.n_heads)
    probs = saved["probs"]
    grad_probs = _mm(grad_mixed, saved["v"].transpose(-2, -1))
    grad_v = _mm(probs.transpose(-2, -1), grad_mixed)
    grad_probs = _replay_dropout(grad_probs, saved["prob_mask"])
    grad_scores = scale(softmax_backward(saved["raw_probs"], grad_probs), module.scale)
    grad_q = _merge(_mm(grad_scores, saved["k"]))
    grad_k = _merge(_mm(grad_scores.transpose(-2, -1), saved["q"]))
    grad_v_lin = _merge(grad_v)
    grad_q_in = _bwd_linear(prefix + ".q_proj", saved["q_in"], module.q_proj.weight, module.q_proj.bias, grad_q, grads)
    grad_k_in = _bwd_linear(prefix + ".k_proj", saved["k_in"], module.k_proj.weight, module.k_proj.bias, grad_k, grads)
    grad_v_in = _bwd_linear(prefix + ".v_proj", saved["v_in"], module.v_proj.weight, module.v_proj.bias, grad_v_lin, grads)
    return grad_q_in, grad_k_in, grad_v_in


def _fwd_ff(module, x, training, seeds, mask_log):
    hidden = _fwd_linear(x, module.fc1.weight, module.fc1.bias)
    activated = gelu(hidden)
    dropped, drop_mask = _apply_dropout(activated, module.dropout_p, training, seeds, mask_log)
    out = _fwd_linear(dropped, module.fc2.weight, module.fc2.bias)
    return out, {"x": x, "hidden": hidden, "activated": dropped, "drop_mask": drop_mask}


def _bwd_ff(module, prefix, saved, grad_out, grads):
    grad_dropped = _bwd_linear(prefix + ".fc2", saved["activated"], module.fc2.weight, module.fc2.bias, grad_out, grads)
    grad_activated = _replay_dropout(grad_dropped, saved["drop_mask"])
    grad_hidden = gelu_backward(saved["hidden"], grad_activated)
    return _bwd_linear(prefix + ".fc1", saved["x"], module.fc1.weight, module.fc1.bias, grad_hidden, grads)


def _fwd_norm(module, x):
    y, mean, rstd = layernorm(x, module.weight, module.bias, float(module.eps))
    return y, {"x": x, "mean": mean, "rstd": rstd}


def _fwd_encoder_layer(layer, x, mask, training, seeds, mask_log):
    norm1, saved1 = _fwd_norm(layer.norm1, x)
    attn, attn_saved = _fwd_mha(layer.self_attn, norm1, norm1, norm1, mask, training, seeds, mask_log)
    attn, attn_mask = _apply_dropout(attn, layer.dropout_p, training, seeds, mask_log)
    x1 = broadcast_add(x, attn)
    norm2, saved2 = _fwd_norm(layer.norm2, x1)
    ff, ff_saved = _fwd_ff(layer.ff, norm2, training, seeds, mask_log)
    ff, ff_mask = _apply_dropout(ff, layer.dropout_p, training, seeds, mask_log)
    x2 = broadcast_add(x1, ff)
    return x2, {"x": x, "norm1": saved1, "attn": attn_saved, "attn_mask": attn_mask, "x1": x1, "norm2": saved2, "ff": ff_saved, "ff_mask": ff_mask}


def _bwd_encoder_layer(layer, prefix, saved, grad, grads):
    grad_ff = _bwd_ff(layer.ff, prefix + ".ff", saved["ff"], _replay_dropout(grad, saved["ff_mask"]), grads)
    grad_x1_norm, grad_w, grad_b = _bwd_ln(grad_ff, saved["norm2"]["x"], layer.norm2.weight, saved["norm2"]["mean"], saved["norm2"]["rstd"])
    _acc(grads, prefix + ".norm2.weight", grad_w)
    _acc(grads, prefix + ".norm2.bias", grad_b)
    grad_x1 = broadcast_add(grad, grad_x1_norm)
    grad_attn = _replay_dropout(grad_x1, saved["attn_mask"])
    grad_q, grad_k, grad_v = _bwd_mha(layer.self_attn, prefix + ".self_attn", saved["attn"], grad_attn, grads)
    grad_h = broadcast_add(broadcast_add(grad_q, grad_k), grad_v)
    grad_x_norm, grad_w, grad_b = _bwd_ln(grad_h, saved["norm1"]["x"], layer.norm1.weight, saved["norm1"]["mean"], saved["norm1"]["rstd"])
    _acc(grads, prefix + ".norm1.weight", grad_w)
    _acc(grads, prefix + ".norm1.bias", grad_b)
    return broadcast_add(grad_x1, grad_x_norm)


def _fwd_decoder_layer(layer, x, memory, self_mask, cross_mask, training, seeds, mask_log):
    norm1, saved1 = _fwd_norm(layer.norm1, x)
    self_attn, self_saved = _fwd_mha(layer.self_attn, norm1, norm1, norm1, self_mask, training, seeds, mask_log)
    self_attn, self_mask_drop = _apply_dropout(self_attn, layer.dropout_p, training, seeds, mask_log)
    x1 = broadcast_add(x, self_attn)
    norm2, saved2 = _fwd_norm(layer.norm2, x1)
    cross, cross_saved = _fwd_mha(layer.cross_attn, norm2, memory, memory, cross_mask, training, seeds, mask_log)
    cross, cross_mask_drop = _apply_dropout(cross, layer.dropout_p, training, seeds, mask_log)
    x2 = broadcast_add(x1, cross)
    norm3, saved3 = _fwd_norm(layer.norm3, x2)
    ff, ff_saved = _fwd_ff(layer.ff, norm3, training, seeds, mask_log)
    ff, ff_mask = _apply_dropout(ff, layer.dropout_p, training, seeds, mask_log)
    x3 = broadcast_add(x2, ff)
    return x3, {
        "x": x,
        "norm1": saved1,
        "self": self_saved,
        "self_mask": self_mask_drop,
        "x1": x1,
        "norm2": saved2,
        "cross": cross_saved,
        "cross_mask": cross_mask_drop,
        "x2": x2,
        "norm3": saved3,
        "ff": ff_saved,
        "ff_mask": ff_mask,
    }


def _bwd_decoder_layer(layer, prefix, saved, grad, grads):
    grad_ff = _bwd_ff(layer.ff, prefix + ".ff", saved["ff"], _replay_dropout(grad, saved["ff_mask"]), grads)
    grad_x2_norm, grad_w, grad_b = _bwd_ln(grad_ff, saved["norm3"]["x"], layer.norm3.weight, saved["norm3"]["mean"], saved["norm3"]["rstd"])
    _acc(grads, prefix + ".norm3.weight", grad_w)
    _acc(grads, prefix + ".norm3.bias", grad_b)
    grad_x2 = broadcast_add(grad, grad_x2_norm)
    grad_cross = _replay_dropout(grad_x2, saved["cross_mask"])
    grad_q, grad_k, grad_v = _bwd_mha(layer.cross_attn, prefix + ".cross_attn", saved["cross"], grad_cross, grads)
    grad_memory = broadcast_add(grad_k, grad_v)
    grad_x1_norm, grad_w, grad_b = _bwd_ln(grad_q, saved["norm2"]["x"], layer.norm2.weight, saved["norm2"]["mean"], saved["norm2"]["rstd"])
    _acc(grads, prefix + ".norm2.weight", grad_w)
    _acc(grads, prefix + ".norm2.bias", grad_b)
    grad_x1 = broadcast_add(grad_x2, grad_x1_norm)
    grad_self = _replay_dropout(grad_x1, saved["self_mask"])
    grad_q, grad_k, grad_v = _bwd_mha(layer.self_attn, prefix + ".self_attn", saved["self"], grad_self, grads)
    grad_h = broadcast_add(broadcast_add(grad_q, grad_k), grad_v)
    grad_x_norm, grad_w, grad_b = _bwd_ln(grad_h, saved["norm1"]["x"], layer.norm1.weight, saved["norm1"]["mean"], saved["norm1"]["rstd"])
    _acc(grads, prefix + ".norm1.weight", grad_w)
    _acc(grads, prefix + ".norm1.bias", grad_b)
    return broadcast_add(grad_x1, grad_x_norm), grad_memory


def _tokens(model, ids, training, seeds, mask_log):
    weight = model.embed.weight
    emb = embedding(ids, weight, model.config.pad_id)
    pos = model.position.pe[:, : ids.size(1)].to(dtype=emb.dtype)
    return _apply_dropout(broadcast_add(emb, pos), model.position.dropout_p, training, seeds, mask_log)


def _prepare(model: Transformer) -> None:
    if not 0.0 <= model.config.dropout < 1.0:
        raise RuntimeError("dropout probability must be in [0, 1)")
    if next(model.parameters()).device.type != "cuda":
        raise RuntimeError("manual backward runs on CUDA")


def manual_gradients(model: Transformer, src: torch.Tensor, tgt_in: torch.Tensor, tgt_out: torch.Tensor, backward: bool = True, mask_log: list | None = None):
    """Return loss, parameter gradients, and logits. Gradients are None when ``backward`` is false."""
    _prepare(model)
    pad = model.config.pad_id
    training = bool(model.training) and model.config.dropout != 0.0
    seeds = [int(getattr(model, "dropout_seed", 0)) & 0xFFFFFFFF]
    grads = {name: _zero(param) for name, param in model.named_parameters()} if backward else None
    with torch.no_grad():
        src_mask = key_padding_allow(src, pad)
        self_mask = decoder_self_allow(tgt_in, pad)
        enc, enc_token_mask = _tokens(model, src, training, seeds, mask_log)
        enc_saved = []
        for index, layer in enumerate(model.encoder_layers):
            enc, saved = _fwd_encoder_layer(layer, enc, src_mask, training, seeds, mask_log)
            enc_saved.append(saved)
        memory, enc_final = _fwd_norm(model.encoder_norm, enc)
        dec, dec_token_mask = _tokens(model, tgt_in, training, seeds, mask_log)
        dec_saved = []
        for layer in model.decoder_layers:
            dec, saved = _fwd_decoder_layer(layer, dec, memory, self_mask, src_mask, training, seeds, mask_log)
            dec_saved.append(saved)
        hidden, dec_final = _fwd_norm(model.decoder_norm, dec)
        logits = _mm(hidden, model.embed.weight.transpose(0, 1))
        loss = cross_entropy_forward(logits, tgt_out, pad)
        if training:
            model.dropout_seed = seeds[0]
        if not backward:
            return float(loss.item()), None, logits
        grad_logits = cross_entropy_backward(logits, tgt_out, pad, 1.0)
        grad_hidden = _mm(grad_logits, model.embed.weight)
        flat_grad = grad_logits.reshape(-1, grad_logits.shape[-1])
        flat_hidden = hidden.reshape(-1, hidden.shape[-1])
        _acc(grads, "embed.weight", _mm(flat_grad.transpose(0, 1), flat_hidden))
        grad_dec, grad_w, grad_b = _bwd_ln(grad_hidden, dec_final["x"], model.decoder_norm.weight, dec_final["mean"], dec_final["rstd"])
        _acc(grads, "decoder_norm.weight", grad_w)
        _acc(grads, "decoder_norm.bias", grad_b)
        grad_memory = _zero(memory)
        for index, layer in reversed(list(enumerate(model.decoder_layers))):
            grad_dec, layer_memory = _bwd_decoder_layer(layer, f"decoder_layers.{index}", dec_saved[index], grad_dec, grads)
            grad_memory = broadcast_add(grad_memory, layer_memory)
        grad_dec = _replay_dropout(grad_dec, dec_token_mask)
        _acc(grads, "embed.weight", embedding_backward(tgt_in, grad_dec, model.embed.weight, pad))
        grad_enc, grad_w, grad_b = _bwd_ln(grad_memory, enc_final["x"], model.encoder_norm.weight, enc_final["mean"], enc_final["rstd"])
        _acc(grads, "encoder_norm.weight", grad_w)
        _acc(grads, "encoder_norm.bias", grad_b)
        for index, layer in reversed(list(enumerate(model.encoder_layers))):
            grad_enc = _bwd_encoder_layer(layer, f"encoder_layers.{index}", enc_saved[index], grad_enc, grads)
        grad_enc = _replay_dropout(grad_enc, enc_token_mask)
        _acc(grads, "embed.weight", embedding_backward(src, grad_enc, model.embed.weight, pad))
        position = _zero(model.position.pe)
        encoder_pos = _sum_batch(grad_enc)
        decoder_pos = _sum_batch(grad_dec)
        position[:, : encoder_pos.shape[1]] = broadcast_add(position[:, : encoder_pos.shape[1]], encoder_pos)
        position[:, : decoder_pos.shape[1]] = broadcast_add(position[:, : decoder_pos.shape[1]], decoder_pos)
        grads["position.pe"] = position
    if training:
        model.dropout_seed = seeds[0]
    return float(loss.item()), grads, logits


def _native_step(model, optimizer, ops, src, tgt_in, tgt_out) -> tuple[float, bool]:
    optimizer.zero_grad(set_to_none=True)
    loss, grads, _logits = manual_gradients(model, src, tgt_in, tgt_out)
    finite = True
    for name, param in model.named_parameters():
        param.grad = grads[name]
        finite = finite and bool(torch.isfinite(param.grad).all())
    ops.clip_grad_norm(list(model.parameters()), 1.0)
    optimizer.step()
    return loss, finite


def run_learning_probe(path: Path, steps: int = 12) -> dict:
    """Tiny fixed batch. Native manual grads, native AdamW, and a PyTorch reference."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(7)
    ops = NativeCudaOps()
    config = ModelConfig(vocab_size=24, d_model=32, n_heads=4, n_encoder_layers=1, n_decoder_layers=1, d_ff=64, dropout=0.0, max_len=8)
    model = Transformer(config).cuda().train()
    model.set_ops(ops)
    initial = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    reference = Transformer(config).cuda().train()
    reference.load_state_dict({key: value.cuda() for key, value in initial.items()})
    generator = torch.Generator(device="cuda")
    generator.manual_seed(7)
    src = torch.randint(1, config.vocab_size, (4, 6), device="cuda", generator=generator)
    tgt = torch.randint(1, config.vocab_size, (4, 6), device="cuda", generator=generator)
    src[:, -1] = config.pad_id
    tgt[:, -1] = config.pad_id
    tgt_in = tgt[:, :-1]
    tgt_out = tgt[:, 1:]
    native_opt = NativeAdamW(model.parameters(), lr=0.05, weight_decay=0.0, ops=ops)
    ref_opt = torch.optim.AdamW(reference.parameters(), lr=0.05, weight_decay=0.0)
    native_losses = []
    reference_losses = []
    finite = True
    for _ in range(steps):
        loss, step_finite = _native_step(model, native_opt, ops, src, tgt_in, tgt_out)
        finite = finite and step_finite
        native_losses.append(loss)
        ref_opt.zero_grad(set_to_none=True)
        ref_logits = reference(src, tgt_in)
        ref_loss = torch.nn.functional.cross_entropy(
            ref_logits.reshape(-1, ref_logits.size(-1)), tgt_out.reshape(-1), ignore_index=config.pad_id
        )
        ref_loss.backward()
        torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
        ref_opt.step()
        reference_losses.append(float(ref_loss.detach().item()))
    changed = any(float((model.state_dict()[key].detach().cpu() - value).abs().max()) > 0 for key, value in initial.items())

    model.load_state_dict({key: value.cuda() for key, value in initial.items()})
    recover_opt = NativeAdamW(model.parameters(), lr=0.05, weight_decay=0.0, ops=ops)
    for _ in range(4):
        _native_step(model, recover_opt, ops, src, tgt_in, tgt_out)
    saved_model = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    saved_opt = recover_opt.state_dict()
    for _ in range(2):
        _native_step(model, recover_opt, ops, src, tgt_in, tgt_out)
    live = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    model.load_state_dict({key: value.cuda() for key, value in saved_model.items()})
    recover_opt.load_state_dict(saved_opt)
    for _ in range(2):
        _native_step(model, recover_opt, ops, src, tgt_in, tgt_out)
    max_abs = 0.0
    for key, value in model.state_dict().items():
        max_abs = max(max_abs, float((value.detach().cpu() - live[key]).abs().max()))

    report = {
        "steps": steps,
        "native_losses": native_losses,
        "reference_losses": reference_losses,
        "native_loss_decreased": native_losses[-1] < native_losses[0],
        "reference_loss_decreased": reference_losses[-1] < reference_losses[0],
        "grads_finite": finite,
        "parameters_changed": changed,
        "checkpoint_recovery_max_abs": max_abs,
        "dropout": 0.0,
        "optimizer": "native AdamW",
        "backward": "manual native kernels",
        "notes": "Checkpoint restore replayed two AdamW steps from the saved moments. Activations still live in PyTorch storage.",
    }
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
