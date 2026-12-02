"""Train the encoder-decoder Transformer on CUDA.

Loss is cross-entropy with padding ignored. Mixed precision is bfloat16 when
the GPU supports it. Checkpoints are written every epoch and can be resumed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from linuxai.config import ModelConfig, TrainConfig
from linuxai.dataset import CommandDataset, make_collate
from linuxai.model import Transformer, token_accuracy
from linuxai.paths import CHECKPOINT_DIR, DATA_DIR, METRICS_DIR
from linuxai.seed import set_seed
from linuxai.tokenizer import CommandTokenizer

def format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row) + "\n")


def gpu_telemetry() -> dict:
    try:
        completed = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,temperature.gpu,memory.used", "--format=csv,noheader,nounits"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
        util, temp, used = [part.strip() for part in completed.stdout.strip().splitlines()[0].split(",")]
        return {"gpu_util_pct": float(util), "gpu_temp_c": float(temp), "gpu_mem_used_mb": float(used)}
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return {}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_epoch(model, loader, optimizer, criterion, device, pad_id, use_bf16, train: bool, grad_clip: float, max_steps: int, global_step: int, epoch: int, epochs: int, log_path: Path, native: bool = False, accum_steps: int = 1, base_lr: float | None = None, total_steps: int = 0, warmup_steps: int = 0, skip_batches: int = 0, on_step=None, lr_step_offset: int = 0):
    model.train(train)
    total_loss = 0.0
    total_tokens = 0
    total_correct = 0
    steps = 0
    pending = 0
    accum_steps = max(1, int(accum_steps))
    started = time.perf_counter()
    if device.type == "cuda" and not native:
        torch.cuda.reset_peak_memory_stats()
    last_batch = int(skip_batches)
    for batch_index, (source, target) in enumerate(loader, start=1):
        last_batch = batch_index
        if batch_index <= skip_batches:
            continue
        source = source.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        target_in = target[:, :-1]
        target_out = target[:, 1:]
        if train and pending == 0:
            optimizer.zero_grad(set_to_none=True)
        grad_norm = None
        current_lr = float(getattr(optimizer, "lr", optimizer.param_groups[0]["lr"])) if not native else float(optimizer.lr)
        if native:
            from linuxai.manual_backward import manual_gradients
            from linuxai.native_loop import apply_grads, forbid_autograd, scheduled_lr

            with forbid_autograd():
                loss_value, grads, logits = manual_gradients(model, source, target_in, target_out, backward=train)
            loss = torch.tensor(loss_value, device=device)
            if train:
                apply_grads(model, grads, 1.0 / accum_steps)
                pending += 1
                if pending == accum_steps or batch_index == len(loader):
                    current_lr = scheduled_lr(global_step - lr_step_offset, total_steps, warmup_steps, base_lr if base_lr is not None else optimizer.lr)
                    optimizer.lr = current_lr
                    grad_norm = model.ops.clip_grad_norm(model.parameters(), grad_clip)
                    optimizer.step()
                    global_step += 1
                    pending = 0
        else:
            with torch.set_grad_enabled(train):
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    logits = model(source, target_in)
                    loss = criterion(logits.reshape(-1, logits.size(-1)), target_out.reshape(-1))
            if train:
                (loss / accum_steps).backward()
                pending += 1
                if pending == accum_steps or batch_index == len(loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    optimizer.step()
                    global_step += 1
                    pending = 0
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at epoch {epoch} step {batch_index}: {loss.item()}")
        correct, count = token_accuracy(logits.detach(), target_out, pad_id)
        total_correct += correct
        total_tokens += count
        total_loss += float(loss.item()) * max(count, 1)
        steps += 1
        elapsed = time.perf_counter() - started
        throughput = total_tokens / elapsed if elapsed > 0 else 0.0
        remaining_steps = (len(loader) - batch_index) + max(0, epochs - epoch) * len(loader)
        eta = remaining_steps * (elapsed / steps)
        reserved_gb = None
        if native:
            from linuxai.native_allocator import allocator_stats

            stats = allocator_stats()
            memory_gb = stats["live_bytes"] / (1024 ** 3)
            reserved_gb = stats["reserved_bytes"] / (1024 ** 3)
        else:
            memory_gb = torch.cuda.memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
        if batch_index == 1 or batch_index % 20 == 0 or batch_index == len(loader):
            message = (
                f"epoch {epoch:02d}/{epochs:02d} step {batch_index:04d}/{len(loader):04d} "
                f"{'train' if train else 'val'} loss {loss.item():.4f} "
                f"tok_acc {correct / count if count else 0:.3f} "
                f"gpu_mem {(reserved_gb if reserved_gb is not None else memory_gb):.2f}GB lr {current_lr:.6f} throughput {throughput:.0f} tok/s "
                f"eta_if_max_epochs {format_duration(eta)}"
            )
            print(message, flush=True)
            append_jsonl(
                log_path,
                {
                    "epoch": epoch,
                    "step": batch_index,
                    "global_step": global_step,
                    "phase": "train" if train else "val",
                    "loss": float(loss.item()),
                    "token_accuracy": (correct / count) if count else 0.0,
                    "gpu_memory_gb": memory_gb,
                    "gpu_reserved_gb": reserved_gb,
                    "tokens_per_sec": throughput,
                    "examples_per_sec": batch_index * source.size(0) / elapsed if elapsed else 0.0,
                    "perplexity": float(torch.exp(torch.clamp(loss.detach(), max=20)).item()),
                    "learning_rate": current_lr,
                    "grad_norm": None if grad_norm is None else float(grad_norm.detach().float().reshape(()).item()),
                    "eta_seconds": eta,
                    **gpu_telemetry(),
                },
            )
        if on_step is not None and train:
            on_step(epoch, global_step, batch_index)
        if train and max_steps and global_step >= max_steps:
            break
    elapsed = time.perf_counter() - started
    mean_loss = total_loss / max(total_tokens, 1)
    accuracy = total_correct / max(total_tokens, 1)
    if native:
        from linuxai.native_allocator import allocator_stats

        peak = allocator_stats()["reserved_bytes"] / (1024 ** 3)
    else:
        peak = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
    return {
        "loss": mean_loss,
        "token_accuracy": accuracy,
        "tokens": total_tokens,
        "seconds": elapsed,
        "tokens_per_sec": total_tokens / elapsed if elapsed else 0.0,
        "gpu_peak_gb": peak,
        "steps": steps,
        "global_step": global_step,
        "batches_completed": last_batch,
        "batches_in_epoch": len(loader),
    }


def probe_batch_size(model, criterion, device, vocab_size, bos_id, pad_id, candidates, lr, weight_decay, use_bf16) -> tuple[int, float]:
    backup = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    chosen = None
    peak = 0.0
    for batch_size in candidates:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            source = torch.randint(0, vocab_size, (batch_size, model.config.max_len), device=device)
            target = torch.randint(0, vocab_size, (batch_size, model.config.max_len), device=device)
            source[:, 0] = bos_id
            target[:, 0] = bos_id
            source[:, -1] = pad_id
            target[:, -1] = pad_id
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(source, target[:, :-1])
                loss = criterion(logits.reshape(-1, vocab_size), target[:, 1:].reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            chosen = batch_size
            print(f"batch size {batch_size} fits; probe peak {peak:.2f} GB", flush=True)
            break
        except torch.cuda.OutOfMemoryError:
            print(f"batch size {batch_size} ran out of memory; reducing", flush=True)
            torch.cuda.empty_cache()
        finally:
            model.zero_grad(set_to_none=True)
            del optimizer
            torch.cuda.empty_cache()
    model.load_state_dict({key: value.to(device) for key, value in backup.items()})
    if chosen is None:
        raise RuntimeError("none of the candidate batch sizes fit in GPU memory")
    return chosen, peak


def save_checkpoint(path: Path, model, optimizer, model_config, train_config, epoch, global_step, best_val_loss, patience_counter, tokenizer_path, history, extra: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "global_step": global_step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "model_config": model_config.to_dict(),
        "train_config": train_config.to_dict(),
        "best_val_loss": best_val_loss,
        "patience_counter": patience_counter,
        "tokenizer_path": str(tokenizer_path),
        "history": history,
        "rng": {
            "python": random.getstate(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
        },
        "dropout_seed": int(getattr(model, "dropout_seed", 0)),
    }
    if extra:
        payload.update(extra)
    temporary = path.with_suffix(path.suffix + ".partial")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the LinuxAI Transformer on CUDA")
    parser.add_argument("--train-path", type=Path, default=DATA_DIR / "train.jsonl")
    parser.add_argument("--val-path", type=Path, default=DATA_DIR / "val.jsonl")
    parser.add_argument("--tokenizer", type=Path, default=DATA_DIR / "tokenizer.json")
    parser.add_argument("--checkpoint-dir", type=Path, default=CHECKPOINT_DIR)
    parser.add_argument("--log-file", type=Path, default=METRICS_DIR / "train_log.jsonl")
    parser.add_argument("--summary-file", type=Path, default=METRICS_DIR / "train_summary.json")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--dropout", type=float, default=None, help="Override dropout. Native training defaults to 0.")
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-train", type=int, default=0)
    parser.add_argument("--limit-val", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=0, help="Stop after this many optimizer steps. 0 means no cap.")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--native", action="store_true", help="Train with native CUDA math, manual backward, and native AdamW.")
    parser.add_argument("--accum-steps", type=int, default=1, help="Microbatches to accumulate before an optimizer step.")
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--checkpoint-every", type=int, default=200)
    parser.add_argument("--d-model", type=int, default=0)
    parser.add_argument("--n-layers", type=int, default=0)
    parser.add_argument("--n-heads", type=int, default=0)
    parser.add_argument("--d-ff", type=int, default=0)
    parser.add_argument("--no-auto-batch", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.epochs = 1
        args.limit_train = args.limit_train or 1024
        args.limit_val = args.limit_val or 256
        if args.checkpoint_dir == CHECKPOINT_DIR:
            args.checkpoint_dir = CHECKPOINT_DIR / "smoke"
        if args.log_file == METRICS_DIR / "train_log.jsonl":
            args.log_file = METRICS_DIR / "smoke_log.jsonl"
        if args.summary_file == METRICS_DIR / "train_summary.json":
            args.summary_file = METRICS_DIR / "smoke_summary.json"

    if args.native:
        from linuxai.native_allocator import install_native_allocator

        install_native_allocator()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for training")
    set_seed(args.seed)
    device = torch.device("cuda")
    use_bf16 = bool(torch.cuda.is_bf16_supported())
    tokenizer = CommandTokenizer.load(args.tokenizer)
    meta_path = args.tokenizer.with_name("tokenizer_meta.json")
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("trained_on") != "train.jsonl":
            raise RuntimeError(f"tokenizer was not trained on train.jsonl: {meta}")
    model_config = ModelConfig(
        vocab_size=tokenizer.vocab_size,
        pad_id=tokenizer.pad_id,
        bos_id=tokenizer.bos_id,
        eos_id=tokenizer.eos_id,
        d_model=args.d_model or ModelConfig.d_model,
        n_heads=args.n_heads or ModelConfig.n_heads,
        n_encoder_layers=args.n_layers or ModelConfig.n_encoder_layers,
        n_decoder_layers=args.n_layers or ModelConfig.n_decoder_layers,
        d_ff=args.d_ff or ModelConfig.d_ff,
        dropout=(args.dropout if args.dropout is not None else (0.0 if args.native else ModelConfig.dropout)),
    )
    train_config = TrainConfig(
        seed=args.seed,
        batch_size=args.batch_size,
        max_epochs=args.epochs,
        lr=args.lr,
        patience=args.patience,
        use_bf16=use_bf16,
    )
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id)
    start_epoch = 1
    global_step = 0
    best_val_loss = float("inf")
    patience_counter = 0
    history = []
    resume_state = None
    if args.resume:
        resume_state = torch.load(args.resume, map_location=device, weights_only=False)
        model_config = ModelConfig.from_dict(resume_state["model_config"])
    model = Transformer(model_config).to(device)
    if args.native:
        from linuxai.cuda_ops import NativeCudaOps

        model.set_ops(NativeCudaOps())
        use_bf16 = False
        train_config.use_bf16 = False
        pad_id = tokenizer.pad_id

        def criterion(flat_logits, flat_target, pad_id=pad_id):
            return model.ops.cross_entropy(flat_logits, flat_target, pad_id)

    if resume_state is not None:
        model.load_state_dict(resume_state["model"])
        model.dropout_seed = int(resume_state.get("dropout_seed", 0))
        if model_config.vocab_size != tokenizer.vocab_size:
            raise RuntimeError("checkpoint vocab size does not match the tokenizer")
        epoch_finished = bool(resume_state.get("epoch_finished", True))
        start_epoch = int(resume_state["epoch"]) + (1 if epoch_finished else 0)
        skip_batches = 0 if epoch_finished else int(resume_state.get("batches_completed", 0))
        global_step = int(resume_state["global_step"])
        best_val_loss = float(resume_state["best_val_loss"])
        patience_counter = 0
        history = list(resume_state.get("history", []))
        rng = resume_state.get("rng")
        if rng:
            random.setstate(rng["python"])
            torch.set_rng_state(rng["torch"].detach().cpu())
            if rng.get("cuda") is not None:
                torch.cuda.set_rng_state(rng["cuda"].detach().cpu())
        print(
            f"resumed from {args.resume} at epoch {start_epoch} (early-stopping counter reset)",
            flush=True,
        )
    batch_size = args.batch_size
    probe_peak = None
    if args.native:
        print("native training skips the autograd batch probe and uses the requested batch size", flush=True)
    elif not args.no_auto_batch:
        candidates = []
        for size in (args.batch_size, 32, 16, 8, 4):
            if size not in candidates and size <= args.batch_size:
                candidates.append(size)
        batch_size, probe_peak = probe_batch_size(
            model,
            criterion,
            device,
            tokenizer.vocab_size,
            tokenizer.bos_id,
            tokenizer.pad_id,
            candidates,
            args.lr,
            train_config.weight_decay,
            use_bf16,
        )
    train_config.batch_size = batch_size
    if args.native:
        from linuxai.native_optim import NativeAdamW

        optimizer = NativeAdamW(model.parameters(), lr=args.lr, weight_decay=train_config.weight_decay, ops=model.ops)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=train_config.weight_decay)
    if resume_state is not None:
        blob = resume_state["optimizer"]
        if args.native and "param_states" not in blob:
            raise RuntimeError("this checkpoint stores a PyTorch AdamW state; native resume needs a checkpoint written with --native")
        optimizer.load_state_dict(blob)

    train_data = CommandDataset(args.train_path, tokenizer, model_config.max_len, args.limit_train)
    val_data = CommandDataset(args.val_path, tokenizer, model_config.max_len, args.limit_val)
    print(
        f"device={torch.cuda.get_device_name(0)} bf16={use_bf16} params={model.parameter_count():,} "
        f"batch_size={batch_size} train_examples={len(train_data)} val_examples={len(val_data)} "
        f"vocab={tokenizer.vocab_size}",
        flush=True,
    )
    steps_per_epoch = max(1, (len(train_data) + batch_size * max(1, args.accum_steps) - 1) // (batch_size * max(1, args.accum_steps)))
    total_steps = steps_per_epoch * args.epochs
    lr_step_offset = 0
    schedule_end_step = total_steps
    if resume_state is not None and resume_state.get("total_steps"):
        from linuxai.native_loop import continuation_schedule

        lr_step_offset, total_steps, schedule_end_step = continuation_schedule(
            global_step,
            steps_per_epoch,
            args.epochs,
            int(resume_state["total_steps"]),
            int(resume_state.get("lr_step_offset", 0)),
            int(resume_state.get("schedule_end_step", 0)),
        )
        extended = lr_step_offset != int(resume_state.get("lr_step_offset", 0)) or total_steps != int(resume_state["total_steps"])
        if extended:
            print(
                f"extended learning-rate schedule from step {lr_step_offset} over {total_steps} steps "
                f"with warmup {args.warmup_steps}",
                flush=True,
            )
        else:
            args.warmup_steps = int(resume_state.get("warmup_steps", args.warmup_steps))
    checkpoint_extra = {
        "native": bool(args.native),
        "dataset_sha256": file_sha256(args.train_path),
        "dataset_path": str(args.train_path),
        "warmup_steps": int(args.warmup_steps),
        "total_steps": int(total_steps),
        "lr_step_offset": int(lr_step_offset),
        "schedule_end_step": int(schedule_end_step),
        "base_lr": float(args.lr),
        "next_epoch": None,
        "epoch_finished": True,
        "batches_completed": 0,
    }
    skip_batches = skip_batches if resume_state is not None else 0
    wall_started = time.perf_counter()
    stop_reason = "max_epochs"
    for epoch in range(start_epoch, args.epochs + 1):
        train_loader = DataLoader(
            train_data,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            pin_memory=True,
            collate_fn=make_collate(tokenizer.pad_id),
            generator=torch.Generator().manual_seed(args.seed + epoch),
        )
        val_loader = DataLoader(
            val_data,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True,
            collate_fn=make_collate(tokenizer.pad_id),
        )
        def save_progress(done_epoch: int, done_step: int, done_batches: int) -> None:
            if args.checkpoint_every <= 0 or done_step % args.checkpoint_every != 0:
                return
            checkpoint_extra["epoch_finished"] = False
            checkpoint_extra["batches_completed"] = done_batches
            checkpoint_extra["next_epoch"] = done_epoch
            save_checkpoint(
                args.checkpoint_dir / "last.pt", model, optimizer, model_config, train_config,
                done_epoch, done_step, best_val_loss, patience_counter, args.tokenizer, history, checkpoint_extra,
            )

        train_metrics = run_epoch(
            model, train_loader, optimizer, criterion, device, tokenizer.pad_id, use_bf16,
            True, train_config.grad_clip, args.max_steps, global_step, epoch, args.epochs, args.log_file,
            args.native, args.accum_steps, args.lr, total_steps, args.warmup_steps,
            skip_batches if epoch == start_epoch else 0,
            save_progress,
            lr_step_offset,
        )
        skip_batches = 0
        global_step = train_metrics["global_step"]
        val_metrics = run_epoch(
            model, val_loader, optimizer, criterion, device, tokenizer.pad_id, use_bf16,
            False, train_config.grad_clip, 0, global_step, epoch, args.epochs, args.log_file,
            args.native, args.accum_steps, args.lr, total_steps, args.warmup_steps,
            0,
            None,
            lr_step_offset,
        )
        sample_rows = val_data.rows[:32]
        free_exact = free_name = free_syntax = free_repeat = 0
        if sample_rows:
            encoded = [torch.tensor(tokenizer.encode(row["instruction"], model_config.max_len), dtype=torch.long) for row in sample_rows]
            source = pad_sequence(encoded, batch_first=True, padding_value=tokenizer.pad_id).to(device)
            generated = model.generate(source)
            from linuxai.evaluate import canon
            from linuxai.validate import validate_command

            for index, row in enumerate(sample_rows):
                prediction = tokenizer.decode(generated[index].tolist())
                free_exact += int(canon(prediction) == canon(row["command"]))
                pred_name = canon(prediction).split()[:1]
                gold_name = canon(row["command"]).split()[:1]
                free_name += int(pred_name == gold_name and bool(pred_name))
                free_syntax += int(validate_command(prediction)[0])
                pieces = prediction.split()
                free_repeat += int(any(pieces[i] == pieces[i + 1] for i in range(len(pieces) - 1)))
        free_count = max(len(sample_rows), 1)
        improved = val_metrics["loss"] < best_val_loss - train_config.min_delta
        if improved:
            best_val_loss = val_metrics["loss"]
            patience_counter = 0
        else:
            patience_counter += 1
        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_token_accuracy": train_metrics["token_accuracy"],
            "val_loss": val_metrics["loss"],
            "val_token_accuracy": val_metrics["token_accuracy"],
            "train_tokens_per_sec": train_metrics["tokens_per_sec"],
            "gpu_peak_gb": max(train_metrics["gpu_peak_gb"], val_metrics["gpu_peak_gb"]),
            "epoch_seconds": train_metrics["seconds"] + val_metrics["seconds"],
            "best_val_loss": best_val_loss,
            "patience_counter": patience_counter,
            "global_step": global_step,
            "improved": improved,
            "free_running_examples": len(sample_rows),
            "free_running_exact_match": free_exact / free_count,
            "free_running_command_name_accuracy": free_name / free_count,
            "free_running_syntax_valid": free_syntax / free_count,
            "free_running_adjacent_repeat": free_repeat / free_count,
        }
        history.append(row)
        print(
            f"epoch {epoch:02d} done train_loss {train_metrics['loss']:.4f} val_loss {val_metrics['loss']:.4f} "
            f"train_tok_acc {train_metrics['token_accuracy']:.3f} val_tok_acc {val_metrics['token_accuracy']:.3f} "
            f"gpu_peak {row['gpu_peak_gb']:.2f}GB "
            f"free_exact {row['free_running_exact_match']:.3f} free_name {row['free_running_command_name_accuracy']:.3f} "
            f"free_syntax {row['free_running_syntax_valid']:.3f}",
            flush=True,
        )
        append_jsonl(args.log_file, {"phase": "epoch", **row})
        epoch_finished = train_metrics["batches_completed"] >= train_metrics["batches_in_epoch"]
        checkpoint_extra["epoch_finished"] = epoch_finished
        checkpoint_extra["batches_completed"] = train_metrics["batches_completed"]
        checkpoint_extra["next_epoch"] = epoch + 1 if epoch_finished else epoch
        save_checkpoint(
            args.checkpoint_dir / "last.pt", model, optimizer, model_config, train_config,
            epoch, global_step, best_val_loss, patience_counter, args.tokenizer, history, checkpoint_extra,
        )
        if improved:
            save_checkpoint(
                args.checkpoint_dir / "best.pt", model, optimizer, model_config, train_config,
                epoch, global_step, best_val_loss, patience_counter, args.tokenizer, history, checkpoint_extra,
            )
        if patience_counter >= args.patience:
            stop_reason = "early_stopping"
            print(f"early stopping at epoch {epoch}; patience {args.patience}", flush=True)
            break
        if args.max_steps and global_step >= args.max_steps:
            stop_reason = "max_steps"
            break
    summary = {
        "stop_reason": stop_reason,
        "epochs_completed": history[-1]["epoch"] if history else start_epoch - 1,
        "best_val_loss": None if best_val_loss == float("inf") else best_val_loss,
        "global_step": global_step,
        "batch_size": batch_size,
        "probe_peak_gb": probe_peak,
        "bf16": use_bf16,
        "device": torch.cuda.get_device_name(0),
        "parameters": model.parameter_count(),
        "vocab_size": tokenizer.vocab_size,
        "seed": args.seed,
        "lr": args.lr,
        "native": bool(args.native),
        "accum_steps": int(args.accum_steps),
        "wall_seconds": time.perf_counter() - wall_started,
        "checkpoint_dir": str(args.checkpoint_dir),
        "history": history,
        "torch": torch.__version__,
    }
    args.summary_file.parent.mkdir(parents=True, exist_ok=True)
    args.summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"wrote {args.summary_file}", flush=True)


if __name__ == "__main__":
    main()
