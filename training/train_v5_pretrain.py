"""
Stage 1 Pretraining Pipeline for MiniGPT V5 (~35.8M Parameters)
Trained from scratch on Simple English Wikipedia corpus (~50M tokens).
Features:
- Mixed precision training (AMP FP16)
- Gradient accumulation (effective batch size = 32)
- Cosine learning rate schedule with warmup
- Memory-mapped streaming dataset
- Automatic checkpointing and auto-resume
- Real-time generation sampling during evaluation
"""

import os
import sys
import math
import time
import json
import argparse
from pathlib import Path
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast, GradScaler
from tokenizers import Tokenizer

from model.gpt import MiniGPT
from training.config_v5 import (
    TOKENIZER_V5_PATH,
    WIKI_DATA_DIR,
    CHECKPOINT_DIR_V5_PRETRAIN,
    LOG_DIR_V5,
    VOCAB_SIZE,
    EMBEDDING_DIM,
    NUM_HEADS,
    NUM_LAYERS,
    BLOCK_SIZE,
    DROPOUT,
    PRETRAIN_BATCH_SIZE,
    PRETRAIN_GRAD_ACCUM,
    PRETRAIN_LR,
    PRETRAIN_MIN_LR,
    PRETRAIN_WEIGHT_DECAY,
    PRETRAIN_WARMUP_STEPS,
    PRETRAIN_MAX_STEPS,
    PRETRAIN_EVAL_INTERVAL,
    PRETRAIN_EVAL_BATCHES,
    PRETRAIN_SAVE_INTERVAL,
    PRETRAIN_LOG_INTERVAL,
    GRAD_CLIP,
    USE_AMP,
    DEVICE,
)
from training.dataset_v5_pretrain import get_pretrain_batch

TRAIN_BIN_PATH = WIKI_DATA_DIR / "train.bin"
VAL_BIN_PATH = WIKI_DATA_DIR / "val.bin"


def get_lr(step: int, max_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    """Cosine learning rate schedule with linear warmup."""
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step > max_steps:
        return min_lr
    decay_ratio = (step - warmup_steps) / (max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


def configure_optimizers(model: nn.Module, weight_decay: float, learning_rate: float):
    """Apply weight decay to 2D matrices (weights) and 0.0 to 1D vectors (biases, norms)."""
    decay = []
    no_decay = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.dim() >= 2:
            decay.append(param)
        else:
            no_decay.append(param)

    optim_groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]

    optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=(0.9, 0.95), eps=1e-8)
    return optimizer


@torch.no_grad()
def evaluate_loss(model: nn.Module, data: np.memmap, num_batches: int, batch_size: int, block_size: int, device: torch.device):
    """Compute average cross-entropy loss over validation batches."""
    model.eval()
    losses = []
    for _ in range(num_batches):
        x, y = get_pretrain_batch(data, batch_size, block_size, device)
        with autocast(device_type="cuda" if DEVICE.type == "cuda" else "cpu", enabled=USE_AMP):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        losses.append(loss.item())
    model.train()
    return float(np.mean(losses))


@torch.no_grad()
def generate_sample(model: nn.Module, tokenizer: Tokenizer, prompt: str, max_new_tokens: int = 40, temperature: float = 0.8, top_k: int = 40):
    """Generate sample continuation from a prompt."""
    model.eval()
    enc = tokenizer.encode(prompt)
    input_ids = torch.tensor(enc.ids, dtype=torch.long, device=DEVICE).unsqueeze(0)

    for _ in range(max_new_tokens):
        # Crop context to BLOCK_SIZE if needed
        idx_cond = input_ids if input_ids.size(1) <= BLOCK_SIZE else input_ids[:, -BLOCK_SIZE:]
        with autocast(device_type="cuda" if DEVICE.type == "cuda" else "cpu", enabled=USE_AMP):
            logits = model(idx_cond)
        next_token_logits = logits[:, -1, :] / max(temperature, 1e-5)

        if top_k is not None:
            v, _ = torch.topk(next_token_logits, min(top_k, next_token_logits.size(-1)))
            next_token_logits[next_token_logits < v[:, [-1]]] = -float("Inf")

        probs = F.softmax(next_token_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        input_ids = torch.cat((input_ids, next_token), dim=1)

    model.train()
    return tokenizer.decode(input_ids[0].tolist())


def main():
    parser = argparse.ArgumentParser(description="MiniGPT V5 Foundation Pretraining on Wikipedia")
    parser.add_argument("--epochs", type=int, default=None, help="Train for N full passes over the entire Wikipedia corpus")
    parser.add_argument("--max-steps", type=int, default=PRETRAIN_MAX_STEPS, help="Maximum training steps")
    parser.add_argument("--batch-size", type=int, default=PRETRAIN_BATCH_SIZE, help="Micro-batch size")
    parser.add_argument("--grad-accum", type=int, default=PRETRAIN_GRAD_ACCUM, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=PRETRAIN_LR, help="Peak learning rate")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint")
    args = parser.parse_args()

    CHECKPOINT_DIR_V5_PRETRAIN.mkdir(parents=True, exist_ok=True)
    LOG_DIR_V5.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("MINIGPT V5 FOUNDATION PRETRAINING (~35.8M PARAMETERS)")
    print("=" * 70)
    print(f"Device        : {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"GPU           : {torch.cuda.get_device_name(0)}")
        print(f"VRAM Available: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")

    # Load Tokenizer
    print(f"\nLoading Tokenizer from: {TOKENIZER_V5_PATH}")
    tokenizer = Tokenizer.from_file(str(TOKENIZER_V5_PATH))
    vocab_size = tokenizer.get_vocab_size()

    # Load Memory-Mapped Data
    print(f"Opening binary training data: {TRAIN_BIN_PATH}")
    train_data = np.memmap(str(TRAIN_BIN_PATH), dtype=np.uint16, mode="r")
    print(f"Opening binary validation data: {VAL_BIN_PATH}")
    val_data = np.memmap(str(VAL_BIN_PATH), dtype=np.uint16, mode="r")
    print(f"Training tokens  : {len(train_data):,} tokens")
    print(f"Validation tokens: {len(val_data):,} tokens")

    # Instantiate Model
    print(f"\nInstantiating MiniGPT V5 Architecture:")
    print(f"  Vocab Size    : {vocab_size}")
    print(f"  Embedding Dim : {EMBEDDING_DIM}")
    print(f"  Num Heads     : {NUM_HEADS}")
    print(f"  Num Layers    : {NUM_LAYERS}")
    print(f"  Block Size    : {BLOCK_SIZE}")
    print(f"  Dropout       : {DROPOUT}")

    model = MiniGPT(
        vocab_size=vocab_size,
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        max_sequence_length=BLOCK_SIZE,
        dropout=DROPOUT,
    ).to(DEVICE)

    num_params = sum(p.numel() for p in model.parameters())
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total Parameters    : {num_params:,} ({num_params / 1e6:.2f}M)")
    print(f"  Trainable Parameters: {num_trainable:,}")

    # Optimizer & Scaler
    optimizer = configure_optimizers(model, PRETRAIN_WEIGHT_DECAY, args.lr)
    scaler = GradScaler("cuda" if DEVICE.type == "cuda" else "cpu", enabled=USE_AMP)

    start_step = 0
    best_val_loss = float("inf")
    metrics_log = []

    # Resume if requested
    latest_ckpt_path = CHECKPOINT_DIR_V5_PRETRAIN / "latest.pt"
    best_ckpt_path = CHECKPOINT_DIR_V5_PRETRAIN / "best.pt"

    if args.resume and latest_ckpt_path.exists():
        print(f"\nResuming from {latest_ckpt_path}...")
        checkpoint = torch.load(latest_ckpt_path, map_location=DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scaler_state_dict" in checkpoint and USE_AMP:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start_step = checkpoint.get("step", 0)
        best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        print(f"Resumed at step {start_step} (Best Val Loss: {best_val_loss:.4f})")

    # Initial Validation
    print(f"\nEvaluating baseline validation loss...")
    val_loss = evaluate_loss(model, val_data, PRETRAIN_EVAL_BATCHES, args.batch_size, BLOCK_SIZE, DEVICE)
    print(f"Baseline Validation Loss: {val_loss:.4f}")

    effective_batch = args.batch_size * args.grad_accum
    tokens_per_step = effective_batch * BLOCK_SIZE
    steps_per_epoch = len(train_data) // tokens_per_step

    if args.epochs is not None:
        max_steps = args.epochs * steps_per_epoch
        print(f"\n[Whole Dataset / Epoch Mode]: Training for {args.epochs} full pass(es) over Wikipedia ({len(train_data):,} tokens).")
        print(f"  Steps per epoch : {steps_per_epoch:,} steps")
        print(f"  Total steps     : {max_steps:,} steps")
    else:
        max_steps = args.max_steps
        print(f"\n[Step Mode]: Target steps: {max_steps:,} (~{max_steps / steps_per_epoch:.2f} passes over Wikipedia).")

    total_tokens_target = (max_steps - start_step) * tokens_per_step
    print(f"Effective Batch Size: {effective_batch} ({tokens_per_step:,} tokens/step)")
    print(f"Remaining Steps: {start_step} -> {max_steps} (~{total_tokens_target / 1e6:.1f}M tokens)")
    print("-" * 70)

    model.train()
    start_time = time.time()
    accum_loss = 0.0

    for step in range(start_step, max_steps):
        lr = get_lr(step, max_steps, PRETRAIN_WARMUP_STEPS, args.lr, PRETRAIN_MIN_LR)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for micro_step in range(args.grad_accum):
            x, y = get_pretrain_batch(train_data, args.batch_size, BLOCK_SIZE, DEVICE)
            with autocast(device_type="cuda" if DEVICE.type == "cuda" else "cpu", enabled=USE_AMP):
                logits = model(x)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
                loss = loss / args.grad_accum

            scaler.scale(loss).backward()
            step_loss += loss.item()

        if GRAD_CLIP > 0.0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)

        scaler.step(optimizer)
        scaler.update()

        accum_loss += step_loss

        # Periodic Logging
        if (step + 1) % PRETRAIN_LOG_INTERVAL == 0:
            avg_train_loss = accum_loss / PRETRAIN_LOG_INTERVAL
            accum_loss = 0.0
            elapsed = time.time() - start_time
            steps_per_sec = (step + 1 - start_step) / max(elapsed, 1e-5)
            tokens_per_sec = steps_per_sec * tokens_per_step
            vram_mb = torch.cuda.memory_allocated() / (1024**2) if DEVICE.type == "cuda" else 0

            print(
                f"Step [{step + 1:5d}/{max_steps}] | "
                f"Train Loss: {avg_train_loss:.4f} | "
                f"LR: {lr:.2e} | "
                f"{steps_per_sec:.2f} step/s ({tokens_per_sec:,.0f} tok/s) | "
                f"VRAM: {vram_mb:.0f} MB"
            )

        # Periodic Evaluation & Sample Generation
        if (step + 1) % PRETRAIN_EVAL_INTERVAL == 0 or (step + 1) == max_steps:
            val_loss = evaluate_loss(model, val_data, PRETRAIN_EVAL_BATCHES, args.batch_size, BLOCK_SIZE, DEVICE)
            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss

            print("\n" + "=" * 55)
            print(f"EVALUATION @ Step {step + 1}: Val Loss = {val_loss:.4f} (Best: {best_val_loss:.4f})")

            # Sample text continuation
            test_prompt = "The Earth is"
            sample = generate_sample(model, tokenizer, test_prompt, max_new_tokens=30)
            print(f"Sample Generation:\n  '{sample}'")
            print("=" * 55 + "\n")

            metrics_log.append({
                "step": step + 1,
                "train_loss": avg_train_loss if "avg_train_loss" in locals() else None,
                "val_loss": val_loss,
                "lr": lr,
            })

            # Save best checkpoint
            if is_best:
                best_ckpt = {
                    "step": step + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scaler_state_dict": scaler.state_dict() if USE_AMP else None,
                    "val_loss": val_loss,
                    "best_val_loss": best_val_loss,
                    "config": {
                        "vocab_size": vocab_size,
                        "embedding_dim": EMBEDDING_DIM,
                        "num_heads": NUM_HEADS,
                        "num_layers": NUM_LAYERS,
                        "block_size": BLOCK_SIZE,
                    },
                }
                torch.save(best_ckpt, best_ckpt_path)
                print(f"  [SAVED NEW BEST] -> {best_ckpt_path}")

        # Periodic Checkpointing (for Resume)
        if (step + 1) % PRETRAIN_SAVE_INTERVAL == 0:
            latest_ckpt = {
                "step": step + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict() if USE_AMP else None,
                "best_val_loss": best_val_loss,
            }
            torch.save(latest_ckpt, latest_ckpt_path)
            print(f"  [CHECKPOINT] Step {step + 1} saved to {latest_ckpt_path}")

            # Save metrics log
            with open(LOG_DIR_V5 / "pretrain_metrics.json", "w", encoding="utf-8") as f_log:
                json.dump(metrics_log, f_log, indent=2)

    total_time = time.time() - start_time
    print("\n" + "=" * 70)
    print("MINIGPT V5 PRETRAINING COMPLETE!")
    print(f"Total Time      : {total_time / 60:.2f} minutes")
    print(f"Best Val Loss   : {best_val_loss:.4f}")
    print(f"Best Checkpoint : {best_ckpt_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
