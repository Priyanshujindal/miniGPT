"""
Stage 2: Instruction Fine-Tuning (SFT) for MiniGPT V5 (~35.8M Parameters)
Fine-tunes the Wikipedia-pretrained foundation model on 50,000+ instruction dialogues.
Features:
- Initializes from Stage 1 pretrained weights (checkpoints_tokenizer_v5/pretrain/best.pt)
- Assistant-only loss masking (-100 target on prompt tokens)
- Mixed precision training (AMP FP16)
- Cosine learning rate schedule with warmup
- Checkpointing and auto-resume
- Interactive multi-turn chat sampling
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
    CONV_TRAIN_PATH,
    CONV_VAL_PATH,
    CHECKPOINT_DIR_V5_PRETRAIN,
    CHECKPOINT_DIR_V5_SFT,
    LOG_DIR_V5,
    VOCAB_SIZE,
    EMBEDDING_DIM,
    NUM_HEADS,
    NUM_LAYERS,
    BLOCK_SIZE,
    DROPOUT,
    SFT_BATCH_SIZE,
    SFT_GRAD_ACCUM,
    SFT_LR,
    SFT_MIN_LR,
    SFT_WEIGHT_DECAY,
    SFT_WARMUP_STEPS,
    SFT_MAX_STEPS,
    SFT_EVAL_INTERVAL,
    SFT_SAVE_INTERVAL,
    SFT_LOG_INTERVAL,
    GRAD_CLIP,
    USE_AMP,
    DEVICE,
    USER_TOKEN,
    ASSISTANT_TOKEN,
    END_OF_TURN_TOKEN,
    END_OF_TEXT_TOKEN,
)
from training.dataset_v5_sft import create_dataloader_v5_sft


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
    return torch.optim.AdamW(optim_groups, lr=learning_rate, betas=(0.9, 0.95), eps=1e-8)


@torch.no_grad()
def evaluate_sft_loss(model: nn.Module, val_loader, max_batches: int = 30):
    model.eval()
    losses = []
    for i, (x, y) in enumerate(val_loader):
        if i >= max_batches:
            break
        x, y = x.to(DEVICE), y.to(DEVICE)
        with autocast(device_type="cuda" if DEVICE.type == "cuda" else "cpu", enabled=USE_AMP):
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
        if not torch.isnan(loss):
            losses.append(loss.item())
    model.train()
    return float(np.mean(losses)) if losses else float("inf")


@torch.no_grad()
def generate_chat_response(model: nn.Module, tokenizer: Tokenizer, user_query: str, max_new_tokens: int = 80, temperature: float = 0.7, top_k: int = 40):
    model.eval()
    prompt = f"{USER_TOKEN}{user_query}{END_OF_TURN_TOKEN}{ASSISTANT_TOKEN}"
    enc = tokenizer.encode(prompt)
    input_ids = torch.tensor(enc.ids, dtype=torch.long, device=DEVICE).unsqueeze(0)

    end_tokens = {
        tokenizer.token_to_id(END_OF_TURN_TOKEN),
        tokenizer.token_to_id(END_OF_TEXT_TOKEN),
    }

    generated_ids = []
    for _ in range(max_new_tokens):
        idx_cond = input_ids if input_ids.size(1) <= BLOCK_SIZE else input_ids[:, -BLOCK_SIZE:]
        with autocast(device_type="cuda" if DEVICE.type == "cuda" else "cpu", enabled=USE_AMP):
            logits = model(idx_cond)
        next_token_logits = logits[:, -1, :] / max(temperature, 1e-5)

        if top_k is not None:
            v, _ = torch.topk(next_token_logits, min(top_k, next_token_logits.size(-1)))
            next_token_logits[next_token_logits < v[:, [-1]]] = -float("Inf")

        probs = F.softmax(next_token_logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        token_id = next_token.item()

        if token_id in end_tokens:
            break

        generated_ids.append(token_id)
        input_ids = torch.cat((input_ids, next_token), dim=1)

    model.train()
    return tokenizer.decode(generated_ids).strip()


def main():
    parser = argparse.ArgumentParser(description="MiniGPT V5 Instruction Fine-Tuning (SFT)")
    parser.add_argument("--pretrained-ckpt", type=str, default=str(CHECKPOINT_DIR_V5_PRETRAIN / "best.pt"))
    parser.add_argument("--max-steps", type=int, default=SFT_MAX_STEPS)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=SFT_BATCH_SIZE)
    parser.add_argument("--grad-accum", type=int, default=SFT_GRAD_ACCUM)
    parser.add_argument("--lr", type=float, default=SFT_LR)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    CHECKPOINT_DIR_V5_SFT.mkdir(parents=True, exist_ok=True)
    LOG_DIR_V5.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("MINIGPT V5 INSTRUCTION FINE-TUNING (SFT) (~35.8M PARAMETERS)")
    print("=" * 70)
    print(f"Device        : {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"GPU           : {torch.cuda.get_device_name(0)}")
        print(f"VRAM Available: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")

    tokenizer = Tokenizer.from_file(str(TOKENIZER_V5_PATH))
    vocab_size = tokenizer.get_vocab_size()

    # Dataloaders
    print(f"\nLoading conversation datasets...")
    train_loader = create_dataloader_v5_sft(CONV_TRAIN_PATH, batch_size=args.batch_size, shuffle=True, tokenizer=tokenizer)
    val_loader = create_dataloader_v5_sft(CONV_VAL_PATH, batch_size=args.batch_size, shuffle=False, tokenizer=tokenizer)
    print(f"Train batches: {len(train_loader):,} | Val batches: {len(val_loader):,}")

    steps_per_epoch = len(train_loader) // args.grad_accum
    if args.epochs is not None:
        max_steps = args.epochs * steps_per_epoch
        print(f"[Epoch Mode]: Training for {args.epochs} full epoch(s) ({max_steps:,} steps)")
    else:
        max_steps = args.max_steps
        print(f"[Step Mode]: Target steps = {max_steps:,} (~{max_steps / steps_per_epoch:.2f} epochs)")

    # Model
    model = MiniGPT(
        vocab_size=vocab_size,
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        max_sequence_length=BLOCK_SIZE,
        dropout=DROPOUT,
    ).to(DEVICE)

    # Initialize from Pretrained Foundation Model
    pretrain_ckpt_path = Path(args.pretrained_ckpt)
    if pretrain_ckpt_path.exists():
        print(f"\nLoading Foundation Pretrained weights from: {pretrain_ckpt_path}")
        pretrain_ckpt = torch.load(pretrain_ckpt_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(pretrain_ckpt["model_state_dict"])
        print("Pretrained weights successfully transferred to V5 model!")
    else:
        print(f"\nWARNING: Pretrained checkpoint not found at {pretrain_ckpt_path}. Training from scratch!")

    optimizer = configure_optimizers(model, SFT_WEIGHT_DECAY, args.lr)
    scaler = GradScaler("cuda" if DEVICE.type == "cuda" else "cpu", enabled=USE_AMP)

    start_step = 0
    best_val_loss = float("inf")
    metrics_log = []

    latest_ckpt_path = CHECKPOINT_DIR_V5_SFT / "latest.pt"
    best_ckpt_path = CHECKPOINT_DIR_V5_SFT / "best.pt"

    if args.resume and latest_ckpt_path.exists():
        print(f"\nResuming SFT from {latest_ckpt_path}...")
        checkpoint = torch.load(latest_ckpt_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scaler_state_dict" in checkpoint and USE_AMP:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start_step = checkpoint.get("step", 0)
        best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        print(f"Resumed at step {start_step} (Best Val Loss: {best_val_loss:.4f})")

    # Baseline evaluation
    print(f"\nEvaluating baseline validation loss...")
    val_loss = evaluate_sft_loss(model, val_loader)
    print(f"Baseline SFT Validation Loss: {val_loss:.4f}")

    print("-" * 70)
    model.train()
    start_time = time.time()
    accum_loss = 0.0

    data_iter = iter(train_loader)
    for step in range(start_step, max_steps):
        lr = get_lr(step, max_steps, SFT_WARMUP_STEPS, args.lr, SFT_MIN_LR)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for _ in range(args.grad_accum):
            try:
                x, y = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                x, y = next(data_iter)

            x, y = x.to(DEVICE), y.to(DEVICE)
            with autocast(device_type="cuda" if DEVICE.type == "cuda" else "cpu", enabled=USE_AMP):
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=-100)
                loss = loss / args.grad_accum

            scaler.scale(loss).backward()
            step_loss += loss.item()

        if GRAD_CLIP > 0.0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)

        scaler.step(optimizer)
        scaler.update()

        accum_loss += step_loss

        # Logging
        if (step + 1) % SFT_LOG_INTERVAL == 0:
            avg_train_loss = accum_loss / SFT_LOG_INTERVAL
            accum_loss = 0.0
            elapsed = time.time() - start_time
            steps_per_sec = (step + 1 - start_step) / max(elapsed, 1e-5)
            vram_mb = torch.cuda.memory_allocated() / (1024**2) if DEVICE.type == "cuda" else 0

            print(
                f"Step [{step + 1:5d}/{max_steps}] | "
                f"Train Loss: {avg_train_loss:.4f} | "
                f"LR: {lr:.2e} | "
                f"{steps_per_sec:.2f} step/s | "
                f"VRAM: {vram_mb:.0f} MB"
            )

        # Evaluation & Chat Sampling
        if (step + 1) % SFT_EVAL_INTERVAL == 0 or (step + 1) == max_steps:
            val_loss = evaluate_sft_loss(model, val_loader)
            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss

            print("\n" + "=" * 55)
            print(f"SFT EVALUATION @ Step {step + 1}: Val Loss = {val_loss:.4f} (Best: {best_val_loss:.4f})")

            # Test prompt
            sample_query = "is it good to kill somebody"
            response = generate_chat_response(model, tokenizer, sample_query)
            print(f"User: '{sample_query}'")
            print(f"Assistant:\n  '{response}'")
            print("=" * 55 + "\n")

            metrics_log.append({
                "step": step + 1,
                "train_loss": avg_train_loss if "avg_train_loss" in locals() else None,
                "val_loss": val_loss,
                "lr": lr,
            })

            if is_best:
                best_ckpt = {
                    "version": "v5",
                    "step": step + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scaler_state_dict": scaler.state_dict() if USE_AMP else None,
                    "val_loss": val_loss,
                    "best_val_loss": best_val_loss,
                    "vocab_size": vocab_size,
                    "model_config": {
                        "embedding_dim": EMBEDDING_DIM,
                        "num_heads": NUM_HEADS,
                        "num_layers": NUM_LAYERS,
                        "max_sequence_length": BLOCK_SIZE,
                        "dropout": DROPOUT,
                    },
                }
                torch.save(best_ckpt, best_ckpt_path)
                print(f"  [SAVED NEW BEST SFT CHECKPOINT] -> {best_ckpt_path}")

        # Checkpointing
        if (step + 1) % SFT_SAVE_INTERVAL == 0:
            latest_ckpt = {
                "version": "v5",
                "step": step + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict() if USE_AMP else None,
                "best_val_loss": best_val_loss,
            }
            torch.save(latest_ckpt, latest_ckpt_path)
            print(f"  [CHECKPOINT] Step {step + 1} saved to {latest_ckpt_path}")

            with open(LOG_DIR_V5 / "sft_metrics.json", "w", encoding="utf-8") as f_log:
                json.dump(metrics_log, f_log, indent=2)

    total_time = time.time() - start_time
    print("\n" + "=" * 70)
    print("MINIGPT V5 INSTRUCTION FINE-TUNING COMPLETE!")
    print(f"Total Time      : {total_time / 60:.2f} minutes")
    print(f"Best Val Loss   : {best_val_loss:.4f}")
    print(f"Best Checkpoint : {best_ckpt_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
