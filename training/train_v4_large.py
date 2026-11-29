"""
MiniGPT V4-Large Training Pipeline (~12.3 Million Parameters)
Trained on 50,000+ Stanford Alpaca and Conversational Instructions
with Assistant-Only Loss Masking.
"""

import argparse
import csv
import math
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from model.gpt import MiniGPT
from training.config_v4_large import (
    TOKENIZER_V4_LARGE_PATH,
    TRAIN_DATA_PATH,
    VAL_DATA_PATH,
    CHECKPOINT_DIR_LARGE,
    LOG_DIR_LARGE,
    VOCAB_SIZE,
    EMBEDDING_DIM,
    NUM_HEADS,
    NUM_LAYERS,
    BLOCK_SIZE,
    DROPOUT,
    BATCH_SIZE,
    GRADIENT_ACCUMULATION_STEPS,
    LEARNING_RATE,
    MIN_LEARNING_RATE,
    WEIGHT_DECAY,
    WARMUP_STEPS,
    GRAD_CLIP,
    EVAL_INTERVAL,
    EVAL_BATCHES,
    LOG_INTERVAL,
    SAVE_INTERVAL,
    MAX_STEPS,
    USE_AMP,
    DEVICE,
)
from training.dataset_v4_large import create_dataloader_v4_large


def parse_arguments():
    parser = argparse.ArgumentParser(description="Train MiniGPT V4-Large (~12.3M parameters).")
    parser.add_argument("--resume", action="store_true", help="Resume from latest checkpoint.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Specific checkpoint path.")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS, help="Total target steps.")
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Train for an exact number of complete epochs over the entire dataset.",
    )
    parser.add_argument("--smoke-test", action="store_true", help="10-step verification test.")
    return parser.parse_args()


def get_learning_rate(step, max_steps):
    if WARMUP_STEPS > 0 and step < WARMUP_STEPS:
        return LEARNING_RATE * (step + 1) / WARMUP_STEPS

    decay_steps = max(1, max_steps - WARMUP_STEPS)
    progress = (step - WARMUP_STEPS) / decay_steps
    progress = min(max(progress, 0.0), 1.0)
    cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    return MIN_LEARNING_RATE + cosine_factor * (LEARNING_RATE - MIN_LEARNING_RATE)


@torch.no_grad()
def estimate_loss(model, dataloader, eval_batches=EVAL_BATCHES):
    model.eval()
    losses = []
    for i, (x, y) in enumerate(dataloader):
        if i >= eval_batches:
            break
        x = x.to(DEVICE)
        y = y.to(DEVICE)

        with torch.autocast(device_type=DEVICE.type, dtype=torch.float16 if DEVICE.type == "cuda" else torch.bfloat16):
            logits = model(x)
            loss = F.cross_entropy(
                logits.reshape(-1, VOCAB_SIZE).float(),
                y.reshape(-1),
                ignore_index=-100,
            )

        if not torch.isnan(loss):
            losses.append(loss.item())

    model.train()
    return sum(losses) / len(losses) if losses else float("inf")


def save_checkpoint(model, optimizer, scaler, step, val_loss, best_val_loss, filename):
    CHECKPOINT_DIR_LARGE.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "version": "v4-large",
        "step": step,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "val_loss": val_loss,
        "best_val_loss": best_val_loss,
        "vocab_size": VOCAB_SIZE,
        "model_config": {
            "embedding_dim": EMBEDDING_DIM,
            "num_heads": NUM_HEADS,
            "num_layers": NUM_LAYERS,
            "max_sequence_length": BLOCK_SIZE,
            "dropout": DROPOUT,
        },
    }
    torch.save(checkpoint, CHECKPOINT_DIR_LARGE / filename)


def main():
    args = parse_arguments()

    print("=" * 70)
    print(f"MINIGPT V4-LARGE TRAINING {'(SMOKE TEST)' if args.smoke_test else ''}")
    print("=" * 70)

    # 1. Tokenizer
    tokenizer = Tokenizer.from_file(str(TOKENIZER_V4_LARGE_PATH))
    assert tokenizer.get_vocab_size() == VOCAB_SIZE, "Tokenizer vocab mismatch!"
    print(f"Tokenizer loaded: Vocab {tokenizer.get_vocab_size()}")

    # 2. Dataloaders
    train_loader = create_dataloader_v4_large(
        TRAIN_DATA_PATH,
        batch_size=BATCH_SIZE,
        block_size=BLOCK_SIZE,
        shuffle=True,
        tokenizer=tokenizer,
    )
    val_loader = create_dataloader_v4_large(
        VAL_DATA_PATH,
        batch_size=BATCH_SIZE,
        block_size=BLOCK_SIZE,
        shuffle=False,
        tokenizer=tokenizer,
    )
    print(f"Training batches: {len(train_loader):,} | Validation batches: {len(val_loader):,}")

    steps_per_epoch = len(train_loader) // GRADIENT_ACCUMULATION_STEPS
    if args.smoke_test:
        max_steps = 10
    elif args.epochs is not None:
        max_steps = args.epochs * steps_per_epoch
        print(f"\n[Epoch Mode]: Training for {args.epochs} full epoch(s) over the entire dataset.")
        print(f"  Total examples   : {len(train_loader.dataset):,}")
        print(f"  Steps per epoch  : {steps_per_epoch:,}")
        print(f"  Total steps      : {max_steps:,}\n")
    else:
        max_steps = args.max_steps
        epochs_approx = max_steps / steps_per_epoch
        print(f"\n[Step Mode]: Target steps: {max_steps:,} (~{epochs_approx:.2f} epochs over the dataset).\n")

    # 3. Model
    print(f"\nInitializing MiniGPT V4-Large (seed=42)...")
    torch.manual_seed(42)
    model = MiniGPT(
        vocab_size=VOCAB_SIZE,
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        max_sequence_length=BLOCK_SIZE,
        dropout=DROPOUT,
    ).to(DEVICE)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total Parameters : {total_params:,} (~{total_params/1e6:.1f}M)")
    print(f"Device           : {DEVICE}")

    # 4. Optimizer and Scaler
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    amp_enabled = USE_AMP and DEVICE.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    start_step = 0
    best_val_loss = float("inf")

    # Resume support
    if args.resume or args.checkpoint:
        ckpt_path = Path(args.checkpoint) if args.checkpoint else CHECKPOINT_DIR_LARGE / "latest.pt"
        if ckpt_path.exists():
            print(f"Resuming from: {ckpt_path}")
            ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scaler.load_state_dict(ckpt["scaler_state_dict"])
            start_step = ckpt["step"]
            best_val_loss = ckpt["best_val_loss"]
            print(f"  Resumed at step {start_step} (best val loss: {best_val_loss:.4f})")

    # Logging
    LOG_DIR_LARGE.mkdir(parents=True, exist_ok=True)
    log_file_path = LOG_DIR_LARGE / "training_log.csv"
    if not (args.resume and log_file_path.exists()):
        with open(log_file_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["step", "train_loss", "val_loss", "learning_rate"])

    # Initial loss
    print("\nComputing baseline validation loss...")
    initial_val = estimate_loss(model, val_loader, eval_batches=min(5, len(val_loader)))
    print(f"Initial Validation Loss: {initial_val:.4f}\n")
    if initial_val < best_val_loss:
        best_val_loss = initial_val

    # Training Loop
    train_iter = iter(train_loader)
    model.train()
    accum_loss = 0.0
    start_time = time.time()

    print(f"Beginning training loop (step {start_step} to {max_steps})...\n")

    for step in range(start_step, max_steps):
        lr = get_learning_rate(step, max_steps)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0

        for micro_step in range(GRADIENT_ACCUMULATION_STEPS):
            try:
                x, y = next(train_iter)
            except StopIteration:
                train_iter = iter(train_loader)
                x, y = next(train_iter)

            x = x.to(DEVICE)
            y = y.to(DEVICE)

            with torch.autocast(device_type=DEVICE.type, dtype=torch.float16 if amp_enabled else torch.float32):
                logits = model(x)
                loss = F.cross_entropy(
                    logits.reshape(-1, VOCAB_SIZE).float(),
                    y.reshape(-1),
                    ignore_index=-100,
                )
                loss = loss / GRADIENT_ACCUMULATION_STEPS

            scaler.scale(loss).backward()
            step_loss += loss.item() * GRADIENT_ACCUMULATION_STEPS

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        scaler.step(optimizer)
        scaler.update()

        accum_loss += step_loss

        # Logging
        if (step + 1) % LOG_INTERVAL == 0 or step == start_step:
            avg_loss = accum_loss / (LOG_INTERVAL if step != start_step else 1)
            accum_loss = 0.0
            elapsed = time.time() - start_time
            ms_per_step = (elapsed / (step + 1 - start_step)) * 1000
            print(
                f"Step {step+1:5d}/{max_steps:5d} | "
                f"Train Loss: {avg_loss:.4f} | "
                f"LR: {lr:.2e} | "
                f"{ms_per_step:.1f}ms/step"
            )

        # Validation & Checkpointing
        if (step + 1) % EVAL_INTERVAL == 0 or (step + 1) == max_steps:
            val_loss = estimate_loss(model, val_loader)
            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss

            print(
                f"\n>>> [EVAL] Step {step+1:5d} | "
                f"Val Loss: {val_loss:.4f} "
                f"{'(NEW BEST!)' if is_best else ''} | "
                f"Best: {best_val_loss:.4f}\n"
            )

            with open(log_file_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([step + 1, round(step_loss, 4), round(val_loss, 4), f"{lr:.2e}"])

            save_checkpoint(model, optimizer, scaler, step + 1, val_loss, best_val_loss, "latest.pt")
            if is_best:
                save_checkpoint(model, optimizer, scaler, step + 1, val_loss, best_val_loss, "best.pt")

    print("\n" + "=" * 70)
    print(f"MINIGPT V4-LARGE TRAINING COMPLETE! Final Best Val Loss: {best_val_loss:.4f}")
    print(f"Checkpoints saved to: {CHECKPOINT_DIR_LARGE}")
    print("=" * 70)


if __name__ == "__main__":
    main()
