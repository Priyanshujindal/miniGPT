"""
Interactive CLI Chat with MiniGPT V5 (~35.8M parameters)
Stage 1: Pretrained on Simple English Wikipedia (~80M tokens)
Stage 2: Instruction Fine-Tuned on 50,000+ Dialogues
"""

import os
import sys
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F
from torch.amp import autocast
from tokenizers import Tokenizer
from model.gpt import MiniGPT
from training.config_v5 import (
    TOKENIZER_V5_PATH,
    CHECKPOINT_DIR_V5_SFT,
    CHECKPOINT_DIR_V5_PRETRAIN,
    VOCAB_SIZE,
    EMBEDDING_DIM,
    NUM_HEADS,
    NUM_LAYERS,
    BLOCK_SIZE,
    DROPOUT,
    USER_TOKEN,
    ASSISTANT_TOKEN,
    SYSTEM_TOKEN,
    END_OF_TURN_TOKEN,
    END_OF_TEXT_TOKEN,
    DEVICE,
    USE_AMP,
)


def load_model_v5(checkpoint_type="sft"):
    if checkpoint_type == "sft":
        ckpt_path = CHECKPOINT_DIR_V5_SFT / "best.pt"
        if not ckpt_path.exists():
            ckpt_path = CHECKPOINT_DIR_V5_SFT / "latest.pt"
    else:
        ckpt_path = CHECKPOINT_DIR_V5_PRETRAIN / "best.pt"
        if not ckpt_path.exists():
            ckpt_path = CHECKPOINT_DIR_V5_PRETRAIN / "latest.pt"

    # Fallback check
    if not ckpt_path.exists():
        pretrain_fallback = CHECKPOINT_DIR_V5_PRETRAIN / "best.pt"
        if pretrain_fallback.exists():
            print(f"Note: SFT checkpoint not found, falling back to Pretrained Foundation model at {pretrain_fallback}")
            ckpt_path = pretrain_fallback
        else:
            raise FileNotFoundError(f"No V5 checkpoint found in {CHECKPOINT_DIR_V5_SFT} or {CHECKPOINT_DIR_V5_PRETRAIN}")

    tokenizer = Tokenizer.from_file(str(TOKENIZER_V5_PATH))
    vocab_size = tokenizer.get_vocab_size()

    checkpoint = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model = MiniGPT(
        vocab_size=vocab_size,
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        max_sequence_length=BLOCK_SIZE,
        dropout=DROPOUT,
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"Loaded MiniGPT V5 (~35.8M) from: {ckpt_path} (step {checkpoint.get('step', 'N/A')}, val loss {checkpoint.get('val_loss', 'N/A')})")
    return model, tokenizer


def generate_response(model, tokenizer, prompt, max_new_tokens=120, temperature=0.6, top_k=40, repetition_penalty=1.15):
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

        # Repetition penalty
        if repetition_penalty != 1.0 and generated_ids:
            for prev_id in set(generated_ids):
                if next_token_logits[0, prev_id] < 0:
                    next_token_logits[0, prev_id] *= repetition_penalty
                else:
                    next_token_logits[0, prev_id] /= repetition_penalty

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

    return tokenizer.decode(generated_ids).strip()


def chat_loop(model_type="sft"):
    print("=" * 65)
    print("MINIGPT V5 (~35.8M PARAMETERS) INTERACTIVE CHAT")
    print("=" * 65)

    model, tokenizer = load_model_v5(model_type)

    history = []
    print("\nCommands:")
    print("  'exit' or 'quit' : End conversation")
    print("  'clear' or 'reset': Start fresh session\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("exit", "quit"):
            print("Session ended.")
            break

        if user_input.lower() in ("clear", "reset"):
            history = []
            print("--- Conversation reset ---")
            continue

        history.append(("user", user_input))

        # Format prompt with conversation context
        prompt = ""
        for role, text in history:
            if role == "user":
                prompt += f"{USER_TOKEN}{text}{END_OF_TURN_TOKEN}"
            elif role == "assistant":
                prompt += f"{ASSISTANT_TOKEN}{text}{END_OF_TURN_TOKEN}"
        prompt += ASSISTANT_TOKEN

        response = generate_response(model, tokenizer, prompt)
        history.append(("assistant", response))
        print(f"\nMiniGPT V5: {response}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--type", choices=["sft", "pretrain"], default="sft")
    args = parser.parse_args()
    chat_loop(args.type)
