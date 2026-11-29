"""
Interactive CLI Chat with MiniGPT V4-Large (~12.3M parameters)
"""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from tokenizers import Tokenizer
from model.gpt import MiniGPT
from generation.generate import generate
from training.config_v4_large import (
    TOKENIZER_V4_LARGE_PATH,
    CHECKPOINT_DIR_LARGE,
    VOCAB_SIZE,
    EMBEDDING_DIM,
    NUM_HEADS,
    NUM_LAYERS,
    BLOCK_SIZE,
    DROPOUT,
    SYSTEM_TOKEN,
    USER_TOKEN,
    ASSISTANT_TOKEN,
    END_OF_TURN_TOKEN,
    END_OF_TURN_TOKEN_ID,
    END_TOKEN_ID,
    DEVICE,
)


def load_model_v4_large(checkpoint_name="best.pt"):
    checkpoint_path = CHECKPOINT_DIR_LARGE / checkpoint_name
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    tokenizer = Tokenizer.from_file(str(TOKENIZER_V4_LARGE_PATH))
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)

    model = MiniGPT(
        vocab_size=VOCAB_SIZE,
        embedding_dim=EMBEDDING_DIM,
        num_heads=NUM_HEADS,
        num_layers=NUM_LAYERS,
        max_sequence_length=BLOCK_SIZE,
        dropout=DROPOUT,
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"Loaded MiniGPT V4-Large from: {checkpoint_path} (step {checkpoint.get('step')})")
    return model, tokenizer, DEVICE


def format_prompt(messages):
    prompt = ""
    for msg in messages:
        role = msg["role"]
        content = msg["content"].strip()
        if role == "system":
            prompt += f"{SYSTEM_TOKEN}{content}{END_OF_TURN_TOKEN}"
        elif role == "user":
            prompt += f"{USER_TOKEN}{content}{END_OF_TURN_TOKEN}"
        elif role == "assistant":
            prompt += f"{ASSISTANT_TOKEN}{content}{END_OF_TURN_TOKEN}"
    prompt += ASSISTANT_TOKEN
    return prompt


def chat_loop(checkpoint_name="best.pt"):
    print("=" * 65)
    print("MINIGPT V4-LARGE (~12.3M PARAMETERS) CONVERSATIONAL CHAT")
    print("=" * 65)

    model, tokenizer, device = load_model_v4_large(checkpoint_name)
    system_prompt = "You are MiniGPT, a polite and helpful assistant."
    messages = [{"role": "system", "content": system_prompt}]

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
        if user_input.lower() in ["exit", "quit"]:
            print("Goodbye!")
            break
        if user_input.lower() in ["clear", "reset"]:
            messages = [{"role": "system", "content": system_prompt}]
            print("[System] New conversation session started.\n")
            continue

        messages.append({"role": "user", "content": user_input})
        prompt_text = format_prompt(messages)
        encoded = tokenizer.encode(prompt_text)
        input_ids = torch.tensor([encoded.ids], dtype=torch.long, device=device)

        # Context length pruning if exceeding BLOCK_SIZE - 60
        max_prompt_len = BLOCK_SIZE - 60
        if input_ids.shape[1] > max_prompt_len:
            while len(messages) > 2 and input_ids.shape[1] > max_prompt_len:
                messages = [messages[0]] + messages[3:]
                prompt_text = format_prompt(messages)
                encoded = tokenizer.encode(prompt_text)
                input_ids = torch.tensor([encoded.ids], dtype=torch.long, device=device)

        try:
            with torch.inference_mode():
                output_ids = generate(
                    model=model,
                    input_ids=input_ids,
                    max_new_tokens=80,
                    temperature=0.6,
                    top_k=40,
                    repetition_penalty=1.15,
                    eos_token_id=END_OF_TURN_TOKEN_ID,
                )

            new_tokens = output_ids[0].tolist()[input_ids.shape[1] :]
            clean_tokens = []
            for tid in new_tokens:
                if tid in [END_OF_TURN_TOKEN_ID, END_TOKEN_ID]:
                    break
                clean_tokens.append(tid)

            response_text = tokenizer.decode(clean_tokens, skip_special_tokens=True).strip()
            if not response_text:
                response_text = "I am not sure how to answer that yet."

            print(f"\nMiniGPT V4-Large: {response_text}\n")
            messages.append({"role": "assistant", "content": response_text})

        except Exception as e:
            print(f"\n[Generation Error]: {e}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chat with MiniGPT V4-Large")
    parser.add_argument("--checkpoint", default="best.pt", help="Checkpoint name")
    args = parser.parse_args()
    chat_loop(checkpoint_name=args.checkpoint)
