"""
Conversation Dataset for MiniGPT V5 Stage 2 Instruction Fine-Tuning (SFT).
Features:
- Dedicated special tokens (<|system|>, <|user|>, <|assistant|>, <|endofturn|>, <|endoftext|>)
- Assistant-only loss masking (-100 target for prompt tokens)
- Fast batch collation
"""

import sys
import json
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.config_v5 import (
    TOKENIZER_V5_PATH,
    SYSTEM_TOKEN,
    USER_TOKEN,
    ASSISTANT_TOKEN,
    END_OF_TURN_TOKEN,
    END_OF_TEXT_TOKEN,
    PAD_TOKEN_ID,
    BLOCK_SIZE,
)


def format_conversation_tokens_v5(messages, tokenizer, block_size=BLOCK_SIZE):
    """
    Format a multi-turn conversation into input_ids and target labels
    with ASSISTANT-ONLY LOSS MASKING (-100 on non-assistant tokens).
    """
    input_tokens = []
    target_tokens = []

    for msg in messages:
        role = msg.get("role", "")
        content = msg.get("content", "").strip()
        if not content:
            continue

        if role == "system":
            prefix = SYSTEM_TOKEN
            suffix = END_OF_TURN_TOKEN
            is_assistant = False
        elif role == "user":
            prefix = USER_TOKEN
            suffix = END_OF_TURN_TOKEN
            is_assistant = False
        elif role == "assistant":
            prefix = ASSISTANT_TOKEN
            suffix = END_OF_TURN_TOKEN + END_OF_TEXT_TOKEN
            is_assistant = True
        else:
            continue

        segment_text = f"{prefix}{content}{suffix}"
        encoded_ids = tokenizer.encode(segment_text).ids

        input_tokens.extend(encoded_ids)
        if is_assistant:
            target_tokens.extend(encoded_ids)
        else:
            target_tokens.extend([-100] * len(encoded_ids))

    if not input_tokens or not any(t != -100 for t in target_tokens):
        return None, None

    # Context window truncation
    if len(input_tokens) > block_size + 1:
        input_tokens = input_tokens[: block_size + 1]
        target_tokens = target_tokens[: block_size + 1]

    # Autoregressive shift: x = tokens[:-1], y = targets[1:]
    x = input_tokens[:-1]
    y = target_tokens[1:]

    # Pad up to block_size
    pad_len = block_size - len(x)
    if pad_len > 0:
        x = x + [PAD_TOKEN_ID] * pad_len
        y = y + [-100] * pad_len

    return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


class ConversationDatasetV5(Dataset):
    def __init__(self, jsonl_path, tokenizer=None, block_size=BLOCK_SIZE, max_samples=None):
        self.block_size = block_size
        self.samples = []

        if tokenizer is None:
            tokenizer = Tokenizer.from_file(str(TOKENIZER_V5_PATH))
        self.tokenizer = tokenizer

        print(f"Loading conversations from: {jsonl_path}...")
        valid_count = 0
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                    messages = item.get("messages", [])
                    x, y = format_conversation_tokens_v5(messages, self.tokenizer, block_size=self.block_size)
                    if x is not None:
                        self.samples.append((x, y))
                        valid_count += 1
                        if max_samples and valid_count >= max_samples:
                            break
                except Exception:
                    continue

        print(f"Loaded {len(self.samples):,} valid conversation sequences.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


def create_dataloader_v5_sft(jsonl_path, batch_size=16, shuffle=True, max_samples=None, tokenizer=None):
    dataset = ConversationDatasetV5(jsonl_path, tokenizer=tokenizer, max_samples=max_samples)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=True if torch.cuda.is_available() else False,
    )
