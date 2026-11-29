import json
import torch
from torch.utils.data import Dataset, DataLoader
from tokenizers import Tokenizer
from training.config_v4_large import (
    TOKENIZER_V4_LARGE_PATH,
    SYSTEM_TOKEN,
    USER_TOKEN,
    ASSISTANT_TOKEN,
    END_OF_TURN_TOKEN,
    BLOCK_SIZE,
    END_OF_TURN_TOKEN_ID,
)


def format_conversation_tokens(messages, tokenizer, block_size=BLOCK_SIZE):
    """
    Format a multi-turn conversation into input_ids and target labels
    with ASSISTANT-ONLY LOSS MASKING.
    Non-assistant tokens are labeled with -100 so cross entropy ignores them.
    """
    input_tokens = []
    target_tokens = []

    for msg in messages:
        role = msg["role"]
        content = msg["content"].strip()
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
            suffix = END_OF_TURN_TOKEN
            is_assistant = True
        else:
            continue

        segment_text = f"{prefix}{content}{suffix}"
        encoded_ids = tokenizer.encode(segment_text).ids

        input_tokens.extend(encoded_ids)
        if is_assistant:
            # Model is trained to predict assistant tokens
            target_tokens.extend(encoded_ids)
        else:
            # Prompt tokens are masked with -100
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
        x = x + [0] * pad_len
        y = y + [-100] * pad_len

    return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


class ConversationDatasetV4Large(Dataset):
    def __init__(self, jsonl_path, tokenizer=None, block_size=BLOCK_SIZE, max_samples=None):
        self.block_size = block_size
        self.samples = []

        if tokenizer is None:
            tokenizer = Tokenizer.from_file(str(TOKENIZER_V4_LARGE_PATH))
        self.tokenizer = tokenizer

        print(f"Loading conversations from: {jsonl_path}...")
        valid_count = 0
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                item = json.loads(line)
                messages = item.get("messages", [])
                if messages:
                    self.samples.append(messages)
                    valid_count += 1
                if max_samples and valid_count >= max_samples:
                    break

        print(f"  Loaded {len(self.samples):,} conversation records.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        messages = self.samples[idx]
        x, y = format_conversation_tokens(messages, self.tokenizer, self.block_size)
        if x is None:
            # Fallback to zeroed tensors if empty
            x = torch.zeros(self.block_size, dtype=torch.long)
            y = torch.full((self.block_size,), -100, dtype=torch.long)
        return x, y


def create_dataloader_v4_large(
    jsonl_path,
    batch_size=16,
    block_size=BLOCK_SIZE,
    shuffle=True,
    tokenizer=None,
    max_samples=None,
    num_workers=0,
):
    dataset = ConversationDatasetV4Large(
        jsonl_path=jsonl_path,
        tokenizer=tokenizer,
        block_size=block_size,
        max_samples=max_samples,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
    )
