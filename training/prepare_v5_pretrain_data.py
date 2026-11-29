"""
Pre-tokenize Wikipedia corpus for MiniGPT V5 Foundation Pretraining.
Saves token IDs as memory-mapped binary files (uint16) for lightning-fast training.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from tokenizers import Tokenizer

from training.config_v5 import (
    TOKENIZER_V5_PATH,
    WIKI_TRAIN_PATH,
    WIKI_VAL_PATH,
    WIKI_DATA_DIR,
    END_OF_TEXT_TOKEN_ID,
)

TRAIN_BIN_PATH = WIKI_DATA_DIR / "train.bin"
VAL_BIN_PATH = WIKI_DATA_DIR / "val.bin"


def process_file(text_path: Path, bin_path: Path, tokenizer: Tokenizer, batch_lines: int = 2000):
    print(f"\nProcessing {text_path.name} -> {bin_path.name}...")
    if not text_path.exists():
        raise FileNotFoundError(f"Missing text file: {text_path}")

    all_ids = []
    line_buffer = []

    with open(text_path, "r", encoding="utf-8", errors="ignore") as f:
        for line_num, line in enumerate(f, 1):
            stripped = line.strip()
            if stripped:
                line_buffer.append(stripped)

            if len(line_buffer) >= batch_lines:
                encoded_batch = tokenizer.encode_batch(line_buffer)
                for enc in encoded_batch:
                    all_ids.extend(enc.ids)
                    all_ids.append(END_OF_TEXT_TOKEN_ID)
                line_buffer = []

                if line_num % 100000 == 0:
                    print(f"  Processed {line_num:,} lines ({len(all_ids):,} tokens accumulated)...")

        # Remaining buffer
        if line_buffer:
            encoded_batch = tokenizer.encode_batch(line_buffer)
            for enc in encoded_batch:
                all_ids.extend(enc.ids)
                all_ids.append(END_OF_TEXT_TOKEN_ID)

    tokens_arr = np.array(all_ids, dtype=np.uint16)
    print(f"Total tokens for {text_path.name}: {len(tokens_arr):,} tokens.")
    print(f"Writing binary array to {bin_path}...")
    tokens_arr.tofile(bin_path)
    file_size_mb = bin_path.stat().st_size / (1024 * 1024)
    print(f"Saved {bin_path.name}: {file_size_mb:.2f} MB")
    return len(tokens_arr)


def main():
    print("=" * 65)
    print("MINIGPT V5 WIKIPEDIA BINARY TOKEN PREPARATION")
    print("=" * 65)

    if not TOKENIZER_V5_PATH.exists():
        raise FileNotFoundError(f"Missing V5 tokenizer at: {TOKENIZER_V5_PATH}")

    print(f"Loading V5 BPE Tokenizer from {TOKENIZER_V5_PATH}...")
    tokenizer = Tokenizer.from_file(str(TOKENIZER_V5_PATH))

    # Process validation set first (fast check)
    val_tokens = process_file(WIKI_VAL_PATH, VAL_BIN_PATH, tokenizer)

    # Process training set
    train_tokens = process_file(WIKI_TRAIN_PATH, TRAIN_BIN_PATH, tokenizer)

    print("\n" + "=" * 65)
    print("BINARY PREPARATION COMPLETE!")
    print(f"  Train: {train_tokens:,} tokens ({TRAIN_BIN_PATH})")
    print(f"  Val  : {val_tokens:,} tokens ({VAL_BIN_PATH})")
    print("=" * 65)


if __name__ == "__main__":
    main()
