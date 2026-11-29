"""
High-Performance Memory-Mapped Dataset for MiniGPT V5 Foundation Pretraining.
Provides instant O(1) random chunk sampling directly from binary token arrays.
"""

import sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.config_v5 import (
    WIKI_DATA_DIR,
    BLOCK_SIZE,
)


class PretrainMemmapDataset(Dataset):
    """
    Continuous causal language modeling dataset backed by uint16 memory-mapped tokens.
    """

    def __init__(self, bin_path: Path, block_size: int = BLOCK_SIZE):
        super().__init__()
        self.bin_path = Path(bin_path)
        self.block_size = block_size

        if not self.bin_path.exists():
            raise FileNotFoundError(f"Binary file not found: {self.bin_path}")

        # Memory map the binary file without loading everything into memory
        self.data = np.memmap(str(self.bin_path), dtype=np.uint16, mode="r")
        self.total_tokens = len(self.data)
        self.num_chunks = max(0, self.total_tokens - self.block_size)

        print(f"Loaded {self.bin_path.name}: {self.total_tokens:,} tokens (~{self.num_chunks:,} samples).")

    def __len__(self):
        return self.num_chunks

    def __getitem__(self, idx):
        # Read block_size + 1 contiguous tokens
        chunk = torch.from_numpy((self.data[idx : idx + self.block_size + 1]).astype(np.int64))
        x = chunk[:-1]
        y = chunk[1:]
        return x, y


def get_pretrain_batch(data: np.memmap, batch_size: int, block_size: int, device: torch.device):
    """Ultra-fast random batch sampler directly from memory-mapped tokens."""
    high = len(data) - block_size - 1
    indices = torch.randint(0, high, (batch_size,))
    x_list = []
    y_list = []
    for idx in indices.tolist():
        chunk = torch.from_numpy((data[idx : idx + block_size + 1]).astype(np.int64))
        x_list.append(chunk[:-1])
        y_list.append(chunk[1:])

    x = torch.stack(x_list).to(device)
    y = torch.stack(y_list).to(device)
    return x, y
