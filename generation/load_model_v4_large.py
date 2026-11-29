from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
from tokenizers import Tokenizer
from model.gpt import MiniGPT
from training.config_v4_large import (
    TOKENIZER_V4_LARGE_PATH,
    CHECKPOINT_DIR_LARGE,
    VOCAB_SIZE,
    EMBEDDING_DIM,
    NUM_HEADS,
    NUM_LAYERS,
    BLOCK_SIZE,
    DROPOUT,
    DEVICE,
)


def load_model_v4_large(checkpoint_name="best.pt"):
    checkpoint_path = CHECKPOINT_DIR_LARGE / checkpoint_name
    if not checkpoint_path.exists():
        # Fallback to latest.pt if best.pt is not yet saved
        checkpoint_path = CHECKPOINT_DIR_LARGE / "latest.pt"

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"V4-Large checkpoint not found in {CHECKPOINT_DIR_LARGE}.\n"
            f"Please run training first."
        )

    if not TOKENIZER_V4_LARGE_PATH.exists():
        raise FileNotFoundError(f"V4-Large tokenizer not found at {TOKENIZER_V4_LARGE_PATH}")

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
    print(f"MiniGPT V4-Large loaded from: {checkpoint_path} (step {checkpoint.get('step')})")
    return model, tokenizer, DEVICE
