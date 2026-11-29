from pathlib import Path
import os
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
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
    DEVICE,
)


def load_model_v5(checkpoint_name="best.pt"):
    """
    Load MiniGPT V5 (~35.8M parameters).
    Prefers v5_inference.pt in DEPLOY_V5_ONLY mode or when best.pt is absent,
    and falls back from SFT checkpoints to pretrain checkpoints.
    """
    deploy_v5_only = os.getenv("DEPLOY_V5_ONLY", "false").lower() in ("1", "true", "yes")
    inference_ckpt = CHECKPOINT_DIR_V5_SFT / "v5_inference.pt"

    if deploy_v5_only and inference_ckpt.exists():
        ckpt_path = inference_ckpt
    else:
        ckpt_path = CHECKPOINT_DIR_V5_SFT / checkpoint_name
        if not ckpt_path.exists():
            ckpt_path = inference_ckpt
        if not ckpt_path.exists():
            ckpt_path = CHECKPOINT_DIR_V5_SFT / "latest.pt"

    if not ckpt_path.exists():
        # Fall back to pretrain checkpoint
        ckpt_path = CHECKPOINT_DIR_V5_PRETRAIN / checkpoint_name
        if not ckpt_path.exists():
            ckpt_path = CHECKPOINT_DIR_V5_PRETRAIN / "latest.pt"

    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"V5 checkpoint not found in {CHECKPOINT_DIR_V5_SFT} or {CHECKPOINT_DIR_V5_PRETRAIN}.\n"
            f"Please run V5 training first."
        )

    if not TOKENIZER_V5_PATH.exists():
        raise FileNotFoundError(f"V5 tokenizer not found at {TOKENIZER_V5_PATH}")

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

    state_dict = {k: v.float() for k, v in checkpoint["model_state_dict"].items()}
    model.load_state_dict(state_dict)
    model.eval()
    print(f"MiniGPT V5 loaded from: {ckpt_path} (step {checkpoint.get('step', 'N/A')}, device: {DEVICE})")
    return model, tokenizer, DEVICE
