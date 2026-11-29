"""
Export a lightweight inference-only checkpoint for MiniGPT V5 deployment.
Strips optimizer and GradScaler states and stores model weights in float16 (~68-72 MB)
so it fits cleanly in Git repositories and deploys rapidly on Hugging Face Spaces.
"""

import sys
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.config_v5 import CHECKPOINT_DIR_V5_SFT


def export_v5_inference(dtype=torch.float16):
    src_path = CHECKPOINT_DIR_V5_SFT / "best.pt"
    dst_path = CHECKPOINT_DIR_V5_SFT / "v5_inference.pt"

    if not src_path.exists():
        raise FileNotFoundError(f"Source checkpoint not found: {src_path}")

    print(f"Loading full checkpoint from: {src_path}")
    ckpt = torch.load(src_path, map_location="cpu", weights_only=False)

    model_state = {
        k: v.to(dtype) for k, v in ckpt["model_state_dict"].items()
    }

    inference_ckpt = {
        "version": ckpt.get("version", "v5"),
        "step": ckpt.get("step"),
        "val_loss": ckpt.get("val_loss"),
        "vocab_size": ckpt.get("vocab_size"),
        "model_config": ckpt.get("model_config"),
        "dtype": str(dtype),
        "model_state_dict": model_state,
    }

    torch.save(inference_ckpt, dst_path)

    src_mb = src_path.stat().st_size / (1024 * 1024)
    dst_mb = dst_path.stat().st_size / (1024 * 1024)
    print(f"Exported inference checkpoint: {dst_path}")
    print(f"Size reduced: {src_mb:.2f} MB -> {dst_mb:.2f} MB")


if __name__ == "__main__":
    export_v5_inference()
