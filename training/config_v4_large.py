import os
from pathlib import Path
import torch

# Project root path
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Tokenizer paths
TOKENIZER_V4_LARGE_PATH = PROJECT_ROOT / "data" / "tokenizer" / "bpe_tokenizer_v4_large.json"
TOKENIZER_V4_LARGE_REPORT_PATH = PROJECT_ROOT / "data" / "tokenizer" / "tokenizer_v4_large_report.json"

# Dataset paths
DATA_DIR_V4_LARGE = PROJECT_ROOT / "data" / "conversations_v4_large"
TRAIN_DATA_PATH = DATA_DIR_V4_LARGE / "train.jsonl"
VAL_DATA_PATH = DATA_DIR_V4_LARGE / "validation.jsonl"
DATASET_REPORT_PATH = DATA_DIR_V4_LARGE / "dataset_report.json"

# Checkpoint directory (completely separate)
CHECKPOINT_DIR_LARGE = PROJECT_ROOT / "checkpoints_tokenizer_v4_large"
LOG_DIR_LARGE = PROJECT_ROOT / "logs_tokenizer_v4_large"

# Special Tokens
END_TOKEN = "<|end|>"
SYSTEM_TOKEN = "<|system|>"
USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"
END_OF_TURN_TOKEN = "<|endofturn|>"

END_TOKEN_ID = 0
SYSTEM_TOKEN_ID = 1
USER_TOKEN_ID = 2
ASSISTANT_TOKEN_ID = 3
END_OF_TURN_TOKEN_ID = 4

# Scaled Model Architecture (~12.3 Million Parameters)
VOCAB_SIZE = 4096
EMBEDDING_DIM = 384       # Scaled up from 256
NUM_HEADS = 6             # 6 heads * 64 head_dim = 384
NUM_LAYERS = 6            # Scaled up from 4
BLOCK_SIZE = 256          # Doubled context window (256 tokens)
DROPOUT = 0.1

# Training Hyperparameters
BATCH_SIZE = 16
GRADIENT_ACCUMULATION_STEPS = 2   # Effective batch size = 32
LEARNING_RATE = 3e-4
MIN_LEARNING_RATE = 3e-5
WEIGHT_DECAY = 0.1
WARMUP_STEPS = 200
GRAD_CLIP = 1.0

EVAL_INTERVAL = 250
EVAL_BATCHES = 30
LOG_INTERVAL = 25
SAVE_INTERVAL = 500

MAX_STEPS = 5000          # 5,000 steps * 32 effective batch = 160,000 sequences
USE_AMP = True

DEVICE = (
    torch.device("cpu")
    if os.getenv("FORCE_CPU", "false").lower() in ("1", "true", "yes")
    else torch.device("cuda" if torch.cuda.is_available() else "cpu")
)
