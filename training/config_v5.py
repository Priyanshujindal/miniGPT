"""
Configuration for MiniGPT V5 (~35.8M Parameters Foundation Model)
Stage 1: Pretraining on Simple English Wikipedia (~250MB clean factual corpus)
Stage 2: Instruction Fine-Tuning (SFT) on 50,000+ conversation dialogues
"""

import os
from pathlib import Path
import torch

# Project root path
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Tokenizer paths
TOKENIZER_V5_PATH = PROJECT_ROOT / "data" / "tokenizer" / "bpe_tokenizer_v5.json"
TOKENIZER_V5_REPORT_PATH = PROJECT_ROOT / "data" / "tokenizer" / "tokenizer_v5_report.json"

# Stage 1: Wikipedia Pretraining Dataset paths
WIKI_DATA_DIR = PROJECT_ROOT / "data" / "wikipedia_v5"
WIKI_TRAIN_PATH = WIKI_DATA_DIR / "wikipedia_train.txt"
WIKI_VAL_PATH = WIKI_DATA_DIR / "wikipedia_val.txt"
WIKI_REPORT_PATH = WIKI_DATA_DIR / "dataset_report.json"

# Stage 2: Instruction Fine-Tuning Dataset paths
CONV_DATA_DIR = PROJECT_ROOT / "data" / "conversations_v4_large"
CONV_TRAIN_PATH = CONV_DATA_DIR / "train.jsonl"
CONV_VAL_PATH = CONV_DATA_DIR / "validation.jsonl"

# V5 Checkpoint and Log directories (strictly separate from v1, v2, v3, v4)
CHECKPOINT_DIR_V5 = PROJECT_ROOT / "checkpoints_tokenizer_v5"
CHECKPOINT_DIR_V5_PRETRAIN = CHECKPOINT_DIR_V5 / "pretrain"
CHECKPOINT_DIR_V5_SFT = CHECKPOINT_DIR_V5 / "sft"
LOG_DIR_V5 = PROJECT_ROOT / "logs_tokenizer_v5"

# Special Tokens
END_OF_TEXT_TOKEN = "<|endoftext|>"
PAD_TOKEN = "<|pad|>"
SYSTEM_TOKEN = "<|system|>"
USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"
END_OF_TURN_TOKEN = "<|endofturn|>"

END_OF_TEXT_TOKEN_ID = 0
PAD_TOKEN_ID = 1
SYSTEM_TOKEN_ID = 2
USER_TOKEN_ID = 3
ASSISTANT_TOKEN_ID = 4
END_OF_TURN_TOKEN_ID = 5

# Scaled Model Architecture (~35.8 Million Parameters)
VOCAB_SIZE = 8192
EMBEDDING_DIM = 512          # d_model = 512
NUM_HEADS = 8                # 8 heads * 64 head_dim = 512
NUM_LAYERS = 10              # 10 transformer blocks
BLOCK_SIZE = 256             # 256 tokens context window
DROPOUT = 0.1

# Pretraining Hyperparameters (Stage 1 - Wikipedia)
PRETRAIN_BATCH_SIZE = 16
PRETRAIN_GRAD_ACCUM = 2      # Effective batch size = 32 (32 * 256 = 8,192 tokens/step)
PRETRAIN_LR = 5e-4           # Peak learning rate for pretraining
PRETRAIN_MIN_LR = 5e-5
PRETRAIN_WEIGHT_DECAY = 0.05
PRETRAIN_WARMUP_STEPS = 250
PRETRAIN_MAX_STEPS = 6000    # ~50M tokens pretraining pass
PRETRAIN_EVAL_INTERVAL = 250
PRETRAIN_EVAL_BATCHES = 25
PRETRAIN_SAVE_INTERVAL = 500
PRETRAIN_LOG_INTERVAL = 25

# SFT Hyperparameters (Stage 2 - Instruction Dialogue)
SFT_BATCH_SIZE = 16
SFT_GRAD_ACCUM = 2           # Effective batch size = 32
SFT_LR = 1.5e-4              # Lower LR for fine-tuning
SFT_MIN_LR = 1.5e-5
SFT_WEIGHT_DECAY = 0.05
SFT_WARMUP_STEPS = 150
SFT_MAX_STEPS = 3000
SFT_EVAL_INTERVAL = 200
SFT_SAVE_INTERVAL = 500
SFT_LOG_INTERVAL = 25

GRAD_CLIP = 1.0
USE_AMP = True
DEVICE = (
    torch.device("cpu")
    if os.getenv("FORCE_CPU", "false").lower() in ("1", "true", "yes")
    else torch.device("cuda" if torch.cuda.is_available() else "cpu")
)
