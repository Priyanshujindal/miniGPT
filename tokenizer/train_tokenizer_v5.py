"""
Train a Byte-Level BPE Tokenizer for MiniGPT V5 (Vocab 8,192)
Trained on Simple English Wikipedia (~240,000 articles) combined with
the Conversational Instruction dataset (~48,000 dialogues).
"""

import json
from pathlib import Path
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WIKI_TRAIN_PATH = PROJECT_ROOT / "data" / "wikipedia_v5" / "wikipedia_train.txt"
CONV_TRAIN_PATH = PROJECT_ROOT / "data" / "conversations_v4_large" / "train.jsonl"

TOKENIZER_OUTPUT_PATH = PROJECT_ROOT / "data" / "tokenizer" / "bpe_tokenizer_v5.json"
REPORT_OUTPUT_PATH = PROJECT_ROOT / "data" / "tokenizer" / "tokenizer_v5_report.json"

TARGET_VOCAB_SIZE = 8192
SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|pad|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|endofturn|>",
]


def text_iterator():
    """Stream text from both Simple Wikipedia and conversational instruction datasets."""
    # 1. Stream Wikipedia articles
    if WIKI_TRAIN_PATH.exists():
        print(f"Streaming from {WIKI_TRAIN_PATH}...")
        with open(WIKI_TRAIN_PATH, "r", encoding="utf-8", errors="ignore") as f:
            buffer = []
            for line in f:
                buffer.append(line)
                if len(buffer) >= 1000:
                    yield "".join(buffer)
                    buffer = []
            if buffer:
                yield "".join(buffer)

    # 2. Stream Conversational Dialogue text
    if CONV_TRAIN_PATH.exists():
        print(f"Streaming from {CONV_TRAIN_PATH}...")
        with open(CONV_TRAIN_PATH, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                    for msg in item.get("messages", []):
                        content = msg.get("content", "").strip()
                        if content:
                            yield content
                except Exception:
                    continue


def main():
    print("=" * 65)
    print(f"TRAINING MINIGPT V5 BPE TOKENIZER (VOCAB {TARGET_VOCAB_SIZE})")
    print("=" * 65)

    tokenizer = Tokenizer(models.BPE(unk_token=None))
    tokenizer.normalizer = normalizers.NFKC()
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=TARGET_VOCAB_SIZE,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )

    print(f"Training BPE model with target vocab size {TARGET_VOCAB_SIZE}...")
    tokenizer.train_from_iterator(text_iterator(), trainer=trainer)

    TOKENIZER_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(TOKENIZER_OUTPUT_PATH))
    print(f"\nTokenizer saved to: {TOKENIZER_OUTPUT_PATH}")

    actual_vocab_size = tokenizer.get_vocab_size()
    print(f"Trained vocabulary size: {actual_vocab_size}")

    # Verify special tokens
    special_token_map = {}
    for st in SPECIAL_TOKENS:
        tid = tokenizer.token_to_id(st)
        special_token_map[st] = tid
        print(f"  Special token '{st}': ID {tid}")
        assert tid is not None, f"Special token {st} missing from vocabulary!"

    # Test sample sentences
    test_phrases = [
        "Hello! Can you write a Python function to sort a list?",
        "Is it good to kill somebody? No, taking a life is illegal and unethical.",
        "Albert Einstein was a German-born theoretical physicist.",
    ]
    print("\nRound-trip tests:")
    for phrase in test_phrases:
        enc = tokenizer.encode(phrase)
        dec = tokenizer.decode(enc.ids)
        print(f"  Input : {phrase}")
        print(f"  Tokens: {len(enc.ids)} tokens -> {enc.ids[:8]}...")
        print(f"  Decoded: {dec}")
        assert dec.strip() == phrase.strip(), f"Roundtrip decoding mismatch for: {phrase}"

    # Save metadata report
    report = {
        "target_vocab_size": TARGET_VOCAB_SIZE,
        "actual_vocab_size": actual_vocab_size,
        "special_tokens": special_token_map,
        "roundtrip_test": "PASSED",
    }
    with open(REPORT_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Report saved to: {REPORT_OUTPUT_PATH}\n")


if __name__ == "__main__":
    main()
