"""
Train a Byte-Level BPE Tokenizer for MiniGPT V4-Large (Vocab 4,096)
Trained directly on the 50,000+ conversation dataset with dedicated special tokens.
"""

import json
from pathlib import Path
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAIN_DATA_PATH = PROJECT_ROOT / "data" / "conversations_v4_large" / "train.jsonl"
TOKENIZER_OUTPUT_PATH = PROJECT_ROOT / "data" / "tokenizer" / "bpe_tokenizer_v4_large.json"
REPORT_OUTPUT_PATH = PROJECT_ROOT / "data" / "tokenizer" / "tokenizer_v4_large_report.json"

TARGET_VOCAB_SIZE = 4096
SPECIAL_TOKENS = [
    "<|end|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|endofturn|>",
]


def text_iterator():
    """Stream conversation text from train.jsonl for tokenizer training."""
    with open(TRAIN_DATA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            for msg in item.get("messages", []):
                content = msg.get("content", "").strip()
                if content:
                    yield content


def main():
    print("=" * 65)
    print(f"TRAINING MINIGPT V4-LARGE BPE TOKENIZER (VOCAB {TARGET_VOCAB_SIZE})")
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

    print("Training BPE model over 48,000+ conversation samples...")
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

    # Round trip test
    test_phrase = "Hello! Can you write a Python function to sort a list?"
    enc = tokenizer.encode(test_phrase)
    dec = tokenizer.decode(enc.ids)
    print(f"\nRound-trip test:")
    print(f"  Input : {test_phrase}")
    print(f"  Tokens: {len(enc.ids)} tokens -> {enc.ids[:8]}...")
    print(f"  Decoded: {dec}")
    assert dec.strip() == test_phrase.strip(), "Roundtrip decoding mismatch!"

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
