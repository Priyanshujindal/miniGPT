"""
Download and prepare Simple English Wikipedia for MiniGPT V5 Foundation Pretraining.
Extracts clean plain-text articles and splits into train and validation sets.
"""

import os
import sys
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "data" / "wikipedia_v5"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_TXT_PATH = OUTPUT_DIR / "wikipedia_train.txt"
VAL_TXT_PATH = OUTPUT_DIR / "wikipedia_val.txt"
REPORT_PATH = OUTPUT_DIR / "dataset_report.json"


def main():
    print("=" * 65)
    print("DOWNLOADING & PREPARING SIMPLE ENGLISH WIKIPEDIA (V5)")
    print("=" * 65)

    import datasets

    dataset_loaded = None
    dataset_candidates = [
        ("wikimedia/wikipedia", "20231101.simple"),
        ("legacy-datasets/wikipedia", "20220301.simple"),
        ("pszemraj/simple_wikipedia", None),
    ]

    for repo, config in dataset_candidates:
        try:
            print(f"\nAttempting to load: {repo} (config: {config})...")
            if config:
                dataset_loaded = datasets.load_dataset(repo, config, split="train", trust_remote_code=True)
            else:
                dataset_loaded = datasets.load_dataset(repo, split="train", trust_remote_code=True)
            print(f"Successfully loaded {repo} with {len(dataset_loaded):,} articles!")
            break
        except Exception as e:
            print(f"  Failed: {e}")

    if dataset_loaded is None:
        raise RuntimeError("Could not download any Simple Wikipedia dataset variant from Hugging Face.")

    print(f"\nTotal articles: {len(dataset_loaded):,}")

    # Extract clean text
    print("Extracting and cleaning text...")
    total_articles = len(dataset_loaded)
    val_count = min(5000, int(total_articles * 0.05))
    train_count = total_articles - val_count

    print(f"Writing {train_count:,} articles to {TRAIN_TXT_PATH}...")
    train_chars = 0
    with open(TRAIN_TXT_PATH, "w", encoding="utf-8") as f_train:
        for i in range(train_count):
            item = dataset_loaded[i]
            text = item.get("text", "").strip()
            title = item.get("title", "").strip()
            if text and len(text) > 100:
                # Include article title as heading
                f_train.write(f"= {title} =\n\n{text}\n\n<|endoftext|>\n\n")
                train_chars += len(text)
            if (i + 1) % 25000 == 0:
                print(f"  Processed {i + 1:,} / {train_count:,} articles...")

    print(f"Writing {val_count:,} articles to {VAL_TXT_PATH}...")
    val_chars = 0
    with open(VAL_TXT_PATH, "w", encoding="utf-8") as f_val:
        for i in range(train_count, total_articles):
            item = dataset_loaded[i]
            text = item.get("text", "").strip()
            title = item.get("title", "").strip()
            if text and len(text) > 100:
                f_val.write(f"= {title} =\n\n{text}\n\n<|endoftext|>\n\n")
                val_chars += len(text)

    report = {
        "dataset_name": "Simple-English-Wikipedia-V5",
        "total_articles": total_articles,
        "train_articles": train_count,
        "val_articles": val_count,
        "train_bytes_approx": train_chars,
        "val_bytes_approx": val_chars,
        "delimiter": "<|endoftext|>",
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f_rep:
        json.dump(report, f_rep, indent=2)

    print("\n" + "=" * 65)
    print("WIKIPEDIA DATASET PREPARATION COMPLETE!")
    print(f"  Train file: {TRAIN_TXT_PATH} (~{train_chars / (1024*1024):.1f} MB)")
    print(f"  Val file  : {VAL_TXT_PATH} (~{val_chars / (1024*1024):.1f} MB)")
    print("=" * 65)


if __name__ == "__main__":
    main()
