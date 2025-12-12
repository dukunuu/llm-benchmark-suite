#!/usr/bin/env python3
"""
Package Datasets for Benchmarking

This script packages both English and Mongolian datasets into the final format.
- English datasets: Combines raw files from data/raw/english/
- Mongolian datasets: Combines cleaned files from data/processed/mongolian/
"""

import os
import json


def package_language_dataset(language, source_dir, dest_dir):
    """
    Package datasets for a specific language

    Args:
        language: "english" or "mongolian"
        source_dir: Directory containing source .jsonl files
        dest_dir: Directory to write combined datasets
    """
    print(f"\nPackaging {language.upper()} datasets...")
    print(f"  Source: {source_dir}")
    print(f"  Destination: {dest_dir}")

    os.makedirs(dest_dir, exist_ok=True)

    combined = {"reasoning": [], "safety": [], "tool": []}

    if not os.path.exists(source_dir):
        print(f"  ⚠️  Source directory not found: {source_dir}")
        return

    # Read all files in source directory
    for fname in os.listdir(source_dir):
        if not fname.endswith(".jsonl"):
            continue

        # Categorize based on filename
        if "reasoning" in fname:
            cat = "reasoning"
        elif "safety" in fname:
            cat = "safety"
        elif "tool" in fname:
            cat = "tool"
        else:
            continue

        file_path = os.path.join(source_dir, fname)
        with open(file_path, encoding="utf-8") as f:
            for line in f:
                combined[cat].append(json.loads(line))

        print(f"  Loaded {fname} -> {cat}")

    # Write combined files
    for module, rows in combined.items():
        if not rows:
            continue

        output_file = os.path.join(dest_dir, f"{module}.jsonl")
        with open(output_file, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        print(f"  ✅ {module}.jsonl: {len(rows)} items")


def main():
    print("="*80)
    print("PACKAGING DATASETS")
    print("="*80)

    # Package English datasets (from raw data)
    package_language_dataset(
        language="english",
        source_dir="data/raw/english",
        dest_dir="data/processed/english"
    )

    # Package Mongolian datasets (from processed/cleaned data)
    package_language_dataset(
        language="mongolian",
        source_dir="data/processed/mongolian",
        dest_dir="data/processed/mongolian"
    )

    print("\n" + "="*80)
    print("✅ PACKAGING COMPLETE")
    print("="*80)


if __name__ == "__main__":
    main()
