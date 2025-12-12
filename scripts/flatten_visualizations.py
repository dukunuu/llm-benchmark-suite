#!/usr/bin/env python3
"""
Flatten visualization file structure to {benchmark}_{image}.png format.
"""

import shutil
from pathlib import Path


def flatten_visualizations(
    source_dir: str = "output/visualizations",
    output_dir: str = "output/visualizations_flat"
):
    """
    Copy visualization files to a flat directory structure with {benchmark}_{image}.png naming.

    Args:
        source_dir: Source directory with nested structure (benchmark/image.png)
        output_dir: Output directory for flattened structure (benchmark_image.png)
    """
    source_path = Path(source_dir)
    output_path = Path(output_dir)

    if not source_path.exists():
        print(f"Error: Source directory not found at {source_path}")
        return

    # Create output directory
    output_path.mkdir(parents=True, exist_ok=True)

    # Define benchmark categories
    categories = ["reasoning", "safety", "tools"]
    viz_types = ["pass_rates", "performance", "token_usage", "cost_comparison"]

    copied_files = []

    for category in categories:
        category_dir = source_path / category

        if not category_dir.exists():
            print(f"Warning: Category directory not found: {category_dir}")
            continue

        for viz_type in viz_types:
            source_file = category_dir / f"{viz_type}.png"

            if not source_file.exists():
                print(f"Warning: Missing {source_file}")
                continue

            # Create flattened filename: {benchmark}_{image}.png
            flattened_name = f"{category}_{viz_type}.png"
            dest_file = output_path / flattened_name

            # Copy file
            shutil.copy2(source_file, dest_file)
            copied_files.append((source_file, dest_file))
            print(f"  {category}/{viz_type}.png -> {flattened_name}")

    print(f"\nSuccessfully copied {len(copied_files)} files to {output_path}")

    # List all files in output directory
    print(f"\nFiles in {output_path}:")
    for file in sorted(output_path.glob("*.png")):
        print(f"  - {file.name}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Flatten visualization file structure to {benchmark}_{image}.png format"
    )
    parser.add_argument(
        "--source",
        type=str,
        default="output/visualizations",
        help="Source directory with nested structure (default: output/visualizations)"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output/visualizations_flat",
        help="Output directory for flattened files (default: output/visualizations_flat)"
    )

    args = parser.parse_args()
    flatten_visualizations(args.source, args.output)
