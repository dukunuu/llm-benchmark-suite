#!/usr/bin/env python3
"""
Combine all benchmark visualizations into a single PDF file.
"""

import os
from pathlib import Path
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image
import matplotlib.pyplot as plt

def combine_visualizations_to_pdf(output_path: str = "output/all_visualizations.pdf"):
    """
    Combine all PNG visualizations from output/visualizations into a single PDF.

    Args:
        output_path: Path where the combined PDF will be saved
    """
    base_dir = Path("output/visualizations")

    if not base_dir.exists():
        print(f"Error: Visualizations directory not found at {base_dir}")
        return

    # Define benchmark categories and visualization types in desired order
    categories = ["reasoning", "safety", "tools"]
    viz_types = ["pass_rates", "performance", "token_usage", "cost_comparison"]

    # Collect all visualization files in order
    viz_files = []
    for category in categories:
        for viz_type in viz_types:
            file_path = base_dir / category / f"{viz_type}.png"
            if file_path.exists():
                viz_files.append((category, viz_type, file_path))
            else:
                print(f"Warning: Missing {file_path}")

    if not viz_files:
        print("Error: No visualization files found!")
        return

    print(f"Found {len(viz_files)} visualizations to combine")

    # Create PDF with all visualizations
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with PdfPages(output_file) as pdf:
        for category, viz_type, file_path in viz_files:
            # Load image
            img = Image.open(file_path)

            # Create figure
            fig = plt.figure(figsize=(11, 8.5))  # Letter size landscape
            ax = fig.add_subplot(111)

            # Display image
            ax.imshow(img)
            ax.axis('off')

            # Add title
            title = f"{category.upper()} - {viz_type.replace('_', ' ').title()}"
            fig.suptitle(title, fontsize=16, fontweight='bold', y=0.98)

            # Save to PDF
            pdf.savefig(fig, bbox_inches='tight', dpi=150)
            plt.close(fig)

            print(f"  Added: {category}/{viz_type}.png")

    print(f"\nSuccessfully created PDF: {output_file}")
    print(f"Total pages: {len(viz_files)}")

    # Get file size
    file_size_mb = output_file.stat().st_size / (1024 * 1024)
    print(f"File size: {file_size_mb:.2f} MB")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Combine all benchmark visualizations into a single PDF"
    )
    parser.add_argument(
        "--output",
        type=str,
        default="output/all_visualizations.pdf",
        help="Output PDF path (default: output/all_visualizations.pdf)"
    )

    args = parser.parse_args()
    combine_visualizations_to_pdf(args.output)
