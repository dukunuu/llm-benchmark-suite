#!/usr/bin/env python3
"""
Prepare All Benchmark Data

This script runs all data preparation steps in the correct order:
1. Extract raw English datasets from HuggingFace
2. Clean/translate Mongolian datasets using LLM
3. Package both English and Mongolian datasets

Usage:
    python prepare_data.py                    # Run all steps
    python prepare_data.py --skip-extract     # Skip extraction (use existing raw data)
    python prepare_data.py --skip-cleanup     # Skip LLM cleanup (use existing cleaned data)
    python prepare_data.py --only-package     # Only run packaging step
"""

import argparse
import subprocess
import sys
import os
from pathlib import Path
from datetime import datetime


# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
DATA_PREP_DIR = PROJECT_ROOT / "data_preparation"


def run_script(script_name: str, description: str) -> bool:
    """
    Run a data preparation script

    Args:
        script_name: Name of the Python script to run
        description: Human-readable description of what the script does

    Returns:
        True if successful, False otherwise
    """
    print("\n" + "="*80)
    print(f"STEP: {description}")
    print("="*80)
    print(f"Running: {script_name}")
    print()

    script_path = DATA_PREP_DIR / script_name

    if not script_path.exists():
        print(f"❌ Script not found: {script_path}")
        return False

    try:
        # Run the script using uv run python
        result = subprocess.run(
            ["uv", "run", "python", str(script_path)],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=False,
            text=True
        )

        print(f"\n✅ {description} completed successfully")
        return True

    except subprocess.CalledProcessError as e:
        print(f"\n❌ {description} failed with exit code {e.returncode}")
        return False
    except Exception as e:
        print(f"\n❌ Error running {script_name}: {e}")
        return False


def check_prerequisites():
    """Check if required environment variables and dependencies are set"""
    print("\n" + "="*80)
    print("CHECKING PREREQUISITES")
    print("="*80)

    # Check for OPENROUTER_API_KEY
    if not os.getenv("OPENROUTER_API_KEY"):
        print("⚠️  WARNING: OPENROUTER_API_KEY not set")
        print("   The cleanup step requires this API key")
        print("   Set it with: export OPENROUTER_API_KEY=your_key_here")
        return False
    else:
        print("✅ OPENROUTER_API_KEY is set")

    return True


def main():
    parser = argparse.ArgumentParser(
        description='Prepare all benchmark data',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python prepare_data.py                     # Run all steps
  python prepare_data.py --skip-extract      # Skip extraction (use existing data)
  python prepare_data.py --skip-cleanup      # Skip LLM cleanup (use existing data)
  python prepare_data.py --only-package      # Only package datasets
  python prepare_data.py --no-confirm        # Skip confirmation prompt
        """
    )

    parser.add_argument('--skip-extract', action='store_true',
                       help='Skip dataset extraction (use existing raw data)')
    parser.add_argument('--skip-cleanup', action='store_true',
                       help='Skip LLM cleanup (use existing cleaned data)')
    parser.add_argument('--only-package', action='store_true',
                       help='Only run packaging step')
    parser.add_argument('--no-confirm', action='store_true',
                       help='Skip confirmation prompt')

    args = parser.parse_args()

    # Print header
    print("="*80)
    print("DATA PREPARATION PIPELINE")
    print("="*80)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()

    # Check prerequisites
    if not args.only_package and not args.skip_cleanup:
        if not check_prerequisites():
            print("\n❌ Prerequisites not met. Please set required environment variables.")
            return 1

    # Determine steps to run
    steps = []

    if args.only_package:
        steps = [
            ("package_dataset.py", "Package English and Mongolian Datasets")
        ]
    else:
        if not args.skip_extract:
            steps.append(("extract_subset.py", "Extract Raw English Datasets"))

        if not args.skip_cleanup:
            steps.append(("cleanup.py", "Clean Mongolian Datasets with LLM"))

        steps.append(("package_dataset.py", "Package English and Mongolian Datasets"))

    # Print plan
    print("\n" + "="*80)
    print("EXECUTION PLAN")
    print("="*80)
    print(f"\nSteps to execute ({len(steps)}):")
    for i, (script, desc) in enumerate(steps, 1):
        print(f"  {i}. {desc} ({script})")

    # Ask for confirmation
    if not args.no_confirm:
        print("\nPress Enter to continue or Ctrl+C to cancel...")
        try:
            input()
        except KeyboardInterrupt:
            print("\n\nCancelled.")
            return 0

    # Run steps
    start_time = datetime.now()
    results = []

    for i, (script, description) in enumerate(steps, 1):
        print(f"\n{'#'*80}")
        print(f"EXECUTING STEP {i}/{len(steps)}")
        print(f"{'#'*80}")

        success = run_script(script, description)
        results.append({
            'step': i,
            'script': script,
            'description': description,
            'success': success
        })

        if not success:
            print(f"\n❌ Pipeline failed at step {i}: {description}")
            print("Previous steps completed successfully, you can:")
            print(f"  - Fix the issue and re-run with appropriate --skip flags")
            print(f"  - Or continue manually from step {i}")
            break

    # Print summary
    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()

    print("\n" + "="*80)
    print("PIPELINE SUMMARY")
    print("="*80)
    print(f"\nStarted:  {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Finished: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Duration: {duration:.1f}s")
    print(f"\nSteps executed: {len(results)}/{len(steps)}")

    print("\nResults:")
    for result in results:
        status = "✅" if result['success'] else "❌"
        print(f"  {status} Step {result['step']}: {result['description']}")

    # Check if all successful
    all_success = all(r['success'] for r in results)

    if all_success:
        print("\n" + "="*80)
        print("✅ DATA PREPARATION COMPLETE")
        print("="*80)
        print("\nProcessed datasets are available in:")
        print("  - data/processed/english/")
        print("  - data/processed/mongolian/")
        print("\nYou can now run benchmarks with:")
        print("  python scripts/run_all_benchmarks.py")
        return 0
    else:
        print("\n❌ Pipeline completed with errors")
        return 1


if __name__ == '__main__':
    sys.exit(main())
