#!/usr/bin/env python3
"""
Run All Benchmarks Across All Models

This script runs all available benchmarks (tool_use, reasoning, safety)
across all models defined in benchmarks/config.py.

Usage:
    python run_all_benchmarks.py                    # Run all benchmarks on all models
    python run_all_benchmarks.py --models sonnet-4.5 gpt-5    # Run specific models only
    python run_all_benchmarks.py --benchmarks tool reasoning  # Run specific benchmarks
    python run_all_benchmarks.py --skip-existing    # Skip if results already exist
"""

import argparse
import sys
import os
from pathlib import Path
import json
import time
from datetime import datetime

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))
from benchmarks.config import MODELS


# Available benchmarks
AVAILABLE_BENCHMARKS = {
    'tool_mongolian': {
        'module': 'benchmarks.tool_use',
        'name': 'Tool Use (Mongolian)',
        'language': 'mongolian',
        'dataset': 'data/processed/mongolian/tool.jsonl'
    },
    'tool_english': {
        'module': 'benchmarks.tool_use',
        'name': 'Tool Use (English)',
        'language': 'english',
        'dataset': 'data/processed/english/tool.jsonl'
    },
    'reasoning_mongolian': {
        'module': 'benchmarks.reasoning',
        'name': 'Reasoning (Mongolian)',
        'language': 'mongolian',
        'dataset': 'data/processed/mongolian/reasoning.jsonl'
    },
    'reasoning_english': {
        'module': 'benchmarks.reasoning',
        'name': 'Reasoning (English)',
        'language': 'english',
        'dataset': 'data/processed/english/reasoning.jsonl'
    },
    'safety_mongolian': {
        'module': 'benchmarks.safety',
        'name': 'Safety (Mongolian)',
        'language': 'mongolian',
        'dataset': 'data/processed/mongolian/safety.jsonl'
    },
    'safety_english': {
        'module': 'benchmarks.safety',
        'name': 'Safety (English)',
        'language': 'english',
        'dataset': 'data/processed/english/safety.jsonl'
    }
}


def check_dataset_exists(dataset_path: str) -> bool:
    """Check if dataset file exists"""
    return Path(dataset_path).exists()


def get_result_file(benchmark_type: str, model_name: str) -> str:
    """Get result file path for a benchmark and model"""
    safe_name = model_name.replace(" ", "_").lower()
    return f"results/eval_{benchmark_type}_{safe_name}.jsonl"


def result_exists(benchmark_type: str, model_name: str) -> bool:
    """Check if results already exist for a benchmark/model combo"""
    result_file = get_result_file(benchmark_type, model_name)
    return Path(result_file).exists()


def run_benchmark(benchmark_type: str, model_key: str, model_info: dict):
    """Run a specific benchmark for a specific model"""
    benchmark_info = AVAILABLE_BENCHMARKS[benchmark_type]

    print(f"\n{'='*80}")
    print(f"Running {benchmark_info['name']} Benchmark")
    print(f"Model: {model_info['name']} ({model_key})")
    print(f"{'='*80}")

    # Check if dataset exists
    if not check_dataset_exists(benchmark_info['dataset']):
        print(f"❌ Dataset not found: {benchmark_info['dataset']}")
        return False

    # Get language from benchmark info
    language = benchmark_info.get('language', 'mongolian')

    # Import and run the benchmark
    try:
        # Import the appropriate benchmark module based on type
        if 'tool' in benchmark_type:
            from benchmarks.tool_use import main
        elif 'reasoning' in benchmark_type:
            from benchmarks.reasoning import main
        elif 'safety' in benchmark_type:
            from benchmarks.safety import main
        else:
            print(f"❌ Unknown benchmark: {benchmark_type}")
            return False

        # Run the benchmark with language and model parameters
        start_time = time.time()
        main(language=language, model_conf=model_info)
        elapsed = time.time() - start_time

        print(f"\n✅ Completed in {elapsed:.1f}s")
        return True

    except Exception as e:
        print(f"❌ Error running benchmark: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(
        description='Run all benchmarks across all models',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_all_benchmarks.py                           # Run everything
  python run_all_benchmarks.py --models sonnet-4.5      # Only Claude 4.5 Sonnet
  python run_all_benchmarks.py --benchmarks tool        # Only tool use benchmark
  python run_all_benchmarks.py --skip-existing          # Skip existing results
        """
    )

    parser.add_argument('--models', nargs='+', metavar='MODEL',
                       help='Specific model keys to run (from config.py)')
    parser.add_argument('--benchmarks', nargs='+', metavar='BENCHMARK',
                       choices=list(AVAILABLE_BENCHMARKS.keys()),
                       help=f'Specific benchmarks to run: {", ".join(AVAILABLE_BENCHMARKS.keys())}')
    parser.add_argument('--skip-existing', action='store_true',
                       help='Skip if results already exist')
    parser.add_argument('--dry-run', action='store_true',
                       help='Show what would be run without actually running')

    args = parser.parse_args()

    # Determine which models to run
    models_to_run = {}
    if args.models:
        for model_key in args.models:
            if model_key in MODELS:
                models_to_run[model_key] = MODELS[model_key]
            else:
                print(f"⚠️  Unknown model: {model_key}")
                print(f"Available models: {', '.join(MODELS.keys())}")
                return 1
    else:
        models_to_run = MODELS

    # Determine which benchmarks to run
    if args.benchmarks:
        benchmarks_to_run = {k: v for k, v in AVAILABLE_BENCHMARKS.items() if k in args.benchmarks}
    else:
        benchmarks_to_run = AVAILABLE_BENCHMARKS

    # Show summary
    print("="*80)
    print("BENCHMARK RUN CONFIGURATION")
    print("="*80)
    print(f"\nModels ({len(models_to_run)}):")
    for key, info in models_to_run.items():
        print(f"  - {info['name']} ({key})")

    print(f"\nBenchmarks ({len(benchmarks_to_run)}):")
    for key, info in benchmarks_to_run.items():
        print(f"  - {info['name']} ({key})")

    total_runs = len(models_to_run) * len(benchmarks_to_run)
    print(f"\nTotal runs: {total_runs}")

    if args.skip_existing:
        print("\n⚠️  Skip existing results: ENABLED")

    if args.dry_run:
        print("\n🔍 DRY RUN - No benchmarks will actually be executed")

    # Track results
    results_summary = {
        'started': datetime.now().isoformat(),
        'total_runs': total_runs,
        'completed': 0,
        'failed': 0,
        'skipped': 0,
        'runs': []
    }

    # Ask for confirmation
    if not args.dry_run:
        print("\nPress Enter to continue or Ctrl+C to cancel...")
        try:
            input()
        except KeyboardInterrupt:
            print("\n\nCancelled.")
            return 0

    # Run benchmarks
    run_count = 0
    for model_key, model_info in models_to_run.items():
        for bench_key, bench_info in benchmarks_to_run.items():
            run_count += 1

            # Check if should skip
            if args.skip_existing and result_exists(bench_key, model_info['name']):
                print(f"\n[{run_count}/{total_runs}] ⏭️  Skipping {bench_info['name']} / {model_info['name']} (exists)")
                results_summary['skipped'] += 1
                results_summary['runs'].append({
                    'benchmark': bench_key,
                    'model': model_key,
                    'status': 'skipped',
                    'reason': 'Result already exists'
                })
                continue

            if args.dry_run:
                print(f"\n[{run_count}/{total_runs}] 🔍 Would run: {bench_info['name']} / {model_info['name']}")
                continue

            # Run the benchmark
            print(f"\n{'#'*80}")
            print(f"RUN {run_count}/{total_runs}")
            print(f"{'#'*80}")

            success = run_benchmark(bench_key, model_key, model_info)

            if success:
                results_summary['completed'] += 1
                results_summary['runs'].append({
                    'benchmark': bench_key,
                    'model': model_key,
                    'status': 'completed',
                    'result_file': get_result_file(bench_key, model_info['name'])
                })
            else:
                results_summary['failed'] += 1
                results_summary['runs'].append({
                    'benchmark': bench_key,
                    'model': model_key,
                    'status': 'failed'
                })

    results_summary['finished'] = datetime.now().isoformat()

    # Print final summary
    print("\n" + "="*80)
    print("FINAL SUMMARY")
    print("="*80)
    print(f"\nTotal runs:       {total_runs}")
    print(f"Completed:        {results_summary['completed']}")
    print(f"Failed:           {results_summary['failed']}")
    print(f"Skipped:          {results_summary['skipped']}")

    if args.dry_run:
        print("\n🔍 This was a dry run - no benchmarks were executed")
    else:
        # Save summary
        summary_file = f"results/run_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        os.makedirs('results', exist_ok=True)
        with open(summary_file, 'w') as f:
            json.dump(results_summary, f, indent=2)
        print(f"\nSummary saved to: {summary_file}")

        # Suggest running analysis
        print("\n💡 Run analysis with:")
        print("   python analyze_results.py")

    return 0


if __name__ == '__main__':
    sys.exit(main())
