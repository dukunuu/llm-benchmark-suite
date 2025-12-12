#!/usr/bin/env python3
"""
Benchmark Results Analyzer and Visualizer

This script provides deep analysis and visualization of benchmark results
from the results directory. It supports:
- Overall statistics and comparisons
- Failure analysis and categorization
- Performance metrics visualization
- Interactive exploration of examples
- Export capabilities for reports
"""

import json
import os
import argparse
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Any, Optional
import sys

# Import pricing from config
try:
    sys.path.insert(0, str(Path(__file__).parent.parent / 'benchmarks'))
    from config import MODELS
    HAS_PRICING = True
except ImportError:
    MODELS = {}
    HAS_PRICING = False

# Optional dependencies for visualization
try:
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False


def get_model_pricing(model_name: str) -> Optional[Dict[str, float]]:
    """Get pricing for a model by matching its name"""
    if not HAS_PRICING:
        return None

    # Try to match model name to config
    for key, model_info in MODELS.items():
        if model_info['name'].lower() in model_name.lower() or model_name.lower() in model_info['name'].lower():
            return model_info.get('pricing')

    return None


def calculate_cost(prompt_tokens: int, completion_tokens: int, pricing: Dict[str, float]) -> float:
    """Calculate cost in USD based on token usage and pricing (per million tokens)"""
    if not pricing:
        return 0.0

    prompt_cost = (prompt_tokens / 1_000_000) * pricing.get('input', 0)
    completion_cost = (completion_tokens / 1_000_000) * pricing.get('output', 0)
    return prompt_cost + completion_cost


class BenchmarkAnalyzer:
    """Analyzes benchmark results from JSONL files"""

    def __init__(self, results_dir: str = "results", benchmark_filter: str = None):
        self.results_dir = Path(results_dir)
        self.results = {}  # {(benchmark_type, model_name): data}
        self.benchmark_filter = benchmark_filter
        self.filtered_counts = {}  # Track how many items were filtered per model
        self.load_results()

    @staticmethod
    def is_rate_limit_error(item: Dict) -> bool:
        """
        Check if a result item is a rate limiting error and should be excluded from analysis.
        """
        # Check student_answer field
        student_answer = item.get('student_answer', '')
        if isinstance(student_answer, str):
            rate_limit_indicators = [
                'rate limit',
                'rate_limit',
                'ratelimit',
                '429',
                'too many requests',
                'quota exceeded',
                'throttled'
            ]
            if any(indicator in student_answer.lower() for indicator in rate_limit_indicators):
                return True

        # Check error field
        error = item.get('error', '')
        if isinstance(error, str) and error:
            if any(indicator in error.lower() for indicator in rate_limit_indicators):
                return True

        # Check judge_reason field
        judge_reason = item.get('judge_reason', '')
        if isinstance(judge_reason, str):
            if any(indicator in judge_reason.lower() for indicator in rate_limit_indicators):
                return True

        return False

    @staticmethod
    def is_passed(item: Dict) -> bool:
        """
        Check if a result item passed.

        Tool use benchmarks use 'passed' field (boolean).
        Reasoning/safety benchmarks use 'judge_score' field (>= 1.0 means passed).
        """
        # Check for 'passed' field first (tool use format)
        if 'passed' in item:
            return bool(item['passed'])

        # Fall back to 'judge_score' (reasoning/safety format)
        return item.get('judge_score', 0) >= 1.0

    def load_results(self):
        """Load all result files from the results directory"""
        if not self.results_dir.exists():
            print(f"Results directory '{self.results_dir}' not found.")
            return

        for file in self.results_dir.glob("**/*.jsonl"):
            if file.name.startswith('run_summary'):
                continue  # Skip summary files

            benchmark_type, model_name, language = self._extract_info(file)

            # Apply benchmark filter if specified
            if self.benchmark_filter and benchmark_type != self.benchmark_filter:
                continue

            data = []
            filtered_count = 0
            with open(file, 'r', encoding='utf-8') as f:
                for line in f:
                    try:
                        item = json.loads(line)
                        # Filter out rate limiting errors
                        if self.is_rate_limit_error(item):
                            filtered_count += 1
                            continue
                        data.append(item)
                    except json.JSONDecodeError:
                        continue

            if data:
                key = f"{language.title()} {benchmark_type.title()} - {model_name}"
                self.results[key] = data
                self.filtered_counts[key] = filtered_count

                status_msg = f"Loaded {len(data)} results for {key}"
                if filtered_count > 0:
                    status_msg += f" (filtered {filtered_count} rate limit errors)"
                print(status_msg)

    def _extract_info(self, file_path: Path) -> tuple:
        """Extract benchmark type, model name, and language from file path"""
        # File path format: {language}/eval_{benchmark}_{model}.jsonl
        # e.g., english/eval_tools_gpt-5.2.jsonl

        # Get language from parent directory
        language = file_path.parent.name if file_path.parent.name != self.results_dir.name else 'unknown'

        # Parse filename: eval_{benchmark}_{model}.jsonl
        filename = file_path.name
        parts = filename.replace('eval_', '').replace('.jsonl', '').split('_')

        # First part is benchmark type
        benchmark_type = parts[0] if parts else 'unknown'

        # Rest is model name
        model_parts = parts[1:] if len(parts) > 1 else []
        model_name = ' '.join(word.capitalize() for word in model_parts)

        return benchmark_type, model_name, language

    def get_benchmarks(self) -> list:
        """Get unique benchmark types"""
        benchmarks = set()
        for key in self.results.keys():
            benchmark = key.split(' - ')[0] if ' - ' in key else key
            benchmarks.add(benchmark)
        return sorted(benchmarks)

    def print_summary(self):
        """Print overall summary statistics"""
        print("\n" + "="*80)
        print("BENCHMARK RESULTS SUMMARY")
        print("="*80)

        if not self.results:
            print("No results found.")
            return

        # Group by benchmark type
        benchmarks = self.get_benchmarks()

        if len(benchmarks) > 1:
            # Multiple benchmark types - show grouped
            for benchmark in benchmarks:
                print(f"\n{'-'*80}")
                print(f"{benchmark} BENCHMARK")
                print(f"{'-'*80}")

                # Filter results for this benchmark
                benchmark_results = {k: v for k, v in self.results.items() if k.startswith(benchmark)}

                for model_name, data in sorted(benchmark_results.items()):
                    self._print_model_summary(model_name, data)

                # Compare models within this benchmark
                if len(benchmark_results) > 1:
                    self._print_comparison(benchmark_results)
        else:
            # Single benchmark type - show normally
            for model_name, data in sorted(self.results.items()):
                self._print_model_summary(model_name, data)

            # Compare models
            if len(self.results) > 1:
                self._print_comparison(self.results)

    def _print_model_summary(self, model_name: str, data: List[Dict]):
        """Print summary for a single model"""
        total = len(data)
        passed = sum(1 for item in data if self.is_passed(item))
        failed = total - passed
        pass_rate = (passed / total * 100) if total > 0 else 0

        # Calculate performance metrics
        latencies = [item.get('metrics', {}).get('latency_seconds', 0) for item in data]
        tps_values = [item.get('metrics', {}).get('tokens_per_second', 0) for item in data]
        prompt_tokens = [item.get('tokens', {}).get('prompt', 0) for item in data]
        completion_tokens = [item.get('tokens', {}).get('completion', 0) for item in data]

        avg_latency = sum(latencies) / len(latencies) if latencies else 0
        avg_tps = sum(tps_values) / len(tps_values) if tps_values else 0
        avg_prompt = sum(prompt_tokens) / len(prompt_tokens) if prompt_tokens else 0
        avg_completion = sum(completion_tokens) / len(completion_tokens) if completion_tokens else 0

        # Calculate costs
        pricing = get_model_pricing(model_name)
        if pricing:
            total_cost = sum(
                calculate_cost(
                    item.get('tokens', {}).get('prompt', 0),
                    item.get('tokens', {}).get('completion', 0),
                    pricing
                )
                for item in data
            )
            avg_cost = total_cost / total if total > 0 else 0
            cost_per_passed = total_cost / passed if passed > 0 else 0

        print(f"\n{model_name}")
        print("-" * 80)
        print(f"  Total examples:      {total}")

        # Show filtered count if any
        filtered = self.filtered_counts.get(model_name, 0)
        if filtered > 0:
            print(f"  Rate limit filtered: {filtered}")

        print(f"  Passed:              {passed} ({pass_rate:.1f}%)")
        print(f"  Failed:              {failed} ({100-pass_rate:.1f}%)")
        print(f"  Avg latency:         {avg_latency:.2f}s")
        print(f"  Avg throughput:      {avg_tps:.2f} tokens/sec")
        print(f"  Avg prompt tokens:   {avg_prompt:.0f}")
        print(f"  Avg completion:      {avg_completion:.0f}")

        if pricing:
            print(f"  Total cost:          ${total_cost:.6f}")
            print(f"  Avg cost/example:    ${avg_cost:.6f}")
            print(f"  Cost/passed test:    ${cost_per_passed:.6f}")
            print(f"  Pricing:             ${pricing['input']}/M input, ${pricing['output']}/M output")

    def _print_comparison(self, results_to_compare: Dict = None):
        """Print comparison between models"""
        if results_to_compare is None:
            results_to_compare = self.results

        print("\n" + "="*80)
        print("MODEL COMPARISON")
        print("="*80)

        comparison_data = []
        for model_name, data in sorted(results_to_compare.items()):
            total = len(data)
            passed = sum(1 for item in data if self.is_passed(item))
            pass_rate = (passed / total * 100) if total > 0 else 0

            latencies = [item.get('metrics', {}).get('latency_seconds', 0) for item in data]
            tps_values = [item.get('metrics', {}).get('tokens_per_second', 0) for item in data]

            avg_latency = sum(latencies) / len(latencies) if latencies else 0
            avg_tps = sum(tps_values) / len(tps_values) if tps_values else 0

            # Calculate cost
            pricing = get_model_pricing(model_name)
            total_cost = 0
            cost_per_passed = 0
            if pricing:
                total_cost = sum(
                    calculate_cost(
                        item.get('tokens', {}).get('prompt', 0),
                        item.get('tokens', {}).get('completion', 0),
                        pricing
                    )
                    for item in data
                )
                cost_per_passed = total_cost / passed if passed > 0 else 0

            comparison_data.append({
                'model': model_name,
                'pass_rate': pass_rate,
                'avg_latency': avg_latency,
                'avg_tps': avg_tps,
                'total_cost': total_cost,
                'cost_per_passed': cost_per_passed,
                'has_pricing': pricing is not None
            })

        # Sort by pass rate
        comparison_data.sort(key=lambda x: x['pass_rate'], reverse=True)

        print(f"\n{'Model':<30} {'Pass Rate':<12} {'Latency':<12} {'TPS':<10} {'Cost/Pass':<12}")
        print("-" * 80)
        for item in comparison_data:
            cost_str = f"${item['cost_per_passed']:.6f}" if item['has_pricing'] else "N/A"
            print(f"{item['model']:<30} {item['pass_rate']:>6.1f}%     "
                  f"{item['avg_latency']:>6.2f}s     "
                  f"{item['avg_tps']:>6.2f}   "
                  f"{cost_str:>10}")

        # Add cost comparison section
        if any(item['has_pricing'] for item in comparison_data):
            print("\n" + "="*80)
            print("COST ANALYSIS")
            print("="*80)

            # Sort by cost efficiency (cost per passed test)
            cost_data = [item for item in comparison_data if item['has_pricing'] and item['cost_per_passed'] > 0]
            cost_data.sort(key=lambda x: x['cost_per_passed'])

            if cost_data:
                print(f"\n{'Model':<30} {'Total Cost':<15} {'Cost/Test':<15} {'Cost/Passed':<15}")
                print("-" * 80)
                for item in cost_data:
                    avg_cost = item['total_cost'] / len(results_to_compare[item['model']])
                    print(f"{item['model']:<30} ${item['total_cost']:>12.6f}  "
                          f"${avg_cost:>12.6f}  ${item['cost_per_passed']:>12.6f}")

                # Show cheapest and most expensive
                cheapest = cost_data[0]
                most_expensive = cost_data[-1]

                print(f"\n  Most cost-efficient:  {cheapest['model']} (${cheapest['cost_per_passed']:.6f}/passed)")
                print(f"  Least cost-efficient: {most_expensive['model']} (${most_expensive['cost_per_passed']:.6f}/passed)")

                if len(cost_data) > 1:
                    ratio = most_expensive['cost_per_passed'] / cheapest['cost_per_passed']
                    print(f"  Cost difference:      {ratio:.1f}x")

    def analyze_failures(self, model_name: str = None):
        """Analyze and categorize failures"""
        print("\n" + "="*80)
        print("FAILURE ANALYSIS")
        print("="*80)

        models_to_analyze = [model_name] if model_name else list(self.results.keys())

        for model in models_to_analyze:
            if model not in self.results:
                print(f"Model '{model}' not found.")
                continue

            data = self.results[model]
            failures = [item for item in data if not self.is_passed(item)]

            if not failures:
                print(f"\n{model}: No failures! 🎉")
                continue

            print(f"\n{model} - {len(failures)} failures")
            print("-" * 80)

            # Categorize failures
            categories = defaultdict(list)

            for item in failures:
                # Extract failure reason from judge reasoning if available
                reasoning = item.get('judge_reasoning', item.get('error', 'Unknown'))

                # Simple categorization
                if 'error' in item and item.get('error'):
                    categories['API/System Errors'].append(item)
                elif 'function' in reasoning.lower() or 'call' in reasoning.lower():
                    categories['Incorrect Function Call'].append(item)
                elif 'refus' in reasoning.lower() or 'cannot' in reasoning.lower():
                    categories['Inappropriate Refusal'].append(item)
                elif 'parameter' in reasoning.lower() or 'argument' in reasoning.lower():
                    categories['Wrong Parameters'].append(item)
                else:
                    categories['Other'].append(item)

            # Print categorized failures
            for category, items in sorted(categories.items(), key=lambda x: len(x[1]), reverse=True):
                print(f"\n  {category}: {len(items)}")

                # Show a few examples
                for item in items[:3]:
                    instruction = item.get('instruction', '')[:100]
                    reasoning = item.get('judge_reasoning', item.get('error', ''))[:150]
                    print(f"    - Instruction: {instruction}...")
                    print(f"      Reason: {reasoning}...")

    def show_examples(self, model_name: str, passed: bool = None, limit: int = 5):
        """Show specific examples"""
        if model_name not in self.results:
            print(f"Model '{model_name}' not found.")
            return

        data = self.results[model_name]

        if passed is not None:
            data = [item for item in data if self.is_passed(item) == passed]

        status = "PASSED" if passed else ("FAILED" if passed is False else "ALL")
        print(f"\n{status} EXAMPLES - {model_name} (showing {min(limit, len(data))} of {len(data)})")
        print("="*80)

        for i, item in enumerate(data[:limit], 1):
            print(f"\n[{i}] {'✓' if self.is_passed(item) else '✗'}")
            print("-" * 80)
            print(f"Instruction: {item.get('instruction', '')}")
            print(f"\nExpected: {item.get('answer', '')[:200]}...")
            print(f"\nActual: {item.get('actual_output', '')[:200]}...")
            if 'judge_reasoning' in item:
                print(f"\nJudge: {item.get('judge_reasoning', '')}")

            metrics = item.get('metrics', {})
            tokens = item.get('tokens', {})
            print(f"\nMetrics: {metrics.get('latency_seconds', 0):.2f}s, "
                  f"{metrics.get('tokens_per_second', 0):.2f} TPS, "
                  f"{tokens.get('prompt', 0)} prompt tokens, "
                  f"{tokens.get('completion', 0)} completion tokens")

    def export_report(self, output_file: str = "output/reports/analysis_report.txt"):
        """Export detailed analysis to a text file"""
        original_stdout = sys.stdout

        with open(output_file, 'w', encoding='utf-8') as f:
            sys.stdout = f

            print("BENCHMARK ANALYSIS REPORT")
            print("=" * 80)
            print(f"Generated from: {self.results_dir}")
            print(f"Models analyzed: {len(self.results)}")
            print("\n")

            self.print_summary()
            self.analyze_failures()

            # Export detailed examples for each model
            for model_name in self.results.keys():
                print(f"\n\n{'='*80}")
                print(f"DETAILED EXAMPLES - {model_name}")
                print("="*80)
                self.show_examples(model_name, passed=False, limit=10)

        sys.stdout = original_stdout
        print(f"\nReport exported to: {output_file}")

    def create_visualizations(self, output_dir: str = "output/visualizations"):
        """Create visualization plots"""
        if not HAS_MATPLOTLIB:
            print("Matplotlib not installed. Skipping visualizations.")
            print("Install with: pip install matplotlib")
            return

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        print(f"\nGenerating visualizations in {output_dir}/")

        # Group results by benchmark type
        benchmark_groups = defaultdict(dict)
        for key, data in self.results.items():
            # Extract benchmark type from key: "{Language} {Benchmark} - {Model}"
            parts = key.split(' - ')
            if len(parts) == 2:
                lang_bench = parts[0]
                model = parts[1]
                # Split "{Language} {Benchmark}"
                lang_bench_parts = lang_bench.split(' ', 1)
                if len(lang_bench_parts) == 2:
                    language = lang_bench_parts[0]
                    benchmark = lang_bench_parts[1]
                    benchmark_groups[benchmark][key] = data

        # Create visualizations for each benchmark type
        for benchmark, results in benchmark_groups.items():
            benchmark_dir = output_path / benchmark.lower().replace(' ', '_')
            benchmark_dir.mkdir(parents=True, exist_ok=True)

            print(f"  Creating visualizations for {benchmark}...")

            # 1. Pass rate comparison
            self._plot_pass_rates(benchmark_dir, results, benchmark)

            # 2. Performance metrics
            self._plot_performance(benchmark_dir, results, benchmark)

            # 3. Token usage
            self._plot_token_usage(benchmark_dir, results, benchmark)

            # 4. Cost comparison
            self._plot_cost_comparison(benchmark_dir, results, benchmark)

        print(f"Visualizations saved to {output_dir}/")

    def _plot_pass_rates(self, output_path: Path, results: Dict = None, benchmark_title: str = ""):
        """Plot pass rate comparison"""
        if results is None:
            results = self.results

        # Language color mapping
        language_colors = {
            'english': '#4472C4',  # Blue
            'mongolian': '#ED7D31',  # Orange
        }

        models = []
        pass_rates = []
        colors = []

        for model_name, data in sorted(results.items()):
            total = len(data)
            passed = sum(1 for item in data if self.is_passed(item))
            pass_rate = (passed / total * 100) if total > 0 else 0

            models.append(model_name)
            pass_rates.append(pass_rate)

            # Extract language from model_name
            language = model_name.split()[0].lower() if model_name else 'english'
            colors.append(language_colors.get(language, '#4472C4'))

        fig, ax = plt.subplots(figsize=(12, 6))
        bars = ax.bar(models, pass_rates, color=colors)

        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.1f}%',
                   ha='center', va='bottom')

        ax.set_ylabel('Pass Rate (%)')
        title = f'{benchmark_title} - Pass Rate Comparison' if benchmark_title else 'Model Pass Rate Comparison'
        ax.set_title(title)
        ax.set_ylim(0, 110)
        plt.xticks(rotation=45, ha='right')

        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#4472C4', label='English'),
            Patch(facecolor='#ED7D31', label='Mongolian')
        ]
        ax.legend(handles=legend_elements, loc='upper right')

        plt.tight_layout()
        plt.savefig(output_path / 'pass_rates.png', dpi=150)
        plt.close()

    def _plot_performance(self, output_path: Path, results: Dict = None, benchmark_title: str = ""):
        """Plot performance metrics (latency and throughput)"""
        if results is None:
            results = self.results

        # Language color mapping
        language_colors = {
            'english': '#4472C4',  # Blue
            'mongolian': '#ED7D31',  # Orange
        }

        models = []
        latencies = []
        tps = []
        colors = []

        for model_name, data in sorted(results.items()):
            lat_values = [item.get('metrics', {}).get('latency_seconds', 0) for item in data]
            tps_values = [item.get('metrics', {}).get('tokens_per_second', 0) for item in data]

            models.append(model_name)
            latencies.append(sum(lat_values) / len(lat_values) if lat_values else 0)
            tps.append(sum(tps_values) / len(tps_values) if tps_values else 0)

            # Extract language from model_name
            language = model_name.split()[0].lower() if model_name else 'english'
            colors.append(language_colors.get(language, '#4472C4'))

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

        # Latency
        bars1 = ax1.bar(models, latencies, color=colors)
        ax1.set_ylabel('Average Latency (seconds)')
        title1 = f'{benchmark_title} - Response Latency' if benchmark_title else 'Average Response Latency'
        ax1.set_title(title1)
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')

        for bar in bars1:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}s',
                    ha='center', va='bottom', fontsize=8)

        # Throughput
        bars2 = ax2.bar(models, tps, color=colors)
        ax2.set_ylabel('Tokens per Second')
        title2 = f'{benchmark_title} - Throughput' if benchmark_title else 'Average Throughput'
        ax2.set_title(title2)
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')

        for bar in bars2:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}',
                    ha='center', va='bottom', fontsize=8)

        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#4472C4', label='English'),
            Patch(facecolor='#ED7D31', label='Mongolian')
        ]
        ax1.legend(handles=legend_elements, loc='upper right')

        plt.tight_layout()
        plt.savefig(output_path / 'performance.png', dpi=150)
        plt.close()

    def _plot_token_usage(self, output_path: Path, results: Dict = None, benchmark_title: str = ""):
        """Plot token usage comparison"""
        if results is None:
            results = self.results

        # Language color mapping (lighter shades for completion)
        language_colors = {
            'english': ('#4472C4', '#8EA9DB'),  # Blue, Light Blue
            'mongolian': ('#ED7D31', '#F4B183'),  # Orange, Light Orange
        }

        models = []
        prompt_tokens = []
        completion_tokens = []
        prompt_colors = []
        completion_colors = []

        for model_name, data in sorted(results.items()):
            prompts = [item.get('tokens', {}).get('prompt', 0) for item in data]
            completions = [item.get('tokens', {}).get('completion', 0) for item in data]

            models.append(model_name)
            prompt_tokens.append(sum(prompts) / len(prompts) if prompts else 0)
            completion_tokens.append(sum(completions) / len(completions) if completions else 0)

            # Extract language from model_name
            language = model_name.split()[0].lower() if model_name else 'english'
            colors = language_colors.get(language, ('#4472C4', '#8EA9DB'))
            prompt_colors.append(colors[0])
            completion_colors.append(colors[1])

        fig, ax = plt.subplots(figsize=(12, 6))

        x = range(len(models))
        width = 0.35

        bars1 = ax.bar([i - width/2 for i in x], prompt_tokens, width, label='Prompt', color=prompt_colors)
        bars2 = ax.bar([i + width/2 for i in x], completion_tokens, width, label='Completion', color=completion_colors)

        ax.set_ylabel('Average Tokens')
        title = f'{benchmark_title} - Token Usage' if benchmark_title else 'Token Usage Comparison'
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.legend()

        plt.tight_layout()
        plt.savefig(output_path / 'token_usage.png', dpi=150)
        plt.close()

    def _plot_cost_comparison(self, output_path: Path, results: Dict = None, benchmark_title: str = ""):
        """Plot cost comparison between models"""
        if results is None:
            results = self.results

        # Language color mapping
        language_colors = {
            'english': '#4472C4',  # Blue
            'mongolian': '#ED7D31',  # Orange
        }

        models = []
        costs_per_test = []
        costs_per_passed = []
        colors = []

        for model_name, data in sorted(results.items()):
            pricing = get_model_pricing(model_name)
            if not pricing:
                continue

            total = len(data)
            passed = sum(1 for item in data if self.is_passed(item))

            total_cost = sum(
                calculate_cost(
                    item.get('tokens', {}).get('prompt', 0),
                    item.get('tokens', {}).get('completion', 0),
                    pricing
                )
                for item in data
            )

            models.append(model_name)
            costs_per_test.append(total_cost / total if total > 0 else 0)
            costs_per_passed.append(total_cost / passed if passed > 0 else 0)

            # Extract language from model_name
            language = model_name.split()[0].lower() if model_name else 'english'
            colors.append(language_colors.get(language, '#4472C4'))

        if not models:
            return  # No pricing data available

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

        # Cost per test
        bars1 = ax1.bar(models, costs_per_test, color=colors)
        ax1.set_ylabel('Cost (USD)')
        title1 = f'{benchmark_title} - Cost per Test' if benchmark_title else 'Average Cost per Test'
        ax1.set_title(title1)
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')

        for bar in bars1:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'${height:.5f}',
                    ha='center', va='bottom', fontsize=8)

        # Cost per passed test
        bars2 = ax2.bar(models, costs_per_passed, color=colors)
        ax2.set_ylabel('Cost (USD)')
        title2 = f'{benchmark_title} - Cost per Passed Test' if benchmark_title else 'Cost per Passed Test (Cost Efficiency)'
        ax2.set_title(title2)
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')

        for bar in bars2:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'${height:.5f}',
                    ha='center', va='bottom', fontsize=8)

        # Add legend
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='#4472C4', label='English'),
            Patch(facecolor='#ED7D31', label='Mongolian')
        ]
        ax1.legend(handles=legend_elements, loc='upper right')

        plt.tight_layout()
        plt.savefig(output_path / 'cost_comparison.png', dpi=150)
        plt.close()


def main():
    parser = argparse.ArgumentParser(
        description='Analyze and visualize benchmark results',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python analyze_results.py                          # Show summary of all models
  python analyze_results.py --failures               # Analyze failures
  python analyze_results.py --model "Claude 4.5"     # Analyze specific model
  python analyze_results.py --examples --failed      # Show failed examples
  python analyze_results.py --visualize              # Create visualizations
  python analyze_results.py --export report.txt      # Export detailed report
        """
    )

    parser.add_argument('--results-dir', default='output/results',
                       help='Directory containing result files (default: output/results)')
    parser.add_argument('--benchmark', type=str,
                       help='Filter by benchmark type (e.g., tools, reasoning, safety)')
    parser.add_argument('--model', type=str,
                       help='Focus on specific model')
    parser.add_argument('--failures', action='store_true',
                       help='Show detailed failure analysis')
    parser.add_argument('--examples', action='store_true',
                       help='Show example outputs')
    parser.add_argument('--passed', action='store_true',
                       help='Show only passed examples (with --examples)')
    parser.add_argument('--failed', action='store_true',
                       help='Show only failed examples (with --examples)')
    parser.add_argument('--limit', type=int, default=5,
                       help='Number of examples to show (default: 5)')
    parser.add_argument('--visualize', action='store_true',
                       help='Generate visualization plots')
    parser.add_argument('--export', type=str, metavar='FILE',
                       help='Export detailed report to file')

    args = parser.parse_args()

    # Create analyzer
    analyzer = BenchmarkAnalyzer(args.results_dir, benchmark_filter=args.benchmark)

    if not analyzer.results:
        print("No results found to analyze.")
        return

    # Default: show summary
    if not any([args.failures, args.examples, args.visualize, args.export]):
        analyzer.print_summary()
        return

    # Show summary first
    analyzer.print_summary()

    # Failure analysis
    if args.failures:
        analyzer.analyze_failures(args.model)

    # Show examples
    if args.examples:
        passed_filter = None
        if args.passed:
            passed_filter = True
        elif args.failed:
            passed_filter = False

        if args.model:
            analyzer.show_examples(args.model, passed=passed_filter, limit=args.limit)
        else:
            for model_name in analyzer.results.keys():
                analyzer.show_examples(model_name, passed=passed_filter, limit=args.limit)

    # Generate visualizations
    if args.visualize:
        analyzer.create_visualizations()

    # Export report
    if args.export:
        analyzer.export_report(args.export)


if __name__ == '__main__':
    main()
