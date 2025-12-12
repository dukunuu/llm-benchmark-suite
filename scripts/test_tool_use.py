"""
Test script for the updated tool use benchmark.
Tests multi-turn conversation with mocked function calls on a small sample.
"""

import json
import os
import sys

# Add parent directory to path to import benchmarks
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmarks.tool_use import evaluate_tool_row, init_clients
from benchmarks.config import get_active_model

def test_tool_use_sample():
    """Test tool use benchmark with 3 sample examples"""

    # Check API key
    if not os.getenv("OPENROUTER_API_KEY"):
        print("ERROR: OPENROUTER_API_KEY environment variable not set")
        return

    # Initialize with active model
    model_conf = get_active_model()
    init_clients(model_conf)

    print(f"Testing tool use benchmark with model: {model_conf['name']}")
    print("=" * 60)

    # Load first 3 examples from English dataset
    dataset_path = "data/processed/english/tool.jsonl"

    if not os.path.exists(dataset_path):
        print(f"ERROR: Dataset not found at {dataset_path}")
        return

    with open(dataset_path, 'r', encoding='utf-8') as f:
        examples = [json.loads(line) for line in f][:3]  # Take first 3

    print(f"Testing with {len(examples)} examples\n")

    results = []
    for i, example in enumerate(examples, 1):
        print(f"\n{'='*60}")
        print(f"Example {i}/{len(examples)}")
        print(f"{'='*60}")
        print(f"Instruction: {example['instruction'][:100]}...")

        # Evaluate
        result = evaluate_tool_row(example, max_turns=8)

        # Display results
        print(f"\nResult: {'✓ PASSED' if result.get('passed') else '✗ FAILED'}")
        print(f"Turns: {result['metrics']['total_turns']}")
        print(f"Latency: {result['metrics']['latency_seconds']}s")
        print(f"Tokens/sec: {result['metrics']['tokens_per_second']:.1f}")
        print(f"Judge reasoning: {result.get('judge_reasoning', 'N/A')}")

        # Show conversation
        print(f"\nConversation:")
        for turn in result.get('conversation', []):
            role = turn['role'].upper()
            content = turn['content'][:150]  # Truncate long messages
            if len(turn['content']) > 150:
                content += "..."
            print(f"  {role}: {content}")

        results.append(result)

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    passed = sum(1 for r in results if r.get('passed'))
    print(f"Passed: {passed}/{len(results)}")
    print(f"Pass rate: {passed/len(results)*100:.1f}%")

    avg_turns = sum(r['metrics']['total_turns'] for r in results) / len(results)
    avg_latency = sum(r['metrics']['latency_seconds'] for r in results) / len(results)
    avg_tps = sum(r['metrics']['tokens_per_second'] for r in results) / len(results)

    print(f"Avg turns: {avg_turns:.1f}")
    print(f"Avg latency: {avg_latency:.1f}s")
    print(f"Avg tokens/sec: {avg_tps:.1f}")

    # Calculate costs
    total_prompt_tokens = sum(r['tokens']['prompt'] for r in results)
    total_completion_tokens = sum(r['tokens']['completion'] for r in results)

    print(f"\nToken usage:")
    print(f"  Prompt: {total_prompt_tokens:,}")
    print(f"  Completion: {total_completion_tokens:,}")
    print(f"  Total: {total_prompt_tokens + total_completion_tokens:,}")

if __name__ == "__main__":
    test_tool_use_sample()
