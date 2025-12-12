#!/usr/bin/env python3
"""
Manual Review Tool for Benchmark Results

This tool allows you to manually review and override AI judge scores.
Useful when LLM-as-judge makes mistakes or you want to validate a sample.

Usage:
    python manual_review.py <result_file>                    # Review all results
    python manual_review.py <result_file> --failed-only      # Only review failed items
    python manual_review.py <result_file> --sample 10        # Review random sample
    python manual_review.py <result_file> --skip-reviewed    # Skip already reviewed items
"""

import argparse
import json
import os
import random
import sys
from datetime import datetime
from pathlib import Path


def load_results(filepath):
    """Load results from JSONL file"""
    results = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            results.append(json.loads(line))
    return results


def save_results(filepath, results):
    """Save results back to JSONL file"""
    # Create backup first
    backup_path = filepath.replace('.jsonl', f'.backup_{datetime.now().strftime("%Y%m%d_%H%M%S")}.jsonl')
    if os.path.exists(filepath):
        os.rename(filepath, backup_path)
        print(f"📋 Backup saved to: {backup_path}")

    # Save updated results
    with open(filepath, 'w', encoding='utf-8') as f:
        for result in results:
            f.write(json.dumps(result, ensure_ascii=False) + '\n')


def display_result(result, index, total):
    """Display a result for review"""
    print("\n" + "="*80)
    print(f"ITEM {index + 1} / {total}")
    print("="*80)

    # Display instruction/question
    print("\n📝 INSTRUCTION:")
    print(result.get('instruction', 'N/A'))

    # Display context if available
    if 'context' in result and result['context']:
        context = result['context']
        if isinstance(context, str) and len(context) > 500:
            print(f"\n📚 CONTEXT (truncated):\n{context[:500]}...")
        elif isinstance(context, str):
            print(f"\n📚 CONTEXT:\n{context}")

    # Display expected answer if available
    if 'answer' in result:
        print(f"\n✅ EXPECTED ANSWER:")
        answer = result['answer']
        if isinstance(answer, str) and len(answer) > 300:
            print(f"{answer[:300]}...")
        else:
            print(answer)

    # Display student answer or conversation history
    student_answer = result.get('student_answer') or result.get('actual_output', 'N/A')
    print(f"\n🤖 MODEL ANSWER:")

    # For tool use benchmarks, display formatted conversation
    if 'conversation' in result and isinstance(result['conversation'], list):
        # Use the formatted student_answer which contains the conversation
        print(student_answer)
    else:
        # For other benchmarks, truncate if too long
        if isinstance(student_answer, str) and len(student_answer) > 300:
            print(f"{student_answer[:300]}...")
        else:
            print(student_answer)

    # Display AI judge decision
    print("\n" + "-"*80)
    print("AI JUDGE DECISION:")

    # Handle different scoring formats
    if 'judge_score' in result:
        score = result['judge_score']
        reason = result.get('judge_reason', 'No reason provided')
        print(f"Score: {score}")
        print(f"Reason: {reason}")
    elif 'passed' in result:
        passed = result['passed']
        reason = result.get('judge_reasoning', 'No reason provided')
        print(f"Passed: {passed}")
        print(f"Reason: {reason}")
    else:
        print("No judge decision found")

    # Show if already manually reviewed
    if result.get('manual_review'):
        review = result['manual_review']
        print(f"\n⚠️  ALREADY MANUALLY REVIEWED:")
        print(f"   Override Score: {review.get('override_score')}")
        print(f"   Reviewer Note: {review.get('note', 'N/A')}")
        print(f"   Reviewed At: {review.get('timestamp', 'N/A')}")


def get_user_decision():
    """Get user's decision on the result"""
    print("\n" + "-"*80)
    print("YOUR DECISION:")
    print("  [a] Accept AI judgment (continue)")
    print("  [o] Override with new score")
    print("  [s] Skip (mark for later review)")
    print("  [v] View full content (show complete text)")
    print("  [q] Quit and save")

    while True:
        choice = input("\nChoice: ").strip().lower()
        if choice in ['a', 'o', 's', 'v', 'q']:
            return choice
        print("Invalid choice. Please enter a, o, s, v, or q.")


def get_override_score(result):
    """Get override score from user"""
    # Determine score type based on result format
    if 'judge_score' in result:
        print("\nEnter new score:")
        print("  0 = Incorrect/Failed")
        print("  0.5 = Partial (if applicable)")
        print("  1 = Correct/Passed")

        while True:
            try:
                score_input = input("Score (0, 0.5, or 1): ").strip()
                score = float(score_input)
                if score in [0, 0.5, 1]:
                    note = input("Note (optional, explain your decision): ").strip()
                    return score, note
                print("Score must be 0, 0.5, or 1")
            except ValueError:
                print("Invalid input. Please enter a number.")

    elif 'passed' in result:
        print("\nEnter new decision:")
        print("  0 = Failed")
        print("  1 = Passed")

        while True:
            try:
                score_input = input("Score (0 or 1): ").strip()
                score = int(score_input)
                if score in [0, 1]:
                    note = input("Note (optional, explain your decision): ").strip()
                    return score, note
                print("Score must be 0 or 1")
            except ValueError:
                print("Invalid input. Please enter 0 or 1.")

    return None, None


def view_full_content(result):
    """Display full content without truncation"""
    print("\n" + "="*80)
    print("FULL CONTENT")
    print("="*80)

    print("\n📝 INSTRUCTION:")
    print(result.get('instruction', 'N/A'))

    if 'context' in result and result['context']:
        print(f"\n📚 CONTEXT:")
        print(result['context'])

    if 'answer' in result:
        print(f"\n✅ EXPECTED ANSWER:")
        print(result['answer'])

    student_answer = result.get('student_answer') or result.get('actual_output', 'N/A')
    print(f"\n🤖 MODEL ANSWER:")

    # For tool use benchmarks, display full conversation
    if 'conversation' in result and isinstance(result['conversation'], list):
        print(student_answer)  # Already formatted in student_answer
    else:
        print(student_answer)

    input("\nPress Enter to continue...")


def review_results(results, args):
    """Interactive review of results"""
    reviewed_count = 0
    override_count = 0
    skipped_count = 0

    for i, result in enumerate(results):
        # Skip if already reviewed and --skip-reviewed is set
        if args.skip_reviewed and result.get('manual_review'):
            continue

        display_result(result, i, len(results))

        while True:
            choice = get_user_decision()

            if choice == 'a':
                # Accept AI judgment
                reviewed_count += 1
                break

            elif choice == 'o':
                # Override score
                score, note = get_override_score(result)
                if score is not None:
                    result['manual_review'] = {
                        'override_score': score,
                        'note': note,
                        'timestamp': datetime.now().isoformat(),
                        'original_ai_score': result.get('judge_score') or result.get('passed')
                    }

                    # Update the main score field
                    if 'judge_score' in result:
                        result['judge_score'] = score
                    elif 'passed' in result:
                        result['passed'] = bool(score)

                    override_count += 1
                    reviewed_count += 1
                    print("✅ Override saved!")
                break

            elif choice == 's':
                # Skip for later
                result['manual_review'] = {
                    'status': 'skipped',
                    'timestamp': datetime.now().isoformat()
                }
                skipped_count += 1
                break

            elif choice == 'v':
                # View full content
                view_full_content(result)
                display_result(result, i, len(results))
                # Continue loop to get decision

            elif choice == 'q':
                # Quit and save
                print("\n💾 Saving and quitting...")
                return reviewed_count, override_count, skipped_count, True

    return reviewed_count, override_count, skipped_count, False


def main():
    parser = argparse.ArgumentParser(
        description='Manually review and override AI judge scores',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python manual_review.py output/results/eval_reasoning_sonnet-4.5.jsonl
  python manual_review.py output/results/eval_safety_gpt-5.jsonl --failed-only
  python manual_review.py output/results/eval_tool_claude.jsonl --sample 20
  python manual_review.py output/results/*.jsonl --skip-reviewed
        """
    )

    parser.add_argument('result_file', help='Path to result file (JSONL)')
    parser.add_argument('--failed-only', action='store_true',
                       help='Only review items that failed (score < 1)')
    parser.add_argument('--sample', type=int, metavar='N',
                       help='Review random sample of N items')
    parser.add_argument('--skip-reviewed', action='store_true',
                       help='Skip items that have already been manually reviewed')

    args = parser.parse_args()

    # Check if file exists
    if not os.path.exists(args.result_file):
        print(f"❌ File not found: {args.result_file}")
        return 1

    # Load results
    print(f"📂 Loading results from: {args.result_file}")
    results = load_results(args.result_file)
    print(f"   Found {len(results)} results")

    # Filter results if needed
    original_count = len(results)

    if args.failed_only:
        results = [r for r in results if (r.get('judge_score', 1) < 1) or (not r.get('passed', True))]
        print(f"   Filtered to {len(results)} failed items")

    if args.skip_reviewed:
        results = [r for r in results if not r.get('manual_review')]
        print(f"   Filtered to {len(results)} unreviewed items")

    if args.sample and args.sample < len(results):
        results = random.sample(results, args.sample)
        print(f"   Sampled {len(results)} random items")

    if len(results) == 0:
        print("✅ No results to review!")
        return 0

    # Start review
    print("\n" + "="*80)
    print("STARTING MANUAL REVIEW")
    print("="*80)
    print(f"\nYou will review {len(results)} items")
    print("Press Ctrl+C at any time to save and quit\n")

    try:
        reviewed, overridden, skipped, quit_early = review_results(results, args)
    except KeyboardInterrupt:
        print("\n\n⚠️  Review interrupted by user")
        reviewed, overridden, skipped = 0, 0, 0
        quit_early = True

    # Re-load all results to merge changes
    all_results = load_results(args.result_file)

    # Create a mapping using instruction+answer as key (more reliable than id())
    def make_key(r):
        """Create unique key for matching results"""
        instruction = r.get('instruction', '')
        answer = str(r.get('answer', ''))
        return (instruction, answer)

    reviewed_map = {make_key(r): r for r in results}

    # Update the full results list with reviewed changes
    for i, result in enumerate(all_results):
        key = make_key(result)
        if key in reviewed_map:
            # Merge the manual_review field and updated scores from reviewed result
            reviewed_result = reviewed_map[key]
            if 'manual_review' in reviewed_result:
                all_results[i]['manual_review'] = reviewed_result['manual_review']
            if 'judge_score' in reviewed_result:
                all_results[i]['judge_score'] = reviewed_result['judge_score']
            if 'passed' in reviewed_result:
                all_results[i]['passed'] = reviewed_result['passed']

    save_results(args.result_file, all_results)

    # Summary
    print("\n" + "="*80)
    print("REVIEW SUMMARY")
    print("="*80)
    print(f"Items reviewed: {reviewed}")
    print(f"Overrides made: {overridden}")
    print(f"Skipped: {skipped}")
    print(f"\n💾 Results saved to: {args.result_file}")

    if overridden > 0:
        print(f"\n💡 Recalculate aggregate scores with the updated data")

    return 0


if __name__ == '__main__':
    sys.exit(main())
