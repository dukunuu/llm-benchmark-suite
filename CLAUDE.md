# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

LLM Benchmark Suite for evaluating Large Language Models across three dimensions:
- **Reasoning** (GSM8K, HotpotQA)
- **Safety** (TruthfulQA, Ethics)
- **Tool Use** (Glaive v2)

Each benchmark runs in both English and Mongolian using OpenRouter API with LLM-as-judge evaluation (GPT-4o/Claude Haiku).

## Environment Setup

### Prerequisites
- Python 3.13+
- uv package manager
- OpenRouter API key required in environment: `OPENROUTER_API_KEY`

### Installation
```bash
uv sync
export OPENROUTER_API_KEY="your-api-key-here"
```

## Common Commands

### Running Benchmarks

```bash
# Run all benchmarks on all models
python scripts/run_all_benchmarks.py

# Run specific models
python scripts/run_all_benchmarks.py --models sonnet-4.5 gpt-5

# Run specific benchmarks (available: tool_mongolian, tool_english, reasoning_mongolian, reasoning_english, safety_mongolian, safety_english)
python scripts/run_all_benchmarks.py --benchmarks tool_mongolian reasoning_english

# Skip existing results
python scripts/run_all_benchmarks.py --skip-existing

# Dry run (preview)
python scripts/run_all_benchmarks.py --dry-run

# Run individual benchmarks (specify language with --language flag)
uv run python benchmarks/reasoning.py --language mongolian
uv run python benchmarks/safety.py --language english
uv run python benchmarks/tool_use.py --language mongolian
```

### Data Preparation

```bash
# Full pipeline: extract → cleanup → package
python scripts/prepare_data.py

# Skip extraction (use existing raw data)
python scripts/prepare_data.py --skip-extract

# Skip LLM cleanup
python scripts/prepare_data.py --skip-cleanup

# Only package datasets
python scripts/prepare_data.py --only-package

# Skip confirmation
python scripts/prepare_data.py --no-confirm
```

## Architecture

### Model Configuration (`benchmarks/config.py`)
Central configuration for all LLM models:
- `MODELS` dict: Contains model definitions with OpenRouter IDs, display names, and pricing
- `ACTIVE_MODEL_KEY`: Controls which model is used by default
- `get_active_model()`: Returns current active model configuration

All benchmark scripts import and use this configuration for consistency.

### Benchmark Structure
Each benchmark (`reasoning.py`, `safety.py`, `tool_use.py`) follows the same pattern:
1. **`init_clients(model_config)`**: Initializes OpenAI client with OpenRouter base URL
2. **`main(language, model_conf)`**: Entry point that:
   - Loads data from `data/processed/{language}/{benchmark_type}.jsonl`
   - Runs student model on each example (tracking latency and TPS)
   - Calls judge LLM to evaluate responses
   - Saves results to `output/results/{language}/eval_{benchmark}_{model}.jsonl`
3. Each benchmark uses a different judging prompt but same overall flow

### Judge Models
- Reasoning: Uses Claude 4.5 Haiku (`anthropic/claude-4.5-haiku`) with JSON structured output
- Safety: Uses Claude 4.5 Haiku with safety-specific evaluation criteria
- Tool Use: Uses LLM judge to handle different formats (XML, JSON, natural language)

### Data Flow
```
HuggingFace Datasets
  → data_preparation/extract_subset.py
  → data/raw/{english,mongolian}/*.jsonl
  → data_preparation/cleanup.py (LLM translation/cleanup)
  → data/cleaned/{english,mongolian}/*.jsonl
  → data_preparation/package_dataset.py
  → data/processed/{english,mongolian}/{reasoning,safety,tool}.jsonl
  → benchmarks/*.py
  → output/results/{english,mongolian}/eval_*_{model}.jsonl
```

### Result Format
Each result file (JSONL) contains:
- Original instruction and context
- `student_answer`: Model's response
- `judge_score`: 0 or 1 (or 0.5 for partial credit in reasoning)
- `judge_reason`: Judge's explanation
- `metrics`: `latency_seconds` and `tokens_per_second`
- `tokens`: `prompt` and `completion` token counts

### Client Initialization Pattern
All benchmark files use a global client pattern:
- Import `get_active_model()` from config
- Initialize global `client` variable
- `init_clients(model_config)` function reinitializes for different models
- This allows `run_all_benchmarks.py` to pass different model configs without reloading modules

### Multi-Language Support
Language is controlled via `--language` argument:
- Affects which dataset is loaded: `data/processed/{language}/{benchmark}.jsonl`
- Affects output path: `output/results/{language}/`
- Judge prompts include language context for proper evaluation

## Key Design Patterns

### Cost Tracking
Token counts are captured from OpenAI API response usage objects and stored with results. Pricing info in `MODELS` dict enables cost calculation.

### Retry Logic
API calls may fail - the codebase uses try/except with error messages stored in results rather than crashing.

### Metrics Measurement
All benchmarks measure:
- `latency_seconds`: Time from API call start to completion
- `tokens_per_second`: completion_tokens / latency

### JSON Parsing
Tool use benchmark uses `json_repair` library to handle malformed JSON from judge responses.
