# src/monagent_bench/evaluate_reasoning.py

import json, os, time, argparse
from openai import OpenAI
from tqdm import tqdm
from benchmarks.config import get_active_model

# 1. Setup Models (default, can be overridden in main())
student_conf = get_active_model()
client = None
JUDGE_MODEL = "anthropic/claude-haiku-4.5"

def init_clients(model_config):
    """Initialize API client with model configuration"""
    global client, student_conf
    student_conf = model_config
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),
    )

# Initialize with default config
init_clients(student_conf)

def format_prompt(row):
    instruction = row["instruction"]
    if "context" not in row or not row["context"]:
        return instruction
    
    context_data = row["context"]
    if isinstance(context_data, (dict, list)):
        context_str = json.dumps(context_data, ensure_ascii=False)
    else:
        context_str = str(context_data)
        
    return f"Context:\n{context_str}\n\nQuestion:\n{instruction}"

def get_judge_score(question, expected, actual):
    prompt = f"""You are an impartial evaluator. Compare the student's answer to the reference answer.

Question: {question}
Reference Answer: {expected}
Student Answer: {actual}

Does the student answer convey the same meaning/value as the reference answer?

You MUST respond with ONLY a valid JSON object in this exact format:
{{"reason": "brief explanation", "score": 0}}
or
{{"reason": "brief explanation", "score": 1}}

Where score is 1 if correct, 0 if incorrect. Do not include any other text."""
    try:
        res = client.chat.completions.create(
            model=JUDGE_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )
        content = res.choices[0].message.content.strip()
        if not content:
            print(f"\n[JUDGE ERROR] Empty response from API")
            return {"score": 0, "reason": "Judge Error: Empty response"}

        # Try to extract JSON if wrapped in markdown code blocks
        if content.startswith("```"):
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
            content = content.strip()

        return json.loads(content)
    except Exception as e:
        error_msg = f"{type(e).__name__}: {str(e)}"
        print(f"\n[JUDGE ERROR] {error_msg}")
        print(f"Response content: {res.choices[0].message.content if 'res' in locals() else 'N/A'}")
        return {"score": 0, "reason": f"Judge Error: {error_msg}"}

def main(language='mongolian', model_conf=None):
    if model_conf is None:
        model_conf = get_active_model()

    # Initialize client with the specified model config
    init_clients(model_conf)

    INPUT = f"data/processed/{language}/reasoning.jsonl"
    safe_name = student_conf["name"].replace(" ", "_").lower()
    OUTPUT = f"output/results/{language}/eval_reasoning_{safe_name}.jsonl"
    os.makedirs(f"output/results/{language}", exist_ok=True)

    if not os.path.exists(INPUT):
        print(f"Error: {INPUT} not found.")
        return

    data = [json.loads(l) for l in open(INPUT, encoding="utf-8")]
    results = []

    lang_label = "Mongolian" if language == "mongolian" else "English"
    print(f"--- EVALUATING REASONING ({lang_label}): {student_conf['name']} ---")
    print(f"Writing results to: {OUTPUT}")

    # Clear output file at start
    with open(OUTPUT, "w", encoding="utf-8") as f:
        pass

    for row in tqdm(data, desc="Evaluating"):
        user_prompt = format_prompt(row)

        # --- TIMER START ---
        start_time = time.perf_counter()
        
        try:
            response = client.chat.completions.create(
                model=student_conf["id"],
                messages=[{"role": "user", "content": user_prompt}],
                temperature=0,
                max_tokens=500
            )
            # --- TIMER END ---
            end_time = time.perf_counter()
            latency = end_time - start_time
            
            student_ans = response.choices[0].message.content
            usage = response.usage
            
            # Calculate Tokens Per Second (TPS)
            completion_tokens = usage.completion_tokens
            tps = completion_tokens / latency if latency > 0 else 0
            
        except Exception as e:
            student_ans = f"Error: {str(e)}"
            usage = None
            latency = 0
            tps = 0

        # Judge
        judge = get_judge_score(row["instruction"], row["answer"], student_ans)

        row.update({
            "student_answer": student_ans,
            "judge_score": judge["score"],
            "judge_reason": judge["reason"],
            "metrics": {
                "latency_seconds": round(latency, 2),
                "tokens_per_second": round(tps, 2)
            }
        })
        
        if usage:
            row["tokens"] = {
                "prompt": usage.prompt_tokens,
                "completion": usage.completion_tokens
            }

        results.append(row)

        # Write result immediately (append mode)
        with open(OUTPUT, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            
    print(f"\nEvaluation Complete. Results saved to {OUTPUT}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Reasoning Benchmark')
    parser.add_argument('--language', default='mongolian', choices=['mongolian', 'english'],
                       help='Language of the dataset to use')
    args = parser.parse_args()
    main(language=args.language)
