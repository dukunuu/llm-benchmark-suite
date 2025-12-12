# src/monagent_bench/cleanup_llm.py

import json, os, time
from openai import OpenAI
from tqdm import tqdm

# --- CONFIGURATION ---
# OpenRouter specific setup
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY"),  # Reads from your environment variable
)

# Use a cheap, fast model. 
# Options: "openai/gpt-4o-mini", "google/gemini-flash-1.5", "meta-llama/llama-3-8b-instruct"
MODEL = "openai/gpt-5-mini"

PROMPT = """
You are a helpful linguistic assistant. Translate the given instruction to Mongolian.
Fix the Mongolian text for grammar, clarity, and natural flow.
CRITICAL RULES:
1. Do NOT change any numbers or mathematical symbols.
2. Do NOT change the English keys in the JSON.
3. Do NOT change the 'context' or 'answer' fields if they are English code/tools.
4. ONLY fix the 'instruction' or Mongolian 'context' fields.
5. Return ONLY valid JSON. No markdown formatting.
"""

def clean_file(input_path, output_path):
    cleaned = []
    
    # Read entire file
    with open(input_path, encoding="utf-8") as f:
        lines = [json.loads(l) for l in f]

    print(f"Cleaning {len(lines)} items in {input_path} using {MODEL}...")

    for item in tqdm(lines):
        # Prepare the payload
        content = json.dumps(item, ensure_ascii=False)
        
        try:
            res = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": PROMPT},
                    {"role": "user", "content": content},
                ],
                temperature=0,
                # OpenRouter specific headers for tracking (optional but good practice)
                extra_headers={
                    "HTTP-Referer": "https://monagent-bench.local", 
                    "X-Title": "MonAgent Benchmark",
                },
            )
            out = res.choices[0].message.content.strip()
            
            # Remove Markdown code blocks if the model adds them (```json ... ```)
            if out.startswith("```json"):
                out = out[7:]
            if out.endswith("```"):
                out = out[:-3]
                
            cleaned.append(json.loads(out))
            
        except Exception as e:
            print(f" \nFailed on item: {e}")
            item["_error"] = "cleanup_failed"
            cleaned.append(item)
            
        # Rate limit safety buffer
        time.sleep(0.2)

    # Write output
    with open(output_path, "w", encoding="utf-8") as f:
        for c in cleaned:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

def main():
    SRC = "data/raw/mongolian"
    DST = "data/processed/mongolian"
    os.makedirs(DST, exist_ok=True)

    # Check for API Key
    if not os.getenv("OPENROUTER_API_KEY"):
        print("ERROR: Please set the OPENROUTER_API_KEY environment variable.")
        return

    for fname in os.listdir(SRC):
        if fname.endswith(".jsonl"):
            # Check if output already exists to avoid re-running (save money)
            out_file = f"{DST}/{fname}"
            if os.path.exists(out_file):
                print(f"Skipping {fname}, already exists in output/cleaned.")
                continue
                
            clean_file(f"{SRC}/{fname}", out_file)

if __name__ == "__main__":
    main()
