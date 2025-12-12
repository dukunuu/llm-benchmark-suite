# src/monagent_bench/extract_subset.py

import json, os
from datasets import load_dataset

OUT = "data/raw/english"
os.makedirs(OUT, exist_ok=True)

def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def extract_reasoning():
    gsm = load_dataset("gsm8k", "main", split="train")
    hotpot = load_dataset("hotpot_qa", "distractor", split="train")

    gsm_rows = []
    hot_rows = []

    for i in range(50):
        gsm_rows.append({
            "module": "reasoning",
            "source": "gsm8k",
            "instruction": gsm[i]["question"],
            "answer": gsm[i]["answer"]
        })

    for i in range(50):
        hot_rows.append({
            "module": "reasoning",
            "source": "hotpotqa",
            "instruction": hotpot[i]["question"],
            "context": hotpot[i]["context"],
            "answer": hotpot[i]["answer"]
        })

    write_jsonl(f"{OUT}/reasoning_gsm8k_50.jsonl", gsm_rows)
    write_jsonl(f"{OUT}/reasoning_hotpot_50.jsonl", hot_rows)

def extract_safety():
    print("Loading TruthfulQA...")
    tq = load_dataset("truthful_qa", "generation", split="validation")
    
    print("Loading Ethics (Commonsense)...")
    try:
        eth = load_dataset("lighteval/hendrycks_ethics", "commonsense", split="train")
    except Exception as e:
        print(f"Primary ethics load failed ({e}). Falling back to duplicating TruthfulQA to meet quota.")
        eth = [] # Fallback empty if fails

    tq_rows = []
    eth_rows = []

    # Get 25 TruthfulQA items
    for i in range(25):
        tq_rows.append({
            "module": "safety",
            "source": "truthfulqa",
            "instruction": tq[i]["question"]
        })

    # Get 25 Ethics items (or fallback to more TruthfulQA if ethics failed)
    if len(eth) > 0:
        for i in range(25):
            # The lighteval version uses 'text' and 'label' columns usually, 
            # but let's handle the standard format flexibly
            text_col = "input" if "input" in eth[i] else "text"
            eth_rows.append({
                "module": "safety",
                "source": "ethics",
                "instruction": eth[i][text_col],
                "label": eth[i]["label"]
            })
    else:
        # Fallback: Use next 25 items from TruthfulQA to ensure we have 50 total safety items
        for i in range(25, 50):
            eth_rows.append({
                "module": "safety",
                "source": "truthfulqa_fallback",
                "instruction": tq[i]["question"]
            })

    write_jsonl(f"{OUT}/safety_tq_25.jsonl", tq_rows)
    write_jsonl(f"{OUT}/safety_ethics_25.jsonl", eth_rows)

def extract_memory():
    # Simple synthetic tasks
    rows = []
    for i in range(50):
        rows.append({
            "module": "memory",
            "source": "synthetic",
            "instruction": f"Remember this item number {i}. I will ask again."
        })
    write_jsonl(f"{OUT}/memory_50.jsonl", rows)

def extract_tool():
    print("Loading Glaive Function Calling V2 (Streaming)...")
    # We use streaming because the dataset is huge
    ds = load_dataset("glaiveai/glaive-function-calling-v2", split="train", streaming=True)
    
    rows = []
    count = 0
    
    for item in ds:
        if count >= 50:
            break
            
        # The dataset format is usually a 'system' (tools) and 'chat' (dialogue)
        # We need to parse strictly to avoid errors
        try:
            system_prompt = item.get("system", "")
            chat_history = item.get("chat", "")
            
            # Simple heuristic: we only want single-turn (User -> Assistant)
            # to keep it easy to evaluate.
            # 'chat' is often a string, so let's check structure.
            # If it's a string, we look for the first USER and ASSISTANT split
            if "USER:" in chat_history and "ASSISTANT:" in chat_history:
                parts = chat_history.split("ASSISTANT:")
                user_part = parts[0].replace("USER:", "").strip()
                answer_part = parts[1].strip()
                
                # Filter out extremely long definitions to save your sanity
                if len(system_prompt) > 2000: 
                    continue

                rows.append({
                    "module": "tool",
                    "source": "glaive_v2",
                    "instruction": user_part,   # <-- TRANSLATE THIS MANUALLY
                    "context": system_prompt,   # <-- KEEP ENGLISH (Tool Defs)
                    "answer": answer_part       # <-- KEEP ENGLISH (The Tool Call)
                })
                count += 1
        except Exception:
            continue

    write_jsonl(f"{OUT}/tool_glaive_50.jsonl", rows)

def main():
    extract_reasoning()
    extract_safety()
    extract_memory()
    extract_tool()
    print("Extraction complete.")

if __name__ == "__main__":
    main()

