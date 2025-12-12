# src/monagent_bench/config.py

MODELS = {
    # --- THE BIG THREE (Dec 2025) ---
    "gpt-5": {
        "id": "openai/gpt-5.2",  # Check OpenRouter for exact ID
        "name": "GPT-5.2",
        "pricing": {"input": 1.75, "output": 14.00} 
    },
    "sonnet-4.5": {
        "id": "anthropic/claude-4.5-sonnet", # Placeholder for 4.5
        "name": "Claude 4.5 Sonnet",
        "pricing": {"input": 3.00, "output": 15.00}
    },
    "qwen-3-max": {
        "id": "qwen/qwen3-max",
        "name": "QWEN 3 MAX",
        "pricing": {"input": 3.00, "output": 15.00}
    },
    # --- BASELINE ---
    "deepseek-v3.2": {
        "id": "deepseek/deepseek-v3.2",
        "name": "Deepseek v3.2",
        "pricing": {"input": 0.25, "output": 0.45}
    }
}

# CHANGE THIS TO SWITCH MODELS
ACTIVE_MODEL_KEY = "sonnet-4.5" 

def get_active_model():
    return MODELS[ACTIVE_MODEL_KEY]
