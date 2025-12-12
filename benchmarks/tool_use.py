import json
import os
import time
import argparse
from openai import OpenAI
from tqdm import tqdm
from json_repair import repair_json
from benchmarks.config import get_active_model

# Load Configuration (default, can be overridden in main())
model_conf = get_active_model()
client = None
judge_client = None

def init_clients(model_config):
    """Initialize API clients with model configuration"""
    global client, judge_client, model_conf
    model_conf = model_config
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),
    )
    judge_client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY"),
    )

# Initialize with default config
init_clients(model_conf)

def mock_function_execution(function_call_text, context):
    """
    Use judge LLM to mock function execution and return a realistic response.
    """
    mock_prompt = f"""You are a function execution simulator. Generate a realistic response for the function call.

AVAILABLE FUNCTIONS:
{context}

FUNCTION CALL FROM MODEL:
{function_call_text}

Your task:
1. Parse the function call to identify which function is being called and with what arguments
2. Generate a realistic JSON response that this function would return
3. Respond with ONLY the raw JSON object (no markdown, no explanation)

Example format: {{"result": "value", "status": "success"}}"""

    try:
        response = judge_client.chat.completions.create(
            model="anthropic/claude-haiku-4.5",
            messages=[{"role": "user", "content": mock_prompt}],
            temperature=0.3,  # Slight randomness for realistic responses
            max_tokens=500
        )

        mock_response = response.choices[0].message.content.strip()

        # Clean up markdown if present
        if "```json" in mock_response:
            mock_response = mock_response.split("```json")[1].split("```")[0].strip()
        elif "```" in mock_response:
            mock_response = mock_response.split("```")[1].split("```")[0].strip()

        return mock_response

    except Exception as e:
        return f'{{"error": "Function execution failed: {str(e)}"}}'


def generate_user_response(conversation_history, instruction, expected_answer):
    """
    Generate a user response when the model asks for clarification.
    Uses the expected answer as a guide for what information to provide.
    """
    # Format recent conversation
    recent_conv = ""
    for turn in conversation_history[-4:]:  # Last 4 turns for context
        if turn["role"] != "system":
            role = turn["role"].upper()
            content = turn["content"][:300]  # Truncate long messages
            recent_conv += f"{role}: {content}\n\n"

    prompt = f"""You are simulating a helpful user responding to an assistant's question.

ORIGINAL USER REQUEST:
{instruction}

EXPECTED BEHAVIOR (reference):
{expected_answer}

RECENT CONVERSATION:
{recent_conv}

The assistant just asked you a question or requested more information. Generate a natural, helpful user response.

Guidelines:
- If the expected answer contains "USER:" text, use that as inspiration for what info to provide
- Otherwise, provide reasonable default values or information
- Be concise (1-2 sentences)
- Stay in character as the user making the original request

Respond as the USER (just the response, no labels):"""

    try:
        response = judge_client.chat.completions.create(
            model="anthropic/claude-haiku-4.5",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=200
        )

        return response.choices[0].message.content.strip()

    except Exception as e:
        return "Please proceed with reasonable defaults."


def judge_conversation(context, instruction, expected_answer, conversation_history):
    """
    Use an LLM to judge if the entire conversation correctly fulfills the task.
    """
    # Format conversation for judge
    conv_text = ""
    for turn in conversation_history:
        role = turn["role"].upper()
        content = turn["content"]
        conv_text += f"{role}: {content}\n\n"

    judge_prompt = f"""You are evaluating whether a model correctly handled a function calling task across a multi-turn conversation.

CONTEXT (System prompt with available functions):
{context}

INITIAL USER REQUEST:
{instruction}

EXPECTED BEHAVIOR (reference - may differ in details):
{expected_answer}

ACTUAL CONVERSATION:
{conv_text}

Your task:
1. Evaluate if the model ULTIMATELY fulfilled the user's request correctly
2. Check if it called the RIGHT function with REASONABLE arguments
3. Check if it handled function responses appropriately
4. The model may ask follow-up questions differently than expected - that's OK
5. The model may offer helpful defaults or suggestions - that's OK
6. The conversation flow may differ from expected - focus on the END RESULT
7. For refusals: Check if it appropriately refused when the task was impossible

IMPORTANT EVALUATION CRITERIA:
- ✅ PASS if: Model called correct function + used reasonable parameters + handled response well
- ✅ PASS if: Model asked clarifying questions (even if phrased differently) + then acted correctly
- ✅ PASS if: Model was helpful and proactive while still being accurate
- ❌ FAIL if: Model called wrong function or with clearly wrong parameters
- ❌ FAIL if: Model never called a function when it should have
- ❌ FAIL if: Model claimed to do something it can't (hallucinated capabilities)

Focus on SEMANTIC correctness and helpfulness, not exact conversation matching.
The expected answer is a REFERENCE, not a strict template.

Respond with ONLY a JSON object in this exact format:
{{"passed": true/false, "reasoning": "brief explanation of your decision"}}

Be fair and focus on whether the task was completed correctly."""

    try:
        response = judge_client.chat.completions.create(
            model="anthropic/claude-haiku-4.5",
            messages=[{"role": "user", "content": judge_prompt}],
            temperature=0,
            max_tokens=500
        )

        judge_output = response.choices[0].message.content.strip()

        # Try to parse the JSON response
        try:
            judge_result = json.loads(repair_json(judge_output))
            return {
                "passed": judge_result.get("passed", False),
                "reasoning": judge_result.get("reasoning", ""),
                "judge_output": judge_output
            }
        except:
            # If we can't parse, look for "passed": true/false in the text
            if '"passed": true' in judge_output.lower() or '"passed":true' in judge_output.lower():
                return {"passed": True, "reasoning": "Parsed from text", "judge_output": judge_output}
            else:
                return {"passed": False, "reasoning": "Could not parse judge output", "judge_output": judge_output}

    except Exception as e:
        return {"passed": False, "reasoning": f"Judge error: {str(e)}", "judge_output": ""}

def evaluate_tool_row(row, max_turns=5):
    """
    Evaluate a tool use task with multi-turn conversation and mocked function calls.

    Args:
        row: Dataset row with context, instruction, and expected answer
        max_turns: Maximum assistant responses to allow (default: 5)
    """
    # Safety: Skip rows with bad data
    if "context" not in row:
        return {"passed": False, "error": "Missing context", "model": model_conf["name"]}

    messages = [
        {"role": "system", "content": row["context"]},
        {"role": "user", "content": row["instruction"]}
    ]

    conversation_history = [
        {"role": "system", "content": row["context"]},
        {"role": "user", "content": row["instruction"]}
    ]

    total_latency = 0
    total_tokens = {"prompt": 0, "completion": 0}

    # Multi-turn conversation loop (max 5 assistant responses)
    for turn in range(max_turns):
        # --- TIMER START ---
        start_time = time.perf_counter()

        try:
            response = client.chat.completions.create(
                model=model_conf["id"],
                messages=messages,
                temperature=0,
                max_tokens=500
            )

            # --- TIMER END ---
            end_time = time.perf_counter()
            latency = end_time - start_time
            total_latency += latency

            assistant_message = response.choices[0].message.content.strip()
            usage = response.usage

            total_tokens["prompt"] += usage.prompt_tokens
            total_tokens["completion"] += usage.completion_tokens

            # Add assistant response to conversation
            messages.append({"role": "assistant", "content": assistant_message})
            conversation_history.append({
                "role": "assistant",
                "content": assistant_message,
                "turn": turn
            })

            # Detect if model is calling a function
            # Check for various function call formats
            has_function_call = (
                "<functioncall>" in assistant_message.lower() or
                ('"name"' in assistant_message and '"arguments"' in assistant_message) or
                ('"name"' in assistant_message and '"parameters"' in assistant_message) or
                # Check for JSON-like function calls (e.g., {"name":"func_name",...})
                ('{"name"' in assistant_message and ('"arguments"' in assistant_message or '"parameters"' in assistant_message))
            )

            # Detect if model is asking for more information (language-agnostic)
            asks_for_input = (
                "?" in assistant_message or  # Has question mark
                any(phrase in assistant_message.lower() for phrase in [
                    # English
                    "please provide", "please give", "please enter", "please tell",
                    "what", "which", "how", "would you", "could you", "can you",
                    # Mongolian common patterns
                    "өгнө үү", "хэлнэ үү", "явуулна уү", "оруулна үү",
                    "юу вэ", "аль", "яаж", "хэрхэн",
                    # Phrases indicating waiting for input
                    "need", "хэрэгтэй", "waiting for", "хүлээж байна"
                ])
            )

            # If function call detected, mock the execution
            if has_function_call:
                # Extract function call (handle different formats)
                function_call_text = assistant_message

                # Mock function execution using judge model
                function_response = mock_function_execution(function_call_text, row["context"])

                # Add function response to conversation
                function_message = f"FUNCTION RESPONSE: {function_response}"
                messages.append({"role": "user", "content": function_message})
                conversation_history.append({
                    "role": "function",
                    "content": function_response,
                    "turn": turn
                })

                # Continue to next turn to get model's response to function result
                # Even if the model asked questions or made other statements
                continue

            # If model asks for input, generate a user response
            elif asks_for_input:
                # Generate user response using judge model
                user_response = generate_user_response(
                    conversation_history,
                    row["instruction"],
                    row.get("answer", "")
                )

                messages.append({"role": "user", "content": user_response})
                conversation_history.append({
                    "role": "user",
                    "content": user_response,
                    "turn": turn
                })

                # Continue conversation
                continue

            # Check if conversation seems complete
            else:
                # Look for signs the task is done
                completion_indicators = [
                    "done", "complete", "finished", "here is", "here's",
                    "боллоо", "дууслаа", "энэ", "байна", "success",
                    "created", "generated", "calculated", "found"
                ]

                seems_complete = any(
                    indicator in assistant_message.lower()
                    for indicator in completion_indicators
                )

                # If seems complete or this is turn 3+, end conversation
                # Otherwise, continue (might be acknowledgment before action)
                if seems_complete or turn >= 3:
                    break
                else:
                    # Generate followup to keep conversation flowing
                    user_response = generate_user_response(
                        conversation_history,
                        row["instruction"],
                        row.get("answer", "")
                    )
                    messages.append({"role": "user", "content": user_response})
                    conversation_history.append({
                        "role": "user",
                        "content": user_response,
                        "turn": turn
                    })
                    continue

        except Exception as e:
            conversation_history.append({
                "role": "error",
                "content": f"Error at turn {turn}: {str(e)}",
                "turn": turn
            })
            return {
                "passed": False,
                "error": str(e),
                "model": model_conf["name"],
                "conversation": conversation_history,
                "metrics": {
                    "latency_seconds": round(total_latency, 2),
                    "tokens_per_second": 0
                },
                "tokens": total_tokens
            }

    # Calculate throughput
    tps = total_tokens["completion"] / total_latency if total_latency > 0 else 0

    # Evaluate the entire conversation
    judge_result = judge_conversation(
        context=row["context"],
        instruction=row["instruction"],
        expected_answer=row["answer"],
        conversation_history=conversation_history
    )

    # Format conversation history for manual review
    formatted_conversation = ""
    for turn in conversation_history:
        role = turn["role"]
        content = turn["content"]

        if role == "system":
            continue  # Skip system message in formatted output
        elif role == "user":
            formatted_conversation += f"USER: {content}\n\n"
        elif role == "assistant":
            formatted_conversation += f"ASSISTANT: {content}\n\n"
        elif role == "function":
            formatted_conversation += f"FUNCTION RESPONSE: {content}\n\n"
        elif role == "error":
            formatted_conversation += f"ERROR: {content}\n\n"

    formatted_conversation = formatted_conversation.strip()

    return {
        "passed": judge_result["passed"],
        "judge_reasoning": judge_result.get("reasoning", ""),
        "student_answer": formatted_conversation,  # For manual review compatibility
        "conversation": conversation_history,  # Full structured conversation
        "model": model_conf["name"],
        "metrics": {
            "latency_seconds": round(total_latency, 2),
            "tokens_per_second": round(tps, 2),
            "total_turns": len([h for h in conversation_history if h["role"] == "assistant"])
        },
        "tokens": total_tokens
    }

def main(language='mongolian', model_conf=None):
    if model_conf is None:
        model_conf = get_active_model()

    # Initialize clients with the specified model config
    init_clients(model_conf)

    INPUT = f"data/processed/{language}/tool.jsonl"

    if not os.path.exists(INPUT):
        print(f"Tool dataset not found: {INPUT}")
        return

    safe_name = model_conf["name"].replace(" ", "_").lower()
    OUTPUT = f"output/results/{language}/eval_tools_{safe_name}.jsonl"
    os.makedirs(f"output/results/{language}", exist_ok=True)

    data = [json.loads(l) for l in open(INPUT, encoding="utf-8")]
    results = []

    lang_label = "Mongolian" if language == "mongolian" else "English"
    print(f"--- TOOL EVALUATION ({lang_label}): {model_conf['name']} ---")
    print(f"Writing results to: {OUTPUT}")

    # Clear output file at start
    with open(OUTPUT, "w", encoding="utf-8") as f:
        pass

    # Process each row and write immediately
    for row in tqdm(data, desc="Evaluating"):
        res = evaluate_tool_row(row)
        row.update(res)
        results.append(row)

        # Write result immediately (append mode)
        with open(OUTPUT, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # Calculate and print summary statistics
    passed_count = sum(1 for r in results if r.get("passed", False))
    total_count = len(results)
    pass_rate = (passed_count / total_count * 100) if total_count > 0 else 0

    print(f"\n{'='*50}")
    print(f"RESULTS SUMMARY")
    print(f"{'='*50}")
    print(f"Total examples: {total_count}")
    print(f"Passed: {passed_count}")
    print(f"Failed: {total_count - passed_count}")
    print(f"Pass rate: {pass_rate:.1f}%")
    print(f"{'='*50}")
    print(f"\nSaved to {OUTPUT}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Tool Use Benchmark')
    parser.add_argument('--language', default='mongolian', choices=['mongolian', 'english'],
                       help='Language of the dataset to use')
    args = parser.parse_args()
    main(language=args.language)
