import os, re, asyncio
import httpx
from collections import Counter
import math
import dotenv
from datasets import load_dataset, Dataset
import pandas as pd
import csv
from huggingface_hub import hf_hub_download
import time
import random

dotenv.load_dotenv()
OPENROUTER_API_KEY = dotenv.get_key(".env", "OPENROUTER_API_KEY")
BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
GROQ_API_KEY = dotenv.get_key(".env", "GROQ_API_KEY")
GROQ_BASE_URL = "https://api.groq.com/openai/v1/chat/completions"

# samples twice with different strats
main_model = "deepseek/deepseek-v3.2-exp"

# samples twice again with different strats --> lower temp, higher confidence
# activates if no gneral consensus or different answers
secondary_models = [
    "moonshotai/kimi-k2-instruct-0905",
    "openai/gpt-oss-120b:exacto",
]
# if disagreement persists, referee model arbs the given choices
ref_model = "deepseek/deepseek-v3.2-exp"

K_INITIAL = 2
K_VERIFY = 2
K_SECONDARY = 2
K_ARBITRATION = 1

TEMP_INITIAL = 0.05
TEMP_VERIFY = 0.02
TEMP_SECONDARY = 0.08
TEMP_ARBITRATION = 0.05

TOP_P = 0.9
MAX_TOKENS = 16384
CONCURRENCY = 200
TIMEOUT_SEC = 120
RETRIES = 5

CONSENSUS_THRESHOLD = 0.7
DISAGREEMENT_THRESHOLD = 2

output = "runs/multi_model_gpqa-diamond1.csv"

ANSWER_PATTERNS = [
    re.compile(r"(?:FINAL ANSWER|The correct answer is|My final answer is|The answer is)\s*:?\s*\(?([A-Da-d])\)?", re.IGNORECASE),
    re.compile(r"(?:Therefore|Thus|Hence|So),?\s+the answer is\s*:?\s*\(?([A-Da-d])\)?", re.IGNORECASE),
    re.compile(r"^([A-Da-d])\s*\.?\s*$", re.MULTILINE),
    re.compile(r"\*\*([A-Da-d])\*\*\s*(?:is correct|is the answer)", re.IGNORECASE),
    re.compile(r"Option\s+([A-Da-d])\s+is\s+(?:correct|the answer)", re.IGNORECASE),
    re.compile(r"^(?:Answer|Solution):\s*([A-Da-d])\s*$", re.MULTILINE | re.IGNORECASE),
]

def system_prompt():
    return (
        "You are a world-renowned expert solving PhD-level science questions. "
        "Your reputation depends on absolute accuracy.\n\n"
        "CRITICAL MISTAKES TO AVOID:\n"
        "1. Unit confusion (mM vs M, μm vs nm, kcal vs kJ)\n"
        "2. Sign errors in thermodynamics (ΔG, ΔH, ΔS)\n" 
        "3. Missing 'NOT' or 'EXCEPT' in questions\n"
        "4. Confusing similar terms (transcription vs translation, oxidation vs reduction)\n"
        "5. Off-by-one errors in counting (atoms, bonds, etc.)\n"
        "6. Forgetting to square or take roots when needed\n"
        "7. Mixing up direct and inverse relationships\n\n"
        "READ THE QUESTION THREE TIMES before starting.\n"
        "DOUBLE-CHECK YOUR ARITHMETIC.\n"
        "VERIFY UNITS MATCH.\n\n"
        "End with: The correct answer is (X)"
    )

def get_advanced_prompt(question, strategy_num):
    strategies = [
        f"""Question: {question}

SYSTEMATIC APPROACH:
1. What is being asked? (restate in your own words)
2. What information is given? (list with units)
3. What principles/formulas apply?
4. Calculate step by step
5. Check dimensions and units
6. Verify the answer makes sense
7. Double-check against each option

The correct answer is (X)""",

        f"""Question: {question}

REVERSE ENGINEERING APPROACH:
1. List all answer options
2. For each option, work backwards to see if it fits
3. Eliminate impossible answers first
4. Calculate to verify the remaining options
5. Choose the one that satisfies all conditions

Show your work for each option.

The correct answer is (X)""",

        f"""Question: {question}

ERROR-PREVENTION APPROACH:
1. Identify potential traps in this question
2. List common mistakes for this type of problem
3. Solve carefully avoiding those mistakes
4. Verify you haven't made any of those errors
5. Cross-check with dimensional analysis

The correct answer is (X)""",

        f"""Question: {question}

EXPLAIN LIKE TEACHING:
Imagine explaining this to a student:
1. Break down the question into simple parts
2. Explain each concept involved
3. Show why wrong answers are wrong
4. Demonstrate why the right answer must be correct
5. Provide a clear solution path

The correct answer is (X)""",

        f"""Question: {question}

DUAL-METHOD VERIFICATION:
1. Solve using the most direct method
2. Solve using an alternative approach
3. Both methods should give the same answer
4. If they differ, find the error
5. Confirm with a third check if needed

The correct answer is (X)""",
    ]
    
    return strategies[strategy_num % len(strategies)]

def get_arb_prompt(question, model_responses):
    response_summary = []
    for i, (model_name, answer, reasoning) in enumerate(model_responses, 1):
        truncated_reasoning = reasoning[:800] + "..." if len(reasoning) > 800 else reasoning
        response_summary.append(
            f"Model {i} ({model_name.split('/')[-1]}): Answer {answer}\n"
            f"Reasoning: {truncated_reasoning}\n"
        )
    
    return f"""Question: {question}

Multiple expert AI models have analyzed this question and provided different answers:

{''.join(response_summary)}

As a SUPREME ARBITRATOR with expertise beyond any single model:
1. Carefully analyze each model's reasoning
2. Identify which reasoning contains errors or misconceptions
3. Identify which reasoning is most sound and rigorous
4. Consider what subtle details might have been missed
5. Provide your independent analysis of the correct answer

Do not simply vote - deeply evaluate the logic and identify the truth.

The correct answer is (X)"""

def parse_answer_robust(text: str) -> str:
    if not text:
        return None
    
    for pattern in ANSWER_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(1).upper()
    
    lines = text.strip().splitlines()
    for line in reversed(lines[-15:]):
        line = line.strip()
        if len(line) <= 10:
            letters = [c for c in line if c.upper() in "ABCD"]
            if len(letters) == 1:
                return letters[0].upper()
        if re.match(r"^(?:is\s+)?([A-D])(?:\s+is)?$", line, re.IGNORECASE):
            return line.strip()[0].upper()
    
    for char in reversed(text[-300:]):
        if char.upper() in "ABCD":
            return char.upper()
    
    return None

async def call_api_with_retry(model, system, user, temperature, max_retries=RETRIES):
    is_groq = "kimi" in model.lower() or model.startswith("moonshotai/")
    
    if is_groq:
        headers = {"Authorization": f"Bearer {GROQ_API_KEY}"}
        base_url = GROQ_BASE_URL
    else:
        headers = {"Authorization": f"Bearer {OPENROUTER_API_KEY}"}
        base_url = BASE_URL
    
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ],
        "temperature": temperature,
        "top_p": TOP_P,
        "max_tokens": MAX_TOKENS,
    }
    
    async with httpx.AsyncClient(timeout=TIMEOUT_SEC) as client:
        for attempt in range(max_retries):
            try:
                response = await client.post(base_url, headers=headers, json=payload)
                response.raise_for_status()
                data = response.json()
                
                choice = data["choices"][0]
                message = choice.get("message", {})
                content = message.get("content", "")
                
                if not content:
                    content = message.get("reasoning", "")
                    if not content:
                        details = message.get("reasoning_details", [])
                        if details:
                            texts = [d.get("text", "") for d in details if isinstance(d, dict)]
                            content = "\n".join(filter(None, texts))
                
                return content
                
            except httpx.HTTPStatusError as e:
                status_code = e.response.status_code
                
                if status_code == 429:
                    wait_time = min(5 + (2 ** attempt) * 2, 30)
                elif status_code == 503:
                    wait_time = min(2 ** attempt * 2, 20)
                else:
                    wait_time = min(2 ** attempt, 10)
                
                if attempt < max_retries - 1:
                    await asyncio.sleep(wait_time)
                    continue
                else:
                    error_msg = f"HTTP {status_code} - {e.response.text[:100]}"
                    raise RuntimeError(f"API failed ({model}): {error_msg[:200]}")
                    
            except Exception as e:
                wait_time = min(2 ** attempt, 10)
                if attempt < max_retries - 1:
                    await asyncio.sleep(wait_time)
                else:
                    error_msg = str(e)
                    raise RuntimeError(f"API failed ({model}): {error_msg[:200]}")

async def solve_with_multi_model(q, sem):
    async with sem:
        all_answers = []
        all_responses = []
        model_contributions = []
        system = system_prompt()
        
        for i in range(K_INITIAL):
            prompt = get_advanced_prompt(q["question"], i)
            response = await call_api_with_retry(main_model, system, prompt, TEMP_INITIAL)
            answer = parse_answer_robust(response)
            if answer:
                all_answers.append(answer)
                all_responses.append((main_model, answer, response))
                model_contributions.append(main_model)
        
        for i in range(K_VERIFY):
            strategy_idx = K_INITIAL + i
            prompt = get_advanced_prompt(q["question"], strategy_idx)
            response = await call_api_with_retry(main_model, system, prompt, TEMP_VERIFY)
            answer = parse_answer_robust(response)
            if answer:
                all_answers.append(answer)
                all_responses.append((main_model, answer, response))
                model_contributions.append(main_model)
        
        primary_consensus_ratio = 0
        activated_secondary = False
        
        if all_answers:
            answer_counts = Counter(all_answers)
            most_common = answer_counts.most_common(1)[0]
            primary_consensus_ratio = most_common[1] / len(all_answers)
            
            if (primary_consensus_ratio < CONSENSUS_THRESHOLD or 
                len(answer_counts) >= DISAGREEMENT_THRESHOLD):
                
                activated_secondary = True
                secondary_tasks = []
                for secondary_model in secondary_models:
                    for i in range(K_SECONDARY):
                        strategy_idx = i % 5
                        prompt = get_advanced_prompt(q["question"], strategy_idx)
                        task = call_api_with_retry(secondary_model, system, prompt, TEMP_SECONDARY + 0.01 * i)
                        secondary_tasks.append((secondary_model, task))
                
                for secondary_model, task in secondary_tasks:
                    response = await task
                    answer = parse_answer_robust(response)
                    if answer:
                        all_answers.append(answer)
                        all_responses.append((secondary_model, answer, response))
                        model_contributions.append(secondary_model)
                
                if all_answers:
                    updated_counts = Counter(all_answers)
                    if len(updated_counts) >= 2:
                        answer_to_response = {}
                        for model_name, answer, reasoning in all_responses:
                            if answer not in answer_to_response:
                                answer_to_response[answer] = (model_name, reasoning)
                        arbitration_data = [(model_name, answer, reasoning) for answer, (model_name, reasoning) in answer_to_response.items()]
                        
                        for i in range(K_ARBITRATION):
                            arb_prompt = get_arb_prompt(q["question"], arbitration_data)
                            arb_response = await call_api_with_retry(ref_model, system, arb_prompt, TEMP_ARBITRATION)
                            arb_answer = parse_answer_robust(arb_response)
                            if arb_answer:
                                all_answers.append(arb_answer)
                                all_responses.append((ref_model, arb_answer, arb_response))
                                model_contributions.append(f"{ref_model}-arbitrator")
        
        if all_answers:
            final_counts = Counter(all_answers)
            final_answer = final_counts.most_common(1)[0][0]
            total_votes = len(all_answers)
            entropy = 0
            if total_votes > 0:
                probs = [count/total_votes for count in final_counts.values()]
                entropy = -sum(p * math.log(p + 1e-12) for p in probs if p > 0)
            
            return {"id": q["id"], "gold": q["answer"], "final": final_answer, "ok": int(final_answer == q["answer"]),
                    "vote_dist": dict(final_counts), "entropy": round(entropy, 4), "total_votes": total_votes,
                    "consensus": round(final_counts[final_answer] / total_votes, 3), "activated_secondary": activated_secondary,
                    "primary_consensus": round(primary_consensus_ratio, 3), "model_votes": dict(Counter(model_contributions))}
        else:
            return {"id": q["id"], "gold": q["answer"], "final": None, "ok": 0, "vote_dist": {}, "entropy": 0.0,
                    "total_votes": 0, "consensus": 0, "activated_secondary": False, "primary_consensus": 0, "model_votes": {}, "error": "No valid answers"}

async def main():
    local_path = hf_hub_download(
        repo_id="fingertap/GPQA-Diamond",
        repo_type="dataset",
        filename="test/gpqa_diamond.parquet",
    )
    df = pd.read_parquet(local_path)
    split = Dataset.from_pandas(df, preserve_index=False)
    print(f"Loaded GPQA-Diamond: {len(split)} questions")
    
    questions = []
    for idx, item in enumerate(split):
        questions.append({
            "id": item.get("id", f"q{idx}"),
            "question": item["question"].strip() if isinstance(item["question"], str) else "",
            "answer": item["answer"]
        })
    
    os.makedirs(os.path.dirname(output), exist_ok=True)
    

    print(f"Processing {len(questions)} questions with K={K_INITIAL + K_VERIFY + K_SECONDARY + K_ARBITRATION} (concurrency={CONCURRENCY})...")
    
    sem = asyncio.Semaphore(CONCURRENCY)
    
    tasks = [solve_with_multi_model(q, sem) for q in questions]
    
    results = []
    start_time = time.time()
    
    for i, task in enumerate(asyncio.as_completed(tasks)):
        result = await task
        results.append(result)
        
        if (i + 1) % 5 == 0 or i == 0 or i == len(tasks) - 1:
            correct_so_far = sum(1 for r in results if r["ok"])
            acc = correct_so_far / len(results)
            elapsed = time.time() - start_time
            rate = (len(results) * 60) / elapsed if elapsed > 0 else 0
            
            secondary_activated = sum(1 for r in results if r.get("activated_secondary", False))
            
            print(f"[{len(results):3d}/{len(tasks)}] "
                  f"Acc: {acc:.4f} ({correct_so_far}/{len(results)}) "
                  f"Secondary: {secondary_activated}/{len(results)} "
                  f"Rate: {rate:.1f} q/min ")
    
    results_by_id = {r["id"]: r for r in results}
    final_results = [results_by_id[q["id"]] for q in questions]
    
    with open(output, "w", newline="") as f:
        fields = ["id", "gold", "final", "ok", "vote_dist", "entropy", 
                 "total_votes", "consensus", "activated_secondary", 
                 "primary_consensus", "model_votes", "error"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in final_results:
            writer.writerow({k: r.get(k, "") for k in fields})
    
    total_correct = sum(r["ok"] for r in final_results)
    accuracy = total_correct / len(final_results)
    
    print(f"\n{'='*70}")
    print(f"FINAL RESULTS:")
    print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

if __name__ == "__main__":
    asyncio.run(main())

