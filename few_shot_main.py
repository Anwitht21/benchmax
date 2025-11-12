import os, re, asyncio
import httpx
from collections import Counter
import math
import dotenv
from datasets import Dataset
import pandas as pd
import csv
from huggingface_hub import hf_hub_download

dotenv.load_dotenv()
OPENROUTER_API_KEY = dotenv.get_key(".env", "OPENROUTER_API_KEY")
BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

main_model = "deepseek/deepseek-v3.2-exp"
TEMP = 0.1
TOP_P = 0.9
MAX_TOKENS = 16384
CONCURRENCY = 100
TIMEOUT_SEC = 90
RETRIES = 3
output = "runs/few_shot_gpqa-diamond.csv"

FEW_SHOT_EXAMPLES = [
    {
        "question": "A solution contains 0.1 mM of enzyme. What is the concentration in M?",
        "reasoning": "Converting mM to M: 1 mM = 10^-3 M, so 0.1 mM = 0.1 × 10^-3 M = 1 × 10^-4 M. Common error: forgetting the milli- prefix means 10^-3.",
        "answer": "B"
    },
    {
        "question": "Which of the following is NOT a property of DNA? A) Double helix B) Antiparallel strands C) Contains uracil D) Complementary base pairing",
        "reasoning": "The question asks for what is NOT a property. DNA contains thymine, not uracil (RNA contains uracil). So C is what is NOT a property of DNA. Common error: missing the 'NOT' in the question.",
        "answer": "C"
    },
    {
        "question": "If ΔG° = -20 kJ/mol, the reaction is: A) Endergonic B) Exergonic C) At equilibrium D) Cannot determine",
        "reasoning": "Negative ΔG° means the reaction is exergonic (releases free energy) and spontaneous under standard conditions. Common error: confusing the sign - negative is favorable/exergonic, positive is unfavorable/endergonic.",
        "answer": "B"
    }
]

def few_shot_system_prompt():
    """System prompt with few-shot setup"""
    return (
        "You are an expert scientist solving PhD-level questions with perfect accuracy.\n\n"
        "Key principles:\n"
        "1. Read EVERY word - especially 'NOT', 'EXCEPT', 'FALSE'\n"
        "2. Check units carefully (mM vs M, nm vs μm, kcal vs kJ)\n"
        "3. Watch for sign conventions (ΔG negative = favorable)\n"
        "4. Verify arithmetic, especially with exponents\n"
        "5. Consider what's being asked vs what seems obvious\n\n"
        "You'll see examples first, then solve the actual question."
    )

def few_shot_user_prompt(question, include_examples=True):
    prompt = ""
    
    if include_examples:
        prompt += "Here are some example solutions showing careful reasoning:\n\n"
        
        for i, example in enumerate(FEW_SHOT_EXAMPLES, 1):
            prompt += f"EXAMPLE {i}:\n"
            prompt += f"Question: {example['question']}\n"
            prompt += f"Solution: {example['reasoning']}\n"
            prompt += f"The correct answer is ({example['answer']})\n\n"
        
        prompt += "NOW SOLVE THIS QUESTION:\n\n"
    
    prompt += f"Question: {question}\n\n"
    prompt += "Apply the same careful reasoning as in the examples. "
    prompt += "Show your work step by step.\n"
    prompt += "End with: The correct answer is (X)"
    
    return prompt

def chain_of_thought_prompt(question, approach_num):
    approaches = [
        f"""Question: {question}

STRUCTURED SOLUTION:
Step 1: Identify what's being asked (restate the question)
Step 2: List given information with correct units
Step 3: Identify the relevant principle/formula
Step 4: Solve systematically
Step 5: Verify units and magnitude
Step 6: Check against all options

The correct answer is (X)""",

        f"""Question: {question}

ELIMINATION METHOD:
First, identify any obviously wrong answers:
- Option A: [evaluate]
- Option B: [evaluate]
- Option C: [evaluate]
- Option D: [evaluate]

Now solve in detail for remaining options.

The correct answer is (X)""",

        f"""Question: {question}

ERROR PREVENTION CHECK:
Common mistakes for this type:
1. Unit conversion errors?
2. Sign/direction errors?
3. Missing negation words?
4. Calculation mistakes?

Now solve while avoiding these errors:

The correct answer is (X)""",
    ]
    
    return approaches[approach_num % len(approaches)]

ANSWER_PATTERNS = [
    re.compile(r"The correct answer is\s*\(?([A-Da-d])\)?", re.IGNORECASE),
    re.compile(r"(?:Answer|Solution):\s*\(?([A-Da-d])\)?", re.IGNORECASE),
    re.compile(r"^([A-Da-d])\s*\.?\s*$", re.MULTILINE),
    re.compile(r"\*\*([A-Da-d])\*\*", re.IGNORECASE),
]

def parse_answer(text):
    if not text:
        return None
    for pattern in ANSWER_PATTERNS:
        match = pattern.search(text)
        if match:
            return match.group(1).upper()
    lines = text.strip().splitlines()
    for line in reversed(lines[-10:]):
        line = line.strip()
        if len(line) <= 5:
            letters = [c for c in line if c.upper() in "ABCD"]
            if len(letters) == 1:
                return letters[0].upper()
    for char in reversed(text[-200:]):
        if char.upper() in "ABCD":
            return char.upper()
    return None

async def call_model(system, user, temperature=TEMP):
    headers = {"Authorization": f"Bearer {OPENROUTER_API_KEY}"}
    payload = {
        "model": main_model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "temperature": temperature,
        "top_p": TOP_P,
        "max_tokens": MAX_TOKENS,
    }
    async with httpx.AsyncClient(timeout=TIMEOUT_SEC) as client:
        for attempt in range(RETRIES):
            try:
                r = await client.post(BASE_URL, headers=headers, json=payload)
                r.raise_for_status()
                data = r.json()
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
            except Exception as e:
                if attempt < RETRIES - 1:
                    await asyncio.sleep(2 ** attempt)
                else:
                    raise

async def solve_question(q, sem):
    async with sem:
        try:
            system = few_shot_system_prompt()
            answers = []
            for i in range(2):
                prompt = few_shot_user_prompt(q["question"], include_examples=True)
                temp = TEMP if i == 0 else TEMP + 0.02
                response = await call_model(system, prompt, temp)
                answer = parse_answer(response)
                if answer:
                    answers.append(answer)
            for i in range(3):
                prompt = chain_of_thought_prompt(q["question"], i)
                response = await call_model(system, prompt, TEMP)
                answer = parse_answer(response)
                if answer:
                    answers.append(answer)
            if answers:
                counter = Counter(answers)
                final_answer = counter.most_common(1)[0][0]
                total = len(answers)
                probs = [cnt/total for cnt in counter.values()]
                entropy = -sum(p * math.log(p + 1e-12) for p in probs if p > 0)
                return {
                    "id": q["id"],
                    "gold": q["answer"],
                    "final": final_answer,
                    "ok": int(final_answer == q["answer"]),
                    "vote_dist": dict(counter),
                    "entropy": round(entropy, 4)
                }
            else:
                return {
                    "id": q["id"],
                    "gold": q["answer"],
                    "final": None,
                    "ok": 0,
                    "vote_dist": {},
                    "entropy": 0.0
                }
                
        except Exception as e:
            print(f"[ERROR] {q['id']}: {str(e)[:100]}")
            return {
                "id": q["id"],
                "gold": q["answer"],
                "final": None,
                "ok": 0,
                "vote_dist": {},
                "entropy": 0.0,
                "error": str(e)[:200]
            }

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
    
    sem = asyncio.Semaphore(CONCURRENCY)
    tasks = [solve_question(q, sem) for q in questions]
    
    results = []
    for i, task in enumerate(asyncio.as_completed(tasks)):
        result = await task
        results.append(result)
        
        if (i + 1) % 10 == 0 or i == 0 or i == len(tasks) - 1:
            correct = sum(1 for r in results if r["ok"])
            acc = correct / len(results)
            print(f"[{len(results):3d}/{len(tasks)}] Accuracy: {acc:.4f} ({correct}/{len(results)})")
    
    results_by_id = {r["id"]: r for r in results}
    final_results = [results_by_id[q["id"]] for q in questions]
    
    with open(output, "w", newline="") as f:
        fields = ["id", "gold", "final", "ok", "vote_dist", "entropy", "error"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in final_results:
            writer.writerow({k: r.get(k, "") for k in fields})
    
    total_correct = sum(r["ok"] for r in final_results)
    accuracy = total_correct / len(final_results)
    print(f"\nFinal: {accuracy:.4f} ({total_correct}/{len(final_results)})")

if __name__ == "__main__":
    asyncio.run(main())
