import os, re, asyncio
import httpx
from collections import Counter
import math
import dotenv
from datasets import load_dataset, Dataset
import pandas as pd
import csv
from huggingface_hub import hf_hub_download

dotenv.load_dotenv()
OPENROUTER_API_KEY = dotenv.get_key(".env", "OPENROUTER_API_KEY")
BASE_URL = "https://openrouter.ai/api/v1/chat/completions"
main_model = "deepseek/deepseek-v3.2-exp"

# follows eval guidelines: samples 1 time, 0.6 temp, max context
K = 1
TEMP = 0.6
TOP_P = 0.95
MAX_TOKENS = 131072
CONCURRENCY = 50
TIMEOUT_SEC = 60
RETRIES = 3

output = "runs/baseline_gpqa-diamond.csv"

LETTER_RE = re.compile(r"Answer:\s*([A-Da-d])\b", re.IGNORECASE)

# idt AA uses a system prompt AFAIK
def system_prompt():
    return ""

# same prompt AA used
def user_prompt(q):
    question_text = q["question"]
    return (
        "Answer the following multiple choice question. "
        "The last line of your response should be in the following format: 'Answer: A/B/C/D' (e.g. 'Answer: A').\n\n"
        f"{question_text}"
    )

def parse_letter(text: str):
    if not text:
        return None
    m = LETTER_RE.search(text)
    if m:
        return m.group(1).upper()
    tail = "\n".join(text.strip().splitlines()[-2:])
    for ch in reversed(tail):
        upper = ch.upper()
        if upper in "ABCD":
            return upper
    return None

def vote(letters):
    letters = [x for x in letters if x in "ABCD"]
    if not letters:
        return None, {}, 0.0
    c = Counter(letters)
    total = sum(c.values())
    majority = c.most_common(1)[0][0]
    probs = [cnt/total for cnt in c.values()]
    H = -sum(p*math.log(p+1e-12) for p in probs)
    return majority, dict(c), H


async def call_model(model, system, user, temperature=TEMP, max_tokens=MAX_TOKENS):
    headers = {"Authorization": f"Bearer {OPENROUTER_API_KEY}"}
    messages = []
    if system:
        messages.append({"role":"system","content":system})
    messages.append({"role":"user","content":user})
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": TOP_P,
        "max_tokens": max_tokens,
    }
    last_exc = None
    async with httpx.AsyncClient(timeout=TIMEOUT_SEC) as client:
        for attempt in range(RETRIES):
            try:
                r = await client.post(BASE_URL, headers=headers, json=payload)
                r.raise_for_status()
                data = r.json()
                choice = data["choices"][0]
                message = choice.get("message", {})
                txt = message.get("content") or ""
                if not txt:
                    reasoning = message.get("reasoning")
                    if reasoning:
                        txt = reasoning
                    else:
                        details = message.get("reasoning_details") or []
                        collected = [d.get("text") for d in details if isinstance(d, dict) and d.get("text")]
                        if collected:
                            txt = "\n".join(collected)
                usage = data.get("usage", {})
                return txt, usage
            except (httpx.RequestError, httpx.HTTPStatusError) as e:
                last_exc = e
                if isinstance(e, httpx.HTTPStatusError):
                    try:
                        error_detail = e.response.json()
                        print(f"[debug] API error response: {error_detail}")
                    except:
                        error_text = e.response.text[:500]
                        print(f"[debug] API error text: {error_text}")
                await asyncio.sleep(2 ** attempt)
    raise RuntimeError(f"shi failed: {last_exc}")

async def solve_one(q):
    sys = system_prompt()
    usr = user_prompt(q)

    texts = []
    for _ in range(K):
        txt, _ = await call_model(main_model, sys, usr)
        texts.append(txt)

    parsed_letters = [parse_letter(t) for t in texts]
    majority, dist, H = vote(parsed_letters)

    ok = int(majority == q["answer"]) if majority else 0
    return {
        "id": q["id"],
        "gold": q["answer"],
        "final": majority,
        "ok": ok,
        "vote_dist": dist,
        "entropy": round(H, 4)
    }

async def main():
    local_path = hf_hub_download(
        repo_id="fingertap/GPQA-Diamond",
        repo_type="dataset",
        filename="test/gpqa_diamond.parquet",
    )
    df = pd.read_parquet(local_path)
    split = Dataset.from_pandas(df, preserve_index=False)
    print(f"Loaded GPQA-Diamond parquet fallback with {len(split)} rows.")

    records = []
    for idx, item in enumerate(split):
        raw_question = item["question"] if isinstance(item["question"], str) else ""
        rid = item.get("id", f"q{idx}")
        records.append({
            "id": rid,
            "question": raw_question.strip(),
            "answer": item["answer"]
        })

    os.makedirs(os.path.dirname(output), exist_ok=True)

    sem = asyncio.Semaphore(CONCURRENCY)

    async def guarded(q):
        async with sem:
            try:
                return await solve_one(q)
            except Exception as e:
                err = str(e)
                print(f"[error] {q['id']} | {err}")
                return {
                    "id": q["id"],
                    "gold": q["answer"],
                    "final": None,
                    "ok": 0,
                    "vote_dist": {},
                    "entropy": 0.0,
                    "error": err,
                }

    print(f"Processing {len(records)} questions with K={K} (concurrency={CONCURRENCY})...")
    tasks = [asyncio.create_task(guarded(q)) for q in records]
    results_by_id = {}
    completed = 0
    total = len(records)

    for task in asyncio.as_completed(tasks):
        res = await task
        results_by_id[res["id"]] = res
        completed += 1
        if completed == 1 or completed % 10 == 0 or completed == total:
            print(f"[progress] {completed}/{total} complete", flush=True)

    results = [results_by_id[q["id"]] for q in records]

    with open(output, "w", newline="", encoding="utf-8") as f:
        fields = ["id","gold","final","ok","vote_dist","entropy","error"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in results:
            w.writerow({k: r.get(k, "") for k in fields})

    acc = sum(r["ok"] for r in results) / len(results)
    print(f"ACC = {acc:.4f} on {len(results)} items")
    print(f"Wrote {output}")

if __name__ == "__main__":
    asyncio.run(main())