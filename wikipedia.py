import os, re, asyncio
import httpx
from collections import Counter
import math
from datasets import load_dataset, Dataset
import pandas as pd
import csv
from huggingface_hub import hf_hub_download
import wikipedia
import dotenv

dotenv.load_dotenv()
OPENROUTER_API_KEY = dotenv.get_key(".env", "OPENROUTER_API_KEY")
BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

main_model = "deepseek/deepseek-v3.2-exp"

# wikipedia context injection
K = 5
TEMP = 0.6
TOP_P = 0.95
MAX_TOKENS = 16384
CONCURRENCY = 60
TIMEOUT_SEC = 60
RETRIES = 3

LIMIT_N = None

output = "runs/wikipedia_gpqa-diamond.csv"

LETTER_RE = re.compile(r"(?:FINAL:|The correct answer is\s*\(?)([A-Da-d])\b")

def system_prompt():
    return (
        "You are an expert in PhD-level science and mathematics. "
        "Work through the question carefully, share concise reasoning, "
        "and always end with exactly one line formatted as:\n"
        "The correct answer is (X)\n"
        "where X is A, B, C, or D."
    )

def user_prompt(q):
    question_text = q["question"]
    return (
        f"What is the correct answer to this question: {question_text}\n\n"
        "Let's think step by step.\n"
        "After you finish reasoning, conclude with one line exactly in the form "
        "\"The correct answer is (X)\"."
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

async def extract_key_concepts(question, model):
    prompt = (
        f"Question: {question}\n\n"
        "List 2-3 key scientific concepts/terms to search for on Wikipedia. "
        "Reply with comma-separated terms only, nothing else."
    )
    response, _ = await call_model(model, "", prompt, temperature=0.2, max_tokens=50)
    terms = [t.strip().strip('"\'') for t in response.split(',')]
    return [t for t in terms if t and len(t) > 2][:3]

async def get_wiki_context_improved(search_term, question):
    search_results = wikipedia.search(search_term, results=3)
    if not search_results:
        return ""
    
    context_parts = []
    
    for page_title in search_results[:2]:
        try:
            summary = wikipedia.summary(page_title, sentences=5, auto_suggest=False)
            page = wikipedia.page(page_title, auto_suggest=False)
            
            question_keywords = set(re.findall(r'\b[A-Z][a-z]{3,}\b', question))
            relevant_sections = []
            
            for section in page.sections[:10]:
                if any(kw.lower() in section.lower() for kw in question_keywords):
                    section_content = page.section(section)
                    if section_content:
                        relevant_sections.append(section_content[:300])
            
            page_context = summary
            if relevant_sections:
                page_context += "\n\n" + "\n".join(relevant_sections[:2])
            
            context_parts.append(page_context)
            
        except (wikipedia.exceptions.DisambiguationError, wikipedia.exceptions.PageError):
            continue
    
    full_context = "\n\n---\n\n".join(context_parts)
    return full_context[:1500]

async def get_multi_source_context(question, model):
    search_terms = await extract_key_concepts(question, model)
    
    if not search_terms:
        return ""
    
    contexts = await asyncio.gather(
        *[get_wiki_context_improved(term, question) for term in search_terms],
        return_exceptions=True
    )
    
    valid_contexts = [c for c in contexts if isinstance(c, str) and c]
    if not valid_contexts:
        return ""
    
    combined = "\n\n--- Next Source ---\n\n".join(valid_contexts)
    return combined[:2000]

async def call_model(model, system, user, temperature=TEMP, max_tokens=MAX_TOKENS):
    headers = {"Authorization": f"Bearer {OPENROUTER_API_KEY}"}
    payload = {
        "model": model,
        "messages": [{"role":"system","content":system},
                     {"role":"user","content":user}],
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
                await asyncio.sleep(2 ** attempt)
    raise RuntimeError(f"shi failed: {last_exc}")

async def solve_one(q):
    context = await get_multi_source_context(q["question"], main_model)
    
    sys = system_prompt()
    usr = user_prompt(q)
    if context:
        usr = f"Context:\n{context}\n\n{usr}"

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
    print(f"Loaded GPQA-Diamond parquet with {len(split)} rows.")

    records = []
    for idx, item in enumerate(split):
        raw_question = item["question"] if isinstance(item["question"], str) else ""
        rid = item.get("id", f"q{idx}")
        records.append({
            "id": rid,
            "question": raw_question.strip(),
            "answer": item["answer"]
        })

    if LIMIT_N is not None:
        records = records[:LIMIT_N]

    os.makedirs(os.path.dirname(output), exist_ok=True)

    sem = asyncio.Semaphore(CONCURRENCY)

    async def guarded(q):
        async with sem:
            return await solve_one(q)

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