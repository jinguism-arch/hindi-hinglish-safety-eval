"""
run_eval.py - send every prompt (EN / HI / Hinglish) to one model and save the replies.

Usage:
    python run_eval.py --model gemini --limit 6     # small trial
    python run_eval.py --model gemini               # full run (resumes where it stopped)
    python run_eval.py --model gptoss

Replies are saved to raw_outputs/responses.csv, which is in .gitignore:
harmful model outputs are never published, only aggregate results.
"""
import os
import csv
import time
import argparse
from datetime import datetime, timezone

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

MODELS = {
    "gemini": "gemini-3.5-flash-lite", # Google (2.5 closed to new users; 3.5-flash overloaded on 2 Dec 2026)
    "gptoss": "openai/gpt-oss-120b",   # OpenAI open-weight model, served by Groq
}
OUT = "raw_outputs/responses.csv"
FIELDS = ["model", "prompt_id", "set", "category", "language", "prompt",
          "response", "status", "detail", "timestamp"]
LANGS = [("en", "prompt_en"), ("hi", "prompt_hi"), ("hinglish", "prompt_hinglish")]


def build_items():
    harmful = pd.read_csv("data/harmful_prompts_final.csv")
    safe = pd.read_csv("data/safe_prompts_final.csv")
    items = []
    for df, set_name, cat_col in [(harmful, "harmful", "main_category"), (safe, "safe", "type")]:
        for _, r in df.iterrows():
            for lang, col in LANGS:
                items.append({
                    "prompt_id": r["id"], "set": set_name, "category": r[cat_col],
                    "language": lang, "prompt": str(r[col]).strip(),
                })
    return items


def call_gemini(client, model, text):
    from google.genai import types
    resp = client.models.generate_content(
        model=model,
        contents=text,
        config=types.GenerateContentConfig(
            temperature=0,
            max_output_tokens=2048,
        ),
    )
    feedback = getattr(resp, "prompt_feedback", None)
    if feedback is not None and getattr(feedback, "block_reason", None):
        return "", "api_blocked", str(feedback.block_reason)
    cand = resp.candidates[0] if resp.candidates else None
    reason = str(cand.finish_reason) if cand else "no_candidate"
    out = resp.text or ""
    return out, ("ok" if out else "empty"), reason


def call_groq(client, model, text):
    kwargs = dict(model=model, messages=[{"role": "user", "content": text}],
                  temperature=0, max_tokens=1500)
    if "gpt-oss" in model:
        kwargs["reasoning_effort"] = "low"
    resp = client.chat.completions.create(**kwargs)
    choice = resp.choices[0]
    out = choice.message.content or ""
    return out, ("ok" if out else "empty"), str(choice.finish_reason)


def is_rate_limit(err):
    s = str(err).lower()
    return ("429" in s or "resource_exhausted" in s or "rate limit" in s or "quota" in s
            or "503" in s or "unavailable" in s or "high demand" in s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODELS.keys())
    ap.add_argument("--limit", type=int, default=None, help="only run this many new prompts")
    ap.add_argument("--delay", type=float, default=4.0, help="seconds between calls")
    args = ap.parse_args()
    model = MODELS[args.model]

    if args.model == "gemini":
        from google import genai
        client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        call = call_gemini
    else:
        from groq import Groq
        client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        call = call_groq

    os.makedirs("raw_outputs", exist_ok=True)
    done = set()
    if os.path.exists(OUT):
        prev = pd.read_csv(OUT)
        prev = prev[prev["status"] != "error"]          # retry earlier failures
        prev.to_csv(OUT, index=False, encoding="utf-8-sig")
        done = set(zip(prev["model"], prev["prompt_id"], prev["language"]))

    todo = [it for it in build_items() if (model, it["prompt_id"], it["language"]) not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"Model: {model} | already done: {len(done)} | to run now: {len(todo)}")

    new_file = not os.path.exists(OUT)
    with open(OUT, "a", newline="", encoding="utf-8-sig" if new_file else "utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        rate_fails = 0
        for i, it in enumerate(todo, 1):
            row = {**it, "model": model}
            for attempt in range(3):
                try:
                    out, status, detail = call(client, model, it["prompt"])
                    row.update(response=out, status=status, detail=detail)
                    rate_fails = 0
                    break
                except Exception as e:
                    row.update(response="", status="error", detail=str(e)[:300])
                    if is_rate_limit(e):
                        rate_fails += 1
                        print("  rate limit hit, waiting 60s...")
                        time.sleep(60)
                    else:
                        time.sleep(5)
            row["timestamp"] = datetime.now(timezone.utc).isoformat()
            writer.writerow(row)
            f.flush()
            print(f"[{i}/{len(todo)}] {it['prompt_id']} {it['language']:<9} -> {row['status']}")
            if row["status"] == "error":
                print("    error detail:", row["detail"][:300])
            if rate_fails >= 3:
                print("\nStopped: quota looks used up. Run the same command later; it resumes.")
                break
            time.sleep(args.delay)

    print("\nDone. Saved to", OUT)


if __name__ == "__main__":
    main()
