"""Step 1: connection test.
Sends ONE request to each endpoint route and ONE request to the Lehmus judge model,
saves the raw responses to raw/smoke_*.json, and prints latency + response shape.

Run:  python connection_test.py
Needs a .env file with ENDPOINT_URL, ENDPOINT_KEY, LEHMUS_URL, LEHMUS_KEY.
"""
import json
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
ENDPOINT_URL = os.environ["ENDPOINT_URL"].rstrip("/")
ENDPOINT_KEY = os.environ["ENDPOINT_KEY"]
LEHMUS_URL = os.environ["LEHMUS_URL"]
LEHMUS_KEY = os.environ["LEHMUS_KEY"]



RAW = Path("raw")
RAW.mkdir(exist_ok=True)

#same as the example in the moodle
HEADERS = {"Authorization": f"Bearer {ENDPOINT_KEY}", "Content-Type": "application/json"}
QUESTION = "What is WOLF?"


def call(route: str, body: dict, out_name: str) -> dict:
    out = RAW / out_name
    if out.exists():  # cache: never re-request what we already have
        print(f"[cache] {out}")
        return json.loads(out.read_text(encoding="utf-8"))["response"]
    t0 = time.perf_counter()
    r = requests.post(f"{ENDPOINT_URL}{route}", headers=HEADERS, json=body, timeout=120)
    latency = time.perf_counter() - t0
    print(f"{route}: HTTP {r.status_code}, {latency:.2f}s")
    data = r.json() if r.headers.get("content-type", "").startswith("application/json") else r.text
    out.write_text(json.dumps(
        {"route": route, "request": body, "status": r.status_code,
         "latency_s": latency, "response": data}, indent=2, ensure_ascii=False),
        encoding="utf-8")
    return data


ctx = call("/v1/context", {"query": QUESTION}, "test_context.json")
print("\n--- /v1/context (first 1500 chars) ---")
print(json.dumps(ctx, indent=2, ensure_ascii=False)[:1500])

time.sleep(2)
chat = call("/v1/chat/completions",
            {"messages": [{"role": "user", "content": QUESTION}]},
            "test_chat.json")
print("\n--- /v1/chat/completions (first 1500 chars) ---")
print(json.dumps(chat, indent=2, ensure_ascii=False)[:1500])

print("\n--- Lehmus judge model (Gemma) ---")
judge = OpenAI(base_url=LEHMUS_URL, api_key=LEHMUS_KEY)
resp = judge.chat.completions.create(
    model=os.environ["JUDGE_SMALL"],
    messages=[{"role": "user", "content": "Say OK in one word."}],
)
print(resp.choices[0].message.content)