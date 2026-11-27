"""A fake OpenAI-compatible provider for load testing, so no real API is called or paid for.

    NAME=primary LATENCY_MS=300 FAIL_RATE=0.15 uvicorn loadtest.mock_upstream:app --port 9001
"""

import asyncio
import os
import random
import re

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

NAME = os.environ.get("NAME", "mock")
LATENCY = float(os.environ.get("LATENCY_MS", 300)) / 1000
FAIL_RATE = float(os.environ.get("FAIL_RATE", 0))
rng = random.Random(int(os.environ.get("SEED", 1)))

app = FastAPI()


def normalise(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    await asyncio.sleep(LATENCY * rng.uniform(0.7, 1.3))
    if rng.random() < FAIL_RATE:
        return JSONResponse({"error": "simulated outage"}, status_code=503)
    prompt_tokens = sum(len(m["content"]) for m in body["messages"]) // 4 + 1
    return {
        "id": "mock", "object": "chat.completion", "model": body["model"],
        "choices": [{"index": 0, "finish_reason": "stop",
                     # Echo the question back (normalised) so the load test can check that
                     # every cached answer really belongs to the question that was asked.
                     "message": {"role": "assistant", "content": normalise(body["messages"][-1]["content"])}}],
        "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 120,
                  "total_tokens": prompt_tokens + 120},
    }
