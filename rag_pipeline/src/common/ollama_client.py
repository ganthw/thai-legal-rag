"""
Thin wrapper around the local Ollama HTTP API (no `ollama` pip package
needed - consistent with embedding_index's minimal-dependency approach).
"""
import json
import os
import sys
import time

import requests

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import config  # noqa: E402


class OllamaError(RuntimeError):
    pass


def generate(prompt, model, json_mode=False, temperature=0.2, timeout=180, keep_alive="30m",
             think=False, num_predict=768):
    """Single-turn generate call. Returns (text, elapsed_seconds).

    keep_alive keeps the model resident in VRAM between calls (default
    Ollama behavior unloads after 5min idle) - important since a single
    tier run interleaves many calls to the same model in sequence, and a
    6GB GPU means reloading a 2.5-3.3GB model is the dominant cost if it
    gets evicted between calls.

    think=False disables typhoon's (Qwen3-based) extended chain-of-thought
    reasoning - measured ~2x faster on realistic RAG prompts.

    num_predict caps output length. Without a cap, small local models
    occasionally fall into a repetition loop and run away generating until
    they exhaust the context window - this is what turned out to cause the
    multi-minute-per-call outliers (up to ~540s) seen during tier runs,
    not thinking mode or GPU contention (those were real but smaller
    issues, fixed separately). 768 tokens comfortably covers this
    project's answers (observed up to ~1300 Thai chars, ~400-500 tokens)
    while bounding worst-case latency.
    """
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "keep_alive": keep_alive,
        "think": think,
        "options": {"temperature": temperature, "num_predict": num_predict},
    }
    if json_mode:
        payload["format"] = "json"

    t0 = time.time()
    resp = requests.post(f"{config.OLLAMA_BASE_URL}/api/generate", json=payload, timeout=timeout)
    elapsed = time.time() - t0
    resp.raise_for_status()
    data = resp.json()
    return data["response"], elapsed


def generate_json(prompt, model, temperature=0.2, timeout=180, retries=2, num_predict=300):
    """Generate + parse JSON output, retrying on malformed JSON. Returns (dict, elapsed_seconds).

    num_predict defaults lower than plain generate()'s - these are all
    short structured objects (a question, a few rewrites, a rubric score),
    so a tight cap also bounds worst-case latency more aggressively.
    """
    last_err = None
    total_elapsed = 0.0
    for attempt in range(retries + 1):
        text, elapsed = generate(prompt, model, json_mode=True, temperature=temperature,
                                  timeout=timeout, num_predict=num_predict)
        total_elapsed += elapsed
        try:
            return json.loads(text), total_elapsed
        except json.JSONDecodeError as e:
            last_err = e
            # small nudge on retry: many models wrap JSON in code fences despite format=json
            stripped = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            try:
                return json.loads(stripped), total_elapsed
            except json.JSONDecodeError:
                continue
    raise OllamaError(f"Failed to get valid JSON from {model} after {retries + 1} attempts: {last_err}")
