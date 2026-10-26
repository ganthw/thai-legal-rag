"""
Query encoder + reranker served by a GPU endpoint (RunPod Serverless, code in
rag_pipeline/worker/) instead of loaded in-process. Turned on by setting
RAG_MODEL_ENDPOINT (+ RUNPOD_API_KEY); see config.py.

Only the models move. The FAISS index, chunk embeddings and sparse doc matrix
stay local, so the endpoint gets one short query (or one query + ~40 chunk
texts to rerank) per call and returns a vector or a list of scores.

RemoteEncoder and RemoteReranker have the same methods the local classes
expose to the retrievers (ChunkDenseRetriever.encode_query, SparseEncoder's
query output, Reranker.score), so nothing above them changes. RemoteLLM is
the generation side of the same worker (when it runs with LLM_MODEL set).
"""
import json
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict

import numpy as np

POLL_INTERVAL_SEC = 1.0
STREAM_POLL_INTERVAL_SEC = 0.25
TERMINAL_STATUSES = ("COMPLETED", "FAILED", "CANCELLED", "TIMED_OUT")


class RemoteModelError(RuntimeError):
    pass


class RunPodClient:
    """Minimal RunPod Serverless client: POST /runsync, and if the job is
    still queued (cold start) when runsync returns, poll /status/<id> until
    it finishes or `timeout` runs out."""

    def __init__(self, endpoint_url, api_key, timeout=300):
        self.base = endpoint_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def _request(self, url, payload=None, timeout=60):
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8") if payload is not None else None,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST" if payload is not None else "GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:300]
            raise RemoteModelError(f"model endpoint HTTP {e.code}: {body}") from e
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise RemoteModelError(f"cannot reach model endpoint {self.base}: {e}") from e

    @staticmethod
    def _pieces(output):
        """The worker streams every op, so a finished job's output is the list
        of pieces it yielded (an older encoder-only worker returned one dict)."""
        pieces = output if isinstance(output, list) else [output]
        for p in pieces:
            if isinstance(p, dict) and p.get("error"):
                raise RemoteModelError(f"model endpoint error: {p['error']}")
        return pieces

    def run(self, job_input, all_pieces=False):
        """The job's result: its last output piece, or every piece with all_pieces."""
        deadline = time.monotonic() + self.timeout
        result = self._request(f"{self.base}/runsync", {"input": job_input},
                               timeout=min(self.timeout, 120))
        while True:
            status = result.get("status")
            if status == "COMPLETED":
                pieces = self._pieces(result.get("output"))
                return pieces if all_pieces else pieces[-1]
            if status in ("FAILED", "CANCELLED", "TIMED_OUT"):
                raise RemoteModelError(f"model endpoint job {status}: {result.get('error', '')}")
            if time.monotonic() >= deadline:
                raise RemoteModelError(f"model endpoint did not answer within {self.timeout}s (status {status})")
            time.sleep(POLL_INTERVAL_SEC)
            result = self._request(f"{self.base}/status/{result['id']}")

    def start(self, job_input):
        """Queue a job without waiting (POST /run); returns its id."""
        return self._request(f"{self.base}/run", {"input": job_input})["id"]

    def stream(self, job_id):
        """Output pieces of a running job as the worker yields them (polls
        GET /stream/<id>), until the job ends or `timeout` runs out."""
        deadline = time.monotonic() + self.timeout
        streamed = False
        while True:
            result = self._request(f"{self.base}/stream/{job_id}")
            items = result.get("stream") or []
            for item in items:
                streamed = True
                yield from self._pieces(item.get("output"))
            status = result.get("status")
            if status == "COMPLETED":
                if not streamed:  # the handler returned instead of yielding (bad input): its answer is the job output
                    output = self._request(f"{self.base}/status/{job_id}").get("output")
                    if output:
                        yield from self._pieces(output)
                return
            if status in TERMINAL_STATUSES:
                raise RemoteModelError(f"model endpoint job {status}: {result.get('error', '')}")
            if time.monotonic() >= deadline:
                raise RemoteModelError(f"model endpoint did not answer within {self.timeout}s (status {status})")
            if not items:
                time.sleep(STREAM_POLL_INTERVAL_SEC)

    def cancel(self, job_id):
        self._request(f"{self.base}/cancel/{job_id}", {})

    def health(self):
        """Worker/job counts (GET /health) -- answered by RunPod itself, so it
        never wakes a worker."""
        return self._request(f"{self.base}/health", timeout=10)


class RemoteEncoder:
    """One endpoint call returns both the dense vector and the sparse
    lexical weights for a query; both are cached, because hybrid search asks
    for the dense one twice and the sparse one once for the same query."""

    def __init__(self, client, cache_size=256):
        self.client = client
        self._cache = OrderedDict()
        self._cache_size = cache_size
        self._lock = threading.Lock()

    def _encode(self, query):
        with self._lock:
            if query in self._cache:
                self._cache.move_to_end(query)
                return self._cache[query]
        out = self.client.run({"op": "encode", "query": query})
        dense = np.asarray([out["dense"]], dtype=np.float32)
        sparse = {int(t): float(w) for t, w in out["sparse"].items()}
        with self._lock:
            self._cache[query] = (dense, sparse)
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return dense, sparse

    def dense(self, query):
        """(1, dim) float32, normalized -- what ChunkDenseRetriever.encode_query returns."""
        return self._encode(query)[0]

    def sparse(self, query):
        """{token_id: weight} -- what SparseEncoder.encode gives for one query."""
        return self._encode(query)[1]

    def encode_many(self, texts, workers=8, on_done=None):
        """[(dense (dim,) float32, sparse dict)] for many texts (an uploaded
        document's chunks), one job each with `workers` in flight -- the
        worker runs that many at once. Not cached: these are seen once.
        on_done(n) is called after each finished text."""
        from concurrent.futures import ThreadPoolExecutor

        def one(text):
            out = self.client.run({"op": "encode", "query": text})
            return (np.asarray(out["dense"], dtype=np.float32),
                    {int(t): float(w) for t, w in out["sparse"].items()})

        results = []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for i, res in enumerate(pool.map(one, texts), 1):
                results.append(res)
                if on_done:
                    on_done(i)
        return results


class RemoteReranker:
    """Same score() interface as retrieval.rerank.Reranker."""

    def __init__(self, client):
        self.client = client

    def score(self, query, texts):
        if not texts:
            return np.zeros(0, dtype=np.float32)
        out = self.client.run({"op": "rerank", "query": query, "texts": list(texts)})
        return np.asarray(out["scores"], dtype=np.float32)


class RemoteLLM:
    """Generation on the worker's vLLM engine. Results use the same stats
    keys as the webapp's Ollama path (eval_count = completion tokens,
    prompt_eval_count = prompt tokens)."""

    def __init__(self, client):
        self.client = client

    @staticmethod
    def stats(done, response, elapsed):
        completion = done.get("completion_tokens", 0)
        gen_sec = done.get("elapsed_sec") or 0
        return {"response": response, "model": done.get("model"), "elapsed_sec": round(elapsed, 2),
                "tokens_per_sec": round(completion / gen_sec, 1) if completion and gen_sec else None,
                "eval_count": completion, "prompt_eval_count": done.get("prompt_tokens", 0)}

    def generate(self, prompt, max_tokens=768, temperature=0.2, json_mode=False):
        t0 = time.time()
        pieces = self.client.run({"op": "generate", "prompt": prompt, "max_tokens": max_tokens,
                                  "temperature": temperature, "json": json_mode}, all_pieces=True)
        text = "".join(p.get("text", "") for p in pieces)
        done = next((p for p in pieces if p.get("done")), {})
        return self.stats(done, text, time.time() - t0)

    def open_stream(self, prompt, max_tokens=768, temperature=0.2):
        job_id = self.client.start({"op": "generate", "prompt": prompt, "max_tokens": max_tokens,
                                    "temperature": temperature, "stream": True})
        return RemoteStream(self.client, job_id)


# Typhoon OCR 1.5 only works with the prompt it was trained on (model card of
# typhoon-ai/typhoon-ocr1.5-2b), so this is copied verbatim.
TYPHOON_OCR_PROMPT = """Extract all text from the image.

Instructions:
- Only return the clean Markdown.
- Do not include any explanation or extra text.
- You must include all information on the page.

Formatting Rules:
- Tables: Render tables using <table>...</table> in clean HTML format.
- Equations: Render equations using LaTeX syntax with inline ($...$) and block ($$...$$).
- Images/Charts/Diagrams: Wrap any clearly defined visual areas (e.g. charts, diagrams, pictures) in:

<figure>
Describe the image's main elements (people, objects, text), note any contextual clues (place, event, culture), mention visible text and its meaning, provide deeper analysis when relevant (especially for financial charts, graphs, or documents), comment on style or architecture if relevant, then give a concise overall summary. Describe in Thai.
</figure>

- Page Numbers: Wrap page numbers in <page_number>...</page_number> (e.g., <page_number>14</page_number>).
- Checkboxes: Use ☐ for unchecked and ☑ for checked boxes."""
OCR_IMAGE_SIDE = 1800  # the model was trained on images whose longer side is 1800 px


class RemoteOCR:
    """Page images -> Markdown text with Typhoon OCR on its own RunPod
    endpoint (RunPod's stock vLLM worker, OpenAI-compatible route), separate
    from the encoder/LLM worker: it only wakes up when a scan is uploaded."""

    def __init__(self, client, model):
        self.client = client
        self.model = model

    def page_text(self, png_bytes, max_tokens=8000):
        """Text of one page; png_bytes already scaled to OCR_IMAGE_SIDE."""
        import base64
        image = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
        out = self.client.run({"openai_route": "/v1/chat/completions", "openai_input": {
            "model": self.model, "max_tokens": max_tokens, "temperature": 0.1,
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": image}},
                                                      {"type": "text", "text": TYPHOON_OCR_PROMPT}]}],
        }})
        choices = (out.get("choices") if isinstance(out, dict) else None) or []
        if not choices:
            raise RemoteModelError(f"OCR endpoint returned no text: {str(out)[:200]}")
        return choices[0]["message"]["content"] or ""


class RemoteStream:
    """A streaming generation: iterate for ("token", text) ... ("done", stats),
    like the webapp's Ollama stream. Closing it before the end (the user hit
    Stop) cancels the job so the GPU stops generating."""

    def __init__(self, client, job_id):
        self.client = client
        self.job_id = job_id
        self.t0 = time.time()
        self.finished = False

    def __iter__(self):
        parts = []
        for piece in self.client.stream(self.job_id):
            if piece.get("text"):
                parts.append(piece["text"])
                yield "token", piece["text"]
            if piece.get("done"):
                self.finished = True
                yield "done", RemoteLLM.stats(piece, "".join(parts), time.time() - self.t0)
                return
        self.finished = True
        raise RemoteModelError("model endpoint stream ended before generation finished")

    def close(self):
        if not self.finished:
            self.finished = True
            try:
                self.client.cancel(self.job_id)
            except RemoteModelError as e:
                print(f"[remote-llm] cancel {self.job_id} failed: {e}")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
