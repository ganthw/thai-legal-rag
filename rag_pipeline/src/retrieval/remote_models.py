"""
Query encoder + reranker served by a GPU endpoint (RunPod Serverless, code in
rag_pipeline/worker/) instead of loaded in-process. Turned on by setting
RAG_MODEL_ENDPOINT (+ RUNPOD_API_KEY); see config.py.

Only the models move. The FAISS index, chunk embeddings and sparse doc matrix
stay local, so the endpoint gets one short query (or one query + ~40 chunk
texts to rerank) per call and returns a vector or a list of scores.

RemoteEncoder and RemoteReranker have the same methods the local classes
expose to the retrievers (ChunkDenseRetriever.encode_query, SparseEncoder's
query output, Reranker.score), so nothing above them changes.
"""
import json
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict

import numpy as np

POLL_INTERVAL_SEC = 1.0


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

    def run(self, job_input):
        deadline = time.monotonic() + self.timeout
        result = self._request(f"{self.base}/runsync", {"input": job_input},
                               timeout=min(self.timeout, 120))
        while True:
            status = result.get("status")
            if status == "COMPLETED":
                output = result.get("output")
                if isinstance(output, dict) and output.get("error"):
                    raise RemoteModelError(f"model endpoint error: {output['error']}")
                return output
            if status in ("FAILED", "CANCELLED", "TIMED_OUT"):
                raise RemoteModelError(f"model endpoint job {status}: {result.get('error', '')}")
            if time.monotonic() >= deadline:
                raise RemoteModelError(f"model endpoint did not answer within {self.timeout}s (status {status})")
            time.sleep(POLL_INTERVAL_SEC)
            result = self._request(f"{self.base}/status/{result['id']}")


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


class RemoteReranker:
    """Same score() interface as retrieval.rerank.Reranker."""

    def __init__(self, client):
        self.client = client

    def score(self, query, texts):
        if not texts:
            return np.zeros(0, dtype=np.float32)
        out = self.client.run({"op": "rerank", "query": query, "texts": list(texts)})
        return np.asarray(out["scores"], dtype=np.float32)
