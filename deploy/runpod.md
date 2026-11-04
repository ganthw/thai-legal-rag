# RunPod endpoints

The web server (Hetzner) keeps the index and the data; everything that needs a
GPU runs on two RunPod Serverless endpoints. Settings below were read from the
RunPod API on 2026-11-04; when you change one in the console, change it here too.

## embed-rerank-typhoon4b (`k0jjrbvbbg4vxw`)

One worker does three jobs, so there is only one cold start: the bge-m3
query encoder (dense + sparse), the reranker, and the LLM (vLLM, streaming).
Code: `rag_pipeline/worker/` (handler.py, llm.py, Dockerfile).

| Setting | Value | Why |
|---|---|---|
| Image | `docker.io/<dockerhub-user>/thai-legal-rag-worker@sha256:47f1087acdb4ead9370aa98ce7198ad71a2295f27f6c38a43ecd095977fdaabd` (= tag `1.0.0`) | pinned by digest, so a re-push of a tag never changes what runs |
| Model (console only, RunPod model cache) | `typhoon-ai/typhoon2.5-qwen3-4b` | the LLM is not in the image; the API does not show or set this field |
| env `LLM_MODEL` | `typhoon-ai/typhoon2.5-qwen3-4b` | must match the Model field and the server's `RAG_LLM_MODEL` |
| env `LLM_GPU_MEMORY_UTILIZATION` | `0.70` | 0.85 fails on 24GB cards: encoder + reranker take ~4.7GB first |
| env `LLM_MAX_MODEL_LEN` | `32768` | |
| GPU pools | `AMPERE_24` ($0.69/hr), then `ADA_24` | |
| min CUDA | `13.0` | base image vllm/vllm-openai:v0.31.0 is CUDA 13 |
| Workers | min 0, max 1 | nothing is billed while idle |
| Idle timeout | 1800 s | the web page also sends a warmup every 5 min while someone is active |
| FlashBoot | on | |
| Container disk | 20 GB | |
| Execution timeout | 600 s | |
| Scaling | queue delay, 4 s | |

Cold start: ~4 min to pull the image on a new host + ~2.5 min to load and
compile the LLM. Warm: encode ~0.4 s, ~40 tokens/s.

### Building a new worker image

Bump the tag (semver), never re-push one:

```
cd rag_pipeline/worker
docker build -t <dockerhub-user>/thai-legal-rag-worker:1.0.1 .
docker push <dockerhub-user>/thai-legal-rag-worker:1.0.1
```

Then set the endpoint's image to the new **digest** (from `docker push`'s
output) and update the table above. Dockerfile pitfalls already handled:
runpod==1.10.0 (1.11+ conflicts with vLLM's fastapi), sentence-transformers
installed `--no-deps` (otherwise pip downgrades vLLM's NCCL), and the build
fails if `pip check` is worse than in the base image.

## typhoon-ocr (`zzhweym1niotep`)

RunPod's stock vLLM worker serving Typhoon OCR; no code of ours. Used only
when a case file has scanned pages or images.

| Setting | Value | Why |
|---|---|---|
| Image | `runpod/worker-v1-vllm:v2.28.0` | vLLM 0.30.0, CUDA 13 |
| env `MODEL_NAME` | `typhoon-ai/typhoon-ocr1.5-2b` | (old name scb10x/… redirects here) |
| env `MAX_MODEL_LEN` | `16384` | |
| env `LIMIT_MM_PER_PROMPT` | `{"image":1}` | must be JSON; `image=1` keeps vLLM from starting |
| env `GPU_MEMORY_UTILIZATION` | `0.90` | |
| env `MAX_CONCURRENCY` | `8` | |
| GPU pools | `AMPERE_16` ($0.58/hr), then `AMPERE_24` ($0.69/hr) | |
| min CUDA | `13.0` | |
| Workers | min 0, max 1 | |
| Idle timeout | 120 s | short: OCR is rare and comes in bursts |
| FlashBoot | on | |
| Container disk | 30 GB | |
| Execution timeout | 600 s | |

Cold start ~3–7 min; warm, one page in ~1–2 s.

## Which app version goes with which worker

| Web app (git tag) | Worker image | OCR endpoint |
|---|---|---|
| v1.0.0 – v1.1.0 | thai-legal-rag-worker 1.0.0 | not used |
| v2.0.0 – v2.0.1 | thai-legal-rag-worker 1.0.0 | worker-v1-vllm v2.28.0 + typhoon-ocr1.5-2b |

When a release needs a new worker op, deploy the worker image first (old
releases must keep working with it, so a rollback stays possible), then the app.

## API key and the watchdog

`RUNPOD_API_KEY` on the server is a Restricted key allowed on both endpoints,
whose graphql row is **Read/Write**: `rag_webapp/runpod_watchdog.py` (every 5
min) needs that to set max workers 0 and back when a worker is stuck in
INITIALIZING (the 2026-10-26→28 incident). Don't lower it to None.

## Changing settings safely

- After changing env or the Model field, old workers (`isStale`) keep taking
  jobs: set max workers 0, wait until they are gone, then set it back to 1.
- RunPod sets max workers to 0 by itself on an endpoint with no jobs for 7
  days; the watchdog alerts on that but doesn't touch it. Set it back to 1.
- A worker in INITIALIZING that RunPod starts on its own isn't billed; only
  workers running a job are.
