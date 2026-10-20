"""
The generation LLM inside the RunPod worker (handler.py), served with vLLM's
async engine so several requests share the GPU in one batch. The encoder +
reranker live in the same worker, so one cold start wakes everything.

Settings (worker env):
    LLM_MODEL                  Hugging Face id; empty = no LLM (encoder-only worker)
    LLM_MAX_MODEL_LEN          context window, tokens        (default 32768)
    LLM_GPU_MEMORY_UTILIZATION share of the GPU vLLM may take (default 0.70). The
                               encoder + reranker load first and hold ~4.7GB, and vLLM
                               refuses to start if this share is more than what's free
                               (0.85 failed on a 24GB card: 18.9GB free < 20.1GB asked)
    LLM_QUANTIZATION           e.g. "fp8" (halves the weights); empty = the weights as published
The weights must come from RunPod's model cache: set the endpoint's Model to
the same Hugging Face id. RunPod then stages them on the host before the
worker starts (not billed) instead of a download on every cold start.
"""
import asyncio
import os
import time
import uuid

HF_CACHE_ROOT = "/runpod-volume/huggingface-cache/hub"

MAX_PROMPT_CHARS = 120_000
MAX_NEW_TOKENS = 2048
DEFAULT_NEW_TOKENS = 768


def resolve_cached_model(model_id, cache_root=HF_CACHE_ROOT):
    """Local snapshot dir of model_id in RunPod's model cache, or None."""
    org, _, name = model_id.partition("/")
    model_root = os.path.join(cache_root, f"models--{org}--{name}")
    snapshots = os.path.join(model_root, "snapshots")
    try:
        with open(os.path.join(model_root, "refs", "main")) as f:
            candidate = os.path.join(snapshots, f.read().strip())
        if os.path.isdir(candidate):
            return candidate
    except OSError:
        pass
    if os.path.isdir(snapshots):
        versions = sorted(d for d in os.listdir(snapshots) if os.path.isdir(os.path.join(snapshots, d)))
        if versions:
            return os.path.join(snapshots, versions[0])
    return None


def parse_generate_input(inp):
    """Validated generate options from a job input, or ValueError."""
    prompt = inp.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if len(prompt) > MAX_PROMPT_CHARS:
        raise ValueError(f"prompt longer than {MAX_PROMPT_CHARS} characters")
    max_tokens = inp.get("max_tokens", DEFAULT_NEW_TOKENS)
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not 1 <= max_tokens <= MAX_NEW_TOKENS:
        raise ValueError(f"max_tokens must be an integer in 1..{MAX_NEW_TOKENS}")
    temperature = inp.get("temperature", 0.2)
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or not 0 <= temperature <= 2:
        raise ValueError("temperature must be a number in 0..2")
    return {"prompt": prompt, "max_tokens": max_tokens, "temperature": float(temperature),
            "json": bool(inp.get("json")), "stream": bool(inp.get("stream"))}


class LLM:
    def __init__(self, model_id):
        self.model_id = model_id
        self.engine = None
        self.tokenizer = None
        self._lock = asyncio.Lock()

    async def ensure_loaded(self):
        """Builds the engine on first use. It has to happen inside the event
        loop the runpod SDK runs jobs on, which is why it isn't done at import."""
        if self.engine is not None:
            return
        async with self._lock:
            if self.engine is not None:
                return
            from transformers import AutoTokenizer
            from vllm import AsyncEngineArgs, AsyncLLMEngine

            path = resolve_cached_model(self.model_id)
            if path is None:
                # The image runs with HF_HUB_OFFLINE=1: downloading ~60GB on billed
                # GPU time on every cold start is exactly what the cache avoids.
                raise RuntimeError(f"{self.model_id} is not in RunPod's model cache ({HF_CACHE_ROOT}); "
                                   "set it as the endpoint's Model")
            print(f"[worker] loading LLM {self.model_id} from {path}", flush=True)
            t0 = time.time()
            args = AsyncEngineArgs(
                model=path,
                served_model_name=[self.model_id],
                max_model_len=int(os.environ.get("LLM_MAX_MODEL_LEN", "32768")),
                gpu_memory_utilization=float(os.environ.get("LLM_GPU_MEMORY_UTILIZATION", "0.70")),
                quantization=os.environ.get("LLM_QUANTIZATION") or None,
                enable_prefix_caching=True,
            )
            self.tokenizer = AutoTokenizer.from_pretrained(path)
            self.engine = AsyncLLMEngine.from_engine_args(args)
            print(f"[worker] LLM ready in {time.time() - t0:.0f}s", flush=True)

    def _chat_prompt(self, prompt):
        # Same as Ollama's /api/generate: the prompt is one user turn in the
        # model's chat template. enable_thinking=False is Qwen3's switch for
        # no hidden reasoning (Ollama's think=False); other templates ignore it.
        return self.tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                  add_generation_prompt=True, enable_thinking=False)

    @staticmethod
    def _sampling_params(opts):
        from vllm import SamplingParams

        kwargs = {"temperature": opts["temperature"], "max_tokens": opts["max_tokens"]}
        if opts["json"]:
            try:
                from vllm.sampling_params import StructuredOutputsParams
                kwargs["structured_outputs"] = StructuredOutputsParams(json_object=True)
            except ImportError:  # older vLLM: the caller still parses + retries
                pass
        return SamplingParams(**kwargs)

    async def generate(self, opts):
        """Yields {"text": new piece} as tokens arrive (one piece in total when
        not streaming), then {"done": True, token counts, elapsed}."""
        await self.ensure_loaded()
        request_id = uuid.uuid4().hex
        t0 = time.time()
        sent, final = 0, None
        try:
            async for out in self.engine.generate(self._chat_prompt(opts["prompt"]),
                                                  self._sampling_params(opts), request_id):
                final = out
                text = out.outputs[0].text
                if opts["stream"] and len(text) > sent:
                    yield {"text": text[sent:]}
                    sent = len(text)
        except (asyncio.CancelledError, GeneratorExit):
            await self.engine.abort(request_id)  # job cancelled / client gone: free the GPU slot
            raise
        text = final.outputs[0].text if final else ""
        if not opts["stream"] and text:
            yield {"text": text}
        yield {"done": True, "model": self.model_id, "elapsed_sec": round(time.time() - t0, 2),
               "prompt_tokens": len(final.prompt_token_ids or []) if final else 0,
               "completion_tokens": len(final.outputs[0].token_ids) if final else 0,
               "finish_reason": final.outputs[0].finish_reason if final else None}
