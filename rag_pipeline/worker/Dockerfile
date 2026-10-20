# One RunPod Serverless worker for the query encoder + reranker + generation
# LLM (see handler.py / llm.py), so a cold start wakes everything at once.
# Build from the REPO ROOT so config.py and models_config.py are in context:
#   docker build -f rag_pipeline/worker/Dockerfile -t <user>/thai-legal-rag-worker:<tag> .
#
# The LLM weights are NOT in the image (~60GB): set the endpoint's Model to the
# same Hugging Face id as LLM_MODEL and RunPod stages them on the host before
# the worker starts (/runpod-volume/huggingface-cache/hub, not billed).
FROM vllm/vllm-openai:v0.31.0

WORKDIR /app
# Pin every package the base image ships (torch, fastapi, ...): pip may only
# add what the encoders + runpod need, never swap one vLLM depends on.
# nvidia-* wheels came from the PyTorch index, not PyPI, so pip can't resolve
# them as constraints; sentence-transformers goes in with --no-deps so pip
# never re-resolves torch (it would "fix" vLLM's newer NCCL back to torch's pin).
# The build fails if `pip check` reports anything the base image didn't already.
COPY rag_pipeline/worker/requirements.txt /app/rag_pipeline/worker/requirements.txt
RUN pip freeze | grep '==' | grep -v '^nvidia-' > /tmp/keep.txt \
 && (pip check > /tmp/check_before.txt || true) \
 && pip install --no-cache-dir -c /tmp/keep.txt -r /app/rag_pipeline/worker/requirements.txt \
 && pip install --no-cache-dir --no-deps sentence-transformers==5.6.1 \
 && (pip check > /tmp/check_after.txt || true) \
 && diff /tmp/check_before.txt /tmp/check_after.txt

# The encoder + reranker are small (~4.5GB) and baked in, so they load from local disk.
ENV HF_HOME=/models
RUN python3 -c "from huggingface_hub import snapshot_download as d; \
d('VISAI-AI/nitibench-ccl-human-finetuned-bge-m3'); d('BAAI/bge-reranker-v2-m3')"
ENV HF_HUB_OFFLINE=1

COPY embedding_index/src/models_config.py /app/embedding_index/src/models_config.py
COPY rag_pipeline/config.py /app/rag_pipeline/config.py
COPY rag_pipeline/src/retrieval/sparse.py rag_pipeline/src/retrieval/year_filter.py /app/rag_pipeline/src/retrieval/
COPY rag_pipeline/worker/handler.py rag_pipeline/worker/llm.py /app/rag_pipeline/worker/

# The base image's entrypoint is `vllm serve`; this worker runs the runpod handler instead.
ENTRYPOINT []
CMD ["python3", "-u", "/app/rag_pipeline/worker/handler.py"]
