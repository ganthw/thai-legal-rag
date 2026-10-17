# Query encoder + reranker worker for RunPod Serverless (see handler.py).
# Build from the REPO ROOT so config.py and models_config.py are in context:
#   docker build -f rag_pipeline/worker/Dockerfile -t <user>/rag-encoder-worker:1 .
FROM pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime

WORKDIR /app
COPY rag_pipeline/worker/requirements.txt /app/rag_pipeline/worker/requirements.txt
RUN pip install --no-cache-dir -r /app/rag_pipeline/worker/requirements.txt

# Bake both models into the image: a cold start then only reads local disk
# instead of downloading ~4.5GB from Hugging Face every time.
ENV HF_HOME=/models
RUN python -c "from huggingface_hub import snapshot_download as d; \
d('VISAI-AI/nitibench-ccl-human-finetuned-bge-m3'); d('BAAI/bge-reranker-v2-m3')"
ENV HF_HUB_OFFLINE=1

COPY embedding_index/src/models_config.py /app/embedding_index/src/models_config.py
COPY rag_pipeline/config.py /app/rag_pipeline/config.py
COPY rag_pipeline/src/retrieval/sparse.py rag_pipeline/src/retrieval/year_filter.py /app/rag_pipeline/src/retrieval/
COPY rag_pipeline/worker/handler.py /app/rag_pipeline/worker/handler.py

CMD ["python", "-u", "/app/rag_pipeline/worker/handler.py"]
