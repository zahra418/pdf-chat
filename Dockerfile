# Chat with your documents - app container.
# Ollama (the LLM) runs on your own machine; this container talks to it.
#
#   docker compose up --build        then open http://localhost:7860

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860 \
    GRADIO_ANALYTICS_ENABLED=False \
    OLLAMA_URL=http://host.docker.internal:11434 \
    INDEX_CACHE=/data/index

WORKDIR /app

# CPU-only PyTorch: ~10x smaller than the default build with GPU libraries
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install -r requirements.txt

# Download the embedding and reranker models into the image, so the
# container starts fast and works without internet.
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2'); \
CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"
ENV HF_HUB_OFFLINE=1

COPY app/ app/

# don't run as root
RUN useradd --create-home appuser && mkdir -p /data \
    && chown -R appuser /data /models
USER appuser

EXPOSE 7860
CMD ["python", "-m", "app.ui"]
