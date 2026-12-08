# aidetect API + web UI. Works as-is on Hugging Face Spaces (Docker SDK, port 7860) and Render.
#   docker build -t aidetect .
#   docker run -p 7860:7860 aidetect        -> http://localhost:7860
# The model is downloaded at build time (checksum-verified); see deploy/huggingface for a PyPI-based Space.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    AIDETECT_MODEL_DIR=/app/models/detector \
    PORT=7860

# xgboost needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 1000 app
WORKDIR /app

COPY pyproject.toml README.md ./
COPY aidetect ./aidetect
RUN pip install ".[model,api]" \
    && aidetect download-model --dest /app/models/detector

USER app

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
  CMD python -c "import urllib.request,os; urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health')"
CMD ["sh", "-c", "aidetect-server --host 0.0.0.0 --port ${PORT}"]
