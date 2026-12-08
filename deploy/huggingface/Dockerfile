# Hugging Face Space (Docker SDK) for AIDetect.
# Installs the published package from PyPI and the model from GitHub Releases
# (checksum-verified by `aidetect download-model`), so the Space repo only needs
# this Dockerfile and README.md. Bump AIDETECT_VERSION to deploy a new release.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    AIDETECT_MODEL_DIR=/app/model \
    PORT=7860

# xgboost needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Spaces run containers as uid 1000
RUN useradd --create-home --uid 1000 app
WORKDIR /app

ARG AIDETECT_VERSION=0.3.1
RUN pip install "aidetect-offline[model,api]==${AIDETECT_VERSION}" \
    && aidetect download-model --dest /app/model

USER app
EXPOSE 7860
CMD ["sh", "-c", "aidetect-server --host 0.0.0.0 --port ${PORT}"]
