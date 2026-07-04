FROM python:3.11-slim

# Build metadata (pass at build time: --build-arg GIT_COMMIT=$(git rev-parse --short HEAD)
# --build-arg BUILD_DATE=$(date -u +%Y-%m-%d)). Surfaced as OCI image labels AND baked into
# the app so /health, the About page, and startup logs all report the same stamp.
ARG GIT_COMMIT=unknown
ARG BUILD_DATE=unknown
ARG VERSION=0.2.0

LABEL org.opencontainers.image.title="GST RAG Chatbot" \
      org.opencontainers.image.authors="Jay Pokale" \
      org.opencontainers.image.url="https://jaypokale.me" \
      org.opencontainers.image.source="https://jaypokale.me" \
      org.opencontainers.image.vendor="Jay Pokale" \
      org.opencontainers.image.licenses="Proprietary" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${GIT_COMMIT}" \
      org.opencontainers.image.created="${BUILD_DATE}"

WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential tesseract-ocr && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN pip install --no-cache-dir -e .

# Write the build stamp the app reads (gst_rag/version.py -> _build_stamp.py) so the
# in-container /health + About show the real commit/date even without a .git dir.
RUN printf 'GIT_COMMIT = "%s"\nBUILD_DATE = "%s"\n' "$GIT_COMMIT" "$BUILD_DATE" \
    > gst_rag/_build_stamp.py

# Distribution-integrity gate at build: fail the image build if LICENSE/NOTICE are absent.
RUN python -m gst_rag.integrity --check

EXPOSE 8000
CMD ["uvicorn", "gst_rag.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
