FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/artifacts/hf_cache \
    API_BASE_URL=http://127.0.0.1:8000

RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user required by Hugging Face Spaces (uid 1000)
RUN useradd -m -u 1000 user

COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY --chown=user:user . .
RUN sed -i 's/\r$//' scripts/start_hf.sh && chmod +x scripts/start_hf.sh \
    && mkdir -p /app/artifacts/models /app/artifacts/cache /app/artifacts/mlruns /app/artifacts/hf_cache \
    && chown -R user:user /app

USER user

# Port 7860 is the default public HTTP port on Hugging Face Spaces
EXPOSE 7860 8000

CMD ["bash", "scripts/start_hf.sh"]
