FROM python:3.11-slim

# Hugging Face Spaces runs as user 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    DEPLOY_V5_ONLY=true

WORKDIR /app

# Install CPU-only Python dependencies
COPY --chown=user requirements-deploy.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-deploy.txt

# Copy backend, model architecture, generation, and V5 config
COPY --chown=user api/ ./api/
COPY --chown=user model/ ./model/
COPY --chown=user generation/ ./generation/
COPY --chown=user training/config_v5.py ./training/config_v5.py
COPY --chown=user training/config_v4_large.py ./training/config_v4_large.py
COPY --chown=user training/config_v4.py ./training/config_v4.py
COPY --chown=user training/config_v3.py ./training/config_v3.py
RUN touch ./training/__init__.py

# Copy V5 tokenizer & lightweight inference checkpoint (~68.4 MB)
COPY --chown=user data/tokenizer/bpe_tokenizer_v5.json ./data/tokenizer/bpe_tokenizer_v5.json
COPY --chown=user checkpoints_tokenizer_v5/sft/v5_inference.pt ./checkpoints_tokenizer_v5/sft/v5_inference.pt

EXPOSE 7860

CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "7860"]
