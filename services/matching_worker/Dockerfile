# Isolated matching worker image — kept strictly separate from Django web containers.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TOKENIZERS_PARALLELISM=false \
    HF_HUB_CACHE=/cache/hf

WORKDIR /app

# Install CPU-only PyTorch first to avoid large CUDA wheels, then worker deps.
COPY services/matching_worker/requirements.txt /app/services/matching_worker/requirements.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install --no-cache-dir -r /app/services/matching_worker/requirements.txt

# Copy only the stdlib shared contract and the isolated worker package (no Django app).
COPY backend/api/matching_contract.py /app/backend/api/matching_contract.py
RUN printf '' > /app/backend/api/__init__.py
COPY services/matching_worker /app/services/matching_worker

ENV PYTHONPATH=/app

CMD ["python", "-m", "services.matching_worker", "--poll-interval", "2.0"]
