# Dockerfile for building the AE image (LSTM RL policy submission).
# CPU-only torch keeps the image manageable (~1.5GB).

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_ROOT_USER_ACTION=ignore
WORKDIR /workspace

RUN pip install -U pip

# Install CPU-only torch first (faster + smaller than full CUDA build).
RUN pip install --no-cache-dir torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source files, including the trained policy checkpoint.
COPY src .

# Starts the model server.
CMD uvicorn ae_server:app --port 5005 --host 0.0.0.0
