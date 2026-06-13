# Dockerfile for building the CV image.

FROM nvcr.io/nvidia/pytorch:25.11-py3

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_ROOT_USER_ACTION=ignore
WORKDIR /workspace

RUN pip install -U pip
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt && \
    pip uninstall -y opencv-python opencv-python-headless || true && \
    pip install --no-cache-dir opencv-python-headless

# Copies your source files (including best.pt).
COPY src .

CMD ["uvicorn", "cv_server:app", "--port", "5002", "--host", "0.0.0.0"]
