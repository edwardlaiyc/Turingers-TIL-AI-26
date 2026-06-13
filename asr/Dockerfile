FROM nvcr.io/nvidia/pytorch:25.11-py3

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PIP_ROOT_USER_ACTION=ignore
WORKDIR /workspace

ENV CUDA_LIB=/usr/local/cuda-13.0/targets/x86_64-linux/lib
RUN ln -sf ${CUDA_LIB}/libcublas.so.13   ${CUDA_LIB}/libcublas.so.12 && \
    ln -sf ${CUDA_LIB}/libcublasLt.so.13 ${CUDA_LIB}/libcublasLt.so.12 && \
    ln -sf ${CUDA_LIB}/libcudart.so.13   ${CUDA_LIB}/libcudart.so.12
ENV LD_LIBRARY_PATH=${CUDA_LIB}:${LD_LIBRARY_PATH}

RUN pip install -U pip
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

ENV HF_HUB_OFFLINE=1

COPY whisper-medium-ct2 /workspace/whisper-medium-ct2
COPY whisper-orig-ct2 /workspace/whisper-orig-ct2
COPY whisper-finetuned-ct2 /workspace/whisper-turbo-ct2
COPY mms-1b-all /workspace/mms-1b-all
COPY src .

CMD ["uvicorn", "asr_server:app", "--port", "5001", "--host", "0.0.0.0"]
