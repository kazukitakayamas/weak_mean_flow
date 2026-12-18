FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    HOME=/cache TORCH_HOME=/cache/torch MPLCONFIGDIR=/cache/matplotlib \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
WORKDIR /app/runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir numpy==1.26.4 pillow==11.2.1 && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu118 torch==2.7.1+cu118 torchvision==0.22.1+cu118 && \
    pip install --no-cache-dir pandas==2.2.3 matplotlib==3.10.3 torchmetrics==1.7.4 torch-fidelity==0.3.0 tqdm==4.67.1 && pip check
COPY runtime/ /app/runtime/
COPY weak_v0.py /app/
RUN python -c "import core,train,measure,report,torchmetrics" && python verify.py && python ../weak_v0.py --check
CMD ["python", "../weak_v0.py", "--help"]
