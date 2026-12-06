FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AEROPV_BACKEND=onnx \
    AEROPV_CLS_WEIGHTS=/app/models/stage1_convnext_tiny_static_int8.onnx \
    AEROPV_SEG_WEIGHTS=/app/models/stage2_unet_effb2_static_int8.onnx

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 libgl1 && \
    rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    onnxruntime>=1.17.0 \
    opencv-python-headless>=4.9.0 \
    numpy>=1.26.0 \
    Pillow>=10.2.0 \
    PyYAML>=6.0.1 \
    fastapi>=0.110.0 \
    uvicorn[standard]>=0.27.0 \
    python-multipart>=0.0.9

COPY configs/ ./configs/
COPY src/ ./src/
COPY api.py ./api.py

RUN mkdir -p /app/models

EXPOSE 8000
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
