"""Production FastAPI Inference Service for AeroPV (Static QDQ INT8 ONNX Runtime)."""

import os
import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile
import numpy as np

from src.pipeline import CascadedSolarInspector

CLS_ONNX = os.environ.get("AEROPV_CLS_WEIGHTS", "models/stage1_convnext_tiny_static_int8.onnx")
SEG_ONNX = os.environ.get("AEROPV_SEG_WEIGHTS", "models/stage2_unet_effb2_static_int8.onnx")
BACKEND  = os.environ.get("AEROPV_BACKEND", "onnx")

app = FastAPI(
    title="AeroPV Defect Inspection API",
    version="2.0.0",
    description="Calibrated two-stage aerial solar panel inspection (ConvNeXt-Tiny + Distilled U-Net EffNet-B2, Static QDQ INT8).",
)

_inspector: CascadedSolarInspector | None = None


def get_inspector() -> CascadedSolarInspector:
    global _inspector
    if _inspector is None:
        if not (os.path.exists(CLS_ONNX) and os.path.exists(SEG_ONNX)):
            raise HTTPException(
                status_code=503,
                detail=f"Model weights not found at '{CLS_ONNX}' and '{SEG_ONNX}'. Download Static QDQ INT8 binaries from GitHub Releases.",
            )
        _inspector = CascadedSolarInspector(CLS_ONNX, SEG_ONNX, backend=BACKEND, device="cpu")
    return _inspector


@app.get("/health")
def health():
    return {
        "status": "ok",
        "backend": BACKEND,
        "weights_ready": os.path.exists(CLS_ONNX) and os.path.exists(SEG_ONNX),
    }


@app.post("/inspect")
async def inspect_image(file: UploadFile = File(...)):
    raw_bytes = await file.read()
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame_bgr is None:
        raise HTTPException(status_code=400, detail="Invalid or unreadable image file.")

    inspector = get_inspector()
    res = inspector.inspect_frame(frame_bgr)
    return {
        "pred_class": res.pred_class,
        "calibrated_confidence_pct": round(res.calibrated_confidence * 100.0, 2),
        "calibrated_healthy_mass_pct": round(res.healthy_prob_mass * 100.0, 2),
        "stage2_triggered": res.stage2_triggered,
        "defect_area_pct": round(res.defect_area_pct, 2),
        "severity": res.severity,
        "latency_ms": round(res.latency_ms, 2),
    }
