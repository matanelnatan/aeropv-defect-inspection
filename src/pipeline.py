"""End-to-End Calibrated Two-Stage Cascaded Inspection Pipeline (Zero Train-Inference Skew).

PyTorch dependencies are lazily imported only when backend="pytorch", keeping the default
ONNX Runtime CPU container lightweight and free of PyTorch overhead.
"""

import argparse
from dataclasses import dataclass
import time

import cv2
import numpy as np
import onnxruntime as ort

from src.preprocess import auto_crop_black_borders, letterbox_and_normalize, unpad_and_resize_mask

CLS_CLASSES = ["Bird-drop", "Clean", "Dusty", "Electrical-damage", "Physical-Damage"]
HEALTHY_INDICES = [1, 2]
DEFECT_INDICES = [0, 3, 4]


@dataclass
class FrameInspectionResult:
    pred_class: str
    calibrated_confidence: float
    healthy_prob_mass: float
    stage2_triggered: bool
    defect_area_pct: float
    severity: str
    latency_ms: float
    mask: np.ndarray | None = None


class CascadedSolarInspector:
    """Calibrated two-stage inspector supporting Static QDQ INT8 ONNX Runtime and PyTorch."""

    def __init__(
        self,
        cls_weights: str,
        seg_weights: str,
        backend: str = "onnx",
        device: str = "cpu",
        cls_size: int = 288,
        seg_size: int = 512,
        temperature: float = 1.1901,
        healthy_exit_threshold: float = 0.93,
        seg_binary_threshold: float = 0.75,
        seg_mode: str = "binary",
        cpu_threads: int = 2,
    ):
        self.backend = backend
        self.cls_size = cls_size
        self.seg_size = seg_size
        self.temperature = temperature
        self.healthy_exit_threshold = healthy_exit_threshold
        self.seg_binary_threshold = seg_binary_threshold
        self.seg_mode = seg_mode

        if backend == "onnx":
            so = ort.SessionOptions()
            so.intra_op_num_threads = cpu_threads
            so.inter_op_num_threads = 1
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            providers = (
                ["CUDAExecutionProvider", "CPUExecutionProvider"]
                if device == "cuda"
                else ["CPUExecutionProvider"]
            )
            self.cls_sess = ort.InferenceSession(cls_weights, sess_options=so, providers=providers)
            self.seg_sess = ort.InferenceSession(seg_weights, sess_options=so, providers=providers)
        elif backend == "pytorch":
            import torch
            from src.models import load_stage1_classifier, load_stage2_segmenter

            self._torch = torch
            self.device = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
            self.classifier = load_stage1_classifier("convnext_tiny", len(CLS_CLASSES), cls_weights, str(self.device))
            num_seg_cls = 1 if seg_mode == "binary" else 4
            self.segmenter = load_stage2_segmenter("tu-efficientnet_b2", num_seg_cls, seg_weights, str(self.device))
        else:
            raise ValueError(f"Unsupported backend: {backend}. Choose 'onnx' or 'pytorch'.")

    def inspect_frame(self, frame_bgr: np.ndarray) -> FrameInspectionResult:
        t0 = time.perf_counter()
        clean_bgr = auto_crop_black_borders(frame_bgr)
        h, w = clean_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(clean_bgr, cv2.COLOR_BGR2RGB)

        # Stage 1: Temperature-Calibrated Triage (Exact Letterbox 288px)
        inp_cls = letterbox_and_normalize(frame_rgb, self.cls_size)
        if self.backend == "onnx":
            logits = self.cls_sess.run(None, {"input": inp_cls})[0][0] / self.temperature
            exp = np.exp(logits - np.max(logits))
            probs = exp / exp.sum()
        else:
            with self._torch.no_grad():
                logits_t = self.classifier(self._torch.from_numpy(inp_cls).to(self.device)) / self.temperature
                probs = self._torch.softmax(logits_t, dim=1)[0].cpu().numpy()

        p_healthy = float(probs[HEALTHY_INDICES].sum())
        pred_idx = int(np.argmax(probs))
        pred_label = CLS_CLASSES[pred_idx]
        conf = float(probs[pred_idx])

        # Asymmetric Recall-Driven Gate: skip Stage 2 ONLY when calibrated P(Clean+Dusty) >= threshold
        if p_healthy >= self.healthy_exit_threshold:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return FrameInspectionResult(
                pred_label, conf, p_healthy, False, 0.0, "NONE (EARLY EXIT)", latency_ms, None
            )

        # Stage 2: Conditional Decoupled Defect Segmentation (Exact Letterbox 512px)
        defect_label = (
            pred_label
            if pred_idx in DEFECT_INDICES
            else CLS_CLASSES[DEFECT_INDICES[int(np.argmax(probs[DEFECT_INDICES]))]]
        )
        defect_conf = float(probs[CLS_CLASSES.index(defect_label)])

        inp_seg = letterbox_and_normalize(frame_rgb, self.seg_size)
        if self.backend == "onnx":
            seg_logits = self.seg_sess.run(None, {"input": inp_seg})[0]
        else:
            with self._torch.no_grad():
                seg_logits = self.segmenter(self._torch.from_numpy(inp_seg).to(self.device)).cpu().numpy()

        if self.seg_mode == "binary":
            prob_map = 1.0 / (1.0 + np.exp(-np.clip(seg_logits[0, 0], -40.0, 40.0)))
            seg_pad = (prob_map >= self.seg_binary_threshold).astype(np.uint8)
        else:
            seg_pad = (np.argmax(seg_logits[0], axis=0) > 0).astype(np.uint8)

        mask = unpad_and_resize_mask(seg_pad, h, w, self.seg_size)
        area_pct = (np.count_nonzero(mask) / float(h * w)) * 100.0
        if area_pct >= 5.0:
            severity = "HIGH"
        elif area_pct >= 1.5:
            severity = "MEDIUM"
        elif area_pct >= 0.10:
            severity = "LOW"
        else:
            severity = "NONE (VERIFIED BG)"

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return FrameInspectionResult(defect_label, defect_conf, p_healthy, True, area_pct, severity, latency_ms, mask)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run AeroPV Calibrated Cascaded Inspection on an image.")
    parser.add_argument("--image", required=True, help="Path to input aerial solar panel image")
    parser.add_argument("--cls-weights", required=True, help="Path to Stage-1 checkpoint (.onnx or .pth)")
    parser.add_argument("--seg-weights", required=True, help="Path to Stage-2 checkpoint (.onnx or .pth)")
    parser.add_argument("--backend", choices=["onnx", "pytorch"], default="onnx")
    args = parser.parse_args()

    inspector = CascadedSolarInspector(args.cls_weights, args.seg_weights, backend=args.backend)
    img = cv2.imread(args.image)
    res = inspector.inspect_frame(img)
    print(
        f"Prediction: {res.pred_class} ({res.calibrated_confidence*100:.1f}%) | "
        f"P_healthy: {res.healthy_prob_mass*100:.1f}% | Stage-2 Seg: {res.stage2_triggered} | "
        f"Defect Area: {res.defect_area_pct:.2f}% | Severity: {res.severity} | Latency: {res.latency_ms:.2f} ms"
    )
