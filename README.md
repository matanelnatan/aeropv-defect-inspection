# AeroPV: Zero-Leakage Aerial Solar Panel Defect Inspection

[![Python 3.11](https://img.shields.io/badge/Python-3.11-blue.svg)]([https://www.python.org/](https://www.python.org/))
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-Static%20QDQ%20INT8-005CED.svg)](https://onnxruntime.ai/)
[![FastAPI + Docker](https://img.shields.io/badge/Deploy-FastAPI%20%2B%20Docker-009688.svg)](Dockerfile)
[![CI Tests](https://img.shields.io/badge/Tests-Pytest%20CI-brightgreen.svg)](.github/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**AeroPV** is an end-to-end Computer Vision system for automated photovoltaic (PV) module inspection from RGB drone footage. Rather than stopping at an inflated public-dataset score, this project documents and resolves real-world ML engineering failure modes—starting with a forensic audit that exposed severe cross-split data leakage in the public Kaggle benchmark—and delivers a **temperature-calibrated, Grounded-SAM 2.1 distilled, Static QDQ INT8 containerized cascade** validated on **100% unseen drone videos**.

> **Technical Engineering Report (PDF):** [docs/AeroPV_Technical_Engineering_Report.pdf](docs/AeroPV_Technical_Engineering_Report.pdf)

![Unseen Video Cascaded Pipeline Demo](assets/cascaded_pipeline_demo.gif)

---

## 1. Forensic Data-Integrity Audit: Exposing & Fixing Public Dataset Leakage

During baseline validation (`EfficientNet-B0` on the official pre-split of `alicjalena/pv-panel-defect-dataset`), Validation Macro-F1 spiked to **`0.9586`** while unseen drone test accuracy lagged at **`47.62%`**. A forensic audit across exact **MD5** byte-hashes and **64-bit perceptual dHash** (Hamming distance <= `6`) uncovered severe cross-split leakage:

* **Official Split Leakage:** **`86.5%` of Validation** (`396/458`, including `385` exact MD5 copies) and **`78.5%` of Test** (`62/79`, including `59` exact MD5 copies) leaked directly from `Train`.
* **Zero-Leakage Remediation (`772` Clean Images):** Pooled all `1312` raw Kaggle files, purged **`600` exact MD5 duplicates** and **`8` conflicting-label files**, grouped `55` near-duplicate clusters via Union-Find (`630` total clusters), and rebuilt a deterministic **Stratified Group 70/15/15 split** (`533` Train / `110` Val / `129` Test) with hard zero-leakage assertions.
* **Cross-Stage Segmentation Alignment:** Re-mapped **`65/103` (`63.1%`)** of pixel-annotated masks into matching clean splits (and removed `6` near-duplicates), verifying **0 within-stage and 0 cross-stage leaks**.
* **Unseen Video Isolation:** Extracted `68` unique sharp frames (`OpenCLIP ViT-B-32` dedup + Laplacian blur filter) from 6 drone/PV videos and held out 3 complete clips exclusively for unseen Test evaluation.

| Dataset Regime (Identical Backbone: `EfficientNet-B0`) | Val Macro-F1 | Static Test Macro-F1 | Unseen Drone Test Acc |
| :--- | :---: | :---: | :---: |
| **Before:** Official Pre-Split (`86.5%` Val / `78.5%` Test leaked) | 0.9586 | 0.9146 | 47.62% |
| **After:** Verified Zero-Leakage Clean Split | **0.7109** | **0.6631** | **42.86%** |
| **Measured Metric Inflation Removed** | **`-24.8 pts`** | **`-25.1 pts`** | *Honest generalization baseline* |

![Forensic Leakage Impact](assets/leakage_before_after.png)

---

## 2. System Architecture: Calibrated Decoupled Cascade + Temporal Tracker

```text
Raw Aerial Frame (RGB) -> Auto Black-Border Crop -> Letterbox 288px (Zero Train-Inference Skew)
                                                               |
                                                               v
            +----------------------------------------------------------------------------+
            | STAGE 1: ConvNeXt-Tiny (@288px) + Temperature Scaling (T=1.1901)      |
            | Classes: Clean | Dusty | Bird-drop | Electrical-damage | Physical-Damage   |
            +--------------+----------------------------------------------+--------------+
                           |                                              |
          P_cal(Clean+Dusty) >= 0.93                            P_cal(Clean+Dusty) < 0.93
          (Safe Early Exit)                               (100% Held-Out Defect Recall Gate)
                           |                                              |
                           v                                              v
            Skip Stage 2 Segmentation                     +----------------------------------------------+
            (Up to 60% saved on healthy footage)          | STAGE 2: Decoupled Binary U-Net (EffNet-B2)  |
                                                          | @512px | Grounded-SAM 2.1 Distilled (thr=0.75)|
                                                          +----------------------+-----------------------+
                                                                                 |
                                                                                 v
                                                          +----------------------------------------------+
                                                          | STAGE 3: Temporal IoU Defect Tracker         |
                                                          | Flicker Filter -> Unique PV-DEF Work Orders  |
                                                          +----------------------------------------------+
```

---

## 3. Experimental Benchmarks (All Zero-Leakage)

### Stage 1: Multi-Class Triage, Bootstrap CIs & Probability Calibration (`n=129` Test)

| Model Architecture (Letterbox) | Val Macro-F1 | Test Acc (95% CI) | Test Macro-F1 (95% CI) | Static Test F1 | Unseen Drone Acc | Train-Test Gap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **EfficientNet-B0** | 0.7109 | 62.02% [54.3-70.5] | 0.6346 [0.549-0.713] | 0.6631 | 42.86% | 31.0% |
| **MobileNetV3-Large** | 0.7927 | 71.32% [63.6-79.1] | 0.7195 [0.637-0.798] | 0.7765 | 38.10% | 28.5% |
| **ConvNeXt-Tiny (@288px)** *(Selected)* | 0.8777 | 87.60% [82.2-93.0] | 0.8793 [0.818-0.933] | 0.9264 | 61.90% | 11.8% |

* **5-Fold Stratified Group CV (`ConvNeXt-Tiny (@288px)` over `538` unique dHash + video groups):** **`82.07% +/- 6.64%` Accuracy** | **`0.8118 +/- 0.0696` Macro-F1**.
* **Unseen Drone Domain Breakdown (`n=21`):** `61.90%` 5-class exact accuracy -> **`80.95%` Binary Healthy-vs-Defect accuracy** (3 of 8 errors were benign `Clean <-> Dusty` swaps).
* **Temperature Scaling & Safety Routing (`T=1.1901`, Val-selected `tau=0.93`):** Improved Test NLL (`0.4746` -> `0.4626`) and boosted Held-Out Defect Recall from **`95.38%`** (naive raw softmax) to **`100.00%`** overall — and **`100.00%`** on unseen drone defects — while still skipping **`29.5%`** of Stage-2 compute.

![Stage-1 Calibration & Early-Exit Curve](assets/calibration_reliability.png)

---

### Stage 2: Decoupled Segmentation, DINOv3, SAM 2.1 & Grounded-SAM 2.1 Distillation (`n=32` Test, Native Resolution)

Decoupling Stage 2 from 4-class prediction into **Class-Agnostic Binary Defect Localization** (trained with **Tversky (alpha=0.3, beta=0.7) + Focal** loss) jumped `U-Net (ResNet34) @384px` Test `Img-mIoU` from `0.1696` to `0.3784` (+123% relative). We benchmarked 6 paradigms including **Meta DINOv3 ViT-B/16**, **SAM 2.1**, and **Zero-Shot Grounded-SAM 2.1**:

| Model Architecture | Mode / Paradigm | Val CompIoU | Bin IoU | Img mIoU | Dice | Phys IoU | Elec IoU | Bird IoU | NegBG | GPU Lat | Size |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| U-Net (ResNet34) 4-Class @384 | multiclass | 0.2558 | 0.1503 | 0.1696 | 0.2613 | 0.2124 | 0.1454 | 0.2226 | 96.5% | 11.4 ms | 93.4 MB |
| U-Net (ResNet34) Binary @384 | binary | 0.3018 | 0.2501 | 0.3784 | 0.4001 | 0.2924 | 0.2763 | 0.1447 | 95.9% | 11.4 ms | 93.4 MB |
| U-Net (EffNet-B2) Binary @512 | binary | 0.3071 | 0.1868 | 0.3275 | 0.3148 | 0.2552 | 0.1785 | 0.2288 | 97.7% | 27.6 ms | 36.8 MB |
| DINOv3 ViT-B/16 Decoder (Bin @384) | binary | 0.4266 | 0.2144 | 0.2407 | 0.3531 | 0.1535 | 0.3116 | 0.1582 | 96.1% | 17.5 ms | 332.0 MB |
| SAM 2.1 (Hiera-Base+, Box Oracle) | box_prompted | -- | 0.6538 | 0.7900 | 0.7907 | 0.9084 | 0.6448 | 0.3915 | 100.0% | 347.2 ms | 279.7 MB |
| Grounded-SAM 2.1 (Zero-Shot) | autonomous zero-shot | 0.2500 | 0.0956 | 0.4461 | 0.1745 | 0.6481 | 0.1894 | 0.1323 | 62.2% | 1070.4 ms | 936.8 MB |
| **U-Net (EffNet-B2) @512 + Grounded-SAM 2.1 Distilled *(Production)*** | binary distilled | **0.5102** | **0.2371** | **0.4172** | **0.3834** | **0.3793** | **0.2094** | **0.1889** | **99.0%** | **27.6 ms** | **36.8 MB** |

#### Semi-Supervised Distillation Ablation & Validation-Only Promotion Gate
From `177` zero-leakage unlabeled `Train`-only images, we compared two teacher prompting strategies for `SAM 2.1` under a strict **Validation-Only Promotion Gate** (zero test-set peeking):
* **`Grad-CAM + SAM 2.1` (`78` masks):** Val CompIoU dropped (`0.3114` -> `0.2934`) -> **Automatically Rejected**, preventing a real Test regression (`ImgIoU`: `0.2993` -> `0.1606`).
* **`Grounding DINO + SAM 2.1` (`103` masks):** Val CompIoU surged (`0.3114` -> **`0.5102`**, `Val NegBG=99.6%`) -> **Automatically Promoted**, boosting Test **Img-mIoU by +39.4% relative (`0.2993` -> `0.4172`)** and hairline-crack **`Physical-Damage IoU` (`0.2929` -> `0.3793`)** while running **~39x faster** and **~25x smaller** than Grounded-SAM 2.1 (`36.8 MB` vs `936.8 MB`) with **`99.0%`** clean-panel specificity (vs `62.2%` for zero-shot Grounded-SAM 2.1).

![Stage-2 Segmentation Comparison](assets/seg_5model_comparison.png)

---

## 4. Edge CPU Deployment: Sensitivity-Aware Static QDQ INT8 (`2` Threads)

Exported both production models to **ONNX (Opset 17)** (verified parity: max logit diff `0.000004` / `0.000512`), preserved final prediction heads in FP32, and selected calibration (`MinMax (Head FP32)` for Stage 1, `Percentile (Head FP32)` for Stage 2) strictly on Validation:

| Stage & Model | Runtime / Precision | Primary Test Metric | Secondary Metric | CPU P50 / P95 | Size | Compression |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Stage 1: ConvNeXt-Tiny (@288) | PyTorch FP32 (CPU) | 87.60% Acc | 100.00% Recall | 100.6 / 105.4 ms | 106.21 MB | 1.00x |
| Stage 1: ConvNeXt-Tiny (@288) | ONNX FP32 (CPU) | 87.60% Acc | 100.00% Recall | 93.5 / 98.6 ms | 106.21 MB | 1.00x |
| Stage 1: ConvNeXt-Tiny (@288) | ONNX Dynamic INT8 (CPU) | 86.05% Acc | 100.00% Recall | 208.4 / 229.8 ms | 26.91 MB | 3.95x |
| **Stage 1: ConvNeXt-Tiny (@288)** | **ONNX Static QDQ INT8 (CPU)** | **86.05% Acc** | 98.46% Recall | **92.0 / 96.0 ms** | **27.21 MB** | **3.90x** |
| Stage 2: U-Net EffNet-B2 (@512) | PyTorch FP32 (CPU) | 0.4174 ImgIoU | 0.2370 BinIoU | 355.3 / 371.5 ms | 36.87 MB | 1.00x |
| Stage 2: U-Net EffNet-B2 (@512) | ONNX FP32 (CPU) | 0.4174 ImgIoU | 0.2370 BinIoU | 170.3 / 175.2 ms | 36.38 MB | 1.01x |
| Stage 2: U-Net EffNet-B2 (@512) | ONNX Dynamic INT8 (CPU) | 0.0502 ImgIoU | 0.0124 BinIoU | 458.3 / 484.9 ms | 9.59 MB | 3.85x |
| **Stage 2: U-Net EffNet-B2 (@512)** | **ONNX Static QDQ INT8 (CPU)** | **0.4242 ImgIoU** | 0.2811 BinIoU | **246.2 / 256.2 ms** | **10.25 MB** | **3.60x** |

* **Total Storage Compression:** **`3.82x`** (`143.1 MB` -> **`37.5 MB`** combined).
* **Critical Quantization Finding:** Naive `ONNX Dynamic INT8` collapsed Stage-2 segmentation (`ImgIoU`: `0.0502`) and ran slower than FP32 (`458.3 ms`). Sensitivity-aware **Static QDQ INT8 (`Percentile`, head FP32)** preserved Stage-2 Test accuracy (`ImgIoU = 0.4242`, `PhysIoU = 0.5331`) while running **`1.86x` faster** than Dynamic INT8 (and `2.26x` faster on Stage 1).
* **Effective Pure-CPU Throughput (`Intel(R) Xeon(R) CPU @ 2.00GHz`, `2` threads, no AVX-512 VNNI):** **`258.0 ms` effective P50 (`3.9 FPS`)** after factoring `32.6%` Early-Exit skipping.

![Edge CPU Pareto Frontier](assets/edge_deployment_pareto.png)

---

## 5. End-to-End Validation on 100% Unseen Held-Out Drone Videos

| Unseen Test Clip | Domain | Frames | Early-Exit Saved | GPU Throughput | Tracker Output |
| :--- | :--- | :---: | :---: | :---: | :--- |
| Unseen Defect Clip #1 | Cracked PV Panel | 123 | 0.0% (0 missed) | P50 46.6 ms (21.5 FPS) | 4 events (2 transient filtered) |
| Unseen Healthy Drone Clip #3 (4K Aerial) | Unseen Healthy Drone | 80 | 60.0% | 28.2 ms (35.5 FPS) | 2 low-area events |
| Unseen Healthy Drone Clip #4 (High-Altitude Aerial) | Unseen Healthy Drone | 80 | 1.2% | 46.0 ms (21.7 FPS) | 3 low-area events |

* **Temporal Consolidation Highlight:** **`PV-DEF-03`** (`Physical-Damage`, `2.2s - 6.1s`, **`58` consecutive frames** -> 1 consolidated work order, peak area **`22.19%`**, calibrated confidence **`95.1%`**, severity **`HIGH`**).

![Real Unseen Video Inspection Telemetry](assets/video_inspection_telemetry.png)

---

## 6. Quick Start: Slim ONNX Docker, FastAPI, Gradio & CLI

Download the two SHA256-verified Static QDQ INT8 binaries from **GitHub Releases** into `models/`:
* `stage1_convnext_tiny_static_int8.onnx` (`27.21 MB`, SHA256: `29b2768db3ee3423...`)
* `stage2_unet_effb2_static_int8.onnx` (`10.25 MB`, SHA256: `345775cd641edb20...`)

### Option A: Slim ONNX Containerized REST API (Docker + FastAPI, No PyTorch Overhead)
```bash
docker build -t aeropv:v2 .
docker run -p 8000:8000 -v $(pwd)/models:/app/models aeropv:v2
# Test inference endpoint:
curl -X POST http://localhost:8000/inspect -F "file=@assets/samples/sample_1_physical_damage.jpg"
```

### Option B: Interactive Gradio Web App or CLI
```bash
pip install -r requirements.txt
python app.py

# Or single-image CLI inference:
python -m src.pipeline \
  --image assets/samples/sample_1_physical_damage.jpg \
  --cls-weights models/stage1_convnext_tiny_static_int8.onnx \
  --seg-weights models/stage2_unet_effb2_static_int8.onnx \
  --backend onnx
```

### Repository Layout
```text
aeropv-defect-inspection/
|-- .github/workflows/ci.yml             # Automated GitHub Actions pytest suite
|-- assets/                              # Real benchmarks, telemetry plots, GIF & sample frames
|-- configs/config.yaml                  # Externalized calibration, thresholds & SHA256 hashes
|-- docs/                                # Technical Engineering Report PDF
|-- src/
|   |-- preprocess.py                    # Border auto-crop, sharpness, Letterbox 288/512, mask unpad
|   |-- models.py                        # ConvNeXt-Tiny & U-Net (EffNet-B2) PyTorch builders
|   |-- tracker.py                       # Temporal IoU defect tracker & transient noise filter
|   `-- pipeline.py                      # Calibrated Two-Stage Cascaded Inspector (ONNX & PyTorch)
|-- tests/test_pipeline.py               # Unit tests for preprocessing, tracker, cascade & FastAPI
|-- api.py                               # FastAPI REST inference service
|-- app.py                               # Interactive Gradio demo
|-- Dockerfile                           # Slim CPU ONNX Runtime container (no PyTorch)
|-- pyproject.toml                       # Pytest configuration
|-- requirements.txt
`-- README.md
```
