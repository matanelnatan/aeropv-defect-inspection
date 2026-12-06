"""Frame preprocessing, aspect-ratio-preserving Letterbox normalization, and mask restoration."""

import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def auto_crop_black_borders(frame_bgr: np.ndarray, threshold: int = 12) -> np.ndarray:
    """Remove dark letterboxing/pillarboxing borders from drone video frames."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    mask = gray > threshold
    if mask.mean() < 0.15:
        return frame_bgr
    coords = np.argwhere(mask)
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    return frame_bgr[y0:y1, x0:x1]


def compute_sharpness_score(frame_bgr: np.ndarray) -> float:
    """Compute Laplacian variance as a motion-blur quality metric."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def letterbox_and_normalize(frame_rgb: np.ndarray, target_size: int) -> np.ndarray:
    """
    Match Albumentations LongestMaxSize + PadIfNeeded + ImageNet Normalize exactly.
    Returns a contiguous float32 NCHW array of shape (1, 3, target_size, target_size).
    """
    h, w = frame_rgb.shape[:2]
    scale = target_size / float(max(h, w))
    new_h, new_w = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(frame_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    pad_top = (target_size - new_h) // 2
    pad_bottom = target_size - new_h - pad_top
    pad_left = (target_size - new_w) // 2
    pad_right = target_size - new_w - pad_left
    padded = cv2.copyMakeBorder(
        resized, pad_top, pad_bottom, pad_left, pad_right,
        borderType=cv2.BORDER_CONSTANT, value=(0, 0, 0),
    )

    arr = padded.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    arr = np.transpose(arr, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(arr, dtype=np.float32)


def unpad_and_resize_mask(
    pred_padded: np.ndarray, orig_h: int, orig_w: int, target_size: int = 512
) -> np.ndarray:
    """Invert LongestMaxSize + PadIfNeeded back to native frame resolution."""
    scale = target_size / float(max(orig_h, orig_w))
    new_h, new_w = int(round(orig_h * scale)), int(round(orig_w * scale))
    pad_top = (target_size - new_h) // 2
    pad_left = (target_size - new_w) // 2
    cropped = pred_padded[pad_top : pad_top + new_h, pad_left : pad_left + new_w]
    return cv2.resize(cropped.astype(np.uint8), (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
