"""Temporal IoU defect tracker for deduplicating aerial video detections into maintenance events."""

import numpy as np


def box_iou(b1: list[int], b2: list[int]) -> float:
    x_a, y_a = max(b1[0], b2[0]), max(b1[1], b2[1])
    x_b, y_b = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, x_b - x_a) * max(0, y_b - y_a)
    area1 = max(1, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    area2 = max(1, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return inter / float(area1 + area2 - inter)


class TemporalDefectTracker:
    """Consolidates consecutive per-frame masks into unique, flicker-filtered PV defect records."""

    def __init__(
        self,
        max_frame_gap: int = 8,
        min_iou_match: float = 0.10,
        min_confirmed_area_pct: float = 0.10,
        min_frames_for_event: int = 2,
    ):
        self.max_frame_gap = max_frame_gap
        self.min_iou_match = min_iou_match
        self.min_confirmed_area_pct = min_confirmed_area_pct
        self.min_frames_for_event = min_frames_for_event
        self.tracks: list[dict] = []
        self._next_id = 1

    def update(
        self,
        frame_idx: int,
        defect_class: str,
        conf: float,
        mask: np.ndarray,
        area_pct: float,
        t_sec: float | None = None,
    ):
        if area_pct < self.min_confirmed_area_pct:
            return None, None
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            return None, None
        bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]

        matched = None
        best_iou = 0.0
        for tr in self.tracks:
            if (frame_idx - tr["end_frame"]) <= self.max_frame_gap:
                score = box_iou(tr["last_bbox"], bbox)
                if score >= self.min_iou_match and score >= best_iou:
                    best_iou = score
                    matched = tr

        if matched is None:
            matched = {
                "track_id": self._next_id,
                "class_votes": {defect_class: 1},
                "start_frame": frame_idx,
                "end_frame": frame_idx,
                "start_sec": t_sec,
                "end_sec": t_sec,
                "frame_count": 1,
                "last_bbox": bbox,
                "peak_area_pct": round(area_pct, 2),
                "mean_area_acc": area_pct,
                "peak_confidence": round(conf * 100.0, 1),
            }
            self.tracks.append(matched)
            self._next_id += 1
        else:
            matched["end_frame"] = frame_idx
            matched["end_sec"] = t_sec
            matched["frame_count"] += 1
            matched["last_bbox"] = bbox
            matched["class_votes"][defect_class] = matched["class_votes"].get(defect_class, 0) + 1
            matched["peak_area_pct"] = max(matched["peak_area_pct"], round(area_pct, 2))
            matched["mean_area_acc"] += area_pct
            matched["peak_confidence"] = max(matched["peak_confidence"], round(conf * 100.0, 1))

        return matched["track_id"], bbox

    def finalize_report(self, video_name: str, total_frames: int, fps: float = 30.0) -> dict:
        events = []
        filtered_transient = 0
        for tr in self.tracks:
            if tr["frame_count"] < self.min_frames_for_event:
                filtered_transient += 1
                continue
            dom_cls = max(tr["class_votes"].items(), key=lambda kv: kv[1])[0]
            s_t = tr["start_sec"] if tr["start_sec"] is not None else tr["start_frame"] / fps
            e_t = tr["end_sec"] if tr["end_sec"] is not None else tr["end_frame"] / fps
            sev = "HIGH" if tr["peak_area_pct"] >= 5.0 else ("MEDIUM" if tr["peak_area_pct"] >= 1.5 else "LOW")
            events.append({
                "defect_id": f"PV-DEF-{len(events) + 1:02d}",
                "defect_type": dom_cls,
                "timestamp_sec": f"{s_t:.1f}s - {e_t:.1f}s",
                "frames_observed": tr["frame_count"],
                "peak_affected_area_pct": tr["peak_area_pct"],
                "mean_affected_area_pct": round(tr["mean_area_acc"] / tr["frame_count"], 2),
                "peak_calibrated_confidence_pct": tr["peak_confidence"],
                "maintenance_severity": sev,
            })
        return {
            "video_source": video_name,
            "processed_frames": total_frames,
            "transient_single_frame_noise_filtered": filtered_transient,
            "unique_defects_detected": len(events),
            "defect_events": events,
        }
