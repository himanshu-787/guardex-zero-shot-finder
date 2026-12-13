"""Clean industrial visualization marking detected and labeled instances."""

from __future__ import annotations

from collections import Counter

import cv2
import numpy as np

from src.matcher import DetectedObject

# Distinct, restrained palette (BGR)
PALETTE = [
    (60, 195, 95),    # Emerald
    (40, 165, 255),   # Orange/Amber
    (230, 170, 50),   # Sky Blue
    (180, 110, 220),  # Muted Violet
    (90, 210, 210),   # Teal
]


def draw_detections(
    image_bgr: np.ndarray,
    detections: list[DetectedObject],
    latency_ms: float | None = None,
) -> np.ndarray:
    """Draw labeled bounding boxes, center markers, and summary header onto image."""
    vis = image_bgr.copy()
    h, w = vis.shape[:2]
    thickness = max(2, int(round(min(h, w) / 400.0)))
    font_scale = max(0.45, min(0.62, w / 1800.0))

    classes = sorted({d.label for d in detections})
    color_map = {lbl: PALETTE[idx % len(PALETTE)] for idx, lbl in enumerate(classes)}

    for idx, det in enumerate(sorted(detections, key=lambda d: (d.label, d.bbox[0])), start=1):
        x1, y1, x2, y2 = det.bbox
        color = color_map[det.label]
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)

        cx, cy = int(round(det.center_px[0])), int(round(det.center_px[1]))
        cv2.circle(vis, (cx, cy), max(3, thickness + 1), color, -1)

        tag = f"{det.label} ({det.score:.2f})"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        ty1 = max(0, y1 - th - 10)
        cv2.rectangle(vis, (x1, ty1), (min(w - 1, x1 + tw + 10), ty1 + th + 8), (20, 24, 30), -1)
        cv2.putText(
            vis,
            tag,
            (x1 + 5, ty1 + th + 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            color,
            2,
            cv2.LINE_AA,
        )

    counts = Counter(d.label for d in detections)
    summary_parts = [f"{lbl}: {counts[lbl]}" for lbl in sorted(counts)]
    summary_txt = f"Total: {len(detections)} | " + (" | ".join(summary_parts) if summary_parts else "None")
    if latency_ms is not None:
        summary_txt += f" | {latency_ms:.1f} ms"

    (sw, sh), _ = cv2.getTextSize(summary_txt, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
    cv2.rectangle(vis, (10, 10), (min(w - 10, 24 + sw), 22 + sh), (20, 24, 30), -1)
    cv2.putText(
        vis,
        summary_txt,
        (16, 16 + sh),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (240, 244, 248),
        2,
        cv2.LINE_AA,
    )
    return vis
