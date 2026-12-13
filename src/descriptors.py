"""Classical illumination-robust region descriptors: Color (LAB/HS) + Shape (Hu) + Texture (mini-HOG)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class RegionDescriptor:
    """L2-normalized sub-descriptors enabling fast cosine / Bhattacharyya matching."""

    color_vec: np.ndarray  # Hellinger-normalized LAB a*, b* + Hue histogram
    shape_vec: np.ndarray  # Circularity, aspect, solidity, log-Hu moments
    texture_vec: np.ndarray  # 2x2x8 spatial gradient orientation histogram (mini-HOG)

    def combined_vector(
        self,
        color_w: float = 0.65,
        shape_w: float = 0.15,
        texture_w: float = 0.20,
    ) -> np.ndarray:
        vec = np.concatenate(
            [
                np.sqrt(max(0.0, color_w)) * self.color_vec,
                np.sqrt(max(0.0, shape_w)) * self.shape_vec,
                np.sqrt(max(0.0, texture_w)) * self.texture_vec,
            ]
        )
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-8 else vec


def _l2_normalize(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    return (v / norm).astype(np.float32) if norm > 1e-8 else v.astype(np.float32)


def _hellinger_normalize(hist: np.ndarray, circular: bool = False) -> np.ndarray:
    # Mild 3-tap bin smoothing prevents 1-bin quantization cliff under illumination shifts
    h = hist.astype(np.float32)
    if len(h) >= 3:
        if circular:
            h = 0.25 * np.roll(h, 1) + 0.50 * h + 0.25 * np.roll(h, -1)
        else:
            padded = np.pad(h, 1, mode="edge")
            h = 0.25 * padded[:-2] + 0.50 * padded[1:-1] + 0.25 * padded[2:]
    s = float(np.sum(h))
    if s > 1e-8:
        h = h / s
    # Square-root transform makes dot-product equal to Bhattacharyya coefficient!
    return _l2_normalize(np.sqrt(np.maximum(0.0, h)))


class ClassicalDescriptorExtractor:
    """Extracts illumination-invariant color, geometric shape, and gradient texture features."""

    def extract(
        self,
        image_bgr: np.ndarray,
        bbox: tuple[int, int, int, int],
        mask: Optional[np.ndarray] = None,
        solidity: Optional[float] = None,
        circularity: Optional[float] = None,
    ) -> RegionDescriptor:
        x1, y1, x2, y2 = bbox
        crop_bgr = image_bgr[y1:y2, x1:x2]
        if crop_bgr.size == 0:
            raise ValueError(f"Empty crop for bbox {bbox}")

        ch, cw = crop_bgr.shape[:2]
        if mask is None:
            # Elliptical center mask downweights background corners on unsegmented reference boxes
            mask_u8 = np.zeros((ch, cw), dtype=np.uint8)
            cv2.ellipse(mask_u8, (cw // 2, ch // 2), (max(1, int(cw * 0.44)), max(1, int(ch * 0.44))), 0, 0, 360, 255, -1)
        else:
            mask_u8 = (mask > 0).astype(np.uint8) * 255

        # 1. Color Descriptor: LAB a*, b* + saturation-gated HSV Hue
        lab = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2LAB)
        hsv = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2HSV)

        hist_a = cv2.calcHist([lab], [1], mask_u8, [16], [0, 256]).flatten()
        hist_b = cv2.calcHist([lab], [2], mask_u8, [16], [0, 256]).flatten()

        sat_mask = cv2.bitwise_and(mask_u8, np.where(hsv[:, :, 1] > 28, 255, 0).astype(np.uint8))
        if cv2.countNonZero(sat_mask) < 10:
            sat_mask = mask_u8
        hist_h = cv2.calcHist([hsv], [0], sat_mask, [16], [0, 180]).flatten()

        color_vec = _l2_normalize(
            np.concatenate(
                [
                    _hellinger_normalize(hist_a, circular=False),
                    _hellinger_normalize(hist_b, circular=False),
                    _hellinger_normalize(hist_h, circular=True),
                ]
            )
        )

        # 2. Shape Descriptor: aspect ratio, solidity, circularity, log-Hu moments
        aspect = float(min(cw, ch)) / float(max(1, max(cw, ch)))
        if solidity is None or circularity is None:
            cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                cnt = max(cnts, key=cv2.contourArea)
                area = max(1.0, float(cv2.contourArea(cnt)))
                hull_area = max(1.0, float(cv2.contourArea(cv2.convexHull(cnt))))
                perim = max(1.0, float(cv2.arcLength(cnt, True)))
                solidity = area / hull_area
                circularity = min(1.0, (4.0 * np.pi * area) / (perim * perim))
            else:
                solidity = 1.0
                circularity = 0.78

        hu = cv2.HuMoments(cv2.moments(mask_u8)).flatten()
        log_hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-12)
        log_hu = np.clip(log_hu / 10.0, -1.5, 1.5)
        shape_vec = _l2_normalize(np.array([aspect, float(solidity), float(circularity), *log_hu], dtype=np.float32))

        # 3. Texture Descriptor: 2x2 spatial cells x 8 unsigned gradient orientation bins (mini-HOG)
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        patch = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
        gx = cv2.Sobel(patch, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(patch, cv2.CV_32F, 0, 1, ksize=3)
        mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
        ang_unsigned = np.mod(ang, 180.0)
        bins = np.clip((ang_unsigned / 22.5).astype(int), 0, 7)

        hog_cells = []
        for cy_idx in (0, 16):
            for cx_idx in (0, 16):
                cell_mag = mag[cy_idx : cy_idx + 16, cx_idx : cx_idx + 16]
                cell_bin = bins[cy_idx : cy_idx + 16, cx_idx : cx_idx + 16]
                cell_hist = np.bincount(cell_bin.ravel(), weights=cell_mag.ravel(), minlength=8)
                hog_cells.append(cell_hist)
        texture_vec = _l2_normalize(np.concatenate(hog_cells))

        return RegionDescriptor(color_vec=color_vec, shape_vec=shape_vec, texture_vec=texture_vec)


def descriptor_similarity(
    a: RegionDescriptor,
    b: RegionDescriptor,
    color_w: float = 0.65,
    shape_w: float = 0.15,
    texture_w: float = 0.20,
) -> float:
    """Weighted cosine similarity in [0, 1] across color, shape, and texture."""
    c_sim = float(np.clip(np.dot(a.color_vec, b.color_vec), 0.0, 1.0))
    s_sim = float(np.clip(np.dot(a.shape_vec, b.shape_vec), 0.0, 1.0))
    t_sim = float(np.clip(np.dot(a.texture_vec, b.texture_vec), 0.0, 1.0))
    total_w = max(1e-6, color_w + shape_w + texture_w)
    return (color_w * c_sim + shape_w * s_sim + texture_w * t_sim) / total_w
