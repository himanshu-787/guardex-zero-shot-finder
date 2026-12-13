"""Classical multi-cue image search: background contrast + boundary closure + watershed split."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import maximum_filter


@dataclass
class RegionProposal:
    """Candidate object region returned by classical search."""

    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2) in working resolution
    contour: np.ndarray
    mask: np.ndarray  # Binary uint8 mask cropped to bbox (h_box, w_box)
    area_px: float
    solidity: float
    circularity: float
    saliency_score: float
    from_split: bool = False


class ClassicalProposalSearcher:
    """Searches an image for candidate object regions without any pre-trained detector."""

    def __init__(
        self,
        border_margin_frac: float = 0.06,
        blur_kernel: int = 5,
        luma_weight: float = 0.40,
        chroma_weight: float = 1.00,
        min_area_frac: float = 0.0025,
        max_area_frac: float = 0.35,
        min_solidity: float = 0.55,
        open_kernel: int = 5,
        close_kernel: int = 9,
        watershed_enabled: bool = True,
        solidity_split_threshold: float = 0.86,
        area_split_ratio: float = 1.55,
        watershed_peak_ratio: float = 0.40,
        watershed_min_peak_dist_px: int = 28,
        seam_suppression_weight: float = 0.65,
    ) -> None:
        self.border_margin_frac = float(border_margin_frac)
        k = int(blur_kernel) | 1
        self.blur_kernel = max(3, k)
        self.luma_weight = float(luma_weight)
        self.chroma_weight = float(chroma_weight)
        self.min_area_frac = float(min_area_frac)
        self.max_area_frac = float(max_area_frac)
        self.min_solidity = float(min_solidity)
        self._open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(open_kernel) | 1, int(open_kernel) | 1))
        self._close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(close_kernel) | 1, int(close_kernel) | 1))
        self.watershed_enabled = bool(watershed_enabled)
        self.solidity_split_threshold = float(solidity_split_threshold)
        self.area_split_ratio = float(area_split_ratio)
        self.watershed_peak_ratio = float(watershed_peak_ratio)
        self.watershed_min_peak_dist_px = max(7, int(watershed_min_peak_dist_px))
        self.seam_suppression_weight = float(seam_suppression_weight)

    def search(self, image_bgr: np.ndarray) -> tuple[list[RegionProposal], np.ndarray]:
        """Generate candidate object proposals and return (proposals, foreground_mask)."""
        h, w = image_bgr.shape[:2]
        img_area = float(h * w)
        min_area = max(120.0, self.min_area_frac * img_area)
        max_area = self.max_area_frac * img_area

        smooth = cv2.GaussianBlur(image_bgr, (self.blur_kernel, self.blur_kernel), 0)
        lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB).astype(np.float32)
        gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)

        # 1. Estimate background LAB distribution from image perimeter strips
        m_y = max(4, int(round(h * self.border_margin_frac)))
        m_x = max(4, int(round(w * self.border_margin_frac)))
        border_pixels = np.concatenate(
            [
                lab[:m_y, :, :].reshape(-1, 3),
                lab[-m_y:, :, :].reshape(-1, 3),
                lab[:, :m_x, :].reshape(-1, 3),
                lab[:, -m_x:, :].reshape(-1, 3),
            ],
            axis=0,
        )
        bg_med = np.median(border_pixels, axis=0)
        bg_mad = np.median(np.abs(border_pixels - bg_med), axis=0)
        scale = np.maximum(bg_mad * 1.4826, np.array([10.0, 4.5, 4.5], dtype=np.float32))

        dL = np.abs(lab[:, :, 0] - bg_med[0]) / scale[0]
        da = np.abs(lab[:, :, 1] - bg_med[1]) / scale[1]
        db = np.abs(lab[:, :, 2] - bg_med[2]) / scale[2]

        chroma_dist = np.sqrt(da * da + db * db)
        saliency = self.chroma_weight * chroma_dist + self.luma_weight * dL
        sal_u8 = np.clip((saliency / max(4.0, float(np.percentile(saliency, 98)))) * 255.0, 0, 255).astype(np.uint8)

        otsu_val, fg_color = cv2.threshold(sal_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # Ensure minor noise on uniform scenes doesn't trigger false Otsu floor
        if otsu_val < 22:
            _, fg_color = cv2.threshold(sal_u8, 28, 255, cv2.THRESH_BINARY)

        # 2. Closed boundary edge cue (helps when an object's color is close to background)
        med_g = float(np.median(gray))
        canny_lo = max(15, int(0.45 * med_g))
        canny_hi = max(50, int(1.15 * med_g))
        edges = cv2.Canny(gray, canny_lo, canny_hi)
        edges_closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

        # Keep edge-filled components only where saliency also shows local foreground contrast
        combined = cv2.bitwise_or(fg_color, cv2.bitwise_and(edges_closed, np.where(saliency > 1.6, 255, 0).astype(np.uint8)))
        fg_clean = cv2.morphologyEx(combined, cv2.MORPH_OPEN, self._open_kernel)
        fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_CLOSE, self._close_kernel)

        # Fill interior holes (specular highlights on shiny fruit) via solid external contour fill
        ext_cnts, _ = cv2.findContours(fg_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled = np.zeros_like(fg_clean)
        valid_cnts = []
        for cnt in ext_cnts:
            area = float(cv2.contourArea(cnt))
            if min_area <= area <= max_area:
                cv2.drawContours(filled, [cnt], -1, 255, thickness=-1)
                valid_cnts.append(cnt)

        # Estimate typical single-object area from solid contours
        solid_areas = []
        for cnt in valid_cnts:
            area = float(cv2.contourArea(cnt))
            hull_area = max(1.0, float(cv2.contourArea(cv2.convexHull(cnt))))
            if area / hull_area >= self.solidity_split_threshold:
                solid_areas.append(area)
        median_single_area = float(np.median(solid_areas)) if solid_areas else max_area

        proposals: list[RegionProposal] = []
        for cnt in valid_cnts:
            area = float(cv2.contourArea(cnt))
            hull_area = max(1.0, float(cv2.contourArea(cv2.convexHull(cnt))))
            solidity = area / hull_area
            if solidity < self.min_solidity:
                continue

            perim = max(1.0, float(cv2.arcLength(cnt, True)))
            circularity = float(min(1.0, (4.0 * np.pi * area) / (perim * perim)))
            bx, by, bw, bh = cv2.boundingRect(cnt)
            aspect_elongated = max(bw, bh) / max(1.0, float(min(bw, bh)))

            should_split = self.watershed_enabled and (
                solidity < self.solidity_split_threshold
                or (circularity < 0.72 and aspect_elongated >= 1.55)
                or (len(solid_areas) >= 2 and area >= self.area_split_ratio * median_single_area)
            )
            if should_split:
                parts = self._split_touching_contour(cnt, gray, saliency, min_area, max_area)
                if len(parts) > 1:
                    proposals.extend(parts)
                    continue

            prop = self._build_proposal(cnt, saliency, min_area, max_area, from_split=False)
            if prop is not None:
                proposals.append(prop)

        return proposals, filled

    def _build_proposal(
        self,
        cnt: np.ndarray,
        saliency: np.ndarray,
        min_area: float,
        max_area: float,
        from_split: bool,
    ) -> RegionProposal | None:
        area = float(cv2.contourArea(cnt))
        if area < min_area or area > max_area:
            return None

        bx, by, bw, bh = cv2.boundingRect(cnt)
        if bw < 12 or bh < 12:
            return None

        hull_area = max(1.0, float(cv2.contourArea(cv2.convexHull(cnt))))
        solidity = area / hull_area
        if solidity < self.min_solidity:
            return None

        perim = max(1.0, float(cv2.arcLength(cnt, True)))
        circularity = float(min(1.0, (4.0 * np.pi * area) / (perim * perim)))

        crop_mask = np.zeros((bh, bw), dtype=np.uint8)
        shifted = cnt - np.array([[[bx, by]]])
        cv2.drawContours(crop_mask, [shifted], -1, 255, thickness=-1)

        sal_crop = saliency[by : by + bh, bx : bx + bw]
        mean_sal = float(np.mean(sal_crop[crop_mask > 0])) if np.any(crop_mask > 0) else 0.0

        return RegionProposal(
            bbox=(bx, by, bx + bw, by + bh),
            contour=cnt,
            mask=crop_mask,
            area_px=area,
            solidity=solidity,
            circularity=circularity,
            saliency_score=mean_sal,
            from_split=from_split,
        )

    def _split_touching_contour(
        self,
        cnt: np.ndarray,
        gray: np.ndarray,
        saliency: np.ndarray,
        min_area: float,
        max_area: float,
    ) -> list[RegionProposal]:
        bx, by, bw, bh = cv2.boundingRect(cnt)
        pad = 3
        rx1 = max(0, bx - pad)
        ry1 = max(0, by - pad)
        rx2 = min(gray.shape[1], bx + bw + pad)
        ry2 = min(gray.shape[0], by + bh + pad)
        rw, rh = rx2 - rx1, ry2 - ry1
        if rw < 24 or rh < 24:
            return []

        blob_mask = np.zeros((rh, rw), dtype=np.uint8)
        cv2.drawContours(blob_mask, [cnt - np.array([[[rx1, ry1]]])], -1, 255, thickness=-1)

        dist = cv2.distanceTransform(blob_mask, cv2.DIST_L2, 5)
        max_dist = float(dist.max())
        if max_dist <= 2.0:
            return []

        sub_gray = gray[ry1:ry2, rx1:rx2]
        gx = cv2.Sobel(sub_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(sub_gray, cv2.CV_32F, 0, 1, ksize=3)
        gmag = cv2.GaussianBlur(cv2.magnitude(gx, gy), (3, 3), 0)
        gmax = float(gmag.max())
        if gmax > 1e-5:
            dist_scored = np.maximum(0.0, dist - (gmag / gmax) * (self.seam_suppression_weight * max_dist))
        else:
            dist_scored = dist

        local_max = maximum_filter(dist_scored, size=self.watershed_min_peak_dist_px) == dist_scored
        peaks_mask = (
            local_max & (blob_mask > 0) & (dist_scored >= self.watershed_peak_ratio * float(dist_scored.max()))
        ).astype(np.uint8)

        num_markers, markers = cv2.connectedComponents(peaks_mask)
        if num_markers <= 2:
            return []

        sure_bg = cv2.dilate(blob_mask, np.ones((3, 3), np.uint8), iterations=2)
        ws_seed = np.zeros_like(markers, dtype=np.int32)
        ws_seed[sure_bg == 0] = 1
        fg_peaks = markers > 0
        ws_seed[fg_peaks] = markers[fg_peaks] + 1

        ws_img = cv2.cvtColor(cv2.GaussianBlur(sub_gray, (5, 5), 0), cv2.COLOR_GRAY2BGR)
        ws_markers = cv2.watershed(ws_img, ws_seed)

        parts: list[RegionProposal] = []
        for label_id in range(2, num_markers + 1):
            part_mask = np.where(ws_markers == label_id, 255, 0).astype(np.uint8)
            part_mask = cv2.bitwise_and(part_mask, blob_mask)
            part_cnts, _ = cv2.findContours(part_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not part_cnts:
                continue
            largest = max(part_cnts, key=cv2.contourArea)
            shifted_cnt = largest + np.array([[[rx1, ry1]]])
            prop = self._build_proposal(shifted_cnt, saliency, min_area, max_area, from_split=True)
            if prop is not None:
                parts.append(prop)

        return parts
