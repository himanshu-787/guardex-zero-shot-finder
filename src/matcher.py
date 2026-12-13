"""Classical matching: 1-shot exemplar similarity, sliding-window pyramid, and zero-label clustering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from src.descriptors import ClassicalDescriptorExtractor, RegionDescriptor, descriptor_similarity
from src.proposals import RegionProposal


@dataclass
class DetectedObject:
    """Final matched and NMS-filtered detection."""

    bbox: tuple[int, int, int, int]
    label: str
    score: float
    area_px: float
    center_px: tuple[float, float]
    mask: Optional[np.ndarray] = None


def compute_iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = float(iw * ih)
    if inter <= 0.0:
        return 0.0
    area_a = float(max(0, ax2 - ax1) * max(0, ay2 - ay1))
    area_b = float(max(0, bx2 - bx1) * max(0, by2 - by1))
    return inter / max(1e-6, area_a + area_b - inter)


def non_max_suppression(detections: list[DetectedObject], iou_threshold: float = 0.35) -> list[DetectedObject]:
    """Greedy IoU Non-Maximum Suppression keeping highest-scoring detections."""
    ordered = sorted(detections, key=lambda d: d.score, reverse=True)
    kept: list[DetectedObject] = []
    for cand in ordered:
        if all(compute_iou(cand.bbox, prev.bbox) <= iou_threshold for prev in kept):
            kept.append(cand)
    return kept


class ClassicalObjectMatcher:
    """Matches proposals (and optional sliding windows) against exemplars or discovers clusters."""

    def __init__(
        self,
        extractor: ClassicalDescriptorExtractor,
        color_weight: float = 0.65,
        shape_weight: float = 0.15,
        texture_weight: float = 0.20,
        min_exemplar_similarity: float = 0.62,
        min_cluster_similarity: float = 0.68,
        nms_iou_threshold: float = 0.35,
        sliding_scales: tuple[float, ...] = (0.75, 1.0, 1.3),
        sliding_stride_frac: float = 0.25,
    ) -> None:
        self.extractor = extractor
        self.color_weight = float(color_weight)
        self.shape_weight = float(shape_weight)
        self.texture_weight = float(texture_weight)
        self.min_exemplar_similarity = float(min_exemplar_similarity)
        self.min_cluster_similarity = float(min_cluster_similarity)
        self.nms_iou_threshold = float(nms_iou_threshold)
        self.sliding_scales = tuple(float(s) for s in sliding_scales)
        self.sliding_stride_frac = float(sliding_stride_frac)

    def match_with_references(
        self,
        image_bgr: np.ndarray,
        proposals: list[RegionProposal],
        references: dict[str, list[tuple[RegionDescriptor, tuple[int, int]]]],
        fg_mask: Optional[np.ndarray] = None,
        use_sliding: bool = False,
    ) -> list[DetectedObject]:
        """Match proposals (and optionally sliding windows) to 1-shot reference exemplars."""
        candidates: list[DetectedObject] = []

        # 1. Score segmented proposals
        for prop in proposals:
            desc = self.extractor.extract(
                image_bgr,
                prop.bbox,
                mask=prop.mask,
                solidity=prop.solidity,
                circularity=prop.circularity,
            )
            best_label, best_score = self._best_class_match(desc, references)
            if best_label is not None and best_score >= self.min_exemplar_similarity:
                x1, y1, x2, y2 = prop.bbox
                candidates.append(
                    DetectedObject(
                        bbox=prop.bbox,
                        label=best_label,
                        score=best_score,
                        area_px=prop.area_px,
                        center_px=(0.5 * (x1 + x2), 0.5 * (y1 + y2)),
                        mask=prop.mask,
                    )
                )

        # 2. Optional multi-scale sliding-window search guided by foreground mask
        if use_sliding:
            candidates.extend(self._sliding_window_search(image_bgr, references, fg_mask))

        return non_max_suppression(candidates, self.nms_iou_threshold)

    def match_unsupervised_clusters(
        self,
        image_bgr: np.ndarray,
        proposals: list[RegionProposal],
        num_classes: Optional[int] = None,
        class_names: Optional[list[str]] = None,
    ) -> list[DetectedObject]:
        """Zero-label discovery: cluster proposals in descriptor space when no exemplars exist."""
        if not proposals:
            return []

        descs = [
            self.extractor.extract(
                image_bgr,
                p.bbox,
                mask=p.mask,
                solidity=p.solidity,
                circularity=p.circularity,
            )
            for p in proposals
        ]
        vecs = np.vstack(
            [d.combined_vector(self.color_weight, self.shape_weight, self.texture_weight) for d in descs]
        )

        n = len(proposals)
        if n == 1:
            k = 1
            labels = np.array([0])
            centroids = vecs.copy()
        else:
            if num_classes is not None:
                k = max(1, min(int(num_classes), n))
                labels, centroids = self._kmeans_cosine(vecs, k)
            else:
                # Automatically choose k in [2..min(4, n-1)] using Silhouette score
                best_k = 1
                best_sil = 0.18  # require clear separation to split into >1 class
                best_res = (np.zeros(n, dtype=int), np.mean(vecs, axis=0, keepdims=True))
                max_k = min(4, n - 1)
                for k_try in range(2, max_k + 1):
                    lbls, cents = self._kmeans_cosine(vecs, k_try)
                    if len(np.unique(lbls)) < 2:
                        continue
                    sil = self._silhouette_cosine(vecs, lbls)
                    if sil > best_sil:
                        best_sil = sil
                        best_k = k_try
                        best_res = (lbls, cents)
                k = best_k
                labels, centroids = best_res

        # Deterministic cluster ordering (left-to-right mean X so labels don't flip arbitrarily)
        cluster_order = sorted(
            range(k),
            key=lambda cid: float(np.mean([proposals[i].bbox[0] for i in range(n) if labels[i] == cid]))
            if np.any(labels == cid)
            else 1e9,
        )
        remap = {old: new for new, old in enumerate(cluster_order)}

        default_names = [f"Product_{chr(65 + i)}" for i in range(max(k, 1))]
        names = class_names if class_names and len(class_names) >= k else default_names

        detections: list[DetectedObject] = []
        for i, prop in enumerate(proposals):
            cid_orig = int(labels[i])
            cid = remap[cid_orig]
            sim = float(np.clip(np.dot(vecs[i], centroids[cid_orig]), 0.0, 1.0))
            if sim < self.min_cluster_similarity:
                continue
            x1, y1, x2, y2 = prop.bbox
            detections.append(
                DetectedObject(
                    bbox=prop.bbox,
                    label=names[cid],
                    score=sim,
                    area_px=prop.area_px,
                    center_px=(0.5 * (x1 + x2), 0.5 * (y1 + y2)),
                    mask=prop.mask,
                )
            )

        return non_max_suppression(detections, self.nms_iou_threshold)

    def _best_class_match(
        self,
        desc: RegionDescriptor,
        references: dict[str, list[tuple[RegionDescriptor, tuple[int, int]]]],
    ) -> tuple[Optional[str], float]:
        best_label: Optional[str] = None
        best_score = -1.0
        for label, ref_items in references.items():
            for ref_desc, _ in ref_items:
                sim = descriptor_similarity(
                    desc,
                    ref_desc,
                    color_w=self.color_weight,
                    shape_w=self.shape_weight,
                    texture_w=self.texture_weight,
                )
                if sim > best_score:
                    best_score = sim
                    best_label = label
        return best_label, best_score

    def _sliding_window_search(
        self,
        image_bgr: np.ndarray,
        references: dict[str, list[tuple[RegionDescriptor, tuple[int, int]]]],
        fg_mask: Optional[np.ndarray],
    ) -> list[DetectedObject]:
        h, w = image_bgr.shape[:2]
        hits: list[DetectedObject] = []

        for label, ref_items in references.items():
            if not ref_items:
                continue
            base_w = int(np.median([sz[0] for _, sz in ref_items]))
            base_h = int(np.median([sz[1] for _, sz in ref_items]))
            for sc in self.sliding_scales:
                win_w = max(24, int(round(base_w * sc)))
                win_h = max(24, int(round(base_h * sc)))
                if win_w >= w or win_h >= h:
                    continue
                stride_x = max(12, int(round(win_w * self.sliding_stride_frac)))
                stride_y = max(12, int(round(win_h * self.sliding_stride_frac)))

                for y in range(0, h - win_h + 1, stride_y):
                    for x in range(0, w - win_w + 1, stride_x):
                        if fg_mask is not None:
                            fg_frac = float(np.count_nonzero(fg_mask[y : y + win_h, x : x + win_w])) / float(win_w * win_h)
                            if fg_frac < 0.35:
                                continue
                        desc = self.extractor.extract(image_bgr, (x, y, x + win_w, y + win_h), mask=None)
                        best_lbl, best_sc = self._best_class_match(desc, {label: ref_items})
                        if best_lbl is not None and best_sc >= self.min_exemplar_similarity + 0.04:
                            hits.append(
                                DetectedObject(
                                    bbox=(x, y, x + win_w, y + win_h),
                                    label=best_lbl,
                                    score=best_sc,
                                    area_px=float(win_w * win_h),
                                    center_px=(x + win_w * 0.5, y + win_h * 0.5),
                                )
                            )
        return hits

    @staticmethod
    def _kmeans_cosine(vecs: np.ndarray, k: int, max_iter: int = 25) -> tuple[np.ndarray, np.ndarray]:
        """Deterministic k-means++ initialization + spherical k-means in pure NumPy."""
        n = vecs.shape[0]
        # Deterministic farthest-first init starting from norm-median vector
        first = int(np.argmin(np.linalg.norm(vecs - np.mean(vecs, axis=0), axis=1)))
        centroids = [vecs[first].copy()]
        for _ in range(1, k):
            sims = np.max(np.vstack([vecs @ c for c in centroids]), axis=0)
            nxt = int(np.argmin(sims))
            centroids.append(vecs[nxt].copy())
        C = np.vstack(centroids)

        labels = np.zeros(n, dtype=int)
        for _ in range(max_iter):
            sims = vecs @ C.T
            new_labels = np.argmax(sims, axis=1)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for ci in range(k):
                members = vecs[labels == ci]
                if len(members) > 0:
                    mean_v = np.mean(members, axis=0)
                    norm = float(np.linalg.norm(mean_v))
                    C[ci] = mean_v / norm if norm > 1e-8 else mean_v
        return labels, C

    @staticmethod
    def _silhouette_cosine(vecs: np.ndarray, labels: np.ndarray) -> float:
        n = vecs.shape[0]
        dist_mat = np.clip(1.0 - (vecs @ vecs.T), 0.0, 2.0)
        sils = []
        for i in range(n):
            own = labels == labels[i]
            own_count = int(np.sum(own)) - 1
            a = float(np.sum(dist_mat[i, own]) / own_count) if own_count > 0 else 0.0
            b = 2.0
            for cid in np.unique(labels):
                if cid == labels[i]:
                    continue
                other = labels == cid
                b = min(b, float(np.mean(dist_mat[i, other])))
            denom = max(a, b)
            sils.append((b - a) / denom if denom > 1e-8 else 0.0)
        return float(np.mean(sils))
