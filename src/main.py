"""CLI and library entry point for Guardex AI Task 2 (Classical Zero-Detector Object Finder)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import yaml

from src.descriptors import ClassicalDescriptorExtractor, RegionDescriptor
from src.matcher import ClassicalObjectMatcher, DetectedObject
from src.proposals import ClassicalProposalSearcher
from src.visualization import draw_detections


def load_config(config_path: str | Path) -> dict[str, Any]:
    with Path(config_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resize_for_edge(image_bgr: np.ndarray, max_dim: int = 960) -> tuple[np.ndarray, float]:
    h, w = image_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_dim:
        return image_bgr, 1.0
    scale = max_dim / float(longest)
    resized = cv2.resize(image_bgr, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    return resized, scale


def load_reference_folder(
    refs_dir: str | Path,
    extractor: ClassicalDescriptorExtractor,
    max_dim: int = 320,
) -> dict[str, list[tuple[RegionDescriptor, tuple[int, int]]]]:
    """Load 1-shot exemplar images from refs_dir (filename stem or subfolder = class label)."""
    root = Path(refs_dir)
    if not root.exists():
        raise FileNotFoundError(f"Reference folder not found: {root}")

    refs: dict[str, list[tuple[RegionDescriptor, tuple[int, int]]]] = {}
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in exts:
            continue
        img = cv2.imread(str(path))
        if img is None:
            continue
        # Subfolder name is class label if nested, otherwise filename stem (e.g. apple_1.jpg -> apple)
        if path.parent != root:
            label = path.parent.name
        else:
            label = path.stem.split("_")[0]
        label = label.strip().capitalize()

        scaled, _ = resize_for_edge(img, max_dim=max_dim)
        sh, sw = scaled.shape[:2]
        desc = extractor.extract(scaled, (0, 0, sw, sh), mask=None)
        refs.setdefault(label, []).append((desc, (sw, sh)))

    if not refs:
        raise ValueError(f"No valid reference images found in {root}")
    return refs


def interactive_select_references(
    working_bgr: np.ndarray,
    extractor: ClassicalDescriptorExtractor,
) -> dict[str, list[tuple[RegionDescriptor, tuple[int, int]]]]:
    """Let user draw 1 bounding box per new product directly on the input image."""
    refs: dict[str, list[tuple[RegionDescriptor, tuple[int, int]]]] = {}
    print("Interactive 1-shot selection: draw a box on the image, press ENTER/SPACE, then type class name.")
    while True:
        roi = cv2.selectROI("Select 1 Exemplar Box (ESC when done)", working_bgr, fromCenter=False, showCrosshair=True)
        x, y, w, h = [int(v) for v in roi]
        if w <= 5 or h <= 5:
            break
        label = input("Enter label for selected object (e.g., Apple or Orange): ").strip() or f"Class_{len(refs)+1}"
        desc = extractor.extract(working_bgr, (x, y, x + w, y + h), mask=None)
        refs.setdefault(label, []).append((desc, (w, h)))
        more = input("Add another exemplar? [y/N]: ").strip().lower()
        if more != "y":
            break
    cv2.destroyAllWindows()
    return refs


def find_objects(
    image_bgr: np.ndarray,
    cfg: dict[str, Any],
    refs_dir: Optional[str | Path] = None,
    select_refs: bool = False,
    mode: str = "auto",
    num_classes: Optional[int] = None,
    class_names: Optional[list[str]] = None,
) -> tuple[list[DetectedObject], np.ndarray, dict[str, Any]]:
    """Run full classical search + description + matching pipeline."""
    t0 = time.perf_counter()
    max_dim = int(cfg.get("image", {}).get("max_dim", 960))
    working, scale = resize_for_edge(image_bgr, max_dim=max_dim)

    searcher = ClassicalProposalSearcher(**cfg.get("proposals", {}))
    extractor = ClassicalDescriptorExtractor()

    desc_cfg = cfg.get("descriptors", {})
    match_cfg = cfg.get("matcher", {})
    matcher = ClassicalObjectMatcher(
        extractor=extractor,
        color_weight=desc_cfg.get("color_weight", 0.65),
        shape_weight=desc_cfg.get("shape_weight", 0.15),
        texture_weight=desc_cfg.get("texture_weight", 0.20),
        min_exemplar_similarity=match_cfg.get("min_exemplar_similarity", 0.62),
        min_cluster_similarity=match_cfg.get("min_cluster_similarity", 0.68),
        nms_iou_threshold=match_cfg.get("nms_iou_threshold", 0.35),
        sliding_scales=tuple(match_cfg.get("sliding_scales", [0.75, 1.0, 1.3])),
        sliding_stride_frac=match_cfg.get("sliding_stride_frac", 0.25),
    )

    refs = None
    if select_refs:
        refs = interactive_select_references(working, extractor)
    elif refs_dir is not None:
        refs = load_reference_folder(refs_dir, extractor)

    t_search_0 = time.perf_counter()
    proposals, fg_mask = searcher.search(working)
    t_search_1 = time.perf_counter()

    if refs is not None and (mode in ("refs", "sliding", "auto")):
        detections_work = matcher.match_with_references(
            working,
            proposals,
            refs,
            fg_mask=fg_mask,
            use_sliding=(mode == "sliding"),
        )
        effective_mode = "sliding_refs" if mode == "sliding" else "one_shot_refs"
    else:
        detections_work = matcher.match_unsupervised_clusters(
            working,
            proposals,
            num_classes=num_classes,
            class_names=class_names,
        )
        effective_mode = "unsupervised_cluster"

    t_end = time.perf_counter()

    # Map detections back to original full image resolution
    inv_scale = 1.0 / scale
    detections_orig: list[DetectedObject] = []
    for d in detections_work:
        x1, y1, x2, y2 = d.bbox
        ox1, oy1 = int(round(x1 * inv_scale)), int(round(y1 * inv_scale))
        ox2, oy2 = int(round(x2 * inv_scale)), int(round(y2 * inv_scale))
        detections_orig.append(
            DetectedObject(
                bbox=(ox1, oy1, ox2, oy2),
                label=d.label,
                score=round(d.score, 3),
                area_px=round(d.area_px * inv_scale * inv_scale, 1),
                center_px=(d.center_px[0] * inv_scale, d.center_px[1] * inv_scale),
            )
        )

    total_ms = (t_end - t0) * 1000.0
    annotated = draw_detections(image_bgr, detections_orig, latency_ms=total_ms)
    stats = {
        "mode": effective_mode,
        "input_resolution": f"{image_bgr.shape[1]}x{image_bgr.shape[0]}",
        "working_resolution": f"{working.shape[1]}x{working.shape[0]}",
        "proposals_found": len(proposals),
        "detections_kept": len(detections_orig),
        "proposal_search_ms": round((t_search_1 - t_search_0) * 1000.0, 2),
        "match_and_nms_ms": round((t_end - t_search_1) * 1000.0, 2),
        "total_latency_ms": round(total_ms, 2),
    }
    return detections_orig, annotated, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Guardex AI Task 2 - Classical Zero-Detector Object Finder")
    parser.add_argument("--image", required=True, help="Path to input photo.")
    parser.add_argument("--config", default="config/config.yaml", help="Path to YAML config.")
    parser.add_argument("--refs", default=None, help="Optional directory of 1-shot reference crops.")
    parser.add_argument("--select-refs", action="store_true", help="Interactively click/drag 1 exemplar box per class.")
    parser.add_argument("--mode", choices=["auto", "refs", "sliding"], default="auto", help="Matching mode.")
    parser.add_argument("--num-classes", type=int, default=None, help="Optional expected number of classes in auto mode.")
    parser.add_argument("--names", default=None, help="Comma-separated class names for auto clusters (e.g. Apple,Orange).")
    parser.add_argument("--save", default="outputs/output_marked.jpg", help="Output annotated image path.")
    parser.add_argument("--save-json", default="outputs/detections.json", help="Output detections JSON path.")
    parser.add_argument("--show", action="store_true", help="Show result window.")
    args = parser.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise FileNotFoundError(f"Could not read input image: {args.image}")

    cfg = load_config(args.config)
    names = [s.strip() for s in args.names.split(",")] if args.names else None

    detections, annotated, stats = find_objects(
        image_bgr=img,
        cfg=cfg,
        refs_dir=args.refs,
        select_refs=args.select_refs,
        mode=args.mode,
        num_classes=args.num_classes,
        class_names=names,
    )

    out_img = Path(args.save)
    out_img.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_img), annotated)

    out_json = Path(args.save_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stats": stats,
        "detections": [
            {
                "label": d.label,
                "score": d.score,
                "bbox_xyxy": list(d.bbox),
                "center_px": [round(d.center_px[0], 1), round(d.center_px[1], 1)],
            }
            for d in detections
        ],
    }
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(json.dumps(payload, indent=2))
    if args.show:
        cv2.imshow("Guardex Task 2 - Classical Object Finder", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
