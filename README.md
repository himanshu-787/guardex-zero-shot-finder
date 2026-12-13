# Guardex AI — Task 2: Classical Object Finder (No Pre-Trained Detector)

A lightweight, pure classical computer vision pipeline (OpenCV + NumPy + SciPy) that searches an image for unseen products, describes each candidate region, and matches/labels every instance—**with zero YOLO, SSD, Faster R-CNN, DETR, SAM, Grounding DINO, OWL-ViT, VLMs, or any pre-trained neural detector**.

---

## How It Works

1. **Image Search (`src/proposals.py`)**
   - Estimates background statistics from image border strips in **CIE LAB** (`median` + `MAD`, down-weighting luminance `L` relative to chrominance `a*, b*` so cast shadows do not merge with objects).
   - Combines Otsu-thresholded LAB Mahalanobis saliency with closed Canny edge boundaries and fills interior highlights.
   - Splits touching objects using Euclidean Distance Transform + internal Sobel seam suppression + marker-controlled `cv2.watershed`.

2. **Region Description (`src/descriptors.py`)**
   - **Color**: Hellinger-normalized (`sqrt(hist)`) 16-bin LAB `a*`, `b*` + circularly smoothed saturation-gated HSV `Hue` histograms (so dot-product equals Bhattacharyya similarity and red hue wraps cleanly across `0/179`).
   - **Shape**: Aspect ratio, solidity, circularity, and log-Hu moments.
   - **Texture**: 2×2×8 spatial gradient orientation histogram (`mini-HOG` on `32×32` patch).

3. **Matching & Decision (`src/matcher.py`)**
   - **1-Shot Exemplar Mode (`--mode refs` or `--select-refs`)**: Matches every candidate region (and optionally a foreground-gated multi-scale sliding-window pyramid `--mode sliding`) against just 1 cropped exemplar per new product using weighted cosine/Bhattacharyya similarity + threshold + IoU Non-Maximum Suppression (NMS).
   - **Zero-Label Unsupervised Mode (`--mode auto`)**: Automatically discovers distinct product groups in a single image via deterministic cosine K-Means + Silhouette selection (`k=1..4`) and rejects outlier background clutter.

---

## Quick Start

```bash
pip install -r requirements.txt
pytest -v
```

### Run on Your Own Photo (Recommended for Form Upload)

1. Take one photo containing 4–5 apples and 4–5 oranges (or bottles/cartons) on a reasonably uncluttered surface (`data/my_photo.jpg`).
2. **Option A — 1-click exemplar labeling** (draw 1 box on one apple and 1 box on one orange, press ENTER):

```bash
python -m src.main --image data/my_photo.jpg --select-refs --save outputs/my_output.jpg --show
```

3. **Option B — Using reference crops** (`data/refs/apple.jpg`, `data/refs/orange.jpg`):

```bash
python -m src.main --image data/my_photo.jpg --refs data/refs --mode refs --save outputs/my_output.jpg
```

4. **Option C — Zero-label automatic clustering** (optional custom names):

```bash
python -m src.main --image data/my_photo.jpg --mode auto --num-classes 2 --names Apple,Orange --save outputs/my_output.jpg
```

---

## Verification on Controlled Tabletop Fixture (`data/sample_apples_oranges.jpg`)

> Note: `scripts/generate_sample_scene.py` creates a controlled 1280×860 fixture (5 shaded apples + 5 oranges including a touching pair) for repeatable unit/integration testing. Capture a real photo for final form upload.

| Mode | Result | Working Resolution | Latency (CPU) |
|---|---|---|---:|
| `--mode refs` (1-shot exemplars) | 10/10 matched (`5 Apple`, `5 Orange`) | `960 × 645` | ~153 ms total (`~32 ms` search + `~5 ms` match) |
| `--mode auto` (zero labels) | 10/10 clustered (`5 Product_A`, `5 Product_B`) | `960 × 645` | ~153 ms total |
