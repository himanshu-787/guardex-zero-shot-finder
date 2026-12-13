# Task 2 — Google Form Written Answer Guides

## 1. "Task 2 – Your approach (short)"
*(How your method finds the objects, in a few lines.)*

- **Key technical points from the code**:
  1. **Search**: I normalize the image to `960px` max side and build a foreground proposal map from border-estimated CIE LAB chrominance distance (`a*, b*` weighted higher than `L` to suppress shadows) fused with closed Canny boundaries, then run Euclidean distance transform + Sobel-seam watershed to separate touching items.
  2. **Describe**: Each candidate region (and any 1-shot reference crop) is described by a compact classical vector combining Hellinger-normalized LAB `a*/b*` + circular HSV Hue histograms (color), solidity/circularity/aspect/log-Hu moments (shape), and a 2×2×8 gradient orientation histogram (texture).
  3. **Match**: Using weighted cosine/Bhattacharyya similarity, candidates are either matched against 1-shot exemplars (with optional foreground-gated sliding-window search) or automatically grouped by cosine K-Means + Silhouette scoring when zero labels exist, followed by threshold filtering and IoU NMS.

---

## 2. "Task 2 – In your own words: what was this task about, and how did you think about it?"
*(Talking points to write in your own natural words.)*

- **Core problem**: On a real factory line, you often can't wait weeks to collect hundreds of labeled images and train/deploy a heavy neural detector every time a new SKU arrives. You need a fast way to spot and distinguish objects immediately on CPU/edge hardware.
- **Why searching + describing + matching beats brittle color thresholding**: Pure RGB thresholding fails as soon as lighting or shadows change, and raw contours merge touching items into one blob. Switching to LAB chrominance (`a*, b*`) + circular Hue handles shading and highlights on curved objects; adding watershed splitting separates touching neighbors; and pairing color with simple shape and edge-gradient descriptors keeps the representation fast (`< 160 ms` single-shot on CPU, no weights to load) and easy to adapt to new products from just one cropped example—or even cluster them automatically without labels.
