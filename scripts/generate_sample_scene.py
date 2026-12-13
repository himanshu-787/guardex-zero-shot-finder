"""Generate a controlled tabletop verification photo (5 apples + 5 oranges) & 1-shot refs.

NOTE: Strictly a controlled test fixture for offline verification. For final Google Form
submission, run `src.main` on your own real smartphone photo of 4-5 apples and 4-5 oranges.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def _draw_shaded_fruit(
    canvas: np.ndarray,
    center: tuple[int, int],
    radius: int,
    base_bgr: tuple[int, int, int],
    is_apple: bool,
    rng: np.random.Generator,
) -> None:
    cx, cy = center
    h, w = canvas.shape[:2]

    # Soft directional cast shadow (bottom-right)
    shadow_layer = canvas.copy()
    cv2.ellipse(shadow_layer, (cx + 12, cy + 14), (int(radius * 1.02), int(radius * 0.90)), 10, 0, 360, (55, 50, 45), -1)
    canvas[:] = cv2.addWeighted(shadow_layer, 0.35, canvas, 0.65, 0)

    # Bounding patch for 3D spherical shading + subtle surface texture
    pad = radius + 6
    x1, y1 = max(0, cx - pad), max(0, cy - pad)
    x2, y2 = min(w, cx + pad), min(h, cy + pad)
    yy, xx = np.mgrid[y1:y2, x1:x2]
    dx = (xx - cx) / float(radius)
    dy = (yy - cy) / float(radius)
    if is_apple:
        # Slightly pinched top/bottom apple silhouette
        r2 = (dx / 1.03) ** 2 + (dy / 0.96) ** 2
    else:
        r2 = dx ** 2 + dy ** 2

    inside = r2 <= 1.0
    nz = np.sqrt(np.maximum(0.0, 1.0 - r2))
    # Light from top-left (-0.45, -0.55, 0.70)
    lambert = np.clip(-0.45 * dx - 0.55 * dy + 0.70 * nz, 0.28, 1.15)
    spec = np.clip((-0.35 * dx - 0.45 * dy + 0.82 * nz), 0.0, 1.0) ** 24

    patch = canvas[y1:y2, x1:x2].astype(np.float32)
    base = np.array(base_bgr, dtype=np.float32)

    # Fine peel pores for oranges vs faint vertical streaks for apples
    if is_apple:
        tex = 1.0 + 0.05 * np.sin(dx * 16.0) + rng.normal(0.0, 0.02, size=dx.shape)
    else:
        tex = 1.0 + rng.normal(0.0, 0.045, size=dx.shape)

    shaded = base[None, None, :] * lambert[:, :, None] * tex[:, :, None] + spec[:, :, None] * 115.0
    patch[inside] = np.clip(shaded[inside], 0, 255)
    canvas[y1:y2, x1:x2] = patch.astype(np.uint8)

    # Small stem / dimple on top
    if is_apple:
        cv2.line(canvas, (cx, cy - int(radius * 0.72)), (cx + 4, cy - int(radius * 1.02)), (35, 55, 70), 4, cv2.LINE_AA)
    else:
        cv2.circle(canvas, (cx, cy - int(radius * 0.70)), 3, (35, 75, 50), -1)


def generate_scene(out_dir: str | Path = "data") -> tuple[Path, Path, Path]:
    out = Path(out_dir)
    refs = out / "refs"
    out.mkdir(parents=True, exist_ok=True)
    refs.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(2026)
    w, h = 1280, 860

    # Neutral light wood-grain tabletop background
    bg = np.full((h, w, 3), (175, 192, 206), dtype=np.float32)
    y_grad = np.linspace(-10, 10, h)[:, None, None]
    grain = np.sin(np.linspace(0, 38, h))[:, None, None] * 4.5 + rng.normal(0.0, 3.0, size=(h, w, 1))
    canvas = np.clip(bg + y_grad + grain, 0, 255).astype(np.uint8)

    # 5 Apples (deep red variants) and 5 Oranges (vibrant orange variants), including a touching pair
    apples = [
        ((230, 220), 64, (42, 42, 185)),
        ((515, 195), 60, (38, 48, 172)),
        ((370, 440), 66, (45, 36, 195)),  # Touches orange at (505, 445)
        ((960, 230), 62, (40, 45, 180)),
        ((830, 625), 65, (48, 40, 188)),
    ]
    oranges = [
        ((505, 445), 64, (32, 132, 240)),  # Touches apple at (370, 440)
        ((210, 635), 62, (28, 125, 232)),
        ((745, 225), 60, (36, 138, 245)),
        ((560, 660), 65, (30, 128, 236)),
        ((1050, 560), 63, (35, 135, 242)),
    ]

    for pos, rad, col in apples:
        _draw_shaded_fruit(canvas, pos, rad, col, is_apple=True, rng=rng)
    for pos, rad, col in oranges:
        _draw_shaded_fruit(canvas, pos, rad, col, is_apple=False, rng=rng)

    img_path = out / "sample_apples_oranges.jpg"
    cv2.imwrite(str(img_path), canvas)

    # Generate separate 1-shot exemplar patches under slightly different brightness
    apple_ref = np.full((170, 170, 3), (185, 198, 210), dtype=np.uint8)
    _draw_shaded_fruit(apple_ref, (85, 88), 58, (44, 40, 182), is_apple=True, rng=rng)
    apple_ref_path = refs / "apple.jpg"
    cv2.imwrite(str(apple_ref_path), apple_ref)

    orange_ref = np.full((170, 170, 3), (185, 198, 210), dtype=np.uint8)
    _draw_shaded_fruit(orange_ref, (85, 88), 58, (32, 130, 238), is_apple=False, rng=rng)
    orange_ref_path = refs / "orange.jpg"
    cv2.imwrite(str(orange_ref_path), orange_ref)

    return img_path, apple_ref_path, orange_ref_path


if __name__ == "__main__":
    p, ra, ro = generate_scene()
    print(f"Generated {p}, refs: {ra}, {ro}")
