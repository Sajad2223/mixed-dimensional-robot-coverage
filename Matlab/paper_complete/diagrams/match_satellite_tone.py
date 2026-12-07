"""Tone-match the satellite background to deployment panels (a) and (b) of Fig. 3.

Panels (a) and (b), figures/mixed_initial_deployment.png and
figures/mixed_final_deployment.png, show figures/source/satellite_background.png
with a lighter, less saturated forest and tan lanes. Panel (c) is drawn by
MATLAB over the raw image, so it looked more colorful than (a) and (b).

This script pairs raw and rendered pixels in patches where the background shows
through (aligned by correlation, with white, gray, and black overlay pixels
masked out), fits a second-order RGB polynomial per channel, and writes
figures/source/satellite_background_matched.png with the alpha channel
unchanged. main.m draws panel (c) over that file.

Run from paper_complete/:  python3 diagrams/match_satellite_tone.py
"""
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
PATCH = 40


def load(path, mode="RGB"):
    return np.asarray(Image.open(path).convert(mode)).astype(float) / 255.0


def features(rgb):
    r, g, b = rgb.T
    return np.column_stack([np.ones_like(r), r, g, b, r * r, g * g, b * b, r * g, r * b, g * b])


def best_shift(panel, background, y0, x0, radius):
    """Shift of a background patch inside the panel with the highest correlation."""
    ref = background[y0:y0 + PATCH, x0:x0 + PATCH, 1].ravel()
    if ref.std() < 0.03:
        return None
    best = None
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            ys, xs = y0 + dy, x0 + dx
            if ys < 0 or xs < 0 or ys + PATCH > panel.shape[0] or xs + PATCH > panel.shape[1]:
                continue
            r = np.corrcoef(panel[ys:ys + PATCH, xs:xs + PATCH, 1].ravel(), ref)[0, 1]
            if best is None or r > best[0]:
                best = (r, dy, dx)
    return best


def overlay_mask(rgb):
    """Pixels covered by white mesh, gray graph, or black markers."""
    spread = rgb.max(1) - rgb.min(1)
    return (spread < 0.12) | (rgb.mean(1) < 0.12)


def main():
    background = load(FIG / "source" / "satellite_background.png", "RGBA")
    # (panel, search radius, minimum correlation). Panel (b) sits about 20 px
    # further left; its plain lanes also give the lane color, so its patches may
    # include the white dashed graph, which overlay_mask removes.
    panels = [
        (load(FIG / "mixed_initial_deployment.png"), 6, 0.97),
        (load(FIG / "mixed_final_deployment.png"), 24, 0.90),
    ]

    raw, rendered = [], []
    for panel, radius, minCorr in panels:
        for y0 in range(20, background.shape[0] - 260, PATCH // 2):
            for x0 in range(210, background.shape[1] - PATCH, PATCH // 2):
                if background[y0:y0 + PATCH, x0:x0 + PATCH, 3].min() < 1:
                    continue
                shift = best_shift(panel, background, y0, x0, radius)
                if shift is None or shift[0] < minCorr:
                    continue
                _, dy, dx = shift
                src = background[y0:y0 + PATCH, x0:x0 + PATCH, :3].reshape(-1, 3)
                dst = panel[y0 + dy:y0 + dy + PATCH, x0 + dx:x0 + dx + PATCH].reshape(-1, 3)
                keep = ~overlay_mask(dst)
                raw.append(src[keep])
                rendered.append(dst[keep])
    raw, rendered = np.vstack(raw), np.vstack(rendered)

    design = features(raw)
    coeffs, *_ = np.linalg.lstsq(design, rendered, rcond=None)
    rmse = np.sqrt(((design @ coeffs - rendered) ** 2).mean(0))
    print(f"{len(raw)} pixel pairs, RMSE per channel {np.round(rmse, 4)}")

    rgb = background[..., :3].reshape(-1, 3)
    matched = np.clip(features(rgb) @ coeffs, 0, 1)
    out = np.dstack([matched.reshape(background.shape[:2] + (3,)), background[..., 3]])
    Image.fromarray(np.round(out * 255).astype(np.uint8), "RGBA").save(
        FIG / "source" / "satellite_background_matched.png")
    print("wrote figures/source/satellite_background_matched.png")


if __name__ == "__main__":
    main()
