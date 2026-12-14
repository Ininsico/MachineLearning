"""Generate the sample garments shipped in assets/garments/. Run once."""

import os

import cv2
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "garments")
os.makedirs(OUT, exist_ok=True)

# Flat background colour of the sample photos. The matting backend recognises it
# as a plain studio background, so the samples go through the same path a real
# product photo would.
BG = 252


def shade(canvas, mask, base, drop=0.42):
    """Vertical gradient + slight noise so the cloth reads as fabric.

    ``drop`` is the brightness range from the top to the bottom of the garment
    (relative to ``base``), and the fixed noise seed keeps the samples
    reproducible run to run.
    """
    h, w = canvas.shape[:2]
    # 1.0 +/- drop/2 down the image, broadcast over the width.
    grad = np.linspace(1.0 + drop * 0.5, 1.0 - drop * 0.5, h, dtype=np.float32)[:, None]
    tinted = np.clip(np.array(base, np.float32)[None, None, :] * grad[:, :, None], 0, 255)
    noise = np.random.default_rng(3).normal(0, 3.0, (h, w, 1)).astype(np.float32)
    tinted = np.clip(tinted + noise, 0, 255).astype(np.uint8)
    canvas[mask > 0] = tinted[mask > 0]
    return canvas


def shirt(w=560, h=700, base=(110, 62, 28)):
    """Draw a t-shirt silhouette; returns the BGR canvas and its mask."""
    canvas = np.full((h, w, 3), BG, np.uint8)
    mask = np.zeros((h, w), np.uint8)
    # Body + sleeves as one polygon: neck at the top, sleeves out to the sides,
    # straight sides down to the hem.
    poly = np.array([
        [214, 150], [346, 150], [432, 186], [536, 226], [536, 372], [438, 360],
        [446, 690], [114, 690], [122, 360], [24, 372], [24, 226], [128, 186],
    ], np.int32)
    cv2.fillPoly(mask, [poly], 255, cv2.LINE_AA)
    # Punch the neck opening out of the mask, then outline it on the colour image.
    cv2.ellipse(mask, (280, 152), (66, 34), 0, 0, 360, 0, -1, cv2.LINE_AA)
    shade(canvas, mask, base)
    cv2.ellipse(canvas, (280, 152), (66, 34), 0, 0, 360, (BG, BG, BG), 3, cv2.LINE_AA)
    # A single darker line reads as a side seam.
    cv2.line(canvas, (222, 320), (232, 690), tuple(int(c * 0.8) for c in base), 3, cv2.LINE_AA)
    return canvas, mask


def jeans(w=440, h=820, base=(128, 78, 42)):
    """Draw a pair of jeans (waist block plus two legs); canvas and mask."""
    canvas = np.full((h, w, 3), BG, np.uint8)
    mask = np.zeros((h, w), np.uint8)
    # Waist/hip block and the two legs, leaving a gap between them.
    cv2.rectangle(mask, (62, 40), (378, 300), 255, -1)
    cv2.rectangle(mask, (62, 300), (208, 780), 255, -1)
    cv2.rectangle(mask, (232, 300), (378, 780), 255, -1)
    shade(canvas, mask, base)
    # Cut the crotch gap back out of the painted colour, add a belt line and a button.
    cv2.rectangle(canvas, (206, 300), (234, 404), (BG, BG, BG), -1)
    cv2.line(canvas, (62, 292), (378, 292), tuple(int(min(255, c * 1.3)) for c in base), 4, cv2.LINE_AA)
    cv2.circle(canvas, (220, 74), 9, (200, 200, 205), -1, cv2.LINE_AA)
    return canvas, mask


def dress(w=600, h=900, base=(150, 42, 96)):
    """Draw a flared dress with a floral-ish dot pattern; canvas and mask."""
    canvas = np.full((h, w, 3), BG, np.uint8)
    mask = np.zeros((h, w), np.uint8)
    # Bodice narrowing at the waist and flaring out to a wide hem.
    poly = np.array([
        [232, 96], [368, 96], [400, 150], [438, 300], [512, 858],
        [88, 858], [162, 300], [200, 150],
    ], np.int32)
    cv2.fillPoly(mask, [poly], 255, cv2.LINE_AA)
    cv2.ellipse(mask, (300, 98), (58, 26), 0, 0, 360, 0, -1, cv2.LINE_AA)
    shade(canvas, mask, base, drop=0.3)
    cv2.ellipse(canvas, (300, 98), (58, 26), 0, 0, 360, (BG, BG, BG), 3, cv2.LINE_AA)
    # Dots are only painted where the mask is set, so the pattern follows the
    # silhouette instead of spilling onto the background.
    rng = np.random.default_rng(11)
    for _ in range(90):
        x = int(rng.integers(120, 480))
        y = int(rng.integers(180, 850))
        if mask[y, x]:
            cv2.circle(canvas, (x, y), int(rng.integers(3, 7)), (235, 235, 245), -1, cv2.LINE_AA)
    return canvas, mask


# Rendered once at import time: name -> (BGR canvas, mask).
SAMPLES = {
    "tshirt-navy.png": shirt(),
    "jeans-blue.png": jeans(),
    "dress-floral.png": dress(),
}


def main() -> int:
    """Write every sample as a BGRA PNG and print a one-line summary each."""
    for name, (image, mask) in SAMPLES.items():
        path = os.path.join(OUT, name)
        rgba = cv2.cvtColor(image, cv2.COLOR_BGR2BGRA)
        # The mask becomes the alpha channel, which is what makes the sample
        # usable as a garment without running matting on it.
        rgba[:, :, 3] = mask
        ok, buf = cv2.imencode(".png", rgba)
        if not ok:
            print(f"failed to encode {name}")
            return 1
        buf.tofile(path)
        cover = 100.0 * (mask > 64).mean()
        print(f"{name:22} {image.shape[1]}x{image.shape[0]}  opaque={cover:5.1f}%  -> {path}")
    print(f"\n{len(SAMPLES)} sample garments written to {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
