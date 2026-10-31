"""
Lightweight scene-restoration preprocessing (the SPECTRUM 'enhancement' stage),
distilled from the existing process_video.py SceneRestorationModule so the live
path has no heavy dependencies. Improves detection on hazy / low-contrast /
camouflaged scenes before it hits the detector.
"""
from __future__ import annotations

import cv2
import numpy as np


def enhance_frame(image: np.ndarray) -> np.ndarray:
    """CLAHE contrast restoration + mild decamouflage saturation boost."""
    if image is None or image.size == 0:
        return image

    # CLAHE on the L channel (fog / low-contrast restoration).
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    enhanced = cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)

    # Gentle saturation lift helps reveal camouflaged targets without
    # over-saturating the whole scene.
    hsv = cv2.cvtColor(enhanced, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = cv2.split(hsv)
    s = np.clip(s * 1.25, 0, 255)
    hsv = cv2.merge([h, s, v]).astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
