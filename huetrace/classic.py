import numpy as np
import cv2

from . import device
from .core import prep, strokes, remove_small


def ink_map(rgb, alpha, mw, mh, cfg):
    img = prep(cv2.resize(rgb, (mw, mh), interpolation=cv2.INTER_AREA), cfg)
    scale = max(mw, mh) / 1000.0

    sm = cv2.UMat(img) if device.opencl() else img
    for _ in range(int(cfg.get("smooth", 2))):
        sm = cv2.bilateralFilter(sm, 9, 30, 7)
    if isinstance(sm, cv2.UMat):
        sm = sm.get()
    sm = cv2.pyrMeanShiftFiltering(sm, max(4, int(8 * scale)), cfg.get("flatten", 22))

    lab = cv2.GaussianBlur(cv2.cvtColor(sm, cv2.COLOR_RGB2LAB), (0, 0), max(0.8, 1.2 * scale))
    dx = np.stack([cv2.Sobel(lab[:, :, c], cv2.CV_16S, 1, 0) for c in range(3)])
    dy = np.stack([cv2.Sobel(lab[:, :, c], cv2.CV_16S, 0, 1) for c in range(3)])
    mag = np.hypot(dx.astype(np.float32), dy.astype(np.float32))
    pick = mag.argmax(0)[None]
    gx = np.ascontiguousarray(np.take_along_axis(dx, pick, 0)[0])
    gy = np.ascontiguousarray(np.take_along_axis(dy, pick, 0)[0])
    m = np.take_along_axis(mag, pick, 0)[0]

    hi = max(40.0, float(np.percentile(m, 97 - 12 * float(cfg.get("detail", 0.5)))))
    edges = cv2.Canny(gx, gy, 0.45 * hi, hi, L2gradient=True) > 0

    if alpha is not None:
        solid = (cv2.resize(alpha, (mw, mh), interpolation=cv2.INTER_AREA) > 128).astype(np.uint8)
        edges &= cv2.erode(solid, np.ones((5, 5), np.uint8)) > 0
        rim = cv2.morphologyEx(solid, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        edges |= rim
        m = np.where(rim, m.max(), m)

    b = max(3, mw // 200)
    edges[:b] = edges[-b:] = False
    edges[:, :b] = edges[:, -b:] = False
    edges = remove_small(edges, int(cfg.get("min_len", 22 * max(1.0, scale))))

    strength = np.clip(m / (np.percentile(m[edges], 90) + 1e-6), 0, 1) if edges.any() else m
    w = max(1.0, scale)
    return strokes(edges, strength, w, w * cfg.get("line_var", 2.0)).astype(np.float32) / 255.0
