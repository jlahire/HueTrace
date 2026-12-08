import numpy as np
import cv2
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = None
try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

BASE_DPI = 150
PAGES = {
    "half-letter": (5.5, 8.5),
    "letter": (8.5, 11.0),
    "a4": (8.27, 11.69),
    "a5": (5.83, 8.27),
}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"}


def strip_bars(a):
    g = a[:, :, :3].mean(2)

    def flat(rows):
        return (rows.std(1) < 4) & ((rows.mean(1) < 20) | (rows.mean(1) > 235))

    ys, xs = np.nonzero(~flat(g))[0], np.nonzero(~flat(g.T))[0]
    if len(ys) < 16 or len(xs) < 16:
        return a
    return a[ys[0]:ys[-1] + 1, xs[0]:xs[-1] + 1]


def load_image(path):
    a = strip_bars(np.array(ImageOps.exif_transpose(Image.open(path)).convert("RGBA")))
    rgb, alpha = a[:, :, :3].copy(), a[:, :, 3]
    if (alpha < 250).mean() <= 0.02:
        return rgb, None
    rgb[alpha < 128] = 255
    return rgb, alpha


def prep(img, cfg):
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    L = lab[:, :, 0]
    grain = cv2.Laplacian(cv2.GaussianBlur(L, (3, 3), 0), cv2.CV_32F).var()
    dark = L.mean() < 105 or np.percentile(L, 95) < 190
    if cfg.get("denoise", grain > 120 or dark):
        img = cv2.fastNlMeansDenoisingColored(img, None, 7, 7, 7, 21)
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    if cfg.get("clahe", dark):
        lab[:, :, 0] = cv2.createCLAHE(2.0, (8, 8)).apply(lab[:, :, 0])
        img = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    return img


def strokes(on, strength, wmin, wmax):
    out = np.zeros(on.shape, np.uint8)
    bands = [0, .25, .5, .75, 1.01]
    for i, wd in enumerate(np.linspace(wmin, wmax, 4)):
        m = (on & (strength >= bands[i]) & (strength < bands[i + 1])).astype(np.uint8) * 255
        r = int(round(wd))
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r)) if r > 1 else np.ones((1, 1), np.uint8)
        out = np.maximum(out, cv2.dilate(m, k))
    return out


def remove_small(b, min_len):
    n, lab, st, _ = cv2.connectedComponentsWithStats(b.astype(np.uint8), 8)
    keep = np.zeros(n, bool)
    keep[1:] = np.maximum(st[1:, 2], st[1:, 3]) >= min_len
    return keep[lab]


def crop(rgb, alpha, y0, y1, x0, x1):
    return rgb[y0:y1, x0:x1], (alpha[y0:y1, x0:x1] if alpha is not None else None)


def autotrim(rgb, alpha, tracer, cfg):
    h, w = rgb.shape[:2]
    f = 900 / max(h, w)
    ink = tracer(rgb, alpha, max(8, int(w * f)), max(8, int(h * f)), cfg)
    ys, xs = np.nonzero(ink > 0.3)
    if not len(ys):
        return rgb, alpha
    y0, y1 = np.percentile(ys, [0.4, 99.6])
    x0, x1 = np.percentile(xs, [0.4, 99.6])
    pad = 0.02 * max(h, w) * f
    y0, x0 = max(0, int((y0 - pad) / f)), max(0, int((x0 - pad) / f))
    y1, x1 = min(h, int((y1 + pad) / f)), min(w, int((x1 + pad) / f))
    if y1 - y0 <= 16 or x1 - x0 <= 16:
        return rgb, alpha
    return crop(rgb, alpha, y0, y1, x0, x1)


def render(path, tracer, cfg=None, page="half-letter", dpi=300, orientation="portrait",
           margin_in=0.15, white=False):
    cfg = dict(cfg or {})
    rgb, alpha = load_image(path)
    pw_in, ph_in = PAGES[page]
    h0, w0 = rgb.shape[:2]
    if orientation == "landscape" or (orientation == "auto" and w0 > h0):
        pw_in, ph_in = ph_in, pw_in
    PW, PH = int(round(pw_in * BASE_DPI)), int(round(ph_in * BASE_DPI))
    M = int(round(margin_in * BASE_DPI))

    if "crop" in cfg:
        x0, y0, x1, y1 = cfg["crop"]
        rgb, alpha = crop(rgb, alpha, int(y0 * h0), int(y1 * h0), int(x0 * w0), int(x1 * w0))
    elif cfg.get("trim", True):
        rgb, alpha = autotrim(rgb, alpha, tracer, cfg)

    h, w = rgb.shape[:2]
    s = min((PW - 2 * M) / w, (PH - 2 * M) / h)
    dw, dh = max(1, int(w * s)), max(1, int(h * s))
    k = cfg.get("res", 1.5)
    ink = tracer(rgb, alpha, int(dw * k), int(dh * k), cfg)
    lines = cv2.resize(ink.astype(np.float32), (dw, dh), interpolation=cv2.INTER_AREA)
    lines = np.clip(lines * cfg.get("gain", 1.8), 0, 1)
    if cfg.get("weight", 1):
        bold = cv2.dilate((lines > 0.55).astype(np.float32), np.ones((2, 2), np.uint8))
        lines = np.maximum(lines, bold * 0.9)

    canvas = np.zeros((PH, PW), np.float32)
    x0 = (PW - dw) // 2
    y0 = max(M, int(0.33 * PH - dh / 2)) if dh < 0.62 * PH else (PH - dh) // 2
    canvas[y0:y0 + dh, x0:x0 + dw] = lines

    if dpi != BASE_DPI:
        size = (int(round(pw_in * dpi)), int(round(ph_in * dpi)))
        canvas = cv2.resize(canvas, size, interpolation=cv2.INTER_CUBIC)
        if dpi > BASE_DPI:
            canvas = np.clip((canvas - 0.15) / 0.6, 0, 1)
    a8 = (np.clip(canvas, 0, 1) * 255).astype(np.uint8)
    if white:
        return Image.fromarray(255 - a8, "L")
    out = np.zeros(a8.shape + (4,), np.uint8)
    out[:, :, 3] = a8
    return Image.fromarray(out, "RGBA")
