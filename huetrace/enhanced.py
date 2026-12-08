import numpy as np
import cv2
from PIL import Image

from . import device
from .core import prep, remove_small
from .models import fetch

LINE_URL = "https://huggingface.co/rocca/informative-drawings-line-art-onnx/resolve/main/model.onnx"
LINE_SHA = "1fef40b8f7126d827e30fbebccf95ae9b0b391795df926bf9366a821bad4f498"

_line = None
_seg = None


def line_model(rgb):
    global _line
    if _line is None:
        _line = device.session(fetch("line_art.onnx", LINE_URL, LINE_SHA))
    h, w = rgb.shape[:2]
    x = np.full(((h + 7) // 8 * 8, (w + 7) // 8 * 8, 3), 255, np.uint8)
    x[:h, :w] = rgb
    y = _line.run(None, {"input": (x.astype(np.float32) / 255).transpose(2, 0, 1)[None]})[0][0, 0]
    return 1 - np.clip(y[:h, :w], 0, 1)


def subject_mask(rgb):
    global _seg
    from rembg import remove
    if _seg is None:
        _seg = device.rembg_session("isnet-general-use")
    h, w = rgb.shape[:2]
    f = 1024 / max(h, w)
    small = cv2.resize(rgb, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
    return np.array(remove(Image.fromarray(small), session=_seg, only_mask=True).convert("L"))


def ink_map(rgb, alpha, mw, mh, cfg):
    img = prep(cv2.resize(rgb, (mw, mh), interpolation=cv2.INTER_AREA), cfg)
    d = line_model(img)
    b = max(3, mw // 200)
    d[:b] = 0
    d[-b:] = 0
    d[:, :b] = 0
    d[:, -b:] = 0

    if alpha is not None:
        m = cv2.resize(alpha, (mw, mh), interpolation=cv2.INTER_AREA)
    else:
        m = cv2.resize(subject_mask(rgb), (mw, mh), interpolation=cv2.INTER_LINEAR)
    near = cv2.dilate((m > cfg.get("mask_thr", 60)).astype(np.uint8), np.ones((13, 13), np.uint8)) > 0

    t_s, t_b = cfg.get("t_subj", 0.22), cfg.get("t_bg", 0.36)
    busy = cv2.blur((d > t_b).astype(np.float32), (31, 31)) > cfg.get("busy", 0.42)
    soft = np.clip((d - np.where(near, t_s, t_b)) / 0.25, 0, 1)
    dense = cv2.blur((d > t_s).astype(np.float32), (21, 21))
    soft[near & (dense > cfg.get("hatch", 0.38))] *= cfg.get("hatch_keep", 0.3)
    if alpha is not None or cfg.get("bg", "none") == "none":
        soft[~near] = 0
    else:
        soft[busy & ~near] *= cfg.get("busy_keep", 0.0)

    on = soft > 0.2
    n = cfg.get("min_len", 12)
    keep = remove_small(on, n) & (near | remove_small(on, int(n * cfg.get("bg_len", 2.5))))
    keep = cv2.dilate(keep.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return np.clip(soft * keep * 1.6, 0, 1)
