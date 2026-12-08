import argparse
import json
import os
import sys
import time
from pathlib import Path

from PIL import Image

from . import __version__, device
from .core import IMAGE_EXTS, PAGES, render


def find_images(paths):
    for p in map(Path, paths):
        if p.is_dir():
            yield from sorted(q for q in p.rglob("*") if q.suffix.lower() in IMAGE_EXTS)
        elif p.suffix.lower() in IMAGE_EXTS:
            yield p
        else:
            print(f"skipping {p}", file=sys.stderr)


def need(ap, mods, extra):
    try:
        for m in mods:
            __import__(m)
    except ImportError as e:
        ap.error(f"{extra} needs {e.name}, see requirements.txt")


def to_pdf(pages, dest, dpi):
    flat = []
    for p in pages:
        if p.mode == "RGBA":
            bg = Image.new("RGB", p.size, "white")
            bg.paste((0, 0, 0), mask=p.getchannel("A"))
            p = bg
        flat.append(p.convert("RGB"))
    flat[0].save(dest, save_all=True, append_images=flat[1:], resolution=dpi)


def parser(prog):
    ap = argparse.ArgumentParser(prog=prog, description="HueTrace: turn photos into coloring pages")
    ap.add_argument("--raw", nargs="+", action="extend", default=[], metavar="PATH",
                    help="photos or folders of photos")
    ap.add_argument("inputs", nargs="*", help=argparse.SUPPRESS)
    ap.add_argument("--out", "-o", default="coloring_pages", metavar="PATH")
    ap.add_argument("--mode", "-m", choices=["classic", "enhanced"], default="classic")
    hw = ap.add_mutually_exclusive_group()
    hw.add_argument("--device", choices=["cpu", "gpu", "npu", "auto"], default="cpu")
    for name in ("cpu", "gpu", "npu"):
        hw.add_argument(f"--{name.upper()}", f"--{name}", f"-{name.upper()}", dest="device",
                        action="store_const", const=name, help=f"run models on the {name.upper()}")
    ap.add_argument("--background", choices=["none", "keep"], default="none", help="enhanced mode only")
    ap.add_argument("--detail", type=float, default=0.5, help="classic mode, 0..1")
    ap.add_argument("--page", choices=sorted(PAGES), default="half-letter")
    ap.add_argument("--orientation", choices=["portrait", "landscape", "auto"], default="portrait")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--white", action="store_true", help="white background instead of transparent")
    ap.add_argument("--pdf", metavar="FILE", help="also save every page into one PDF")
    ap.add_argument("--config", metavar="JSON", help="per-photo settings")
    ap.add_argument("--verbose", "-v", action="store_true")
    ap.add_argument("--devices", action="store_true", help="show usable hardware and exit")
    ap.add_argument("--version", action="version", version=__version__)
    return ap


def main(argv=None, prog=None):
    ap = parser(prog or os.path.basename(sys.argv[0]))
    a = ap.parse_args(argv)
    if a.devices:
        device.report()
        return 0
    sources = a.raw + a.inputs
    if not sources:
        ap.error("give photos with --raw PATH")

    device.verbose = a.verbose
    device.use(a.device)
    if a.mode == "enhanced":
        need(ap, ["onnxruntime", "rembg"], "enhanced mode")
        from .enhanced import ink_map
    else:
        from .classic import ink_map

    tweaks = json.loads(Path(a.config).read_text()) if a.config else {}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    images = list(find_images(sources))
    if not images:
        ap.error("no photos found")
    if a.verbose:
        print(f"{len(images)} photos, mode {a.mode}, device {a.device}, "
              f"{a.page} {a.orientation} @ {a.dpi} dpi -> {out}")

    pages, failed, start = [], 0, time.time()
    for i, img in enumerate(images, 1):
        cfg = {"detail": a.detail, "bg": "all" if a.background == "keep" else "none"}
        cfg.update(tweaks.get(img.stem, {}))
        tag = f"[{i}/{len(images)}] {img.name}"
        t = time.time()
        try:
            page = render(img, ink_map, cfg, page=a.page, dpi=a.dpi, orientation=a.orientation, white=a.white)
        except Exception as e:
            failed += 1
            print(f"{tag} failed: {e}", file=sys.stderr)
            if a.verbose:
                import traceback
                traceback.print_exc()
            continue
        dest = out / f"{img.stem}__coloring-page.png"
        page.save(dest, dpi=(a.dpi, a.dpi))
        if a.pdf:
            pages.append(page)
        extra = f" ({time.time() - t:.1f}s)" if a.verbose else ""
        if img.stem in tweaks and a.verbose:
            extra += f" tweaks {tweaks[img.stem]}"
        print(f"{tag} -> {dest}{extra}", flush=True)

    if a.pdf and pages:
        to_pdf(pages, a.pdf, a.dpi)
        print(f"{a.pdf} ({len(pages)} pages)")
    if a.verbose:
        print(f"done in {time.time() - start:.0f}s, {len(images) - failed} ok, {failed} failed")
    return 1 if failed and failed == len(images) else 0


if __name__ == "__main__":
    sys.exit(main())
