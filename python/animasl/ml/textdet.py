#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Manga / illustration text + bubble detector -> full-resolution inpaint mask.

Wraps the fine-tuned ``RFDETRSeg2XLarge`` checkpoint that ships with the koharu
app (4 classes: ``text``, ``onomatopoeia``, ``bubble``, ``panel``) and turns its
segmentation output into an 8-bit single-channel PNG at the ORIGINAL image
resolution:

    255 = "please inpaint / remove this"      0 = keep

Self-contained: runnable as a plain script, no imports from the surrounding
package.

    python textdet.py --image page.png --out-dir out/ \\
        --thresholds text=0.25,onomatopoeia=0.2,bubble=0.5,panel=0.5 \\
        --device cuda --classes text,onomatopoeia --dilate 6

Prints exactly one JSON object on stdout; all progress/diagnostics go to stderr.

Inference strategy (--mode)
---------------------------
The network has a fixed 1152 input.  Feeding it a whole 5000-8000 px dataset
page means a 6x downscale, and measurement on real images shows that destroys
small text completely::

    wm_01.jpg 5130x7350   single-pass: text=0  ono=0  bub=0
                          tiled:       text=11 ono=17 bub=7

So ``--mode auto`` (the default) runs the model as a native-resolution sliding
window whenever the image is bigger than one tile, which keeps glyphs at their
true pixel size and yields the exact-resolution masks we want anyway.
``--mode single`` reproduces the plain downscale-to-1152 behaviour.

Why the checkpoint needs a conversion step
------------------------------------------
The koharu artefact is a bare ``model.safetensors`` (tensors + metadata), while
``rfdetr``'s loader expects a pickled dict ``{"model": state_dict, "args": {...}}``
built by its training stack.  ``_ensure_torch_checkpoint`` rebuilds that envelope
once and caches it next to this package.

The checkpoint is a *fine-tune*: it changes the published ``RFDETRSeg2XLarge``
defaults (resolution 768 -> 1152, num_select 300 -> 160, num_classes 90 -> 4).
All three are overriding constructor arguments below, and the remaining
architecture knobs (patch_size 12, dec_layers 6, num_queries 300, group_detr 13,
num_windows 2) already match the published config exactly.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import sys
import time
import traceback
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")


def _guard_win32_platform() -> None:
    """Bypass Python 3.13's WMI/CIM platform.machine() hang on Windows (mikaze #2)."""
    if sys.platform != "win32" or os.environ.get("ANIMASL_NO_PLATFORM_GUARD") == "1":
        return
    try:
        import platform as _plat

        arch = (
            os.environ.get("PROCESSOR_ARCHITEW6432")
            or os.environ.get("PROCESSOR_ARCHITECTURE")
            or "AMD64"
        )
        if hasattr(_plat, "_wmi_query"):
            def _no_wmi(*_a, **_k):
                raise OSError("WMI query disabled by animasl platform guard")

            _plat._wmi_query = _no_wmi  # type: ignore[attr-defined]
        _orig_machine = _plat.machine
        _plat.machine = lambda: arch or _orig_machine()
    except Exception:
        pass


_guard_win32_platform()

import numpy as np
from PIL import Image, ImageDraw, ImageFile

# A 30-50 MB / 6000 px PNG is a normal dataset page; PIL's decompression-bomb
# guard and its strict truncation check both get in the way of that.
ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None


def _release_cuda(exc: BaseException | None = None) -> None:
    """Drop traceback frames, collect Python objects, then release CUDA cache."""
    if exc is not None and exc.__traceback__ is not None:
        traceback.clear_frames(exc.__traceback__)
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

# --------------------------------------------------------------------------- #
# constants
# --------------------------------------------------------------------------- #

CLASSES = ("text", "onomatopoeia", "bubble", "panel")
DEFAULT_THRESHOLDS = {"text": 0.25, "onomatopoeia": 0.2, "bubble": 0.5, "panel": 0.5}
DEFAULT_CLASSES = ("text", "onomatopoeia")

ARCH = "RFDETRSeg2XLarge"

#: Where the koharu app keeps this snapshot (used when --ckpt is not given).
KNOWN_CKPT_DIRS = (
    r"D:\Program\koharu\store\hugging-face\models"
    r"\mayocream--koharu-layout-rfdetr-seg-2xl-1152\snapshots"
    r"\aed55fdb8ca953c6bec33cf6ed6dd52a9b72bfa2",
)

#: Cache for the converted torch checkpoint: <python>/models/
CACHE_DIR = Path(__file__).resolve().parents[2] / "models"


def _log(msg: str) -> None:
    """Progress/diagnostics -> stderr, so stdout stays pure JSON."""
    print(msg, file=sys.stderr, flush=True)


def _progress(done: int, total: int, msg: str) -> None:
    """Machine-readable progress line consumed by lib/run.js."""
    print("@@PROGRESS " + json.dumps({"done": done, "total": total, "msg": msg}, ensure_ascii=False),
          file=sys.stderr, flush=True)


# --------------------------------------------------------------------------- #
# argument parsing helpers
# --------------------------------------------------------------------------- #


def parse_thresholds(spec: str) -> dict:
    """``"text=0.25,bubble=0.5"`` -> ``{"text": 0.25, "bubble": 0.5}``."""
    out = dict(DEFAULT_THRESHOLDS)
    if not spec:
        return out
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "=" not in chunk:
            raise ValueError(f"bad --thresholds entry {chunk!r}; expected name=value")
        name, _, raw = chunk.partition("=")
        name = name.strip()
        if name not in CLASSES:
            raise ValueError(f"unknown class {name!r} in --thresholds; known: {list(CLASSES)}")
        out[name] = float(raw)
    return out


def parse_classes(spec: str) -> list:
    """``"text,onomatopoeia"`` -> ``["text", "onomatopoeia"]`` (order preserved)."""
    names = [c.strip() for c in (spec or "").split(",") if c.strip()]
    if not names:
        raise ValueError("--classes resolved to an empty list")
    for n in names:
        if n not in CLASSES:
            raise ValueError(f"unknown class {n!r}; known: {list(CLASSES)}")
    return names


def resolve_ckpt(arg: str | None) -> Path:
    """Locate ``model.safetensors`` from --ckpt, $ANIMASL_RFDETR_CKPT, or defaults."""
    cands = []
    if arg:
        cands.append(Path(arg))
    env = os.environ.get("ANIMASL_RFDETR_CKPT")
    if env:
        cands.append(Path(env))
    cands.extend(Path(p) for p in KNOWN_CKPT_DIRS)

    for c in cands:
        if c.is_dir():
            st = c / "model.safetensors"
            if st.is_file():
                return st
        elif c.is_file():
            return c
    raise FileNotFoundError(
        "could not locate the RF-DETR checkpoint; pass --ckpt <model.safetensors|dir>. "
        f"Tried: {[str(c) for c in cands]}"
    )


# --------------------------------------------------------------------------- #
# checkpoint conversion (safetensors -> rfdetr's {"model","args"} envelope)
# --------------------------------------------------------------------------- #


def _ensure_torch_checkpoint(st_path: Path, cache_dir: Path) -> Path:
    """Convert the bare safetensors checkpoint into the dict rfdetr's loader wants.

    ``rfdetr.models.weights.load_pretrain_weights`` does ``torch.load()`` and reads
    ``checkpoint["model"]`` (+ optional ``checkpoint["args"]``), so a raw
    safetensors file cannot be passed straight through.  The conversion is cached
    and only redone when the safetensors file is newer.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / (st_path.stem + ".rfdetr.pt")

    try:
        if out.is_file() and out.stat().st_mtime >= st_path.stat().st_mtime and out.stat().st_size > 0:
            _log(f"[ckpt] using cached torch checkpoint {out}")
            return out
    except OSError:
        pass

    import torch
    from safetensors import safe_open

    _log(f"[ckpt] converting {st_path.name} -> {out.name} (one-off, ~10 s)")
    t0 = time.time()
    state, meta = {}, {}
    with safe_open(str(st_path), framework="pt") as f:
        meta = dict(f.metadata() or {})
        for k in f.keys():
            state[k] = f.get_tensor(k)

    # Class head carries num_classes+1 rows (background/no-object slot).
    if "class_embed.bias" not in state:
        raise RuntimeError("checkpoint has no 'class_embed.bias'; not an RF-DETR detection head")
    n_rows = int(state["class_embed.bias"].shape[0])
    num_classes = max(1, n_rows - 1)

    # num_queries * group_detr == rows of refpoint_embed.weight (300 * 13 == 3900).
    group_detr = 13
    total_q = int(state["refpoint_embed.weight"].shape[0]) if "refpoint_embed.weight" in state else 300 * 13
    num_queries = total_q // group_detr if total_q % group_detr == 0 else total_q

    class_names = None
    raw = meta.get("class_names")
    if raw:
        try:
            class_names = json.loads(raw)
        except Exception:
            class_names = None

    args = {
        "num_classes": num_classes,
        "num_queries": num_queries,
        "group_detr": group_detr,
        "resolution": int(meta.get("resolution", 1152)),
        "num_select": int(meta.get("num_select", 160)),
        "class_names": class_names,
        "format": meta.get("format", "pt"),
        # Let rfdetr's from_checkpoint()-style inference recognise the variant.
        "model_name": ARCH,
        "pretrain_weights": "rf-detr-seg-xxlarge.pt",
    }
    _log(
        f"[ckpt] meta={{{', '.join(f'{k}={meta[k]!r}' for k in sorted(meta))}}} "
        f"-> num_classes={num_classes} num_queries={num_queries} group_detr={group_detr} "
        f"resolution={args['resolution']} num_select={args['num_select']}"
    )

    tmp = out.with_suffix(out.suffix + ".tmp")
    torch.save({"model": state, "args": args}, tmp)
    os.replace(tmp, out)
    _log(f"[ckpt] wrote {out} in {time.time() - t0:.1f}s")
    return out


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #


def load_model(ckpt_pt: Path, device: str):
    """Build RFDETRSeg2XLarge with the fine-tune's overrides and load the weights."""
    import torch
    from rfdetr import RFDETRSeg2XLarge

    logging.getLogger("rfdetr").setLevel(logging.ERROR)

    _log(f"[model] constructing {ARCH} (device={device}) from {ckpt_pt.name}")
    t0 = time.time()
    model = RFDETRSeg2XLarge(
        pretrain_weights=str(ckpt_pt),
        num_classes=4,
        resolution=1152,
        num_select=160,
        device=device,
    )
    # predict() defers .to(device); do it now so the first call isn't paying for it.
    inner = getattr(model, "model", None)
    if inner is not None and getattr(inner, "model", None) is not None:
        inner.model = inner.model.to(torch.device(device))
        inner.model.eval()
    _log(f"[model] ready in {time.time() - t0:.1f}s")
    return model


# --------------------------------------------------------------------------- #
# image i/o
# --------------------------------------------------------------------------- #


def load_image_rgb(path: Path) -> Image.Image:
    """Open any PNG/JPEG the datasets throw at us and return an RGB image.

    Tolerates CMYK, palette, greyscale, 16-bit and truncated files.
    """
    with Image.open(path) as im:
        im.load()  # force the decode so a broken file fails here, not later
        mode = im.mode

        if mode in ("I;16", "I;16B", "I;16L", "I;16N", "I", "F"):
            arr = np.asarray(im)
            if arr.dtype == np.uint16 or (arr.size and float(arr.max()) > 255.0):
                mx = float(arr.max()) or 1.0
                arr = (arr.astype(np.float32) * (255.0 / mx)).clip(0, 255).astype(np.uint8)
            else:
                arr = arr.astype(np.uint8)
            return Image.fromarray(arr, mode="L").convert("RGB")

        if mode in ("RGBA", "LA") or (mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            return Image.alpha_composite(bg, rgba).convert("RGB")
        if mode != "RGB":
            im = im.convert("RGB")
        else:
            im = im.copy()
    return im


# --------------------------------------------------------------------------- #
# mask assembly
# --------------------------------------------------------------------------- #


def _resize_bool(mask_u8: np.ndarray, w: int, h: int) -> np.ndarray:
    """Bilinear up/downscale of a 0/255 mask, re-thresholded at 50 %."""
    if mask_u8.shape == (h, w):
        return mask_u8 >= 128
    resized = Image.fromarray(mask_u8, mode="L").resize((w, h), Image.BILINEAR)
    return np.asarray(resized) >= 128


def dilate_mask(mask_u8: np.ndarray, radius: int) -> np.ndarray:
    """Grow the mask by *radius* px so glyph anti-aliasing/halo is covered."""
    if radius <= 0:
        return mask_u8
    try:
        import cv2

        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        return cv2.dilate(mask_u8, k, iterations=1)
    except Exception:  # pragma: no cover - cv2 is present in our venv
        from PIL import ImageFilter

        size = 2 * radius + 1
        if size < 3:
            size = 3
        im = Image.fromarray(mask_u8, mode="L").filter(ImageFilter.MaxFilter(size))
        return np.asarray(im)


def _tile_origins(total: int, tile: int, overlap: int) -> list:
    """Start offsets covering ``total`` px with the given tile/overlap."""
    if total <= tile:
        return [0]
    stride = max(1, tile - overlap)
    pos, out = 0, []
    while True:
        pos = min(pos, max(0, total - tile))
        if not out or out[-1] != pos:
            out.append(pos)
        if pos + tile >= total:
            break
        pos += stride
    return out


def _iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ub = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = ua + ub - inter
    return inter / denom if denom > 0 else 0.0


def _nms(records: list, iou_thr: float = 0.6) -> list:
    """Drop duplicate boxes that overlapping tiles reported twice (per class)."""
    keep = []
    for lab in {r["label"] for r in records}:
        idx = [i for i, r in enumerate(records) if r["label"] == lab]
        idx.sort(key=lambda i: -records[i]["score"])
        while idx:
            a = idx.pop(0)
            keep.append(a)
            idx = [i for i in idx if _iou(records[a]["box"], records[i]["box"]) < iou_thr]
    return [records[i] for i in sorted(keep)]


FP_STD = 6.0
FP_EDGE = 0.03
FP_FILL = 0.6


def _edge_density_numpy(gray: np.ndarray, sel: np.ndarray) -> float:
    """Fallback edge density using NumPy central differences."""
    if not sel.any():
        return 0.0
    gy, gx = np.gradient(gray.astype(np.float32))
    mag = np.hypot(gx, gy)
    return float((mag[sel] > 24.0).mean())


def _edge_density_cv2(gray: np.ndarray, sel: np.ndarray) -> float:
    """Canny edge density, tolerant of 1px edge/mask misalignment.

    Canny returns a 1px skeleton; on thin 2px strokes that skeleton can sit on
    the pixel just outside the detector mask.  Count mask pixels that have an
    edge within their 3x3 neighbourhood instead of requiring the edge to land
    exactly on the mask pixel (this used to kill real text when cv2 was
    installed, while the np.gradient fallback happened to pass).
    """
    if not sel.any():
        return 0.0
    import cv2

    edges = cv2.Canny(gray, 50, 150)
    if not edges.any():
        return 0.0
    near = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    return float((near[sel] > 0).mean())


def _edge_density(gray: np.ndarray, sel: np.ndarray) -> float:
    """Fraction of mask pixels that carry a real edge (text strokes have many)."""
    if not sel.any():
        return 0.0
    try:
        import cv2  # noqa: F401
    except Exception:
        return _edge_density_numpy(gray, sel)
    try:
        return _edge_density_cv2(gray, sel)
    except Exception:
        return _edge_density_numpy(gray, sel)


def _false_positive_reason(region: np.ndarray, mask: np.ndarray,
                           std_thr: float = FP_STD, edge_thr: float = FP_EDGE) -> str | None:
    """Classify flat censor bars and low-edge skin/limb regions.

    The detector's mask is the suspicious area itself. A real glyph mask is thin
    and high-edge; a censor bar is a filled monochrome rectangle; bare skin is
    filled but almost edge-free.
    """
    if not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    bbox_area = max(1, (int(ys.max()) - int(ys.min()) + 1) * (int(xs.max()) - int(xs.min()) + 1))
    fill = float(mask.sum()) / float(bbox_area)
    gray = np.asarray(Image.fromarray(region).convert("L")) if region.ndim == 3 else region
    vals = gray[mask]
    if vals.size == 0:
        return None
    std = float(vals.std())
    white = float((vals >= 245).mean())
    black = float((vals <= 10).mean())
    if std < std_thr and max(white, black) > 0.85 and fill > FP_FILL:
        return "suspected-censor-bar"
    # Eroded-core check for pure black / white censor bars whose 1px segmentation boundary
    # leaked anti-aliased skin/background pixels (mikaze #13). Thin text strokes vanish
    # under 4-connected erosion, so real glyphs are unaffected.
    if std_thr > 0 and fill > FP_FILL and int(mask.sum()) >= 160:
        h, w = mask.shape
        if h >= 5 and w >= 5:
            core = (
                mask[1:-1, 1:-1]
                & mask[:-2, 1:-1] & mask[2:, 1:-1]
                & mask[1:-1, :-2] & mask[1:-1, 2:]
            )
            if int(core.sum()) >= 64:
                cvals = gray[1:-1, 1:-1][core]
                cstd = float(cvals.std())
                cwhite = float((cvals >= 240).mean())
                cblack = float((cvals <= 20).mean())
                if cstd < max(std_thr, 8.0) and max(cwhite, cblack) > 0.85:
                    return "suspected-censor-bar"
    if _edge_density(gray, mask) < edge_thr:
        return "low-edge-density"
    return None


def _infer_crop(model, crop, gate: float, amp_dtype=None):
    """One forward pass. Returns (xyxy, confidence, labels, masks-or-None)."""
    import torch

    with torch.no_grad():
        dets = _predict_one(model, crop, gate, amp_dtype)
    return _parse_dets(dets)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="textdet.py",
        description="Detect manga text/bubbles and write a full-resolution inpaint mask.",
    )
    p.add_argument("--image", default=None, help="input image (PNG/JPEG, any size); omit with --batch-manifest")
    p.add_argument("--out-dir", default=None, help="directory for <stem>.mask.png (batch items may override)")
    p.add_argument(
        "--thresholds",
        default=",".join(f"{k}={v}" for k, v in DEFAULT_THRESHOLDS.items()),
        help="per-class score thresholds, e.g. text=0.25,onomatopoeia=0.2,bubble=0.5,panel=0.5",
    )
    p.add_argument(
        "--classes",
        default=",".join(DEFAULT_CLASSES),
        help="classes to include in the mask (default: text,onomatopoeia)",
    )
    p.add_argument("--dilate", type=int, default=6, help="mask dilation radius in px (default 6)")
    p.add_argument("--device", default=None, choices=["cuda", "cpu"], help="default: cuda if available")
    p.add_argument("--ckpt", default=None, help="model.safetensors file or its directory")
    p.add_argument("--cache-dir", default=None, help="where the converted .pt is cached")
    p.add_argument("--infer-size", type=int, default=1152, help="max side fed to the network (single mode)")
    p.add_argument(
        "--mode",
        default="auto",
        choices=["auto", "single", "tile"],
        help="auto (default): tile when the image exceeds one tile, else single. "
        "single: downscale the whole image to --infer-size.",
    )
    p.add_argument("--tile", type=int, default=1152, help="tile size for tiled mode (default 1152)")
    p.add_argument("--overlap", type=int, default=192, help="tile overlap in px (default 192)")
    p.add_argument("--json-only", action="store_true", help="suppress progress output on stderr")
    p.add_argument("--save-overlay", action="store_true", help="also write <stem>.overlay.png")
    p.add_argument("--optimize", action="store_true", help="call model.optimize_for_inference() first")
    p.add_argument("--no-optimize", action="store_true",
                   help="skip optimize_for_inference() even in batch/CUDA mode")
    p.add_argument("--no-amp", action="store_true", help="disable CUDA autocast (default: bf16/fp16 auto)")
    p.add_argument("--no-fp-filter", action="store_true",
                   help="disable the flat censor-bar / low-edge false-positive filter")
    p.add_argument("--fp-std", type=float, default=FP_STD, help="flat-region grayscale std threshold")
    p.add_argument("--fp-edge", type=float, default=FP_EDGE, help="minimum edge-density for real text")
    p.add_argument("--batch-size", type=int, default=1,
                   help="tile inference batch size; >1 probes list prediction and falls back to sequential")
    p.add_argument("--batch-manifest", default=None,
                   help="JSON list of {id,image,out_dir?}; loads the model once and emits one JSON line per image")
    return p


def _autocast_dtype(torch, device: str):
    """Pick bf16 when the GPU supports it, otherwise fp16; None disables autocast."""
    if device != "cuda" or not torch.cuda.is_available():
        return None
    try:
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
    except Exception:
        pass
    return torch.float16


def _predict_one(model, crop, gate, amp_dtype):
    """Single-image predict with a guarded CUDA autocast retry."""
    import torch

    def _call():
        return model.predict(crop, threshold=gate, include_source_image=False)

    if amp_dtype is None:
        return _call()
    try:
        with torch.autocast("cuda", dtype=amp_dtype):
            return _call()
    except (RuntimeError, TypeError) as exc:
        if "out of memory" in str(exc).lower() or "outofmemory" in type(exc).__name__.lower():
            # OOM 不能靠再跑一遍 fp32 解决（反而占更多显存），交回上层处理。
            raise
        _log(f"[warn] autocast {amp_dtype} failed ({exc.__class__.__name__}); retrying fp32")
        return _call()


def _parse_dets(dets):
    """Normalise one rfdetr Detections object into xyxy/conf/labels/masks."""
    xyxy = np.asarray(getattr(dets, "xyxy", np.zeros((0, 4))), dtype=np.float64).reshape(-1, 4)
    conf = np.asarray(getattr(dets, "confidence", np.zeros((0,))), dtype=np.float64).reshape(-1)
    names = None
    for src in (getattr(dets, "data", None), getattr(dets, "metadata", None)):
        if isinstance(src, dict) and "class_name" in src:
            try:
                names = [str(x) for x in src["class_name"]]
                break
            except Exception:
                names = None
    labels = []
    cid = np.asarray(getattr(dets, "class_id", np.zeros((0,))), dtype=np.int64).reshape(-1)
    for i in range(len(xyxy)):
        if names is not None and i < len(names):
            labels.append(names[i])
        else:
            c = int(cid[i]) if i < len(cid) else 0
            labels.append(CLASSES[c] if 0 <= c < len(CLASSES) else f"class_{c}")
    masks = getattr(dets, "mask", None)
    masks = None if masks is None else np.asarray(masks)
    if masks is not None and masks.ndim == 4:  # (N, 1, H, W)
        masks = masks[:, 0]
    return xyxy, conf, labels, masks


def _predict_many(model, crops, gate, amp_dtype, batch_size: int):
    """Best-effort batched tile prediction.

    rfdetr versions differ in whether ``predict()`` accepts a list.  This probes
    once per call and falls back to sequential single-image inference, so the
    caller gets the model-load win even on versions without list support.
    """
    if batch_size <= 1 or len(crops) <= 1:
        return [_parse_dets(_predict_one(model, crop, gate, amp_dtype)) for crop in crops]
    try:
        import torch

        chunks = []
        if amp_dtype is None:
            chunks = model.predict(list(crops), threshold=gate, include_source_image=False)
        else:
            with torch.autocast("cuda", dtype=amp_dtype):
                chunks = model.predict(list(crops), threshold=gate, include_source_image=False)
        if isinstance(chunks, list) and len(chunks) == len(crops):
            return [_parse_dets(chunk) for chunk in chunks]
        _log("[warn] predict(list) returned a non-list; falling back to sequential tiles")
    except (RuntimeError, TypeError, ValueError) as exc:
        if "out of memory" in str(exc).lower() or "outofmemory" in type(exc).__name__.lower():
            _release_cuda(exc)
        _log(f"[warn] batched tile predict unsupported ({exc.__class__.__name__}); "
             "falling back to sequential tiles")
    return [_parse_dets(_predict_one(model, crop, gate, amp_dtype)) for crop in crops]


def _process_image(args, model, img_path: Path, device: str, thresholds: dict,
                   want_classes: list, gate: float, amp_dtype, out_dir: Path | None) -> dict:
    """Detect one image with an already-loaded model and write its mask."""
    t_start = time.time()
    img = load_image_rgb(img_path)
    full_w, full_h = img.size
    if full_w == 0 or full_h == 0:
        raise ValueError(f"image has zero extent: {img_path}")
    _log(f"[img] {img_path.name} {full_w}x{full_h} mode={img.mode}")

    tile = max(256, int(args.tile))
    mode = args.mode
    if mode == "auto":
        # Tiling only pays off once a single pass would have to discard real
        # resolution. At <=1.25x the tile size a plain downscale measures
        # better: the model squares every input, so a non-square crop gets
        # aspect-distorted (975x1200: 4 detections downscaled vs 1 tiled).
        mode = "tile" if max(full_w, full_h) > tile * 1.25 else "single"

    union = np.zeros((full_h, full_w), dtype=bool)
    records: list = []
    raw_total = 0
    filtered_total = 0
    full_img = np.asarray(img.convert("RGB"))
    fp_enabled = not args.no_fp_filter

    def _absorb(xyxy, conf, labels, masks, ox, oy, cw, ch, inv):
        """Filter one forward pass, record global boxes, composite its masks."""
        nonlocal raw_total, filtered_total
        raw_total += len(xyxy)
        for i in range(len(xyxy)):
            lab = labels[i]
            if lab not in want_classes or conf[i] < thresholds.get(lab, 0.5):
                continue
            x1 = float(np.clip(xyxy[i][0] * inv + ox, 0, full_w))
            y1 = float(np.clip(xyxy[i][1] * inv + oy, 0, full_h))
            x2 = float(np.clip(xyxy[i][2] * inv + ox, 0, full_w))
            y2 = float(np.clip(xyxy[i][3] * inv + oy, 0, full_h))
            record = {
                "label": lab,
                "score": round(float(conf[i]), 4),
                "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                "area_ratio": round(max(0.0, x2 - x1) * max(0.0, y2 - y1) / float(full_w * full_h), 6),
            }
            local_mask = None
            if masks is not None and i < masks.shape[0]:
                mm = masks[i]
                mm = (mm.astype(np.uint8) * 255) if mm.dtype == bool else mm.astype(np.uint8)
                local_mask = _resize_bool(mm, cw, ch)
            else:
                # Detection-only checkpoint: fall back to the filled box.
                a, b = int(np.floor(x1)), int(np.floor(y1))
                c, d = int(np.ceil(x2)), int(np.ceil(y2))
                if c > a and d > b:
                    local_mask = np.zeros((ch, cw), dtype=bool)
                    lx1 = max(0, int(np.floor(xyxy[i][0] * inv)))
                    ly1 = max(0, int(np.floor(xyxy[i][1] * inv)))
                    lx2 = min(cw, int(np.ceil(xyxy[i][2] * inv)))
                    ly2 = min(ch, int(np.ceil(xyxy[i][3] * inv)))
                    if lx2 > lx1 and ly2 > ly1:
                        local_mask[ly1:ly2, lx1:lx2] = True
            if (
                local_mask is not None
                and fp_enabled
                and lab in ("text", "onomatopoeia")
            ):
                reason = _false_positive_reason(
                    full_img[oy:oy + ch, ox:ox + cw], local_mask,
                    std_thr=float(args.fp_std), edge_thr=float(args.fp_edge),
                )
                if reason:
                    record["filtered"] = reason
                    filtered_total += 1
                    records.append(record)
                    continue
            records.append(record)
            if local_mask is not None:
                union[oy:oy + ch, ox:ox + cw] |= local_mask

    t0 = time.time()
    if mode == "single":
        scale = 1.0
        if max(full_w, full_h) > args.infer_size:
            scale = args.infer_size / float(max(full_w, full_h))
            small = img.resize((max(1, round(full_w * scale)), max(1, round(full_h * scale))), Image.LANCZOS)
        else:
            small = img
        xyxy, conf, labels, masks = _infer_crop(model, small, gate, amp_dtype)
        _absorb(xyxy, conf, labels, masks, 0, 0, full_w, full_h, (1.0 / scale) if scale != 1.0 else 1.0)
    else:
        xs = _tile_origins(full_w, tile, int(args.overlap))
        ys = _tile_origins(full_h, tile, int(args.overlap))
        pending: list = []

        def _flush():
            if not pending:
                return
            crops = [item[0] for item in pending]
            parsed = _predict_many(model, crops, gate, amp_dtype, int(args.batch_size))
            for (_crop, ox, oy, cw, ch), (xyxy, conf, labels, masks) in zip(pending, parsed):
                _absorb(xyxy, conf, labels, masks, ox, oy, cw, ch, 1.0)
            pending.clear()

        for oy in ys:
            for ox in xs:
                cw, ch = min(tile, full_w - ox), min(tile, full_h - oy)
                if cw < 32 or ch < 32:
                    continue
                crop = img.crop((ox, oy, ox + cw, oy + ch))
                if pending and (cw, ch) != (pending[0][3], pending[0][4]):
                    _flush()
                pending.append((crop, ox, oy, cw, ch))
                if len(pending) >= max(1, int(args.batch_size)):
                    _flush()
        _flush()

    infer_s = time.time() - t0
    n_raw = len(records)
    records = _nms(records)
    _log(f"[run] {raw_total} raw -> {n_raw} kept -> {len(records)} after NMS ({infer_s:.2f}s)")

    mask_u8 = (union.astype(np.uint8)) * 255
    mask_u8 = dilate_mask(mask_u8, int(args.dilate))
    text_area_ratio = float((mask_u8 > 0).mean()) if mask_u8.size else 0.0
    out_dir = Path(out_dir or args.out_dir or ".")
    out_dir.mkdir(parents=True, exist_ok=True)
    mask_path = out_dir / f"{img_path.stem}.mask.png"
    Image.fromarray(mask_u8, mode="L").save(mask_path)

    if args.save_overlay:
        base = np.asarray(img.convert("RGB")).copy()
        sel = mask_u8 > 0
        base[sel] = (base[sel] * 0.6 + np.array([255, 0, 0]) * 0.4).astype(np.uint8)
        overlay = Image.fromarray(base)
        draw = ImageDraw.Draw(overlay)
        width = max(2, full_w // 500)
        for index, record in enumerate(records, 1):
            color = (255, 200, 0) if record.get("filtered") else (255, 0, 0)
            box = record["box"]
            draw.rectangle(box, outline=color, width=width)
            draw.text((box[0] + 4, box[1] + 4), f"{index}:{record['label']}", fill=color)
        overlay.save(out_dir / f"{img_path.stem}.overlay.png")

    return {
        "image": str(img_path),
        "width": full_w,
        "height": full_h,
        "classes_used": want_classes,
        "detections": records,
        "filtered_detections": filtered_total,
        "text_area_ratio": round(text_area_ratio, 6),
        "mask_path": str(mask_path),
        "seconds": round(time.time() - t_start, 3),
        "device": device,
    }


def _load_batch_manifest(path: str) -> list:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = data.get("items") or data.get("images") or []
    if not isinstance(data, list):
        raise ValueError("--batch-manifest must contain a JSON list (or {items:[...]})")
    return data


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    global _log
    if args.json_only:
        _log = lambda *_a, **_k: None  # noqa: E731

    t_start = time.time()
    import torch

    thresholds = parse_thresholds(args.thresholds)
    want_classes = parse_classes(args.classes)

    device = args.device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        _log("[warn] cuda requested but unavailable; falling back to cpu")
        device = "cpu"
    if device == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.cuda.reset_peak_memory_stats()
    amp_dtype = None if args.no_amp else _autocast_dtype(torch, device)

    st_path = resolve_ckpt(args.ckpt)
    cache_dir = Path(args.cache_dir) if args.cache_dir else CACHE_DIR
    ckpt_pt = _ensure_torch_checkpoint(st_path, cache_dir)
    model = load_model(ckpt_pt, device)

    do_optimize = args.optimize or (
        args.batch_manifest is not None and device == "cuda" and not args.no_optimize
    )
    if do_optimize:
        try:
            model.optimize_for_inference()
            _log("[model] optimize_for_inference() done")
        except Exception as exc:  # non-fatal
            _log(f"[model] optimize_for_inference() failed, continuing: {exc}")

    gate = min(thresholds[c] for c in want_classes)
    _log(f"[run] classes={want_classes} gate={gate} amp={amp_dtype} device={device}")

    if args.batch_manifest:
        items = _load_batch_manifest(args.batch_manifest)
        total = len(items)
        _log(f"[batch] {total} images, model loaded once")
        for index, item in enumerate(items, 1):
            if isinstance(item, str):
                item = {"image": item}
            item_id = item.get("id", str(index))
            image = item.get("image")
            try:
                if not image:
                    raise ValueError("manifest item has no image")
                result = _process_image(
                    args, model, Path(image), device, thresholds, want_classes, gate, amp_dtype,
                    out_dir=item.get("out_dir"),
                )
                result["id"] = item_id
                print(json.dumps(result), flush=True)
                _log(f"[batch] {index}/{total} {Path(image).name} ratio={result['text_area_ratio']:.4f}")
            except Exception as exc:
                if "out of memory" in str(exc).lower() or "outofmemory" in type(exc).__name__.lower():
                    _release_cuda(exc)
                print(json.dumps({"id": item_id, "image": str(image or ""),
                                  "error": f"{type(exc).__name__}: {exc}"}), flush=True)
                _log(f"[batch] {index}/{total} {image} FAILED: {type(exc).__name__}: {exc}")
            _progress(index, total, "detect")
        if device == "cuda":
            try:
                _log(f"[gpu] peak VRAM {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB alloc")
            except Exception:
                pass
        _log(f"[done] batch total {time.time() - t_start:.2f}s")
        return 0

    if not args.image or not args.out_dir:
        parser.error("--image and --out-dir are required unless --batch-manifest is used")
    img_path = Path(args.image)
    if not img_path.is_file():
        raise FileNotFoundError(f"no such image: {img_path}")
    result = _process_image(args, model, img_path, device, thresholds, want_classes, gate, amp_dtype,
                            out_dir=Path(args.out_dir))
    if device == "cuda":
        try:
            _log(f"[gpu] peak VRAM {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB alloc")
        except Exception:
            pass
    _log(f"[done] total {time.time() - t_start:.2f}s")
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
