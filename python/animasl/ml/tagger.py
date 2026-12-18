#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Native anime tagger for the autotag stage.

Backends
--------
* ``pixai-v1`` (default) - ``pixai-labs/pixai-tagger-v1.0`` (1008 px, 30,877 tags,
  six native categories).  Loaded through ``transformers`` with
  ``trust_remote_code=True``; CUDA runs in BF16 with an FP32 sigmoid.
* ``camie-v2`` - ``Camais03/camie-tagger-v2`` (512 px ONNX).  ``artist`` is always
  filtered here so a style dataset can never learn the tagger's artist leakage.
* ``pixai-onnx`` - ONNX path for ``A1yCE/pixai-tagger-v1.0-onnx-fp16``
  (``tags.json``) or ``bdsqlsz/pixai-tagger-v1.0-ONNX`` (``config.json``);
  only when onnxruntime-gpu is available.

The script is intentionally self-contained (no imports from the surrounding
package).  stdout is **pure JSONL** - one object per image; every progress line
and diagnostic goes to stderr:

    python tagger.py --batch-manifest batch.json --backend pixai-v1 \
        --model-dir E:/LoRA_Train/models/taggers/pixai-tagger-v1.0

    {"id":"1","status":"ok","categories":{"general":{"1girl":0.99,...},
     "character":{...},"rating":{"rating:s":0.93}}, "seconds":1.2}

OOM isolation: a single image that runs out of VRAM gets ``status="oom"`` and the
batch continues; ``torch.cuda.empty_cache()`` is called before the next image.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import traceback
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")


def _guard_win32_platform() -> None:
    """Bypass Python 3.13's WMI/CIM platform.machine() hang on Windows."""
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

from PIL import Image, ImageFile  # noqa: E402

ImageFile.LOAD_TRUNCATED_IMAGES = True
Image.MAX_IMAGE_PIXELS = None


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _progress(done: int, total: int, msg: str = "tag") -> None:
    print("@@PROGRESS " + json.dumps(
        {"done": done, "total": total, "msg": msg}, ensure_ascii=False),
        file=sys.stderr, flush=True)


BACKENDS = {
    "pixai-v1": {
        "repo": "pixai-labs/pixai-tagger-v1.0",
        "dir": "pixai-tagger-v1.0",
        "image_size": 1008,
    },
    "camie-v2": {
        "repo": "Camais03/camie-tagger-v2",
        "dir": "camie-tagger-v2",
        "image_size": 512,
    },
    "pixai-onnx": {
        "repo": "A1yCE/pixai-tagger-v1.0-onnx-fp16",
        "dir": "pixai-tagger-v1.0-onnx-fp16",
        "image_size": 1008,
    },
}


def models_root() -> Path:
    env = os.environ.get("ANIMASL_MODELS_DIR")
    if env:
        return Path(env)
    home = os.environ.get("ANIMASL_HOME") or os.environ.get("HOME") or "E:/LoRA_Train"
    return Path(home) / "models"


def default_model_dir(backend: str) -> Path:
    return models_root() / "taggers" / BACKENDS[backend]["dir"]


def resolve_model_dir(backend: str, arg: str | None) -> Path:
    if arg:
        return Path(arg)
    return default_model_dir(backend)


def download_model(backend: str, model_dir: Path) -> int:
    """Download a non-gated tagger into *model_dir* (user-triggered only)."""
    from huggingface_hub import snapshot_download

    info = BACKENDS[backend]
    model_dir.mkdir(parents=True, exist_ok=True)
    _log(f"[download] {info['repo']} -> {model_dir}")
    snapshot_download(repo_id=info["repo"], local_dir=str(model_dir))
    _log("[download] done")
    return 0


def _load_rgb(path: Path) -> Image.Image:
    """Decode any image and composite transparency onto white."""
    with Image.open(path) as im:
        im.load()
        mode = im.mode
        if mode in ("I;16", "I;16B", "I;16L", "I;16N", "I", "F"):
            import numpy as np

            arr = np.asarray(im)
            if arr.dtype == np.uint16 or (arr.size and float(arr.max()) > 255.0):
                mx = float(arr.max()) or 1.0
                arr = (arr.astype("float32") * (255.0 / mx)).clip(0, 255).astype("uint8")
            else:
                arr = arr.astype("uint8")
            return Image.fromarray(arr, mode="L").convert("RGB")
        if mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            canvas = Image.new("RGBA", im.size, (255, 255, 255, 255))
            canvas.alpha_composite(im)
            return canvas.convert("RGB")
        return im.convert("RGB") if mode != "RGB" else im.copy()


def _resize_contain(im: Image.Image, size: int) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Resize keeping aspect ratio and return (image, (left, top, right, bottom))."""
    w, h = im.size
    if w <= 0 or h <= 0:
        raise ValueError("invalid image dimensions")
    ratio = min(size / w, size / h)
    new_w = max(1, int(round(w * ratio)))
    new_h = max(1, int(round(h * ratio)))
    resized = im.resize((new_w, new_h), Image.LANCZOS)
    left = (size - new_w) // 2
    top = (size - new_h) // 2
    right = size - new_w - left
    bottom = size - new_h - top
    return resized, (left, top, right, bottom)


def _parse_tags_split(raw) -> list[tuple[str, int]]:
    """Parse ``tags_split`` from either ``[[cat, count], ...]`` or dict form."""
    splits: list[tuple[str, int]] = []
    for entry in raw or []:
        if isinstance(entry, dict):
            name = entry.get("name") or entry.get("category")
            count = entry.get("count")
            if name is not None and count is not None:
                splits.append((str(name), int(count)))
            continue
        if isinstance(entry, (list, tuple)) and len(entry) >= 2:
            splits.append((str(entry[0]), int(entry[1])))
    return splits


def _parse_pixai_config(config: dict) -> tuple[list[str], list[tuple[str, int]]]:
    """Parse the official PixAI ``config.json`` (flat tags + tags_split)."""
    tags = [str(tag) for tag in (config.get("tags") or [])]
    splits = _parse_tags_split(config.get("tags_split") or [])
    if not tags and isinstance(config.get("id2label"), dict):
        pairs = sorted((int(key), str(value))
                       for key, value in config["id2label"].items())
        tags = [value for _key, value in pairs]
    if tags and not splits:
        splits = [("general", len(tags))]
    return tags, splits


def _parse_pixai_onnx_metadata(data: dict) -> tuple[list[str],
                                                     list[tuple[str, int, int]],
                                                     int]:
    """Parse PixAI ONNX ``tags.json`` into (global tags, splits, image size).

    Supports both known export shapes:

    * ``A1yCE/pixai-tagger-v1.0-onnx-fp16``: ``{"categories": [
      {"name", "offset", "count", "tags"}, ...]}``
    * older dict form: ``{category: {"offset", "count", "tags"}}``
    """
    entries: list[tuple[int, str, int, list[str]]] = []
    categories = data.get("categories")
    if isinstance(categories, list):
        for item in categories:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or item.get("category") or "general")
            offset = int(item.get("offset") or 0)
            tags = [str(tag) for tag in (item.get("tags") or [])]
            count = int(item.get("count") if item.get("count") is not None
                        else len(tags))
            entries.append((offset, name, count, tags))
    else:
        for name, item in data.items():
            if not isinstance(item, dict):
                continue
            if "offset" not in item and "tags" not in item:
                continue
            offset = int(item.get("offset") or 0)
            tags = [str(tag) for tag in (item.get("tags") or [])]
            count = int(item.get("count") if item.get("count") is not None
                        else len(tags))
            entries.append((offset, str(name), count, tags))
    if not entries:
        raise ValueError("tags.json has no category metadata")
    entries.sort(key=lambda entry: entry[0])
    total = int(data.get("num_classes") or 0)
    total = max([total] + [offset + count for offset, _name, count, _tags
                           in entries])
    global_tags = [f"unknown_{index}" for index in range(total)]
    for offset, _name, count, tags in entries:
        for index in range(min(count, len(tags))):
            global_tags[offset + index] = tags[index]
    splits = [(name, count, offset) for offset, name, count, _tags in entries]
    img_size = int(data.get("img_size") or 1008)
    return global_tags, splits, img_size


def _pixai_local_ready(model_dir: Path) -> bool:
    """A local PixAI dir is usable only when config + weights both exist."""
    if not model_dir.is_dir() or not (model_dir / "config.json").is_file():
        return False
    if (model_dir / "model.safetensors").is_file():
        return True
    if (model_dir / "pytorch_model.bin").is_file():
        return True
    return any(path.is_file() and path.suffix.lower() == ".safetensors"
               for path in model_dir.glob("*.safetensors"))


def _pixai_tags_from_config(model_config, model_dir: Path) -> tuple[list[str],
                                                                    list[tuple[str, int]]]:
    """Read tags/tags_split from the model config, falling back to config.json."""
    tags = [str(tag) for tag in (getattr(model_config, "tags", None) or [])]
    splits = _parse_tags_split(getattr(model_config, "tags_split", None) or [])
    if not tags or not splits:
        config_path = model_dir / "config.json"
        if config_path.is_file():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            fallback_tags, fallback_splits = _parse_pixai_config(config)
            if not tags:
                tags = fallback_tags
            if not splits:
                splits = fallback_splits
    if not tags:
        raise ValueError(f"cannot read PixAI tags from {model_dir}")
    if not splits:
        splits = [("general", len(tags))]
    return tags, splits


def _unwrap_logits(output):
    """Accept a tensor, ModelOutput, tuple/list, or dict and return logits."""
    if hasattr(output, "logits") and output.logits is not None:
        return output.logits
    if isinstance(output, dict):
        for key in ("logits", "output", "predictions"):
            if key in output:
                return output[key]
        return next(iter(output.values()))
    if isinstance(output, (tuple, list)):
        return output[0]
    return output


class PixaiBackend:
    """transformers backend for pixai-labs/pixai-tagger-v1.0."""

    def __init__(self, model_dir: Path, device: str) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModel

        self.torch = torch
        self.device = device
        self.dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        local_only = _pixai_local_ready(model_dir)
        kwargs = {"trust_remote_code": True, "local_files_only": local_only}
        _log(f"[model] loading PixAI v1 from {model_dir} (device={device}, "
             f"dtype={'bf16' if device.startswith('cuda') else 'fp32'})")
        t0 = time.time()
        try:
            model = AutoModel.from_pretrained(
                str(model_dir), dtype=self.dtype, **kwargs)
        except TypeError:
            model = AutoModel.from_pretrained(str(model_dir), **kwargs)
            model = model.to(self.dtype)
        self.model = model.eval().to(device)
        try:
            self.processor = AutoImageProcessor.from_pretrained(
                str(model_dir), trust_remote_code=True, local_files_only=local_only)
        except TypeError:
            self.processor = AutoImageProcessor.from_pretrained(
                str(model_dir), trust_remote_code=True)
        self.tags, self.tags_split = _pixai_tags_from_config(self.model.config,
                                                             model_dir)
        _log(f"[model] ready in {time.time() - t0:.1f}s "
             f"({len(self.tags)} tags, {len(self.tags_split)} categories)")

    def tag(self, image: Image.Image, thresholds: dict) -> dict:
        torch = self.torch
        inputs = self.processor(images=[image], return_tensors="pt")
        pixel = inputs["pixel_values"].to(device=self.device, dtype=self.dtype)
        with torch.inference_mode():
            logits = _unwrap_logits(self.model(pixel))
        probs = logits.float().sigmoid()[0].detach().cpu()
        out: dict[str, dict[str, float]] = {}
        start = 0
        for category, count in self.tags_split:
            values = probs[start:start + count]
            thr = float(thresholds.get(category, thresholds.get("general", 0.35)))
            mask = values > thr
            if bool(mask.any()):
                chosen = torch.nonzero(mask, as_tuple=False).flatten()
                scores = values[chosen]
                order = torch.argsort(scores, descending=True)
                out[category] = {
                    self.tags[start + int(chosen[i])]: round(float(scores[i]), 5)
                    for i in order[:200]
                }
            else:
                out[category] = {}
            start += count
        return out


def _sigmoid(x):
    import numpy as np

    return 1.0 / (1.0 + np.exp(-x))


def _onnx_providers(device: str = "") -> list[str]:
    import onnxruntime as ort

    if str(device).strip().lower() == "cpu":
        return ["CPUExecutionProvider"]
    available = set(ort.get_available_providers())
    providers = []
    if "CUDAExecutionProvider" in available:
        providers.append("CUDAExecutionProvider")
    providers.append("CPUExecutionProvider")
    return providers


def _onnx_input_dtype(session, np_module):
    """Honor the ONNX graph's declared input dtype (FP16 exports included)."""
    input_type = str(session.get_inputs()[0].type or "").lower()
    return np_module.float16 if "float16" in input_type else np_module.float32


def _find_file(root: Path, patterns: list[str]) -> Path | None:
    for pattern in patterns:
        hits = sorted(root.glob(pattern))
        if hits:
            return hits[0]
    return None


class CamieBackend:
    """ONNX backend for Camais03/camie-tagger-v2 (512 px, 70,527 tags)."""

    def __init__(self, model_dir: Path, device: str) -> None:
        import numpy as np
        import onnxruntime as ort

        self.np = np
        self.onnx_path = _find_file(model_dir, ["camie-tagger-v2.onnx", "*.onnx"])
        if self.onnx_path is None:
            raise FileNotFoundError(f"no .onnx under {model_dir}")
        meta_path = _find_file(model_dir, ["camie-tagger-v2-metadata.json",
                                           "*metadata*.json"])
        if meta_path is None:
            raise FileNotFoundError(f"no metadata json under {model_dir}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        dataset = meta.get("dataset_info") or {}
        mapping = dataset.get("tag_mapping") or {}
        self.img_size = int((meta.get("model_info") or {}).get("img_size") or 512)
        total = int(dataset.get("total_tags") or 0)
        idx_to_tag = mapping.get("idx_to_tag") or {}
        self.tags = [str(idx_to_tag.get(str(i), f"unknown_{i}")) for i in range(total)]
        self.tag_to_category = mapping.get("tag_to_category") or {}
        providers = _onnx_providers(device)
        _log(f"[model] loading Camie v2 ONNX {self.onnx_path.name} "
             f"(device={device}, providers={providers})")
        self.session = ort.InferenceSession(str(self.onnx_path), providers=providers)
        self.input_dtype = _onnx_input_dtype(self.session, np)
        _log(f"[model] ONNX input dtype = {self.input_dtype.__name__}")

    def _preprocess(self, image: Image.Image):
        np = self.np
        resized, (left, top, right, bottom) = _resize_contain(image, self.img_size)
        canvas = Image.new("RGB", (self.img_size, self.img_size), (124, 116, 104))
        canvas.paste(resized, (left, top))
        arr = np.asarray(canvas).astype("float32") / 255.0
        mean = np.asarray([0.485, 0.456, 0.406], dtype="float32")
        std = np.asarray([0.229, 0.224, 0.225], dtype="float32")
        arr = (arr - mean) / std
        arr = np.transpose(arr, (2, 0, 1))[None, ...]
        return arr.astype(self.input_dtype)

    def tag(self, image: Image.Image, thresholds: dict) -> dict:
        np = self.np
        tensor = self._preprocess(image)
        input_name = self.session.get_inputs()[0].name
        outputs = self.session.run(None, {input_name: tensor})
        logits = outputs[1] if len(outputs) >= 2 else outputs[0]
        probs = _sigmoid(np.asarray(logits, dtype="float32"))[0]
        out: dict[str, dict[str, float]] = {}
        for i, score in enumerate(probs):
            category = str(self.tag_to_category.get(self.tags[i], "general"))
            if category == "artist":          # 强制过滤画师类，避免风格 LoRA 学串
                continue
            thr = float(thresholds.get(category, thresholds.get("general", 0.35)))
            if float(score) <= thr:
                continue
            out.setdefault(category, {})[self.tags[i]] = round(float(score), 5)
        for category in out:
            out[category] = dict(sorted(out[category].items(),
                                        key=lambda kv: kv[1], reverse=True)[:200])
        return out


class PixaiOnnxBackend:
    """ONNX fallback for both PixAI ONNX export layouts."""

    def __init__(self, model_dir: Path, device: str) -> None:
        import numpy as np
        import onnxruntime as ort

        self.np = np
        self.onnx_path = _find_file(model_dir, ["*.onnx"])
        if self.onnx_path is None:
            raise FileNotFoundError(f"no .onnx under {model_dir}")
        tags_path = model_dir / "tags.json"
        config_path = model_dir / "config.json"
        if tags_path.is_file():
            data = json.loads(tags_path.read_text(encoding="utf-8"))
            self.tags, self._splits, self.img_size = _parse_pixai_onnx_metadata(data)
        elif config_path.is_file():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            self.tags, splits = _parse_pixai_config(config)
            if not self.tags:
                raise ValueError(f"no tags in {config_path}")
            offset = 0
            self._splits = []
            for category, count in splits:
                self._splits.append((category, count, offset))
                offset += count
            self.img_size = int(config.get("img_size") or 1008)
        else:
            raise FileNotFoundError(f"no tags.json or config.json under {model_dir}")
        self.tags_split = [(category, count)
                           for category, count, _offset in self._splits]
        providers = _onnx_providers(device)
        _log(f"[model] loading PixAI ONNX {self.onnx_path.name} "
             f"(device={device}, providers={providers})")
        self.session = ort.InferenceSession(str(self.onnx_path), providers=providers)
        self.input_dtype = _onnx_input_dtype(self.session, np)
        _log(f"[model] ONNX input dtype = {self.input_dtype.__name__}")

    def _preprocess(self, image: Image.Image):
        import numpy as np

        resized, (left, top, right, bottom) = _resize_contain(image, self.img_size)
        canvas = Image.new("RGB", (self.img_size, self.img_size), (0, 0, 0))
        canvas.paste(resized, (left, top))
        arr = np.asarray(canvas).astype("float32") / 255.0
        arr = (arr - 0.5) / 0.5
        return np.transpose(arr, (2, 0, 1))[None, ...].astype(self.input_dtype)

    def tag(self, image: Image.Image, thresholds: dict) -> dict:
        import numpy as np

        tensor = self._preprocess(image)
        input_name = self.session.get_inputs()[0].name
        logits = self.session.run(None, {input_name: tensor})[0]
        probs = _sigmoid(np.asarray(logits, dtype="float32"))[0]
        out: dict[str, dict[str, float]] = {}
        for category, count, offset in self._splits:
            values = probs[offset:offset + count]
            thr = float(thresholds.get(category, thresholds.get("general", 0.35)))
            hits = [(self.tags[offset + i], float(v)) for i, v in enumerate(values)
                    if float(v) > thr]
            out[category] = {tag: round(score, 5)
                             for tag, score in sorted(hits, key=lambda kv: kv[1],
                                                      reverse=True)[:200]}
        return out


def load_backend(backend: str, model_dir: Path, device: str):
    if device == "auto":
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
    if backend == "pixai-v1":
        return PixaiBackend(model_dir, device)
    if backend == "camie-v2":
        return CamieBackend(model_dir, device)
    if backend == "pixai-onnx":
        return PixaiOnnxBackend(model_dir, device)
    raise ValueError(f"unknown backend {backend}")


def thresholds_from_args(args) -> dict:
    return {
        "general": float(args.general_thr),
        "character": float(args.character_thr),
        "rating": float(args.rating_thr),
    }


def _is_oom(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    return "outofmemory" in name or "out of memory" in str(exc).lower()


def _clear_cuda_cache(exc: BaseException | None = None) -> None:
    if exc is not None and exc.__traceback__ is not None:
        traceback.clear_frames(exc.__traceback__)
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tagger", description=__doc__)
    parser.add_argument("--backend", default="pixai-v1", choices=sorted(BACKENDS))
    parser.add_argument("--model-dir", default="")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--general-thr", type=float, default=0.35)
    parser.add_argument("--character-thr", type=float, default=0.50)
    parser.add_argument("--rating-thr", type=float, default=0.41)
    parser.add_argument("--batch-manifest", default="")
    parser.add_argument("--image", default="")
    parser.add_argument("--id", default="1")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args(argv)

    model_dir = resolve_model_dir(args.backend, args.model_dir or None)
    if args.download:
        return download_model(args.backend, model_dir)

    items: list[dict] = []
    if args.batch_manifest:
        data = json.loads(Path(args.batch_manifest).read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise SystemExit("batch manifest must be a JSON array")
        items = [item for item in data if isinstance(item, dict) and item.get("image")]
    elif args.image:
        items = [{"id": args.id, "image": args.image}]
    else:
        raise SystemExit("pass --batch-manifest or --image")

    try:
        backend = load_backend(args.backend, model_dir, args.device)
    except Exception as exc:
        _log(f"[fatal] cannot load backend {args.backend}: {type(exc).__name__}: {exc}")
        return 2

    thresholds = thresholds_from_args(args)
    total = len(items)
    ok = failed = oom = 0
    t_all = time.time()
    for index, item in enumerate(items, 1):
        rid = str(item.get("id") or index)
        path = Path(str(item["image"]))
        t0 = time.time()
        record: dict = {"id": rid, "file": path.name}
        try:
            image = _load_rgb(path)
            categories = backend.tag(image, thresholds)
            record.update({"status": "ok", "categories": categories,
                           "seconds": round(time.time() - t0, 2)})
            ok += 1
        except Exception as exc:
            if _is_oom(exc):
                _clear_cuda_cache(exc)
                record.update({"status": "oom",
                               "error": f"{type(exc).__name__}: {str(exc)[:200]}",
                               "seconds": round(time.time() - t0, 2)})
                oom += 1
                _log(f"[oom] {path.name}: cleared CUDA cache, continuing")
            else:
                record.update({"status": "error",
                               "error": f"{type(exc).__name__}: {str(exc)[:300]}",
                               "seconds": round(time.time() - t0, 2)})
                failed += 1
                _log(f"[error] {path.name}: {type(exc).__name__}: {str(exc)[:200]}")
        print(json.dumps(record, ensure_ascii=False), flush=True)
        _progress(index, total, "tag")

    _log(f"[done] {total} images in {time.time() - t_all:.1f}s "
         f"(ok={ok}, oom={oom}, failed={failed})")
    return 0 if ok or (not failed and not oom) else 1


if __name__ == "__main__":
    raise SystemExit(main())
