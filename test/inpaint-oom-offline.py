"""离线回归：LaMa OOM 降级与下采样掩膜。

`_forward_crop()` 遇到 OOM 必须原样抛给 `inpaint()`，否则外层无法
`empty_cache()` 并降级到 tiled 模式，反而会以 fp32 再撞一次 OOM。
降采样时二值掩膜必须按 0..255 覆盖率缩放，避免细笔画被整数舍入清零。

    python test/inpaint-oom-offline.py

没有 torch 的解释器会打印 SKIP 并以 0 退出（CI 的系统 Python 就是这种）。
"""
from __future__ import annotations

import sys
from pathlib import Path

BUNDLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUNDLE / "python" / "animasl" / "ml"))

try:
    import torch
except Exception:
    print("[inpaint-oom-offline] SKIP: 当前解释器没有 torch")
    sys.exit(0)

import numpy as np  # noqa: E402

import inpaint  # noqa: E402

try:
    import cv2  # noqa: E402
except Exception:
    cv2 = None

errors: list[str] = []
passed = 0


def check(ok: bool, message: str) -> None:
    global passed
    if ok:
        passed += 1
        print(f"  ok    {message}")
    else:
        errors.append(message)
        print(f"  FAIL  {message}")


def make_inpainter(model) -> "inpaint.LamaInpainter":
    obj = object.__new__(inpaint.LamaInpainter)
    obj.device = torch.device("cpu")
    obj.pad_to = 8
    obj.amp_dtype = None
    obj.model = model
    return obj


class OomModel:
    def __call__(self, img, mask):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")


class OomStringModel:
    def __call__(self, img, mask):
        raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")


class RetryModel:
    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, img, mask):
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("autocast: unsupported operation")
        return torch.zeros((1, 3, img.shape[2], img.shape[3]), dtype=torch.float32)


image = np.zeros((16, 16, 3), dtype=np.uint8)
mask = np.ones((16, 16), dtype=bool)

for label, model in (("OutOfMemoryError", OomModel()),
                     ("RuntimeError(out of memory)", OomStringModel())):
    try:
        make_inpainter(model)._forward_crop(image, mask)
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        check("out of memory" in str(exc).lower(), f"{label} 原样抛出，不被 AMP 兜底吞掉")
    else:
        check(False, f"{label} 被吞掉（外层无法降级 tiled）")

retry = RetryModel()
out = make_inpainter(retry)._forward_crop(image, mask)
check(retry.calls == 2 and out.shape == (16, 16, 3),
      f"非 OOM 的 autocast 错误仍会重试 fp32（calls={retry.calls}, shape={out.shape}）")

# tiled 分支单 crop 仍 OOM 时，必须清显存并降级 downscale，而不是整张图失败
tiled_obj = make_inpainter(None)
tiled_obj.load_seconds = 0.0
tiled_obj._forward_crop = lambda _img, _mask: (_ for _ in ()).throw(
    torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 1.00 GiB"))
downscale_calls = []


def _fake_downscale(img, mask, max_run):
    downscale_calls.append(max_run)
    return np.zeros_like(img)


tiled_obj._forward_downscaled = _fake_downscale
tiled_out, tiled_mode, tiled_stats = tiled_obj.inpaint(
    image, mask, tile=64, margin=8, max_run=512, full_limit_px=0)
check(tiled_mode == "tiled+downscale" and tiled_stats["downscaled_passes"] == 1,
      f"tiled 单 crop OOM -> tiled+downscale（{tiled_mode}/{tiled_stats}）")
check(downscale_calls == [512], f"降级目标 max_run=max(512, 512//2)（{downscale_calls}）")
check(tiled_out.shape == image.shape, "降级后仍返回原尺寸结果")

captured_masks = []
if cv2 is None:
    print("  skip  当前解释器没有 cv2，跳过低分辨率掩膜回归")
else:
    down_obj = make_inpainter(None)

    def _capture_downscaled(small_img, small_mask):
        captured_masks.append(np.array(small_mask, dtype=bool, copy=True))
        return np.zeros_like(small_img)

    down_obj._forward_crop = _capture_downscaled
    thin_mask = np.zeros((16, 16), dtype=bool)
    thin_mask[7, 7] = True
    down_out = down_obj._forward_downscaled(
        np.zeros((16, 16, 3), dtype=np.uint8), thin_mask, max_run=4)
    check(captured_masks and captured_masks[0].shape == (8, 8)
          and bool(captured_masks[0].any()),
          "4x 降采样仍保留单像素细笔画掩膜（不按 0/1 INTER_AREA 舍入清零）")
    check(down_out.shape == (16, 16, 3), "下采样结果仍还原到原 crop 尺寸")

print("")
if errors:
    print(f"[inpaint-oom-offline] {passed} 项通过，{len(errors)} 项失败：")
    for item in errors:
        print(f"  - {item}")
    sys.exit(1)
print(f"[inpaint-oom-offline] {passed} 项通过，ALL OK")
