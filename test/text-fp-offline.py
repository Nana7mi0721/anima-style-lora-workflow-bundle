"""离线回归：textdet 的平坦色块 / 低边缘误检过滤（WO-09）。

    python test/text-fp-offline.py

只测纯函数，不加载 torch / rfdetr：
  纯白 censor bar -> suspected-censor-bar（不进修补掩膜）
  真实笔画文字     -> 不拦
  平坦肤色/肢体     -> low-edge-density（交人工复核）
"""
from __future__ import annotations

import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BUNDLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUNDLE / "python" / "animasl" / "ml"))

import numpy as np  # noqa: E402

import textdet  # noqa: E402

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


def white_bar() -> tuple[np.ndarray, np.ndarray]:
    image = np.full((200, 200, 3), 255, dtype=np.uint8)
    mask = np.zeros((200, 200), dtype=bool)
    mask[60:140, 40:160] = True
    return image, mask


def text_strokes() -> tuple[np.ndarray, np.ndarray]:
    image = np.full((200, 200, 3), 255, dtype=np.uint8)
    mask = np.zeros((200, 200), dtype=bool)
    for y in range(40, 160, 8):
        mask[y:y + 2, 40:160] = True
        image[y:y + 2, 40:160] = (10, 10, 10)
    for x in range(40, 160, 15):
        mask[40:160, x:x + 2] = True
        image[40:160, x:x + 2] = (10, 10, 10)
    return image, mask


def flat_skin() -> tuple[np.ndarray, np.ndarray]:
    image = np.full((200, 200, 3), (220, 180, 160), dtype=np.uint8)
    mask = np.zeros((200, 200), dtype=bool)
    mask[50:150, 30:170] = True
    return image, mask


image, mask = white_bar()
check(textdet._false_positive_reason(image, mask) == "suspected-censor-bar",
      "纯白矩形被识别为 suspected-censor-bar")

image, mask = text_strokes()
check(textdet._false_positive_reason(image, mask) is None,
      "真实笔画文字不被误杀")
# 两条边缘实现都必须认得出笔画：曾经只有无 cv2 的 NumPy 分支能过，
# 真实 ML 环境装了 opencv 后 Canny 的 1px 边缘落在掩膜外，误杀真文字。
gray = np.asarray(textdet.Image.fromarray(image).convert("L"))
check(textdet._edge_density_numpy(gray, mask) >= textdet.FP_EDGE,
      "NumPy 边缘分支认得真实笔画")
try:
    import cv2  # noqa: F401

    check(textdet._edge_density_cv2(gray, mask) >= textdet.FP_EDGE,
          "cv2/Canny 边缘分支认得真实笔画")
except ImportError:
    print("  skip  cv2/Canny 分支（当前解释器没有 opencv）")

image, mask = flat_skin()
check(textdet._false_positive_reason(image, mask) == "low-edge-density",
      "平坦肤色/肢体被标记为 low-edge-density 交人工复核")

args = textdet.build_parser().parse_args(["--no-fp-filter"])
check(args.no_fp_filter is True, "--no-fp-filter 开关可解析")

image, mask = white_bar()
check(textdet._false_positive_reason(image, mask, std_thr=0.0, edge_thr=0.0) is None,
      "阈值可调（fp_std=0 / fp_edge=0 时不过滤）")

print("")
if errors:
    print(f"[text-fp-offline] {passed} 项通过，{len(errors)} 项失败：")
    for item in errors:
        print(f"  - {item}")
    sys.exit(1)
print(f"[text-fp-offline] {passed} 项通过，ALL OK")
