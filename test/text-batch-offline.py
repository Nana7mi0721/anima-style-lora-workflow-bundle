"""离线回归：text 阶段的三段式批处理编排（WO-04）。

用两个假 ML 脚本验证编排层，不需要 torch / rfdetr / LaMa：

  textdet  batch 调用 1 次（全量检测），verify batch 调用 1 次（修补后复检）
  inpaint  batch 调用 1 次（只修补命中图）
  修补图被原子替换、原图进 orig_text/、掩膜默认清理、drop 移入 _excluded/text/

    python test/text-batch-offline.py [--keep]
"""
from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import shutil
import sys
import tempfile
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

KEEP = "--keep" in sys.argv
BUNDLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUNDLE / "python"))

from PIL import Image  # noqa: E402

from animasl import config as configmod  # noqa: E402
from animasl import manifest as manifestmod  # noqa: E402
from animasl import state as pstate  # noqa: E402
from animasl import text as textmod  # noqa: E402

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


def run(fn, *args, **kwargs):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        value = fn(*args, **kwargs)
    return value, buf.getvalue()


def png(path: Path, rgb=(120, 60, 30)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 48), rgb).save(path)


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


home = Path(tempfile.mkdtemp(prefix="animasl-textbatch-"))
cfg = configmod.Config.load(home=str(home))
ds = cfg.dataset("batch")
ds.ensure_dirs()
manifestmod.Manifest(ds.manifest_file).create(ds.name, trigger="@t").save()
for name in ("keep", "clean", "small", "patch", "drop"):
    png(ds.images_dir / f"{name}.png")
before_patch = md5(ds.images_dir / "patch.png")

calls = home / "calls.log"

FAKE_DETECT = r'''
import argparse, json, sys
from pathlib import Path
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("--batch-manifest", required=True)
p.add_argument("--thresholds", default="")
p.add_argument("--classes", default="")
p.add_argument("--dilate", type=int, default=0)
p.add_argument("--out-dir", default=None)
p.add_argument("--device", default=None)
p.add_argument("--ckpt", default=None)
p.add_argument("--cache-dir", default=None)
p.add_argument("--save-overlay", action="store_true")
a = p.parse_args()
items = json.loads(Path(a.batch_manifest).read_text(encoding="utf-8"))
Path(args_calls).open("a", encoding="utf-8").write("detect\n")
for item in items:
    stem = Path(item["image"]).stem
    if stem == "detectbad":
        print(json.dumps({"id": item["id"], "image": item["image"],
                          "error": "synthetic detect failure"}), flush=True)
        continue
    out_dir = Path(item.get("out_dir") or a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    mask = out_dir / f"{stem}.mask.png"
    if stem != "clean":
        Image.new("L", (64, 48), 255 if stem in ("patch", "small", "drop") else 0).save(mask)
    if stem == "badmask":
        mask.write_bytes(b"not a png")
    if a.save_overlay:
        Image.new("RGB", (64, 48), (90, 30, 30)).save(out_dir / f"{stem}.overlay.png")
    is_verify = "verify" in out_dir.name
    ratio = 0.0 if is_verify else {"patch": 0.12, "small": 0.02, "drop": 0.50}.get(stem, 0.0)
    print(json.dumps({"id": item["id"], "image": item["image"], "mask_path": str(mask),
                      "text_area_ratio": ratio,
                      "detections": [] if ratio == 0 else [{"label": "text"}],
                      "seconds": 0.01}), flush=True)
'''.replace("args_calls", repr(str(calls)))

FAKE_INPAINT = r'''
import argparse, json, sys
from pathlib import Path
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("--batch-manifest", required=True)
p.add_argument("--device", default=None)
p.add_argument("--checkpoint", default=None)
a = p.parse_args()
items = json.loads(Path(a.batch_manifest).read_text(encoding="utf-8"))
Path(args_calls).open("a", encoding="utf-8").write("inpaint\n")
for item in items:
    src = Image.open(item["image"])
    Image.new("RGB", src.size, (1, 2, 3)).save(item["out"])
    print(json.dumps({"id": item["id"], "image": item["image"], "out": item["out"],
                      "seconds": 0.01}), flush=True)
'''.replace("args_calls", repr(str(calls)))

fake_dir = home / "fake_ml"
fake_dir.mkdir(parents=True, exist_ok=True)
detect_py = fake_dir / "textdet.py"
inpaint_py = fake_dir / "inpaint.py"
detect_py.write_text(FAKE_DETECT, encoding="utf-8")
inpaint_py.write_text(FAKE_INPAINT, encoding="utf-8")
textmod.TEXTDET = detect_py
textmod.INPAINT = inpaint_py
# 本机 ML venv 目前没有 PIL/torch；假脚本用当前解释器（有 Pillow）跑。
textmod.cfgmod.find_ml_python = lambda _cfg: sys.executable

ret, out = run(textmod.cmd_text, ds, apply=True)
print(f"[text-batch-offline] {ret}")

launches = calls.read_text(encoding="utf-8").split()
check(launches.count("detect") == 2, f"检测子进程 2 次（全量检测 + 修补后复检，实际 {launches.count('detect')}）")
check(launches.count("inpaint") == 1, f"修补子进程 1 次（只处理命中图，实际 {launches.count('inpaint')}）")
check(len(launches) <= 3, f"5 张图总共 ≤3 次 ML 子进程（实际 {len(launches)}）")
check(ret["patched"] == 1 and ret["dropped"] == 1, f"修补 1 张、剔除 1 张（实际 {ret}）")

report = list(csv.DictReader((ds.pipe_dir / "text_report.csv").open(encoding="utf-8")))
by_file = {row["file"]: row for row in report}
check(by_file["keep.png"]["decision"] == "keep", "keep 图留在数据集")
check(by_file["small.png"]["decision"] == "keep" and "small-text" in by_file["small.png"]["notes"],
      "低于修补阈值的图只留 note、不修补")
check(by_file["patch.png"]["decision"] == "patch" and by_file["patch.png"]["patched"] == "1",
      "patch 图标记为已修补")
check(by_file["patch.png"]["verify_ratio"] == "0.0000", "修补后复检写回 verify_ratio")
check(by_file["drop.png"]["decision"] == "drop", "drop 图标记为剔除")

check(md5(ds.images_dir / "patch.png") != before_patch, "修补结果已原子替换原图")
check((ds.pipe_dir / "orig_text" / "patch.png").exists(), "修补前原图已备份到 orig_text/")
check(not (ds.pipe_dir / "masks" / "patch.mask.png").exists(), "成功修补后的掩膜默认清理")
check((ds.excluded_dir / "text" / "drop.png").exists(), "drop 图移入 _excluded/text/")

# detect-only：只跑一次检测，不修补、不备份
calls.write_text("", encoding="utf-8")
again = ds.images_dir / "patch2.png"
png(again, (50, 90, 20))
before2 = md5(again)
ret2, _out = run(textmod.cmd_text, ds, apply=True, detect_only=True)
calls2 = calls.read_text(encoding="utf-8").split()
check(calls2.count("detect") == 1 and calls2.count("inpaint") == 0,
      f"detectOnly 只启动 1 次检测、0 次修补（实际 {calls2}）")
check(md5(again) == before2, "detectOnly 不改图片像素")
check(any((ds.pipe_dir / "masks").glob("contact_sheet_*.jpg")),
      "detectOnly 产出 contact_sheet_*.jpg 拼图预览")

# export-loss-masks：不改原图，只把 255=patch 反转为 255=正常 loss
calls.write_text("", encoding="utf-8")
before_export = md5(ds.images_dir / "small.png")
ret3, _out3 = run(textmod.cmd_text, ds, apply=True, export_loss_masks=True)
check(ret3.get("loss_masks", 0) >= 5,
      f"export-loss-masks 导出掩膜（实际 {ret3.get('loss_masks')} 张）")
check(md5(ds.images_dir / "small.png") == before_export,
      "export-loss-masks 不改原图像素")
check(calls.read_text(encoding="utf-8").split().count("inpaint") == 0,
      "export-loss-masks 不启动修补")
from PIL import Image as _Image  # noqa: E402
keep_loss = _Image.open(ds.root / "masks_loss" / "keep.png").convert("L")
clean_loss = _Image.open(ds.root / "masks_loss" / "clean.png").convert("L")
patch_loss = _Image.open(ds.root / "masks_loss" / "patch.png").convert("L")
check(keep_loss.getpixel((0, 0)) == 255,
      "无文字图导出为全 255（正常 loss）")
check(clean_loss.getpixel((0, 0)) == 255 and clean_loss.size == (64, 48),
      "无 mask 的干净图也补齐全白掩膜")
check(patch_loss.getpixel((0, 0)) == 0,
      "文字掩膜导出为 0（屏蔽文字区域 loss）")

png(ds.images_dir / "detectbad.png")
png(ds.images_dir / "badmask.png")
calls.write_text("", encoding="utf-8")
ret4, _out4 = run(textmod.cmd_text, ds, apply=True, export_loss_masks=True)
check(ret4.get("failed") == 2
      and not (ds.root / "masks_loss" / "detectbad.png").exists()
      and not (ds.root / "masks_loss" / "badmask.png").exists(),
      f"导出跳过 detect-failed，单图异常计 failed 后继续（{ret4}）")
with open(ds.pipe_dir / "text_report.csv", encoding="utf-8", newline="") as fh:
    _loss_rows = {r["file"]: r for r in csv.DictReader(fh)}
check("detect-failed:" in _loss_rows["detectbad.png"].get("notes", "")
      and "loss-mask-failed:" in _loss_rows["badmask.png"].get("notes", ""),
      "导出失败原因分别保留在 text_report.csv")

# 大数据集回归：stdout 的 JSONL 结果不能被日志限长逻辑裁掉
big = home / "big_ml.py"
big.write_text(
    "import argparse, json\n"
    "p = argparse.ArgumentParser(); p.add_argument('--batch-manifest'); p.parse_known_args()\n"
    "for i in range(1, 501): print(json.dumps({'id': str(i), 'status': 'ok'}), flush=True)\n",
    encoding="utf-8",
)
big_manifest = home / "big_batch.json"
big_manifest.write_text("[]", encoding="utf-8")
big_results, big_error = textmod._run_batch(sys.executable, big, big_manifest, [])
check(len(big_results) == 500 and not big_error,
      f"500 张的 JSONL 结果全部保留（实际 {len(big_results)} 条，error={big_error!r}）")

# WO-21：--inpaint-only 必须按已有掩膜的真实像素占比决定 keep/patch/drop
ds2 = cfg.dataset("inpaintonly")
ds2.ensure_dirs()
for name in ("empty", "mid", "full"):
    png(ds2.images_dir / f"{name}.png")
mask_dir = ds2.pipe_dir / "masks"
mask_dir.mkdir(parents=True, exist_ok=True)
Image.new("L", (64, 48), 0).save(mask_dir / "empty.mask.png")
mid_mask = Image.new("L", (64, 48), 0)
for y in range(10):
    for x in range(64):
        mid_mask.putpixel((x, y), 255)
mid_mask.save(mask_dir / "mid.mask.png")
Image.new("L", (64, 48), 255).save(mask_dir / "full.mask.png")
ret_mask, _ = run(textmod.cmd_text, ds2, apply=False, inpaint_only=True)
report_mask = {row["file"]: row for row in
               csv.DictReader((ds2.pipe_dir / "text_report.csv").open(encoding="utf-8"))}
check(report_mask["empty.png"]["decision"] == "keep"
      and "mask-empty" in report_mask["empty.png"]["notes"],
      f"--inpaint-only 空掩膜判 keep（{report_mask['empty.png']['decision']}/{report_mask['empty.png']['notes']}）")
check(report_mask["mid.png"]["decision"] == "patch",
      f"--inpaint-only 20% 掩膜判 patch（{report_mask['mid.png']['decision']}）")
check(report_mask["full.png"]["decision"] == "drop",
      f"--inpaint-only 全屏掩膜判 drop（{report_mask['full.png']['decision']}）")

# WO-21：text-rollback 恢复原图后同步把 text_report.csv 的 patched 清零
st_rollback = pstate.load(ds)
st_rollback.record("patch.png", patched=True)
st_rollback.save()
rollback, _ = run(textmod.cmd_text_rollback, ds, apply=True)
report_after = {row["file"]: row for row in
                csv.DictReader((ds.pipe_dir / "text_report.csv").open(encoding="utf-8"))}
check(rollback.get("restored") == 1 and md5(ds.images_dir / "patch.png") == before_patch,
      "text-rollback 恢复原图")
check(report_after["patch.png"]["patched"] == "0",
      f"text-rollback 把 patched 置 0（实际 {report_after['patch.png']['patched']}）")
check(pstate.load(ds).get("patch.png").get("patched") is False,
      "text-rollback 同步把 per_image.json 的 patched 置回 False")

if KEEP:
    print(f"  现场保留在 {home}")
else:
    shutil.rmtree(home, ignore_errors=True)

print("")
if errors:
    print(f"[text-batch-offline] {passed} 项通过，{len(errors)} 项失败：")
    for item in errors:
        print(f"  - {item}")
    sys.exit(1)
print(f"[text-batch-offline] {passed} 项通过，ALL OK")
