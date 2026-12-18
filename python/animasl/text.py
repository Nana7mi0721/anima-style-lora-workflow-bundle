"""Text detection + inpainting stage.

Two small GPU scripts do the heavy lifting (they live next to this file so the
bundle stays self-contained):

    ml/textdet.py   RF-DETR-Seg (mayocream koharu-layout-rfdetr-seg-2xl-1152)
                    -> 8-bit mask at the ORIGINAL resolution (255 = patch me)
    ml/inpaint.py   LaMa-manga -> repaint the masked pixels in place

They run under the ML interpreter (``ml_python`` setting -> ``<runtime>/venv`` ->
``<bundle>/python/.venv`` -> the dataset interpreter), never under the toolchain
interpreter, because only that one has torch+rfdetr.

Policy (all thresholds live in ``animasl.config.json`` so they are tunable):

    ratio <= text_warn_ratio                  keep
    text_warn_ratio < ratio <= text_drop_ratio patch (detect_only: report only)
    ratio >  text_drop_ratio                  drop   -> _excluded/text/

Patching necessarily invalidates every caption written before it: auto-taggers
describe the pixels they saw, and those pixels are gone.  So a successful patch
marks the `wash` stage stale.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
import time
import csv
from pathlib import Path

from . import config as cfgmod
from . import manifest
from . import state as pstate
from .progress import emit as progress_emit
from .curate import _match_name, _name_tokens, move_excluded, probe_image, write_csv

ML_DIR = Path(__file__).resolve().parent / "ml"
TEXTDET = ML_DIR / "textdet.py"
INPAINT = ML_DIR / "inpaint.py"

DEFAULT_THRESHOLDS = "text=0.30,onomatopoeia=0.25,bubble=0.5,panel=0.5"


def _run(py: str, script: Path, args: list[str], timeout: int = 1800) -> dict:
    """Run one ML script and return the JSON object it printed on stdout."""
    cmd = [py, "-X", "utf8", str(script)] + args
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                          encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        tail = (proc.stderr or "").strip().splitlines()[-6:]
        raise RuntimeError(f"{script.name} exit {proc.returncode}: " + " | ".join(tail))
    payload = None
    for line in reversed((proc.stdout or "").strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                payload = json.loads(line)
                break
            except Exception:
                continue
    if payload is None:
        tail = (proc.stderr or "").strip().splitlines()[-4:]
        raise RuntimeError(f"{script.name} produced no JSON: " + " | ".join(tail))
    payload["_seconds"] = round(time.time() - t0, 2)
    return payload


def _run_safe(py: str, script: Path, args: list[str], timeout: int = 1800) -> tuple[dict | None, str]:
    try:
        return _run(py, script, args, timeout=timeout), ""
    except Exception as exc:
        return None, str(exc)[:300]


def _write_json(path: Path, data) -> None:
    """Atomic manifest write (a crashed batch must never leave half JSON)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _relay_progress(phase: str, payload: dict) -> None:
    """把 ML 子进程的 @@PROGRESS 转发出去（标上所属阶段）。"""
    try:
        done = int(payload.get("done") or 0)
        total = int(payload.get("total") or 0)
    except (TypeError, ValueError):
        return
    if total > 0:
        progress_emit(done, total, phase)


def _run_batch(py: str, script: Path, manifest: Path, extra: list[str] | None = None,
               timeout: int = 7200, on_progress=None) -> tuple[list[dict], str]:
    """Run one ML script in batch mode; collect its JSONL results.

    The script loads its model exactly once and emits one JSON object per image
    on stdout (errors included).  Stderr is drained on a thread so a verbose
    detector cannot fill the pipe and deadlock the child.
    """
    cmd = [py, "-X", "utf8", str(script)] + [str(x) for x in (extra or [])] + [
        "--batch-manifest", str(manifest),
    ]
    t0 = time.time()
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
    )
    out_lines: list[str] = []
    err_lines: list[str] = []

    def _drain(stream, sink, cap=False):
        try:
            for line in stream:
                stripped = line.rstrip()
                if stripped.startswith("@@PROGRESS "):
                    if on_progress is not None:
                        try:
                            payload = json.loads(stripped[len("@@PROGRESS "):])
                        except Exception:
                            payload = None
                        if isinstance(payload, dict):
                            try:
                                on_progress(payload)
                            except Exception:
                                pass
                    continue
                sink.append(stripped)
                # stdout 是每图一条 JSONL 的结果通道，绝不能裁剪；只有 stderr
                # 的日志尾巴可以限长（>400 张的数据集曾因此丢前面所有结果）。
                if cap and len(sink) > 400:
                    del sink[:200]
        except Exception:
            pass

    threads = [
        threading.Thread(target=_drain, args=(proc.stdout, out_lines), daemon=True),
        threading.Thread(target=_drain, args=(proc.stderr, err_lines, True), daemon=True),
    ]
    for thread in threads:
        thread.start()
    error = ""
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        error = f"{script.name} timed out after {timeout}s"
    for thread in threads:
        thread.join(timeout=5)

    results: list[dict] = []
    for line in out_lines:
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            parsed = json.loads(line)
        except Exception:
            continue
        if isinstance(parsed, dict):
            parsed["_seconds_batch"] = round(time.time() - t0, 2)
            results.append(parsed)
    if proc.returncode not in (0, None) and not error:
        tail = " | ".join(err_lines[-6:])
        error = f"{script.name} exit {proc.returncode}: {tail}"[:500]
    return results, error


def _make_contact_sheets(ds, files_by_id, row_by_id, ids, masks_dir: Path,
                         cols: int = 4, rows: int = 4, cell: int = 384) -> list[Path]:
    """Compose detectOnly overlays into 4x4 contact sheets for quick visual review."""
    try:
        from PIL import Image, ImageDraw
    except Exception:
        return []
    entries = []
    for rid in ids:
        f = files_by_id[rid][0]
        overlay = masks_dir / f"{f.stem}.overlay.png"
        if overlay.exists():
            entries.append((overlay, row_by_id[rid]))
    if not entries:
        return []
    out: list[Path] = []
    label_h = 26
    per_sheet = cols * rows
    for sheet_index, start in enumerate(range(0, len(entries), per_sheet), 1):
        chunk = entries[start:start + per_sheet]
        canvas = Image.new("RGB", (cols * cell, rows * (cell + label_h)), (18, 18, 18))
        draw = ImageDraw.Draw(canvas)
        for index, (overlay_path, row) in enumerate(chunk):
            with Image.open(overlay_path) as overlay:
                image = overlay.convert("RGB")
            image.thumbnail((cell - 8, cell - 8), Image.LANCZOS)
            x = (index % cols) * cell + (cell - image.width) // 2
            y = (index // cols) * (cell + label_h) + (cell - image.height) // 2
            canvas.paste(image, (x, y))
            label = (
                f"#{start + index + 1} {row['file'][:26]} "
                f"ratio={row.get('text_area_ratio') or '-'} filter={row.get('filtered') or 0}"
            )
            draw.text(((index % cols) * cell + 6, (index // cols) * (cell + label_h) + cell + 4),
                      label, fill=(235, 235, 235))
        path = masks_dir / f"contact_sheet_{sheet_index:04d}.jpg"
        canvas.save(path, format="JPEG", quality=90)
        out.append(path)
    return out


def cmd_text_rollback(ds, names: str = "", apply: bool = False, work_set=None) -> dict:
    """把 `orig_text/` 里的原图搬回去（撤销 text 阶段的修补）。

    真实使用踩过的坑（fanzzz 复盘点名）：RF-DETR 会把两样东西当成文字 ———
    纯白 censor bar（大面积平坦色块）与抬起的小腿 + 黑高跟鞋（大面积裸露皮肤/肢体），
    LaMa 一补就不可逆。当时那两张是人工从 danbooru 重下原始字节救回来的，而
    `_pipeline/orig_text/` 里本来就躺着**修补前的原图**，只是没有回去的路。
    修补成功的那一刻 `images/<stem>.txt` 描述的仍是修补前的图，所以回滚后
    必须让依赖 caption 的阶段重跑（这里 invalidate_from("wash")）。

    工作集 = 图桶（images/、clean/、watermark/ …）优先、00_raw 兜底，跟 rename 的编号
    范围一致；备份也是按 stem 扁平存的，跨桶重号会张冠李戴（见 curate.cmd_rename）。
    """
    backup_dir = ds.pipe_dir / "orig_text"
    if not backup_dir.exists():
        print(f"[rollback] 没有 {backup_dir} —— 这个数据集没跑过 text --apply（或备份已被删）")
        return {"count": 0, "restored": 0}

    tokens = _name_tokens(names) if names else []
    # 工作集优先：桶布局下 images/ 是空的，只认它会让回滚一个备份都对不上
    files = ds.work_images(work_set) or ds.raw_images()

    def _match(img: Path) -> bool:
        if not tokens:
            return True
        return _match_name(img.name, tokens)

    todo: list[tuple[Path, Path]] = []
    for bak in sorted(backup_dir.iterdir()):
        if not bak.is_file() or ".inpainted-bad" in bak.name:
            continue
        target = (next((f for f in files if f.name == bak.name), None)
                  or next((f for f in files if f.stem == bak.stem), None))
        if target is not None and _match(target):
            todo.append((bak, target))

    if not todo:
        n_all = len([p for p in backup_dir.iterdir() if p.is_file()])
        print(f"[rollback] orig_text/ 里有 {n_all} 个备份，但没有一个对得上当前图桶"
              + (f"（筛选 names={names}）" if names else "（图可能已被 rename/exclude）"))
        return {"count": 0, "restored": 0}

    print(f"[rollback] {len(todo)} 张会从 orig_text/ 恢复到修补前"
          + ("" if apply else "（dry-run：加 --apply 才写盘）"))
    for bak, target in todo:
        print(f"  {'恢复' if apply else '会恢复'} {target.name}  <-  orig_text/{bak.name}")
        if apply:
            shutil.copy2(bak, target)

    if apply:
        # 回滚也要让 text_report.csv 反映现状：`patched` 是下游 wash 判断
        # “水印已经没了”的依据，恢复原图后必须清零，否则会把真实水印标签剥掉。
        report = ds.pipe_dir / "text_report.csv"
        if report.is_file():
            with open(report, encoding="utf-8", newline="") as fh:
                report_rows = list(csv.DictReader(fh))
            restored_stems = {target.stem for _bak, target in todo}
            changed = 0
            for row in report_rows:
                if Path(str(row.get("file") or "")).stem not in restored_stems:
                    continue
                if str(row.get("patched") or "").strip().lower() in ("1", "true", "yes"):
                    row["patched"] = "0"
                    changed += 1
            if changed:
                write_csv(report, report_rows)
        st = pstate.load(ds)
        for _bak, target in todo:
            st.record(target.name, patched=False,
                      history={"what": "text-rollback", "patched": False})
        st.save()
        mf = manifest.load(ds)
        mf.invalidate_from("wash")
        mf.save()
        print("[rollback] 已恢复原图 -> wash/review/config 标记为 stale"
              "（caption 描述的仍是修补前的图，接着跑 wash 或 review-list）")
    return {"count": len(todo), "restored": len(todo) if apply else 0}


def cmd_text(ds, apply: bool = False, rules_over: dict | None = None, dilate: int = 6,
             device: str = "", classes: str = "text,onomatopoeia", limit: int = 0,
             detect_only: bool = False, inpaint_only: bool = False,
             keep_masks: bool | None = None, work_set=None,
             masks_tag: str = "", export_loss_masks: bool = False) -> dict:
    ds.ensure_dirs()
    cfg = ds.cfg
    rules = dict(rules_over or {})
    if keep_masks is None:
        # 掩膜是中间产物：修补成功后它就没人用了（除了 `--inpaint-only` 想复用）。
        # 默认清理掉本次修补用过的那些，避免 `_pipeline/masks/` 一直躺着几百个文件。
        keep_masks = pstate.hygiene(ds, "keep_masks", False)
    warn = float(rules.get("text_warn_ratio", cfg.get("screen", {}).get("text_warn_ratio", 0.08)))
    drop = float(rules.get("text_drop_ratio", cfg.get("screen", {}).get("text_drop_ratio", 0.30)))
    # Patching is gated at `warn` by default: a 1 % watermark is handled by the
    # caption (tag `watermark`), while a 10 % text block physically ruins the
    # training image.  --patch-small lowers the gate so every detection is
    # repainted (and the rest of the run is proportionally slower).
    patch_min = float(rules.get("patch_min_ratio", warn))
    thresholds = str(rules.get("thresholds", cfg.get("text_thresholds", DEFAULT_THRESHOLDS)))

    py = cfgmod.find_ml_python(cfg)
    layout_ckpt = cfgmod.find_model(cfg, "layout")
    inpaint_ckpt = cfgmod.find_model(cfg, "inpaint")
    cache_dir = cfgmod.runtime_dir() / "ml_cache"
    clean_tag = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(masks_tag or "").strip()).strip("._-")
    masks_dir = (ds.pipe_dir / "masks" / clean_tag) if clean_tag else (ds.pipe_dir / "masks")
    backup_dir = ds.pipe_dir / "orig_text"
    loss_masks_dir = ds.root / "masks_loss"
    masks_dir.mkdir(parents=True, exist_ok=True)
    meta_file = masks_dir / "_run_meta.json"
    if meta_file.is_file() and not inpaint_only:
        try:
            prev_meta = json.loads(meta_file.read_text(encoding="utf-8"))
            if (prev_meta.get("thresholds") != thresholds
                    or prev_meta.get("classes") != classes):
                print(
                    f"[text] ⚠️ {masks_dir.name}/ 上一轮元数据不同"
                    f"（旧 thresholds={prev_meta.get('thresholds')}, classes={prev_meta.get('classes')}；"
                    f"本次将覆盖。要隔离不同阈值轮次请传 --masks-tag / masksTag）"
                )
        except Exception:
            pass
    detect_args = ["--thresholds", thresholds, "--classes", classes, "--dilate", str(dilate)]
    # export_loss_masks 是检测的另一种消费方式：不改原图，只把掩膜反转为
    # sd-scripts 的 loss 权重图（255=正常 loss，0=屏蔽文字区域）。
    preview_only = detect_only or export_loss_masks
    if preview_only:
        detect_args.append("--save-overlay")
    if rules.get("fp_filter", cfg.get("text_fp_filter", True)) is False:
        detect_args.append("--no-fp-filter")
    if rules.get("fp_std") is not None:
        detect_args += ["--fp-std", str(rules["fp_std"])]
    if rules.get("fp_edge") is not None:
        detect_args += ["--fp-edge", str(rules["fp_edge"])]
    if device:
        detect_args += ["--device", device]
    if layout_ckpt:
        detect_args += ["--ckpt", str(layout_ckpt), "--cache-dir", str(cache_dir)]
    inpaint_args = ["--device", device] if device else []
    if inpaint_ckpt:
        inpaint_args += ["--checkpoint", str(inpaint_ckpt)]

    # 工作集优先（图桶 = 成品分组；桶布局下 images/ 常常是空的），没有桶才退回 00_raw
    files = ds.work_images(work_set) or ds.raw_images()
    if limit:
        files = files[:limit]
    if not files:
        print("[text] 没有图片（图桶与 00_raw/ 都为空）")
        return {"count": 0}

    print(f"[text] {len(files)} 张图  占比 >{drop:.0%} 剔除 / >{patch_min:.2%} 修补 / "
          f"classes={classes} dilate={dilate}"
          f"{'（仅检测）' if detect_only else ''}"
          f"{'（导出 masks_loss）' if export_loss_masks else ''}")
    if not TEXTDET.exists() or not INPAINT.exists():
        print(f"[text] ! 缺少 ML 脚本：{TEXTDET} / {INPAINT}")
        return {"count": 0, "failed": len(files)}

    from .curate import load_meta
    meta = load_meta(ds)
    rows: list[dict] = []
    files_by_id: dict[str, tuple[Path, dict, dict]] = {}
    row_by_id: dict[str, dict] = {}
    for idx, f in enumerate(files, 1):
        rid = str(idx)
        info = probe_image(f)
        m = meta.get(f.name, {})
        row = {"file": f.name, "width": info["width"], "height": info["height"],
               "detections": 0, "text_area_ratio": "", "decision": "keep", "patched": 0,
               "verify_ratio": "", "filtered": 0, "censor_bar": 0, "seconds": "", "notes": ""}
        rows.append(row)
        files_by_id[rid] = (f, info, m)
        row_by_id[rid] = row

    used_masks: list[Path] = []
    patched = 0
    failed = 0
    small = 0
    patched_ids: list[str] = []
    detect_ids: list[str] = []
    t_start = time.time()

    # ---- Stage A: detect every image in ONE model-loaded process -----------
    for rid, (f, _info, _m) in files_by_id.items():
        mask_path = masks_dir / f"{f.stem}.mask.png"
        if inpaint_only and mask_path.exists():
            row = row_by_id[rid]
            try:
                import numpy as np
                from PIL import Image

                with Image.open(mask_path) as mask:
                    arr = np.asarray(mask.convert("L"), dtype=np.uint8)
                ratio = float((arr > 0).mean())
            except Exception as exc:
                row["notes"] = "mask-read-failed:" + str(exc)[:120]
                failed += 1
                continue
            row["text_area_ratio"] = f"{ratio:.4f}"
            if ratio <= 0:
                row["notes"] = "mask-empty"
                row["decision"] = "keep"
            elif ratio > drop:
                row["notes"] = "mask-overdrop"
                row["decision"] = "drop"
            elif ratio >= patch_min:
                row["notes"] = "mask-only"
                row["decision"] = "patch"
            else:
                row["notes"] = "small-text(未达修补阈值)"
                row["decision"] = "keep"
                small += 1
        else:
            detect_ids.append(rid)

    if detect_ids:
        detect_manifest = ds.pipe_dir / "text_batch_detect.json"
        _write_json(
            detect_manifest,
            [{"id": rid, "image": str(files_by_id[rid][0]), "out_dir": str(masks_dir)}
             for rid in detect_ids],
        )
        print(f"[text] 检测批次 {len(detect_ids)} 张（模型只加载一次）...")
        detect_seen = [False]

        def _detect_progress(payload: dict) -> None:
            detect_seen[0] = True
            _relay_progress("detect 1/3", payload)

        results, batch_err = _run_batch(py, TEXTDET, detect_manifest, detect_args,
                                        on_progress=_detect_progress)
        by_id = {str(item.get("id")): item for item in results if item.get("id") is not None}
        for pos, rid in enumerate(detect_ids, 1):
            f, _info, m = files_by_id[rid]
            row = row_by_id[rid]
            res = by_id.get(rid)
            if not detect_seen[0]:
                # 子进程没报进度（旧脚本 / 假脚本）时由编排层兜底
                progress_emit(pos, len(detect_ids), "detect 1/3")
            if res is None or res.get("error"):
                detail = (res or {}).get("error") or batch_err or "batch 没有返回该图"
                row["notes"] = "detect-failed:" + str(detail)[:160]
                failed += 1
                print(f"[text] detect {pos}/{len(detect_ids)} {f.name} 失败：{str(detail)[:90]}")
                continue
            ratio = float(res.get("text_area_ratio") or 0.0)
            dets = res.get("detections") or []
            cb_n = sum(1 for d in dets if isinstance(d, dict) and d.get("filtered") == "suspected-censor-bar")
            row["detections"] = len(dets)
            row["filtered"] = int(res.get("filtered_detections") or 0)
            row["censor_bar"] = cb_n
            if cb_n:
                row["notes"] = (row["notes"] + f"|censor-bar-skipped({cb_n})").strip("|")
            row["text_area_ratio"] = f"{ratio:.4f}"
            row["seconds"] = res.get("seconds", "")
            decision = "keep"
            if ratio > 0:
                if ratio > drop:
                    decision = "drop"
                elif ratio >= patch_min:
                    decision = "patch"
                else:
                    row["notes"] = (row["notes"] + "|small-text(未达修补阈值)").strip("|")
                    small += 1
            row["decision"] = decision
            if decision == "patch" and not apply:
                row["notes"] = (row["notes"] + "|dry-run").strip("|")
            if pos % 10 == 0 or pos == len(detect_ids):
                print(f"[text] detect {pos}/{len(detect_ids)}  {(time.time() - t_start) / 60:.1f} min  "
                      f"失败 {failed}")
        if detect_only:
            sheets = _make_contact_sheets(ds, files_by_id, row_by_id, detect_ids, masks_dir)
            if sheets:
                print(f"[text] detectOnly 拼图预览 {len(sheets)} 张 -> {masks_dir}/contact_sheet_*.jpg")

    # ---- Export loss masks: invert 255=patch -> 255=normal loss -------------- 
    exported = 0
    if export_loss_masks:
        try:
            import numpy as np
            from PIL import Image

            loss_masks_dir.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            failed += sum(1 for rid in files_by_id
                          if "detect-failed:" not in str((row_by_id.get(rid) or {}).get("notes") or ""))
            print(f"[text] ! masks_loss 导出失败：{type(exc).__name__}: {exc}")
        else:
            for rid, (f, _info, _m) in files_by_id.items():
                row = row_by_id.get(rid) or {}
                if "detect-failed:" in str(row.get("notes") or ""):
                    continue
                try:
                    mask_path = masks_dir / f"{f.stem}.mask.png"
                    if mask_path.exists():
                        with Image.open(mask_path) as mask:
                            arr = 255 - np.asarray(mask.convert("L"), dtype=np.uint8)
                    else:
                        # 没有检测到文字的图也必须有一张同尺寸全白掩膜；
                        # 否则 makecfg 的 conditioning_data_dir 会让训练器缺图。
                        with Image.open(f) as image:
                            width, height = image.size
                        arr = np.full((height, width), 255, dtype=np.uint8)
                    dest = loss_masks_dir / f"{f.stem}.png"
                    tmp = dest.with_name(f".{dest.stem}.tmp.png")
                    Image.fromarray(arr, mode="L").save(tmp, format="PNG", optimize=True)
                    tmp.replace(dest)
                    exported += 1
                except Exception as exc:
                    failed += 1
                    row["notes"] = (str(row.get("notes") or "")
                                    + f"|loss-mask-failed:{type(exc).__name__}:{str(exc)[:100]}").strip("|")
                    print(f"[text] masks_loss {f.name} 导出失败：{type(exc).__name__}: {exc}")
            print(f"[text] masks_loss 导出 {exported} 张 -> {loss_masks_dir}"
                  "（255=正常 loss，0=屏蔽文字区域）")

    # ---- Stage B: inpaint every patch candidate in ONE process -------------
    if apply and not detect_only and not export_loss_masks:
        patch_ids = [rid for rid, row in row_by_id.items()
                     if row["decision"] == "patch" and not row["patched"]]
        patch_items: list[dict] = []
        for rid in patch_ids:
            f, _info, _m = files_by_id[rid]
            mask_path = masks_dir / f"{f.stem}.mask.png"
            row = row_by_id[rid]
            if not mask_path.exists():
                row["notes"] = (row["notes"] + "|no-mask").strip("|")
                continue
            backup_dir.mkdir(parents=True, exist_ok=True)
            bak = backup_dir / f.name
            if not bak.exists():
                shutil.copy2(f, bak)
            tmp = f.with_name(f.stem + ".patched" + f.suffix)
            patch_items.append({"id": rid, "image": str(f), "mask": str(mask_path), "out": str(tmp)})

        if patch_items:
            inpaint_manifest = ds.pipe_dir / "text_batch_inpaint.json"
            _write_json(inpaint_manifest, patch_items)
            print(f"[text] 修补批次 {len(patch_items)} 张（模型只加载一次）...")
            inpaint_seen = [False]

            def _inpaint_progress(payload: dict) -> None:
                inpaint_seen[0] = True
                _relay_progress("inpaint 2/3", payload)

            results, batch_err = _run_batch(py, INPAINT, inpaint_manifest, inpaint_args,
                                            on_progress=_inpaint_progress)
            by_id = {str(item.get("id")): item for item in results if item.get("id") is not None}
            for pos, rid in enumerate([item["id"] for item in patch_items], 1):
                item = next(it for it in patch_items if it["id"] == rid)
                f, _info, _m = files_by_id[rid]
                row = row_by_id[rid]
                res = by_id.get(rid)
                out = Path(item["out"])
                if not inpaint_seen[0]:
                    progress_emit(pos, len(patch_items), "inpaint 2/3")
                if res is None or res.get("error") or not out.exists():
                    detail = (res or {}).get("error") or batch_err or "没有产出修补图"
                    row["notes"] = (row["notes"] + "|inpaint-failed:" + str(detail)[:120]).strip("|")
                    failed += 1
                    continue
                out.replace(f)
                patched += 1
                row["patched"] = 1
                patched_ids.append(rid)
                used_masks.append(masks_dir / f"{f.stem}.mask.png")
            print(f"[text] 修补完成 {patched}/{len(patch_items)}  "
                  f"{(time.time() - t_start) / 60:.1f} min")

    # ---- Stage C: verify patched pixels in ONE process ---------------------
    if patched_ids and not detect_only:
        verify_dir = masks_dir / "verify"
        verify_manifest = ds.pipe_dir / "text_batch_verify.json"
        _write_json(
            verify_manifest,
            [{"id": rid, "image": str(files_by_id[rid][0]), "out_dir": str(verify_dir)}
             for rid in patched_ids],
        )
        print(f"[text] 复检批次 {len(patched_ids)} 张...")
        verify_seen = [False]

        def _verify_progress(payload: dict) -> None:
            verify_seen[0] = True
            _relay_progress("verify 3/3", payload)

        results, batch_err = _run_batch(py, TEXTDET, verify_manifest, detect_args,
                                        on_progress=_verify_progress)
        by_id = {str(item.get("id")): item for item in results if item.get("id") is not None}
        for pos, rid in enumerate(patched_ids, 1):
            row = row_by_id[rid]
            res = by_id.get(rid)
            if not verify_seen[0]:
                progress_emit(pos, len(patched_ids), "verify 3/3")
            if res is None or res.get("error"):
                row["notes"] = (row["notes"] + "|verify-failed").strip("|")
                continue
            vratio = float(res.get("text_area_ratio") or 0)
            row["verify_ratio"] = f"{vratio:.4f}"
            if vratio > warn:
                row["notes"] = (row["notes"] + "|residual-text").strip("|")

    drops: list[tuple[Path, str, dict]] = []
    if apply and not export_loss_masks:
        for rid, row in row_by_id.items():
            if row["decision"] != "drop":
                continue
            f, _info, m = files_by_id[rid]
            drops.append((f, "text", {"post_id": m.get("post_id", ""), "source": m.get("source", ""),
                                      "rule": f"text_area_ratio>{drop}",
                                      "detail": f"{row['text_area_ratio']} dets={row['detections']}",
                                      "decided_by": "rule"}))

    write_csv(ds.pipe_dir / "text_report.csv", rows)
    _write_json(meta_file, {
        "at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "thresholds": thresholds,
        "classes": classes,
        "dilate": int(dilate),
        "warn_ratio": warn,
        "drop_ratio": drop,
        "patch_min_ratio": patch_min,
        "detect_only": bool(detect_only),
        "export_loss_masks": bool(export_loss_masks),
        "inpaint_only": bool(inpaint_only),
        "masks_tag": clean_tag,
        "count": len(rows),
    })
    if apply and drops:
        n = move_excluded(ds, drops)
        print(f"[text] 剔除 {n} 张（文字占比 > {drop:.0%}）-> {ds.excluded_dir / 'text'}/")

    if patched:
        mf = manifest.ensure(ds)
        if mf.stage_status("wash") == "done":
            mf.invalidate_from("wash")
            mf.save()
            print("[text] 已修补图片 -> wash/review/config 标记为 stale（caption 描述的是修补前的图）")

    kept = len(rows) - len(drops)
    cb_imgs = [r["file"] for r in rows if r.get("censor_bar")]
    print(f"[text] 完成：{len(rows)} 张，keep {kept - patched}，patch {patched}，"
          f"drop {len(drops)}，小字保留 {small}，失败 {failed}；报告 {ds.pipe_dir / 'text_report.csv'}"
          f"{'' if apply else '（dry-run：加 --apply 才写盘）'}")
    if small and patch_min > 0.001:
        print(f"[text] ⚠️ 口径提示：有 {small} 张图检出小面积文字（≤{patch_min:.0%}，未达默认修补阈值），"
              f"因此未计入 patch。切勿仅凭 patch=0 误判为“无需修补”！")
        print("         差分/小拟声词场景如需清理小字，请用 patchSmall:true（建议先 detectOnly:true + "
              "patchSmall:true 看拼图确认，并考虑 dilate:12~16 吃掉描边）。")
    elif patch_min <= 0.001 and dilate <= 6 and (patched or detect_only):
        print("         提示：小字/拟声词带白色描边时 dilate=6 可能留白边，如复核见白块可调至 dilate=12~16。")
    if cb_imgs:
        print(f"[text] ℹ️ 已自动跳过疑似审查条（censor bar）的检测 {len(cb_imgs)} 张："
              + "、".join(cb_imgs[:8]) + (" …" if len(cb_imgs) > 8 else "")
              + "（建议在 contact sheet 里确认）")
    if patched:
        print("         提示：原图已修改，下一步派视觉子代理看图前请重跑 thumbs（或核对 thumbs 时间戳 > 原图 mtime）。")
    backup_used = cfgmod.dir_bytes(backup_dir)
    if backup_used:
        # 唯一会与图片本体同量级的东西：修补是破坏性的，所以每张被修补的图都留了一份原图。
        print(f"         修补前原图备份 {cfgmod.human_bytes(backup_used)} -> {backup_dir}"
              "（确认修补结果没问题后可以整个删掉，删了就无法回退到修补前）")

    # 掩膜只在"检测 → 修补"之间活着：修好的那些留着没用（除非想复用 --inpaint-only），
    # 反复跑 text 会让 masks/ 堆到几百个小文件。所以默认清掉本次修补用掉的那批，
    # **失败/未修补的掩膜一律保留**（重试还要用）。要全留：keepMasks:true。
    freed = 0
    removed = 0
    if apply and not keep_masks:
        for mp in used_masks:
            try:
                freed += mp.stat().st_size
                mp.unlink()
                removed += 1
            except OSError:
                continue
    masks_used = cfgmod.dir_bytes(masks_dir)
    if removed:
        print(f"         掩膜已清理 {removed} 个（{cfgmod.human_bytes(freed)}）；"
              f"masks/ 现在 {cfgmod.human_bytes(masks_used)}"
              "（要留着重跑 --inpaint-only 就传 keepMasks:true）")
    elif masks_used and apply and not keep_masks:
        print(f"         masks/ 现在 {cfgmod.human_bytes(masks_used)}"
              "（含失败图与未修补图的掩膜，重试要用；要全清就手动删 masks/）")
    return {"count": len(rows), "patched": patched, "dropped": len(drops), "failed": failed,
            "small": small, "kept": kept, "masks_removed": removed, "masks_freed": freed,
            "loss_masks": exported}
