"""Native autotag stage (PixAI Tagger v1.0 primary, Camie v2 backup).

The heavy lifting happens in :mod:`animasl.ml.tagger`; this module owns the
dataset semantics:

* skip images that already have a non-empty caption or authoritative booru tags
  (``--only-missing`` is on by default);
* drop whole categories according to the dataset kind
  (style -> ``style,copyright,meta``; character -> ``character,copyright,meta``);
* write ``<bucket>/<stem>.txt`` atomically with ``", "`` separators, lowercase,
  underscores converted to spaces;
* snapshot existing captions before the first write and record
  ``caption_source="autotag"`` in ``per_image.json``.

Dry-run is the default and writes ``_pipeline/autotag_report.csv`` only.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from . import config as cfgmod
from . import manifest
from . import state as pstate
from .curate import load_meta, load_rename_map, write_csv
from .progress import emit as progress_emit
from .wash import _SYMBOL_TAGS

ML_DIR = Path(__file__).resolve().parent / "ml"
TAGGER = ML_DIR / "tagger.py"

TAGGER_DIRS = {
    "pixai-v1": "pixai-tagger-v1.0",
    "camie-v2": "camie-tagger-v2",
    "pixai-onnx": "pixai-tagger-v1.0-onnx-fp16",
}

REPORT_FIELDS = ["file", "skipped", "general_n", "char_n", "rating",
                 "dropped_cats", "status", "seconds"]


def _run_batch(py: str, script: Path, manifest_file: Path, extra: list[str],
               timeout: int = 7200, on_progress=None) -> tuple[list[dict], str]:
    """Run tagger.py once (model loaded once) and collect its JSONL output."""
    cmd = [py, "-X", "utf8", str(script)] + [str(x) for x in extra] + [
        "--batch-manifest", str(manifest_file),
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
        error = f"tagger.py timed out after {timeout}s"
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
        error = f"tagger.py exit {proc.returncode}: {tail}"[:600]
    return results, error


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.stem}.",
                               suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _caption_tag(tag: str) -> str:
    """Model tag (underscore form) -> training caption form (space form)."""
    text = re.sub(r"\s+", " ", str(tag).strip()).lower()
    if text in _SYMBOL_TAGS:
        return text
    return text.replace("_", " ")


RATING_MAP = {
    "rating:g": "safe", "rating:s": "sensitive",
    "rating:q": "questionable", "rating:e": "explicit",
    "rating_general": "safe", "rating_sensitive": "sensitive",
    "rating_questionable": "questionable", "rating_explicit": "explicit",
    "general": "safe", "safe": "safe", "sensitive": "sensitive",
    "questionable": "questionable", "explicit": "explicit", "nsfw": "explicit",
}


def _rating(categories: dict, threshold: float) -> str:
    best_score = 0.0
    best_label = ""
    for tag, score in (categories.get("rating") or {}).items():
        label = RATING_MAP.get(str(tag).strip().lower())
        if label and float(score) > best_score:
            best_score = float(score)
            best_label = label
    return best_label if best_score >= threshold else ""


def _default_drop(kind: str) -> list[str]:
    kind = (kind or "style").lower()
    if kind == "style":
        return ["style", "copyright", "meta"]
    if kind == "character":
        return ["character", "copyright", "meta"]
    return ["copyright", "meta"]


def _parse_drop(spec: str, kind: str) -> list[str]:
    text = str(spec or "").strip()
    if not text:
        return _default_drop(kind)
    if text.lower() in ("none", "-", "off"):
        return []
    return [part.strip().lower() for part in re.split(r"[,;]", text) if part.strip()]


def _has_booru_tags(ds, image: Path, rmap: dict, meta: dict) -> bool:
    row = rmap.get(image.name) or {}
    old_name = str(row.get("old_name") or image.name)
    info = meta.get(old_name) or {}
    if info.get("tags"):
        return True
    return bool(str(row.get("tags_full") or "").strip())


def _caption_path(ds, image: Path) -> Path:
    return image.with_suffix(".txt")


def cmd_autotag(ds, backend: str = "pixai-v1", general_thr: float = 0.35,
                character_thr: float = 0.50, rating_thr: float = 0.41,
                drop_categories: str = "", only_missing: bool = True,
                overwrite: bool = False, limit: int = 0,
                apply: bool = False, work_set=None) -> dict:
    ds.ensure_dirs()
    mf = manifest.ensure(ds)
    kind = str(mf.cfg("kind", "style") or "style")
    drop = _parse_drop(drop_categories, kind)

    images = ds.work_images(work_set) or ds.raw_images()
    if limit:
        images = images[:limit]
    if not images:
        print("[autotag] 没有图片（图桶与 00_raw/ 都为空）")
        return {"count": 0, "written": 0}

    rmap = load_rename_map(ds)
    meta = load_meta(ds)
    rows: list[dict] = []
    pending: list[tuple[dict, Path]] = []
    row_by_file: dict[str, dict] = {}
    skipped = 0
    for image in images:
        row = {"file": image.name, "skipped": 0, "general_n": "", "char_n": "",
               "rating": "", "dropped_cats": "", "status": "pending", "seconds": ""}
        rows.append(row)
        row_by_file[image.name] = row
        if only_missing and not overwrite:
            txt = _caption_path(ds, image)
            if txt.exists() and txt.read_text(encoding="utf-8", errors="replace").strip():
                row["skipped"] = 1
                row["status"] = "skipped-txt"
                skipped += 1
                continue
            if _has_booru_tags(ds, image, rmap, meta):
                row["skipped"] = 1
                row["status"] = "skipped-booru"
                skipped += 1
                continue
        pending.append((row, image))

    report_path = ds.pipe_dir / "autotag_report.csv"
    if not pending:
        write_csv(report_path, rows, REPORT_FIELDS)
        print(f"[autotag] {len(images)} 张：全部无需打标（已有 caption 或 booru 标签），报告 {report_path}")
        return {"count": len(images), "skipped": skipped, "written": 0}

    cfg = ds.cfg
    py = cfgmod.find_ml_python(cfg)
    model_dir = Path(cfg.models_dir) / "taggers" / TAGGER_DIRS[backend]
    manifest_file = ds.pipe_dir / "autotag_batch.json"
    _write_json(manifest_file, [
        {"id": str(index), "image": str(image)}
        for index, (_row, image) in enumerate(pending, 1)
    ])
    by_id = {str(index): row for index, (row, _image) in enumerate(pending, 1)}
    by_id_image = {str(index): image for index, (_row, image) in enumerate(pending, 1)}

    print(f"[autotag] {len(images)} 张：跳过 {skipped}，待打标 {len(pending)}；"
          f"backend={backend}  kind={kind}  drop={','.join(drop) or '(none)'}")
    print(f"[autotag] 模型 {model_dir}")
    if not TAGGER.is_file():
        print(f"[autotag] ! 缺少 ML 脚本 {TAGGER}")
        for row in rows:
            if row["status"] == "pending":
                row["status"] = "missing-tagger"
        write_csv(report_path, rows, REPORT_FIELDS)
        return {"count": len(images), "skipped": skipped, "failed": len(pending)}

    seen = [False]

    def _progress(payload: dict) -> None:
        seen[0] = True
        try:
            done = int(payload.get("done") or 0)
            total = int(payload.get("total") or 0)
        except (TypeError, ValueError):
            return
        if total > 0:
            progress_emit(done, total, "autotag")

    results, batch_error = _run_batch(
        py, TAGGER, manifest_file,
        ["--backend", backend, "--model-dir", str(model_dir), "--device", "auto",
         "--general-thr", str(general_thr), "--character-thr", str(character_thr),
         "--rating-thr", str(rating_thr)],
        on_progress=_progress,
    )
    result_by_id = {str(item.get("id")): item for item in results if item.get("id") is not None}
    if not seen[0]:
        for index in range(1, len(pending) + 1):
            progress_emit(index, len(pending), "autotag")

    to_write: list[tuple[Path, str, dict]] = []
    written = failed = oom = 0
    for index in range(1, len(pending) + 1):
        rid = str(index)
        row = by_id[rid]
        image = by_id_image[rid]
        result = result_by_id.get(rid)
        if result is None:
            row["status"] = "failed"
            row["seconds"] = ""
            failed += 1
            continue
        row["seconds"] = result.get("seconds", "")
        status = str(result.get("status") or "error")
        if status != "ok":
            row["status"] = status
            if status == "oom":
                oom += 1
            else:
                failed += 1
            continue
        categories = result.get("categories") or {}
        rating = _rating(categories, rating_thr)
        row["rating"] = rating
        kept: list[str] = []
        seen_tags: set[str] = set()
        if rating and "rating" not in drop:
            rating_tag = _caption_tag(rating)
            if rating_tag:
                kept.append(rating_tag)
                seen_tags.add(rating_tag)
        general_n = char_n = 0
        dropped_counts: list[str] = []
        for category, tags in categories.items():
            name = str(category).strip().lower()
            if name in drop:
                if tags:
                    dropped_counts.append(f"{name}:{len(tags)}")
                continue
            if name == "rating":
                continue
            if name == "general":
                general_n = len(tags)
            elif name == "character":
                char_n = len(tags)
            for tag in (tags or {}):
                caption_tag = _caption_tag(tag)
                if caption_tag and caption_tag not in seen_tags:
                    seen_tags.add(caption_tag)
                    kept.append(caption_tag)
        row["general_n"] = general_n
        row["char_n"] = char_n
        row["dropped_cats"] = ";".join(dropped_counts)
        if not kept:
            row["status"] = "empty"
            continue
        row["status"] = "ok"
        row["tag_n"] = len(kept)
        to_write.append((image, ", ".join(kept), row))

    if batch_error:
        print(f"[autotag] ⚠️ tagger 批次异常：{batch_error}")
        for row in rows:
            if row["status"] == "pending":
                row["status"] = "failed"
                failed += 1

    if apply and to_write:
        snap = pstate.snapshot_captions(
            ds, work_set=work_set, label="autotag",
            names=[image.name for image, _text, _row in to_write],
        )
        if snap:
            print(f"[autotag] caption 快照 -> {snap}")
        st = pstate.State.load(ds)
        for image, text, _row in to_write:
            _atomic_text(_caption_path(ds, image), text)
            st.record(image.name, caption=text, caption_source="autotag",
                      tag_count=int(_row.get("tag_n") or 0),
                      history={"what": "autotag", "backend": backend,
                               "tags": int(_row.get("tag_n") or 0)})
            written += 1
        st.save()
        if mf.stage_status("wash") == "done":
            mf.invalidate_from("wash")
            mf.save()
            print("[autotag] 已重写 caption -> wash/review/config 标记为 stale")
    elif to_write and not apply:
        print(f"[autotag] dry-run：{len(to_write)} 张可写入（加 --apply 才写盘）")

    write_csv(report_path, rows, REPORT_FIELDS)
    ok = sum(1 for row in rows if row["status"] == "ok")
    empty = sum(1 for row in rows if row["status"] == "empty")
    print(f"[autotag] 完成：{len(rows)} 张，ok {ok}，empty {empty}，"
          f"跳过 {skipped}，OOM {oom}，失败 {failed}，写盘 {written}；报告 {report_path}")
    return {"count": len(rows), "ok": ok, "skipped": skipped,
            "empty": empty, "oom": oom, "failed": failed, "written": written}
