"""数据集级状态：每张图一条、只追加，caption 的唯一基准是 images/<stem>.txt。

为什么要有这个模块（来自一次真实使用的复盘）
------------------------------------------------
跑完一次 72 张图的完整流程，技术卡点（去重 / 筛除 / 文字检测）全顺，成本全花在
「状态文件的所有权」上：

  * rename_map.csv 是一次性快照，第二次 rename 整文件覆盖 ⇒ 第一批 26 行的元数据没了；
  * images/*.txt 既是 wash 的输出、又是人工/视觉补标的输入，重跑 wash 会把人工
    删掉的标签从图源标签里重新并回来；
  * 图片、编号、来源、post_id、修补状态、视觉台账散在 5 个文件里，谁都能写，
    没有单一事实来源 ⇒ 72 张图里靠外部脚本救了 3 次场。

这里给出两句话的契约：

  1. `_pipeline/per_image.json` 是「这张图的一切已知事实」的唯一事实来源，
     **只追加不删除**：改名只往 old_names 里追加，跑过的阶段往 history 里追加。
  2. caption 的唯一权威副本是 `images/<stem>.txt`。下游一律读它，
     **不要读 rename_map.csv 里的 tags_full**（那是下载时的原始标签，不是成品）。

其余模块通过 State 读写这些事实：curate.rename 记编号与来源，wash 记「并入了哪些
图源标签」「哪几个标签是人删掉的」，apply-review / fix-caption 记人工改动。
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from .atomic import atomic_write_text, backup_broken

STATE_NAME = "per_image.json"
VERSION = 1
HISTORY_CAP = 30
IMG_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def now() -> str:
    """当前时间戳（本地时区、秒级）—— 别的模块记历史时用这个，别碰 _now。"""
    return _now()


def _as_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    return [str(v) for v in value if str(v)]


def _union(old, new) -> list[str]:
    """保序并集：老的在前，新的追加在后面（只追加语义）。"""
    out = _as_list(old)
    seen = set(out)
    for item in _as_list(new):
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def state_file(ds) -> Path:
    return ds.pipe_dir / STATE_NAME


def caption_path(ds, name: str) -> Path:
    """caption 的唯一权威路径：**与图同目录**的同名 .txt。

    成品图可能住在 images/ 之外的桶里（clean/、watermark/ …），caption 始终跟着图走；
    找不到图时回落到 images/（新建 caption 的默认落点）。
    """
    hit, _ = locate(ds, name)
    if hit is not None:
        return hit.with_suffix(".txt")
    return ds.images_dir / (Path(name).stem + ".txt")


def locate(ds, name: str) -> tuple[Path | None, str]:
    """在成品图桶（images/、clean/、watermark/ …）与 00_raw/ 里找这张图。

    返回 (路径, 桶名)；桶名是 "images"/"clean"/… 或 "00_raw"，找不到是 ""。
    先成品桶后 00_raw：改名前后同名时以成品为准。
    """
    stem = Path(name).stem
    bases = [(label, path) for label, path in ds.bucket_dirs()] + [("00_raw", ds.raw_dir)]
    for where, base in bases:
        if not base.exists():
            continue
        direct = base / name
        if direct.is_file():
            return direct, where
        for p in base.iterdir():
            if p.is_file() and p.stem == stem and p.suffix.lower() in IMG_EXTS:
                return p, where
    return None, ""


def resolve_name(ds, name: str) -> str:
    """把 0001 / 0001.jpg / 旧文件名 都解析成当前文件名（解析不出来就原样返回）。"""
    stem = Path(name).stem
    hit, _ = locate(ds, name)
    if hit is not None:
        return hit.name
    st = load(ds)
    if stem in st.images:
        return stem
    for cur, item in st.images.items():
        if stem == Path(cur).stem or stem in _as_list(item.get("old_names")):
            return cur
    for cur, item in st.images.items():
        for old in _as_list(item.get("old_names")):
            if Path(old).stem == stem:
                return cur
    return name


class State:
    """`_pipeline/per_image.json` 的读写封装。"""

    def __init__(self, ds, data: dict | None = None) -> None:
        self.ds = ds
        self.path = state_file(ds)
        data = data or {}
        self.data = {
            "version": VERSION,
            "dataset": data.get("dataset") or ds.name,
            "created_at": data.get("created_at") or _now(),
            "updated_at": data.get("updated_at") or "",
            "images": data.get("images") or {},
            "batches": data.get("batches") or [],
        }

    # -- 读写 ----------------------------------------------------------
    @classmethod
    def load(cls, ds) -> "State":
        path = state_file(ds)
        if not path.exists():
            return cls(ds)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            # 状态文件坏了不能挡流程：留个 .broken 副本，从空状态继续
            try:
                path.replace(path.with_suffix(".json.broken"))
            except Exception:
                pass
            return cls(ds)
        if not isinstance(data, dict):
            return cls(ds)
        return cls(ds, data)

    def save(self) -> Path:
        self.data["updated_at"] = _now()
        self.data["version"] = VERSION
        text = json.dumps(self.data, ensure_ascii=False, indent=2, sort_keys=True)
        return atomic_write_text(self.path, text + "\n")

    # -- 查询 ----------------------------------------------------------
    @property
    def images(self) -> dict:
        return self.data["images"]

    def get(self, name: str) -> dict:
        return self.images.get(name) or {}

    def has(self, name: str) -> bool:
        return name in self.images

    def names(self) -> list[str]:
        return sorted(self.images)

    def find_by_old_name(self, old: str) -> str:
        if old in self.images:
            return old
        stem = Path(old).stem
        for cur, item in self.images.items():
            for candidate in _as_list(item.get("old_names")):
                if candidate == old or Path(candidate).stem == stem:
                    return cur
        return ""

    def merged_tags(self, name: str) -> list[str]:
        """上一次 wash 从图源标签里并进来的标签（用来识别「人删掉的」）。"""
        return _as_list(self.get(name).get("merged_tags"))

    def manual_removed(self, name: str) -> list[str]:
        return _as_list(self.get(name).get("manual_removed"))

    def caption(self, name: str) -> str:
        """权威 caption：优先读 images/<stem>.txt，读不到回落到状态里记的副本。"""
        path = caption_path(self.ds, name)
        if path.exists():
            try:
                return path.read_text(encoding="utf-8")
            except Exception:
                pass
        return str(self.get(name).get("caption") or "")

    # -- 写入 ----------------------------------------------------------
    def record(self, name: str, **fields) -> dict:
        """把已知事实并进这条记录。只追加：old_names / merged_tags / manual_removed
        取并集，history 追加，标量字段覆盖（None 与空串不覆盖）。"""
        item = self.images.setdefault(
            name,
            {"name": name, "stem": Path(name).stem, "first_seen": _now()},
        )
        history = fields.pop("history", None)
        for key, value in fields.items():
            if value is None:
                continue
            if key in ("old_names", "merged_tags", "manual_removed"):
                item[key] = _union(item.get(key), value)
            elif key == "vision" and isinstance(value, dict):
                merged = dict(item.get("vision") or {})
                merged.update(value)
                item["vision"] = merged
            elif isinstance(value, str) and value == "" and key not in ("caption",):
                continue
            else:
                item[key] = value
        item["name"] = name
        item["stem"] = Path(name).stem
        item["updated_at"] = _now()
        if history:
            rows = item.get("history") or []
            rows.append({"at": item["updated_at"], **history})
            item["history"] = rows[-HISTORY_CAP:]
        return item

    def note_manual_removed(self, name: str, tags) -> list[str]:
        """记住「这几个标签是人为删掉的」，重跑 wash 时不再从图源标签复活。"""
        clean = [t for t in _as_list(tags) if t]
        if not clean:
            return self.manual_removed(name)
        self.record(name, manual_removed=clean, history={"what": "manual-remove", "tags": clean})
        return self.manual_removed(name)

    def clear_manual_removed(self, name: str, tags=None) -> list[str]:
        """把标签从「人为删除」名单里放出来（下次 wash 可以重新并入）。"""
        item = self.get(name)
        keep = set(_as_list(item.get("manual_removed")))
        drop = set(_as_list(tags)) if tags else keep
        item["manual_removed"] = sorted(keep - drop)
        self.record(name, history={"what": "manual-remove-cleared", "tags": sorted(drop)})
        return item["manual_removed"]

    def link_rename(self, new_name: str, old_name: str, **fields) -> dict:
        """改名：新名字建一条、把旧名字并进 old_names，同时把旧记录的事实搬过来。"""
        old = self.images.pop(old_name, None)
        item = self.record(new_name, old_names=[old_name], **fields)
        if old:
            for key, value in old.items():
                if key in ("name", "stem", "first_seen", "updated_at", "history"):
                    continue
                if key not in item or item.get(key) in (None, "", [], {}):
                    item[key] = value
                elif key in ("old_names", "merged_tags", "manual_removed"):
                    item[key] = _union(item.get(key), value)
            item["history"] = ((old.get("history") or []) + (item.get("history") or []))[-HISTORY_CAP:]
        return item

    def add_batch(self, start: int, end: int, count: int, report: str) -> dict:
        row = {"start": start, "end": end, "count": count, "report": report, "at": _now()}
        self.data["batches"] = (self.data["batches"] or []) + [row]
        return row

    def caption_stats(self) -> dict:
        """状态里记的 caption 概况（不读盘）。"""
        rows = [self.get(n) for n in self.images]
        counts = [int(r.get("tag_count") or 0) for r in rows]
        return {
            "tracked": len(rows),
            "with_caption": sum(1 for r in rows if r.get("caption")),
            "min_tags": min(counts) if counts else 0,
            "max_tags": max(counts) if counts else 0,
            "avg_tags": round(sum(counts) / len(counts), 1) if counts else 0.0,
        }


def load(ds) -> State:
    return State.load(ds)


# -- caption 快照与逐图 diff ----------------------------------------------------
#
# 真实使用的痛点 11/12：wash 就地覆盖 images/*.txt，洗坏了没有后悔药；也没有
# 「本次 vs 上次」的逐图差异（只看到汇总行的 added/removed 数）。
# 规则：**任何会写 caption 的阶段（wash / apply-review / fix-caption）在写盘前先
# 快照当前的全部 caption**，并和上一版快照做 diff，产出 `wash_diff.csv`。

SNAPSHOT_DIR = "captions_prev"
# 默认只留上一版：快照是"洗坏了能回退一格"的保险，不是版本库。想多看几代就调
# `<home>/.animasl/animasl.config.json` 的 `hygiene.caption_snapshots`（设置页「空间与备份」）。
SNAPSHOT_KEEP = 1


def _snapshot_root(ds) -> Path:
    return ds.pipe_dir / SNAPSHOT_DIR


def hygiene(ds, key: str, default):
    """读 `hygiene.*` 配置（数据集 → runtime → bundle 三层已由 Config 合并）。

    这些值决定"备份/快照类副产物留多少份"。缺配置、类型不对、连 cfg 都没有时安静回落
    到 default —— 一个数字不该让控制流崩掉。
    """
    try:
        sec = ds.cfg.get("hygiene", {}) or {}
        value = sec.get(key, default)
    except Exception:
        return default
    if value is None:
        return default
    if isinstance(default, bool):
        return bool(value)
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _snapshot_rows(ds, work_set=None, names=None) -> list[tuple[str, str, str]]:
    """当前工作集里的 caption（只收已经存在的 txt）。

    `names` 给了就只取这些文件（按 stem 匹配）——fix-caption 只改一两张时不必整库复制。
    """
    want: set[str] | None = None
    if names is not None:
        want = {Path(str(n)).stem for n in names if str(n).strip()}
        if not want:
            return []
    pairs = [(p, p.with_suffix(".txt")) for p in ds.work_images(work_set)]
    return [(ds.bucket_of(img) or "images", img.name,
             txt.read_text(encoding="utf-8", errors="replace"))
            for img, txt in pairs
            if txt.exists() and (want is None or Path(img.name).stem in want)]


def _snapshot_names(rows: list[tuple[str, str, str]]) -> dict[tuple[str, str], str]:
    """(bucket, filename) -> snapshot filename; only cross-bucket stem clashes get a prefix."""
    counts: dict[str, int] = {}
    for _bucket, name, _text in rows:
        counts[Path(name).stem] = counts.get(Path(name).stem, 0) + 1
    out: dict[tuple[str, str], str] = {}
    for bucket, name, _text in rows:
        stem = Path(name).stem
        out[(bucket, name)] = f"{stem}.txt" if counts[stem] == 1 else f"{bucket}__{stem}.txt"
    return out


def _same_as_latest(ds, rows: list[tuple[str, str, str]]) -> bool:
    """当前 caption 是否与最新那份快照逐字节相同（用来避免"没变也留一份"）。

    只比 `rows` 覆盖到的那些文件，**不要求**份数相等：按文件快照（`names=[...]`）时
    快照里本来就只有这几张，拿整库份数去比会让每次单文件快照都判成"变了"。
    """
    latest = latest_snapshot(ds)
    if latest is None:
        return False
    names = _snapshot_names(rows)
    for bucket, name, text in rows:
        try:
            snap = latest / names[(bucket, name)]
            if not snap.exists():               # 兼容旧版扁平快照
                snap = latest / f"{Path(name).stem}.txt"
            if snap.read_text(encoding="utf-8", errors="replace") != text:
                return False
        except OSError:
            return False
    return True


def snapshot_captions(ds, work_set=None, label: str = "", keep: int | None = None,
                      skip_if_same: bool = True, names=None) -> Path | None:
    """把当前工作集里的 caption 抄一份到 `_pipeline/captions_prev/<时间戳>/`。

    `names` 只备份这些文件（点改场景，例如 fix-caption 只动一两张）：整库复制 283 份
    caption 只为留一张的旧版本，既慢又把上一份整库快照挤掉（保留代数默认只有 1）。

    返回**真正写了盘**的那份快照目录；没写就返回 None，三种情况：
      - 一张 caption 都没有；
      - `skip_if_same` 且当前 caption 与最新快照逐字节相同（没变化 ⇒ 不留新副本）；
      - `keep <= 0`（用户明确不要快照）。

    只保留最新 keep 份（默认取 `hygiene.caption_snapshots`，出厂值 1），避免越跑越多。
    """
    rows = _snapshot_rows(ds, work_set, names)
    if not rows:
        return None
    if keep is None:
        keep = hygiene(ds, "caption_snapshots", SNAPSHOT_KEEP)
    if keep <= 0:
        _prune_snapshots(ds, 0)
        return None
    if skip_if_same and _same_as_latest(ds, rows):
        _prune_snapshots(ds, keep)
        return None
    # 名字精确到**微秒**：同一秒内连写两次（fix-caption 批量、apply-review 紧接 wash）
    # 不会撞名；而 prune / latest_snapshot 只按目录名排，所以名字的字典序必须就是时间序。
    # 早先用秒级名 + 撞名加 `-2` 后缀踩过坑：基础名比 "…-2" 排得前，之后再写一份基础
    # 名，prune 会把**最新的**那份当旧的删掉（离线测试直接抓到了这个）。
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    dest = _snapshot_root(ds) / stamp
    if dest.exists():                       # 同一微秒撞名（几乎不可能）：加序号，仍排在后面
        n = 2
        while dest.exists():
            dest = _snapshot_root(ds) / f"{stamp}-{n:02d}"
            n += 1
    dest.mkdir(parents=True, exist_ok=True)
    names = _snapshot_names(rows)
    for bucket, name, text in rows:
        path = dest / names[(bucket, name)]
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
    meta = {"at": _now(), "label": label, "files": len(rows)}
    (dest / "_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
                                     encoding="utf-8")
    _prune_snapshots(ds, keep)
    return dest


def _prune_snapshots(ds, keep: int | None = None) -> list[str]:
    if keep is None:
        keep = hygiene(ds, "caption_snapshots", SNAPSHOT_KEEP)
    root = _snapshot_root(ds)
    if not root.exists():
        return []
    dirs = sorted([p for p in root.iterdir() if p.is_dir()], key=lambda p: p.name)
    removed = []
    for old in dirs[:-keep] if keep > 0 else dirs:
        import shutil
        shutil.rmtree(old, ignore_errors=True)
        removed.append(old.name)
    return removed


def latest_snapshot(ds, exclude: Path | None = None) -> Path | None:
    root = _snapshot_root(ds)
    if not root.exists():
        return None
    dirs = sorted([p for p in root.iterdir() if p.is_dir()], key=lambda p: p.name)
    if exclude is not None:
        dirs = [p for p in dirs if p.name != Path(exclude).name]
    return dirs[-1] if dirs else None


def caption_diff(ds, prev: Path | None, work_set=None, names=None,
                 before: dict[str, str] | None = None) -> list[dict]:
    """逐图比较「上一版 caption」与「现在盘上的 caption」→ 每张一行。

    `names` 只比这些文件（按 stem 匹配）——fix-caption 只动一两张，没必要把整库列出来。
    `before` 是**写盘前读到的文本**（键用图片名或 stem）：快照只留了部分文件、或上一份
    快照已被保留代数清掉时，仍能拿到真实的 before（否则 diff 会把整库判成 "new"）。
    """
    want: set[str] | None = None
    if names is not None:
        want = {Path(str(n)).stem for n in names if str(n).strip()}
        if not want:
            return []
    rows: list[dict] = []
    for img in ds.work_images(work_set):
        if want is not None and img.stem not in want:
            continue
        txt = img.with_suffix(".txt")
        old_text: str | None = None
        if before is not None:
            if img.name in before:
                old_text = before[img.name]
            elif img.stem in before:
                old_text = before[img.stem]
        if old_text is None and prev is not None:
            bucket = ds.bucket_of(img) or "images"
            snap = prev / f"{bucket}__{img.stem}.txt"
            if not snap.exists():
                snap = prev / f"{img.stem}.txt"
            if snap.exists():
                old_text = snap.read_text(encoding="utf-8", errors="replace")
        after = txt.read_text(encoding="utf-8", errors="replace") if txt.exists() else ""
        b = (old_text or "").strip()
        a = after.strip()
        if b == a:
            continue
        bt = [t.strip() for t in b.split(",") if t.strip()]
        at = [t.strip() for t in a.split(",") if t.strip()]
        added = [t for t in at if t not in set(bt)]
        removed = [t for t in bt if t not in set(at)]
        no_baseline = prev is None and before is None
        rows.append({
            "file": img.name,
            "bucket": ds.bucket_of(img),
            "before_tags": len(bt),
            "after_tags": len(at),
            "added": added,
            "removed": removed,
            "status": (
                "initial-no-baseline"
                if (no_baseline and not b and a)
                else ("new" if not b else ("emptied" if not a else "changed"))
            ),
        })
    return rows


def diff_line(ds, rows: list[dict], prev: Path | None) -> str:
    if prev is None:
        return (f"  逐图 diff       首次无基线（没有上一版快照，before_tags=0 不代表清空），"
                f"本次写了 {len(rows)} 张")
    add = sum(len(r["added"]) for r in rows)
    rem = sum(len(r["removed"]) for r in rows)
    return (f"  逐图 diff       与上一版快照比较：{len(rows)} 张有变化"
            f"（+{add} 标签 / −{rem} 标签）；明细 _pipeline/wash_diff.csv；"
            f"上一版 caption 副本 _pipeline/{SNAPSHOT_DIR}/{prev.name}/")


# -- 用户手删清单 ---------------------------------------------------------------
#
# 真实使用时用户手删了 4 张图，工具只在下一轮 rename 里发现「少了 4 张」，
# 既不知道删的是谁、也没留归档路径 ⇒ 补一张只追加的清单，记原文件名 + 归档位置。

DELETED_NAME = "user_deleted.json"


def user_deleted_path(ds) -> Path:
    return ds.pipe_dir / DELETED_NAME


def load_user_deleted(ds) -> dict:
    path = user_deleted_path(ds)
    if not path.exists():
        return {"version": VERSION, "entries": []}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        backup_broken(path)
        return {"version": VERSION, "entries": []}
    if not isinstance(data, dict):
        return {"version": VERSION, "entries": []}
    data.setdefault("version", VERSION)
    data.setdefault("entries", [])
    return data


def save_user_deleted(ds, data: dict) -> Path:
    path = user_deleted_path(ds)
    data["updated_at"] = _now()
    return atomic_write_text(
        path, json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def user_deleted_names(ds) -> set[str]:
    return {str(e.get("name") or "") for e in load_user_deleted(ds)["entries"] if e.get("name")}


def note_user_deleted(ds, name: str, archived: str = "", reason: str = "",
                      old_names=None, note: str = "", bucket: str = "") -> dict:
    data = load_user_deleted(ds)
    entries = data["entries"]
    for row in entries:
        if row.get("name") == name and not row.get("restored_at"):
            row.update({"archived": archived or row.get("archived", ""),
                        "reason": reason or row.get("reason", ""),
                        "note": note or row.get("note", ""),
                        "bucket": bucket or row.get("bucket", "")})
            save_user_deleted(ds, data)
            return row
    row = {
        "name": name,
        "stem": Path(name).stem,
        "old_names": _as_list(old_names),
        "archived": archived,
        "bucket": bucket,
        "reason": reason,
        "note": note,
        "at": _now(),
    }
    entries.append(row)
    save_user_deleted(ds, data)
    return row


def clear_user_deleted(ds, name: str) -> bool:
    data = load_user_deleted(ds)
    hit = False
    for row in data["entries"]:
        if row.get("name") == name and not row.get("restored_at"):
            row["restored_at"] = _now()
            hit = True
    if hit:
        save_user_deleted(ds, data)
    return hit


def sync_images(ds, st: State | None = None, work_set=None) -> dict:
    """把成品图桶里的实际文件与状态对齐：新图建记录、消失的图只记一笔（不删记录）。"""
    st = st or State.load(ds)
    present = {}
    for label, base in ds.bucket_dirs(work_set):
        for p in sorted(base.iterdir()):
            if p.is_file() and p.suffix.lower() in IMG_EXTS:
                present[p.name] = label
    added = []
    for name in sorted(present):
        if not st.has(name):
            st.record(name, bucket=present[name], first_seen=_now(), history={"what": "adopted"})
            added.append(name)
        elif st.get(name).get("bucket") != present[name]:
            st.record(name, bucket=present[name], history={"what": "moved-bucket", "to": present[name]})
    missing = [n for n in st.names() if n not in present]
    if missing:
        for name in missing:
            item = st.get(name)
            if item.get("missing_at"):
                continue
            st.record(name, missing_at=_now(), history={"what": "missing-from-buckets"})
    return {"added": added, "missing": missing, "present": len(present), "buckets": present}


_LEADING_TRIGGER = re.compile(r"^@\S+")


def caption_health(ds, trigger: str = "", min_tags: int = 20, max_tags: int = 45,
                   work_set=None, protect_buckets=None) -> dict:
    """caption 健康度（A5）：形态问题 + 触发词位置 + 有图无 txt / 有 txt 无图。

    跨桶统计：成品图在哪个桶就算哪个桶，caption 与图同目录。
    """
    buckets = ds.bucket_dirs(work_set)
    imgs: dict[tuple[str, str], str] = {}      # (桶, stem) -> 文件名
    where: dict[str, str] = {}     # 文件名 -> 桶名
    txts: dict[tuple[str, str], Path] = {}     # (桶, stem) -> 路径
    per_bucket: dict[str, dict] = {}
    for label, base in buckets:
        rows = [p for p in sorted(base.iterdir()) if p.is_file() and p.suffix.lower() in IMG_EXTS]
        if not rows:
            continue
        for p in rows:
            imgs[(label, p.stem)] = p.name
            where[p.name] = label
        txt_rows = [p for p in sorted(base.glob("*.txt"))]
        for p in txt_rows:
            txts[(label, p.stem)] = p
        per_bucket[label] = {
            "dir": str(base),
            "images": len(rows),
            "captions": sum(1 for p in rows if p.with_suffix(".txt").exists()),
        }
    missing_txt = sorted(name for key, name in imgs.items() if key not in txts)
    orphan_txt = sorted(p.name for key, p in txts.items() if key not in imgs)
    counts: list[int] = []
    total_token_counts: list[int] = []
    under: list[str] = []
    over: list[str] = []
    bad_trigger: list[str] = []
    trigger_space: list[str] = []
    empty: list[str] = []
    duplicates: list[str] = []
    seen_text: dict[str, str] = {}
    protected = {str(x).strip().lower() for x in (protect_buckets or ()) if str(x).strip()}
    for (bucket_label, _stem), path in txts.items():
        if (bucket_label, _stem) not in imgs:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except Exception:
            continue
        body = text.strip()
        if not body:
            empty.append(path.name)
            continue
        # Tags+NL 模式用 `|||` 分隔；标签数只数左边标签段。
        body_tags = body.split("|||", 1)[0].strip()
        tags = [t.strip() for t in body_tags.split(",") if t.strip()]
        total_token_counts.append(len(tags))
        # 触发词（`@xxx`）不算进标签数：指南 §3 与用户实测都按「不含触发词」计，
        # 早先算进去会恒定多报 1 个，45 上限附近全是假越界（g4ku 复盘 5.1 #2）。
        counted = [t for t in tags if not t.startswith("@")]
        counts.append(len(counted))
        if len(counted) < min_tags:
            under.append(path.name)
        elif len(counted) > max_tags:
            over.append(path.name)
        if tags and tags[0].startswith("@") and any(ch.isspace() for ch in tags[0]):
            trigger_space.append(path.name)
        if trigger and bucket_label.lower() not in protected:
            # 按切分后的 tag 精确比对：`@foo_bar` 不能被 `@foo` 前缀命中。
            if not tags or tags[0] != trigger or sum(1 for t in tags if t == trigger) != 1:
                bad_trigger.append(path.name)
        prev = seen_text.get(body)
        if prev:
            duplicates.append(f"{prev} = {path.name}")
        else:
            seen_text[body] = path.name
    return {
        "buckets": per_bucket,
        "work_set": [str(b) for _, b in buckets],
        "images": len(imgs),
        "captions": len(txts),
        "where": where,
        "missing_txt": missing_txt,
        "orphan_txt": orphan_txt,
        "empty": empty,
        "min_tags": min(counts) if counts else 0,
        "max_tags": max(counts) if counts else 0,
        "avg_tags": round(sum(counts) / len(counts), 1) if counts else 0.0,
        "max_total_tokens": max(total_token_counts) if total_token_counts else 0,
        "under_min": under,
        "over_max": over,
        "trigger_not_first": bad_trigger,
        "trigger_has_space": trigger_space,
        "duplicate_captions": duplicates,
    }


def health_lines(ds, trigger: str = "", min_tags: int = 20, max_tags: int = 45,
                 work_set=None, protect_buckets=None) -> list[str]:
    """caption 健康度 → 给人看的几行。"""
    h = caption_health(ds, trigger=trigger, min_tags=min_tags, max_tags=max_tags,
                       work_set=work_set, protect_buckets=protect_buckets)
    tot_note = (f"；含触发词最高 {h['max_total_tokens']}"
                if h.get("max_total_tokens", 0) > h.get("max_tags", 0) else "")
    out = [
        f"  caption 健康度  图 {h['images']} 张 / txt {h['captions']} 个"
        f"　内容标签 {h['min_tags']}~{h['max_tags']}（均 {h['avg_tags']}，不含触发词{tot_note}）",
        f"                  低于 {min_tags}：{len(h['under_min'])}"
        f"　高于 {max_tags}：{len(h['over_max'])}"
        f"　空 caption：{len(h['empty'])}"
        + (f"　触发词不在首位/重复：{len(h['trigger_not_first'])}" if trigger else "")
        + (f"　触发词含空格：{len(h['trigger_has_space'])}" if h.get("trigger_has_space") else ""),
    ]
    if h["buckets"]:
        desc = "　".join(f"{name} {row['images']}图/{row['captions']}txt" for name, row in h["buckets"].items())
        out.append(f"  图桶            {desc}")
    else:
        out.append("  ⚠ 图桶          没找到任何含图的目录（images/ 是空的？）"
                   "　成品图放数据集根下任意子目录都行，工具会自动认。")
    if h["missing_txt"]:
        out.append(f"  ⚠ 有图无 txt（{len(h['missing_txt'])}）：{', '.join(h['missing_txt'][:8])}"
                   + (" …" if len(h["missing_txt"]) > 8 else ""))
    if h["orphan_txt"]:
        out.append(f"  ⚠ 有 txt 无图（{len(h['orphan_txt'])}）：{', '.join(h['orphan_txt'][:8])}"
                   + (" …" if len(h["orphan_txt"]) > 8 else ""))
    if h["under_min"]:
        out.append(f"  ⚠ 标签过少：{', '.join(h['under_min'][:8])}" + (" …" if len(h["under_min"]) > 8 else ""))
    if h["over_max"]:
        out.append(f"  ⚠ 标签过多：{', '.join(h['over_max'][:8])}" + (" …" if len(h["over_max"]) > 8 else ""))
    if h["empty"]:
        out.append(f"  ⚠ 空 caption：{', '.join(h['empty'][:8])}" + (" …" if len(h["empty"]) > 8 else ""))
    if h["trigger_not_first"]:
        out.append(f"  ⚠ 触发词问题：{', '.join(h['trigger_not_first'][:8])}"
                   + (" …" if len(h["trigger_not_first"]) > 8 else ""))
    if h["duplicate_captions"]:
        out.append(f"  ⚠ 两张图 caption 一模一样（{len(h['duplicate_captions'])} 对）："
                   f"{', '.join(h['duplicate_captions'][:4])}" + (" …" if len(h["duplicate_captions"]) > 4 else ""))
    return out
