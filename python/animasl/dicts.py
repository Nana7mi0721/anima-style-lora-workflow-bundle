"""Offline tag dictionaries.

Sources already on disk:
  * tags.json                         328k danbooru tags {category, cn_name, name, post_count}
                                      -> existence check + post_count (underscore form)
  * danbooru_dataset_general.csv      106k general tags with other_names / parent_tag /
                                      category_l1 (Chinese taxonomy) / post_count
  * danbooru_tags_classified.csv      114k tags with a two level Korean taxonomy (anima_lora)
  * danbooru_character_tags.csv       character tags with copyright

The merged view is cached in SQLite next to tags.json (`tags.json.animasl.sqlite`).
The cache is rebuilt automatically when any source file's mtime/size changes.  Small
read-only commands use `query_many()` against the cache; wash still preloads the full
dictionary because it needs global tag/children lookups for every caption.
"""

from __future__ import annotations

import csv
import os
import tempfile
import urllib.parse
import json
import sqlite3
from pathlib import Path
from typing import Iterable

_CACHE: dict[str, "TagDict"] = {}
_CACHE_SIG: str | None = None
_CACHE_VERSION = 1


class _Children(dict):
    """`parent -> child names`, querying SQLite only when a subset miss needs it."""

    def __init__(self, data: dict | None = None, db_path: Path | None = None) -> None:
        super().__init__(data or {})
        self._db_path = Path(db_path) if db_path else None

    def get(self, key, default=None):
        if key in self:
            return super().get(key, default)
        if self._db_path is None:
            return default
        con = sqlite3.connect(str(self._db_path))
        try:
            rows = {row[0] for row in con.execute(
                "SELECT name FROM tags WHERE parent = ?", (key,))}
        except sqlite3.Error:
            return default
        finally:
            con.close()
        self[key] = rows
        return rows if rows else default


class TagDict:
    def __init__(self, db_path: Path | None = None, total: int | None = None) -> None:
        self.meta: dict[str, dict] = {}       # name -> {category, post_count, l1, l2, parent}
        self.alias_to_canonical: dict[str, str] = {}
        self.children: dict[str, set[str]] = {}
        self._db_path = Path(db_path) if db_path else None
        self._total = total

    # -- SQLite-backed lazy lookups -------------------------------------
    def _db_rows(self, names: Iterable[str]) -> dict[str, dict]:
        wanted = [str(name) for name in names if name]
        if not wanted or self._db_path is None:
            return {}
        out: dict[str, dict] = {}
        con = sqlite3.connect(str(self._db_path))
        try:
            for start in range(0, len(wanted), 500):
                chunk = wanted[start:start + 500]
                marks = ",".join("?" for _ in chunk)
                for row in con.execute(
                        f"SELECT name, category, post_count, l1, l2, parent FROM tags "
                        f"WHERE name IN ({marks})", chunk):
                    out[row[0]] = {
                        "category": int(row[1] or 0),
                        "post_count": int(row[2] or 0),
                        "l1": row[3] or "",
                        "l2": row[4] or "",
                        "parent": row[5] or "",
                    }
        except sqlite3.Error:
            return {}
        finally:
            con.close()
        return out

    def _db_aliases(self, names: Iterable[str]) -> dict[str, str]:
        wanted = [str(name) for name in names if name]
        if not wanted or self._db_path is None:
            return {}
        out: dict[str, str] = {}
        con = sqlite3.connect(str(self._db_path))
        try:
            for start in range(0, len(wanted), 500):
                chunk = wanted[start:start + 500]
                marks = ",".join("?" for _ in chunk)
                for alt, canonical in con.execute(
                        f"SELECT alt, canonical FROM aliases WHERE alt IN ({marks})", chunk):
                    out[alt] = canonical
        except sqlite3.Error:
            return {}
        finally:
            con.close()
        return out

    def record(self, name: str) -> dict | None:
        """A tag record, fetching a single miss from the SQLite cache when available."""
        rec = self.meta.get(name)
        if rec is not None:
            return rec
        rec = self._db_rows([name]).get(name)
        if rec is not None:
            self.meta[name] = rec
        return rec

    def query_many(self, names: Iterable[str]) -> dict[str, dict]:
        """Batch lookup: `{name: record}` for names present in the dictionary."""
        wanted: list[str] = []
        seen: set[str] = set()
        for name in names:
            key = str(name)
            if not key or key in seen:
                continue
            seen.add(key)
            wanted.append(key)
        missing = [name for name in wanted if name not in self.meta]
        if missing:
            self.meta.update(self._db_rows(missing))
        return {name: self.meta[name] for name in wanted if name in self.meta}

    def prefix(self, prefix: str) -> list[str]:
        """Names whose first characters equal `prefix` (DB-backed when possible)."""
        if self._db_path is not None:
            con = sqlite3.connect(str(self._db_path))
            try:
                return [row[0] for row in con.execute(
                    "SELECT name FROM tags WHERE substr(name, 1, ?) = ?", (len(prefix), prefix))]
            except sqlite3.Error:
                return []
            finally:
                con.close()
        return [name for name in self.meta if name[:len(prefix)] == prefix]

    def ending(self, suffix: str, min_posts: int = 0, limit: int = 400) -> list[str]:
        """High-frequency names ending in `suffix`, highest post_count first."""
        if self._db_path is not None:
            con = sqlite3.connect(str(self._db_path))
            try:
                return [row[0] for row in con.execute(
                    "SELECT name FROM tags WHERE substr(name, -?) = ? AND post_count > ? "
                    "ORDER BY post_count DESC LIMIT ?",
                    (len(suffix), suffix, int(min_posts), int(limit)))]
            except sqlite3.Error:
                return []
            finally:
                con.close()
        rows = [(name, int(rec.get("post_count") or 0))
                for name, rec in self.meta.items()
                if name.endswith(suffix) and int(rec.get("post_count") or 0) > min_posts]
        rows.sort(key=lambda item: -item[1])
        return [name for name, _ in rows[:limit]]

    def __contains__(self, name: str) -> bool:
        return self.record(name) is not None

    def posts(self, name: str) -> int:
        rec = self.record(name)
        return int(rec.get("post_count") or 0) if rec else 0

    def l1(self, name: str) -> str:
        return (self.record(name) or {}).get("l1", "")

    def parent(self, name: str) -> str:
        return (self.record(name) or {}).get("parent", "")

    def canonical(self, name: str) -> str | None:
        value = self.alias_to_canonical.get(name)
        if value is not None or self._db_path is None:
            return value
        value = self._db_aliases([name]).get(name)
        if value is not None:
            self.alias_to_canonical[name] = value
        return value

    def size(self) -> int:
        return self._total if self._total is not None else len(self.meta)


def _configured(cfg, key: str) -> Path | None:
    value = str(cfg.get(key) or "").strip()
    return Path(value) if value else None


def _source_paths(cfg) -> dict[str, Path | None]:
    return {
        "tags": _configured(cfg, "tag_dict"),
        "general": _configured(cfg, "danbooru_general"),
        "aliases": _configured(cfg, "tag_aliases"),
    }


def _cache_path(tags_json: Path) -> Path:
    return tags_json.with_name(tags_json.name + ".animasl.sqlite")


def _signature(paths: dict[str, Path | None]) -> str:
    rows = []
    for key, path in paths.items():
        if path is None:
            rows.append([key, None, None, None])
            continue
        try:
            stat = path.stat()
            rows.append([key, str(path), stat.st_mtime_ns, stat.st_size])
        except OSError:
            rows.append([key, str(path), None, None])
    return json.dumps(rows, ensure_ascii=False, separators=(",", ":"))


def _db_is_current(cache: Path, signature: str) -> bool:
    if not cache.is_file():
        return False
    try:
        con = sqlite3.connect(str(cache))
        try:
            version = con.execute("SELECT value FROM meta WHERE key = 'version'").fetchone()
            sources = con.execute("SELECT value FROM meta WHERE key = 'sources'").fetchone()
        finally:
            con.close()
        return bool(version and sources and version[0] == str(_CACHE_VERSION)
                    and sources[0] == signature)
    except sqlite3.Error:
        return False


def _build_db(cache: Path, paths: dict[str, Path | None], signature: str) -> None:
    # mkstemp 保证并发构建时各自写自己的 .part，不会两个进程抢同一个文件名。
    fd, tmp_name = tempfile.mkstemp(
        dir=str(cache.parent), prefix=f".{cache.name}.", suffix=".part")
    os.close(fd)
    tmp = Path(tmp_name)
    con = sqlite3.connect(str(tmp))
    try:
        con.execute("PRAGMA journal_mode=DELETE")
        con.execute("PRAGMA synchronous=OFF")
        con.execute(
            "CREATE TABLE tags(name TEXT PRIMARY KEY, category INT, post_count INT, "
            "l1 TEXT, l2 TEXT, parent TEXT)")
        con.execute("CREATE TABLE aliases(alt TEXT PRIMARY KEY, canonical TEXT)")
        con.execute("CREATE INDEX idx_tags_parent ON tags(parent)")
        con.execute("CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT)")

        tags_json = paths["tags"]
        if tags_json is not None and tags_json.is_file():
            data = json.loads(tags_json.read_text(encoding="utf-8"))
            rows = []
            for rec in data:
                name = (rec.get("name") or "").strip()
                if not name:
                    continue
                rows.append((name, int(rec.get("category") or 0),
                             int(rec.get("post_count") or 0), "", "", ""))
                if len(rows) >= 5000:
                    con.executemany("INSERT OR REPLACE INTO tags VALUES (?,?,?,?,?,?)", rows)
                    rows.clear()
            if rows:
                con.executemany("INSERT OR REPLACE INTO tags VALUES (?,?,?,?,?,?)", rows)

        general = paths["general"]
        if general is not None and general.is_file():
            with open(general, encoding="utf-8-sig", errors="replace", newline="") as fh:
                for row in csv.DictReader(fh):
                    name = (row.get("tag") or "").strip()
                    if not name:
                        continue
                    parent = (row.get("parent_tag") or "").strip()
                    pc = (row.get("post_count") or "").strip()
                    post_count = int(pc) if pc.isdigit() else 0
                    con.execute(
                        "INSERT INTO tags(name, category, post_count, l1, l2, parent) "
                        "VALUES (?, 0, ?, ?, ?, ?) "
                        "ON CONFLICT(name) DO UPDATE SET "
                        "l1 = excluded.l1, l2 = excluded.l2, "
                        "parent = CASE WHEN excluded.parent <> '' THEN excluded.parent "
                        "              ELSE tags.parent END, "
                        "post_count = MAX(tags.post_count, excluded.post_count)",
                        (name, post_count,
                         (row.get("category_l1") or "").strip(),
                         (row.get("category_l2") or "").strip(),
                         parent))
                    aliases = (row.get("other_names") or "").strip()
                    if aliases:
                        for alt in aliases.split(","):
                            alt = alt.strip().replace(" ", "_")
                            if alt and alt != name:
                                con.execute(
                                    "INSERT OR IGNORE INTO aliases(alt, canonical) VALUES (?, ?)",
                                    (alt, name))

        # 在线拉取过的别名表（`animasl synonyms`）优先级最高：它是 danbooru 的 in-house
        # 别名，比 csv 的 other_names（多数是日文/中文同义写法，不是英文别名）准确得多。
        extra = paths["aliases"]
        if extra is not None and extra.is_file():
            try:
                rows = json.loads(extra.read_text(encoding="utf-8"))
                for alt, canon in rows.items():
                    alt = (alt or "").strip().replace(" ", "_")
                    canon = (canon or "").strip().replace(" ", "_")
                    if alt and canon and alt != canon:
                        con.execute("INSERT OR REPLACE INTO aliases(alt, canonical) VALUES (?, ?)",
                                    (alt, canon))
            except Exception:
                pass

        con.execute("INSERT INTO meta(key, value) VALUES ('version', ?)", (str(_CACHE_VERSION),))
        con.execute("INSERT INTO meta(key, value) VALUES ('sources', ?)", (signature,))
        con.commit()
    finally:
        con.close()
    os.replace(tmp, cache)


def _ensure_cache(cfg, rebuild: bool = False) -> Path | None:
    paths = _source_paths(cfg)
    tags_json = paths["tags"]
    if tags_json is None or not tags_json.is_file():
        return None
    cache = _cache_path(tags_json)
    signature = _signature(paths)
    if not rebuild and _db_is_current(cache, signature):
        return cache
    try:
        _build_db(cache, paths, signature)
    except (OSError, sqlite3.Error):
        return None
    return cache


def _load_db(cache: Path) -> TagDict:
    td = TagDict(db_path=cache)
    con = sqlite3.connect(str(cache))
    try:
        total = con.execute("SELECT COUNT(*) FROM tags").fetchone()
        td._total = int(total[0] if total else 0)
        for name, category, post_count, l1, l2, parent in con.execute(
                "SELECT name, category, post_count, l1, l2, parent FROM tags"):
            td.meta[name] = {
                "category": int(category or 0),
                "post_count": int(post_count or 0),
                "l1": l1 or "",
                "l2": l2 or "",
                "parent": parent or "",
            }
            if parent:
                td.children.setdefault(parent, set()).add(name)
        for alt, canonical in con.execute("SELECT alt, canonical FROM aliases"):
            td.alias_to_canonical[alt] = canonical
    finally:
        con.close()
    return td


def _load_subset(cache: Path, names: Iterable[str]) -> TagDict:
    td = TagDict(db_path=cache)
    con = sqlite3.connect(str(cache))
    try:
        total = con.execute("SELECT COUNT(*) FROM tags").fetchone()
        td._total = int(total[0] if total else 0)
    finally:
        con.close()

    wanted = {str(name) for name in names if name}
    closure = set(wanted)
    checked: set[str] = set()
    for _ in range(8):
        pending = sorted(closure - checked)
        if not pending:
            break
        checked.update(pending)
        aliases = td._db_aliases(pending)
        if not aliases:
            break
        td.alias_to_canonical.update(aliases)
        closure.update(aliases.values())

    records = td._db_rows(closure)
    td.meta.update(records)
    for name, rec in records.items():
        parent = rec.get("parent") or ""
        if parent:
            td.children.setdefault(parent, set()).add(name)
    td.children = _Children(td.children, db_path=cache)
    return td


def _load_sources(cfg) -> TagDict:
    td = TagDict()
    paths = _source_paths(cfg)

    tags_json = paths["tags"]
    if tags_json is not None and tags_json.is_file():
        data = json.loads(tags_json.read_text(encoding="utf-8"))
        for rec in data:
            name = (rec.get("name") or "").strip()
            if not name:
                continue
            td.meta[name] = {
                "category": int(rec.get("category") or 0),
                "post_count": int(rec.get("post_count") or 0),
                "l1": "", "l2": "", "parent": "",
            }

    gen = paths["general"]
    if gen is not None and gen.is_file():
        with open(gen, encoding="utf-8-sig", errors="replace", newline="") as fh:
            for row in csv.DictReader(fh):
                name = (row.get("tag") or "").strip()
                if not name:
                    continue
                rec = td.meta.setdefault(name, {"category": 0, "post_count": 0,
                                                "l1": "", "l2": "", "parent": ""})
                rec["l1"] = (row.get("category_l1") or "").strip()
                rec["l2"] = (row.get("category_l2") or "").strip()
                parent = (row.get("parent_tag") or "").strip()
                if parent:
                    rec["parent"] = parent
                    td.children.setdefault(parent, set()).add(name)
                pc = (row.get("post_count") or "").strip()
                if pc.isdigit() and int(pc) > int(rec.get("post_count") or 0):
                    rec["post_count"] = int(pc)
                names = (row.get("other_names") or "").strip()
                if names:
                    for alt in names.split(","):
                        alt = alt.strip().replace(" ", "_")
                        if alt and alt != name and alt not in td.alias_to_canonical:
                            td.alias_to_canonical[alt] = name

    extra = paths["aliases"]
    if extra is not None and extra.is_file():
        try:
            rows = json.loads(extra.read_text(encoding="utf-8"))
            for alt, canon in rows.items():
                alt = (alt or "").strip().replace(" ", "_")
                canon = (canon or "").strip().replace(" ", "_")
                if alt and canon and alt != canon:
                    td.alias_to_canonical[alt] = canon
        except Exception:
            pass

    return td


def load(cfg, rebuild: bool = False, names: Iterable[str] | None = None) -> TagDict:
    """Merged dictionary: tags.json + general csv + aliases.

    `names` is an optional subset for cheap lookups; otherwise the full dictionary is
    preloaded for wash/verify/status paths that need to scan every tag.
    """
    global _CACHE_SIG
    paths = _source_paths(cfg)
    signature = _signature(paths)

    if names is not None:
        cache = _ensure_cache(cfg, rebuild)
        if cache is not None:
            return _load_subset(cache, names)
        return _load_sources(cfg)

    if not rebuild and _CACHE.get("merged") is not None and _CACHE_SIG == signature:
        return _CACHE["merged"]

    cache = _ensure_cache(cfg, rebuild)
    td = _load_db(cache) if cache is not None else _load_sources(cfg)
    _CACHE["merged"] = td
    _CACHE_SIG = signature
    return td


def load_query(cfg, names: Iterable[str], rebuild: bool = False) -> TagDict:
    """Load only the records/aliases needed by dict-check / fix-caption style commands."""
    return load(cfg, rebuild=rebuild, names=names)


def query_many(cfg, names: Iterable[str], rebuild: bool = False) -> dict[str, dict]:
    """Module-level batch lookup: `{name: record}` for names present in the dictionary."""
    return load_query(cfg, names, rebuild=rebuild).query_many(names)


def alias_chain(td: TagDict, name: str, limit: int = 8) -> str:
    """跟着别名链走到终点（防止 a→b→c 只跳一步）。返回终点，不为别名则返回原名。"""
    seen: set[str] = set()
    cur = name
    for _ in range(limit):
        nxt = td.canonical(cur)
        if not nxt or nxt == cur or nxt in seen:
            break
        seen.add(cur)
        cur = nxt
    return cur


def resolve(td: TagDict, name: str) -> tuple[str, str]:
    """把用户/模型给的标签归一到 danbooru 真实形态。

    返回 (canonical, why)：
      why = "exact"     本来就在词典里
            "alias"     跟着别名链走到了真实标签（chinese_dress -> qipao）
            "deprecated" 词典里有但 post_count=0（bangs / cap / star 这类）
            "missing"   词典里没有，也没别名可走
    """
    if name in td and td.posts(name) > 0:
        return name, "exact"
    canon = alias_chain(td, name)
    if canon != name and canon in td and td.posts(canon) > 0:
        return canon, "alias"
    if name in td:
        return name, "deprecated"
    return name, "missing"


def lookup_posts(td: TagDict, name: str) -> int:
    return td.posts(name)


def cmd_synonyms(cfg, apply: bool = False, refresh: bool = False, limit: int = 0) -> int:
    """拉 danbooru 的活跃别名表，落盘成 dicts.load() 认得的 tag_aliases。

    为什么非要单独的阶段：本地的 `tags.json`（328k）与 `danbooru_dataset_general.csv`
    都是**规范标签表**，`other_names` 里放的是日文/中文写法（`qipao` 的 other_names
    是「チャイナドレス, 旗袍, Cheongsam」），**不是英文别名**。所以模型写出来的
    `chinese_dress` / `amber_eyes` / `low_angle` / `sofa` 这类 danbooru 认可的历史写法，
    本地词典一条都认不出来 —— g4ku 复盘里「13 个自造词被词典拒收，其中 7 个其实能映射」
    就是这个洞。在线表 41k 条，拉一次存下来，之后纯离线。
    """
    import time

    from . import net

    raw_dest = str(cfg.get("tag_aliases") or "").strip()
    if not raw_dest:
        print("[synonyms] 配置里没有 tag_aliases，先补上路径")
        return 2
    dest = Path(raw_dest)
    if dest.exists() and not refresh:
        try:
            have = json.loads(dest.read_text(encoding="utf-8"))
        except Exception:
            have = {}
        print(f"[synonyms] 已有 {len(have)} 条：{dest}")
        print("           要重拉加 --refresh")
        return 0

    s = net.danbooru_session(cfg)
    out: dict[str, str] = {}
    page, ok_pages, t0 = 1, 0, time.time()
    while True:
        q = urllib.parse.urlencode({
            "search[status]": "active", "limit": 1000, "page": page,
            "only": "antecedent_name,consequent_name",
        })
        got = net.curl_get_json(s, "https://danbooru.donmai.us/tag_aliases.json?" + q, timeout=90)
        if not got:
            if page == 1:
                print("[synonyms] 一条都没拉到（Cloudflare / 网络），先用本地词典继续；稍后再试")
                return 1
            break
        for row in got:
            alt = (row.get("antecedent_name") or "").strip()
            canon = (row.get("consequent_name") or "").strip()
            if alt and canon and alt != canon:
                out[alt] = canon
        ok_pages += 1
        print(f"  page {page}: +{len(got)}  累计 {len(out)}", flush=True)
        if len(got) < 1000 or (limit and len(out) >= limit):
            break
        page += 1
        time.sleep(0.4)

    if limit:
        out = dict(list(out.items())[:limit])

    # 别名可能指向另一个别名（a→b→c）：压平成一步到位，省得下游反复跟链
    flat = {}
    for alt, canon in out.items():
        cur, seen = canon, set()
        while cur in out and cur not in seen:
            seen.add(cur)
            cur = out[cur]
        flat[alt] = cur

    multi = sum(1 for alt, v in flat.items() if v != out.get(alt, alt))
    print(f"[synonyms] 拉到 {len(flat)} 条活跃别名（{ok_pages} 页，{time.time()-t0:.0f}s），"
          f"其中 {multi} 条压平了多级别名链")
    for probe in ("chinese_dress", "amber_eyes", "low_angle", "sofa", "hair_clip", "gemstone"):
        if probe in flat:
            print(f"  {probe:16} -> {flat[probe]}")

    if not apply:
        print(f"[synonyms] dry-run：会写 {dest}（{len(flat)} 条）。加 --apply 落盘")
        return 0

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_text(json.dumps(flat, ensure_ascii=False, indent=0, sort_keys=True), encoding="utf-8")
    tmp.replace(dest)
    print(f"[synonyms] 已写 {dest}（{len(flat)} 条）。dict-check / wash 下次调用即生效")
    return 0
