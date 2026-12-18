"""Per-dataset SQLite cache for cheap image features.

The cache lives at ``<dataset>/_pipeline/image_cache.sqlite`` and is keyed by
``(rel_path, size, mtime_ns)``.  A changed file therefore misses automatically;
nothing is shared between datasets.  Feature rows hold::

    (md5, width, height, phash, small_64x64_bytes)

An internal ``image_signatures`` table stores the families stage's 256x256
visual signature so a second run can skip decoding.  It is not part of the
public five-value feature row.

sqlite being unavailable is not an error: the cache degrades to a no-op and all
callers simply recompute their features.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Iterable

try:
    import sqlite3
except Exception:  # pragma: no cover - unusual Python builds
    sqlite3 = None  # type: ignore[assignment]

PHASH_MASK = (1 << 64) - 1
_SIGNED_MAX = (1 << 63) - 1


def _encode_phash(value: int | None) -> int | None:
    """SQLite INTEGER is signed 64-bit; pHash uses the full unsigned range."""
    if value is None:
        return None
    value = int(value) & PHASH_MASK
    return value - (1 << 64) if value > _SIGNED_MAX else value


def _decode_phash(value: int | None) -> int | None:
    if value is None:
        return None
    try:
        return int(value) & PHASH_MASK
    except (TypeError, ValueError):
        return None


class ImageCache:
    """Small, thread-safe feature cache bound to one dataset."""

    def __init__(self, ds) -> None:
        self.ds = ds
        self.root = Path(ds.root)
        self.db_path = Path(getattr(ds, "pipe_dir", self.root / "_pipeline")) / "image_cache.sqlite"
        self.enabled = False
        self.error: str | None = None
        self._conn = None
        self._lock = threading.RLock()
        if sqlite3 is None:
            self.error = "sqlite3 unavailable"
            return
        try:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(self.db_path), timeout=30,
                                   check_same_thread=False)
            self._conn = conn
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute("PRAGMA busy_timeout=5000")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS image_features (
                    rel_path TEXT NOT NULL,
                    size INTEGER NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    md5 TEXT,
                    width INTEGER,
                    height INTEGER,
                    phash INTEGER,
                    small_64x64_bytes BLOB,
                    PRIMARY KEY (rel_path, size, mtime_ns)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS image_signatures (
                    rel_path TEXT NOT NULL,
                    size INTEGER NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    sig256 BLOB NOT NULL,
                    PRIMARY KEY (rel_path, size, mtime_ns)
                )
                """
            )
            conn.execute(
                "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)"
            )
            # A copied cache must never leak features from another dataset.
            root_key = str(self.root.resolve())
            row = conn.execute("SELECT value FROM meta WHERE key='dataset_root'").fetchone()
            if row and row[0] != root_key:
                conn.execute("DELETE FROM image_features")
                conn.execute("DELETE FROM image_signatures")
            conn.execute(
                "INSERT INTO meta(key, value) VALUES('dataset_root', ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (root_key,),
            )
            conn.commit()
            self.enabled = True
        except Exception as exc:  # pragma: no cover - defensive fallback
            self.error = f"{type(exc).__name__}: {exc}"
            try:
                if self._conn is not None:
                    self._conn.close()
            except Exception:
                pass
            self._conn = None
            self.enabled = False
            # 坏库（半截 SQLite / 版本不兼容）改名 .broken 后重建一次。
            if not getattr(self, "_retried_broken", False):
                self._retried_broken = True
                try:
                    if self.db_path.exists():
                        broken = self.db_path.with_suffix(self.db_path.suffix + ".broken")
                        self.db_path.replace(broken)
                except OSError:
                    pass
                self.__init__(ds)

    # -- key helpers ----------------------------------------------------
    def _rel(self, path) -> str | None:
        try:
            return Path(path).resolve().relative_to(self.root.resolve()).as_posix()
        except Exception:
            return None

    def _key(self, path) -> tuple[str, int, int] | None:
        rel = self._rel(path)
        if rel is None:
            return None
        try:
            stat = Path(path).stat()
        except OSError:
            return None
        return rel, int(stat.st_size), int(stat.st_mtime_ns)

    # -- reads ----------------------------------------------------------
    def get(self, path, with_signature: bool = False) -> dict[str, Any] | None:
        key = self._key(path)
        if not self.enabled or key is None:
            return None
        try:
            with self._lock:
                row = self._conn.execute(
                    "SELECT md5, width, height, phash, small_64x64_bytes "
                    "FROM image_features WHERE rel_path=? AND size=? AND mtime_ns=?",
                    key,
                ).fetchone()
        except Exception:
            return None
        if row is None:
            return None
        rec = {
            "rel_path": key[0],
            "size": key[1],
            "mtime_ns": key[2],
            "md5": row[0],
            "width": row[1],
            "height": row[2],
            "phash": _decode_phash(row[3]),
            "small_64x64_bytes": row[4],
        }
        if with_signature:
            try:
                with self._lock:
                    sig_row = self._conn.execute(
                        "SELECT sig256 FROM image_signatures "
                        "WHERE rel_path=? AND size=? AND mtime_ns=?",
                        key,
                    ).fetchone()
                rec["sig256"] = sig_row[0] if sig_row else None
            except Exception:
                rec["sig256"] = None
        return rec

    def many(self, paths: Iterable, with_signature: bool = False) -> dict:
        """Bulk lookup keyed by the original path object (``None`` = miss)."""
        return {path: self.get(path, with_signature=with_signature) for path in paths}

    # -- writes ---------------------------------------------------------
    def _stat_key(self, path) -> tuple[str, int, int] | None:
        return self._key(path)

    def set(self, path, md5: str | None = None, width: int | None = None,
            height: int | None = None, phash: int | None = None,
            small_64x64_bytes: bytes | None = None,
            sig256: bytes | None = None) -> bool:
        key = self._stat_key(path)
        if not self.enabled or key is None:
            return False
        try:
            with self._lock, self._conn:
                # 只清同一 rel_path 的旧版本（size/mtime 已变），当前 key 交给 upsert。
                self._conn.execute(
                    "DELETE FROM image_features WHERE rel_path=? AND NOT (size=? AND mtime_ns=?)",
                    (key[0], key[1], key[2]))
                self._conn.execute(
                    "DELETE FROM image_signatures WHERE rel_path=? AND NOT (size=? AND mtime_ns=?)",
                    (key[0], key[1], key[2]))
                self._conn.execute(
                    """
                    INSERT INTO image_features
                        (rel_path, size, mtime_ns, md5, width, height, phash,
                         small_64x64_bytes)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(rel_path, size, mtime_ns) DO UPDATE SET
                        md5=COALESCE(excluded.md5, image_features.md5),
                        width=COALESCE(excluded.width, image_features.width),
                        height=COALESCE(excluded.height, image_features.height),
                        phash=COALESCE(excluded.phash, image_features.phash),
                        small_64x64_bytes=COALESCE(excluded.small_64x64_bytes,
                                                   image_features.small_64x64_bytes)
                    """,
                    (key[0], key[1], key[2], md5, width, height,
                     _encode_phash(phash), small_64x64_bytes),
                )
                if sig256 is not None:
                    self._conn.execute(
                        """
                        INSERT INTO image_signatures
                            (rel_path, size, mtime_ns, sig256)
                        VALUES (?, ?, ?, ?)
                        ON CONFLICT(rel_path, size, mtime_ns) DO UPDATE SET
                            sig256=excluded.sig256
                        """,
                        (key[0], key[1], key[2], sig256),
                    )
            return True
        except Exception:
            return False

    def set_many(self, entries: Iterable[tuple]) -> int:
        """``[(path, {"md5": ...}), ...]`` in one transaction; returns rows written."""
        rows = 0
        if not self.enabled:
            return 0
        try:
            with self._lock, self._conn:
                for entry in entries:
                    if isinstance(entry, dict):
                        values = entry
                        path = values.get("path")
                    else:
                        path, values = entry
                    if path is None:
                        continue
                    key = self._stat_key(path)
                    if key is None:
                        continue
                    values = values or {}
                    phash = values.get("phash")
                    self._conn.execute("SAVEPOINT image_cache_row")
                    try:
                        if phash is not None:
                            _encode_phash(phash)
                        self._conn.execute(
                            "DELETE FROM image_features WHERE rel_path=? "
                            "AND NOT (size=? AND mtime_ns=?)",
                            (key[0], key[1], key[2]))
                        self._conn.execute(
                            "DELETE FROM image_signatures WHERE rel_path=? "
                            "AND NOT (size=? AND mtime_ns=?)",
                            (key[0], key[1], key[2]))
                        self._conn.execute(
                            """
                            INSERT INTO image_features
                                (rel_path, size, mtime_ns, md5, width, height, phash,
                                 small_64x64_bytes)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                            ON CONFLICT(rel_path, size, mtime_ns) DO UPDATE SET
                                md5=COALESCE(excluded.md5, image_features.md5),
                                width=COALESCE(excluded.width, image_features.width),
                                height=COALESCE(excluded.height, image_features.height),
                                phash=COALESCE(excluded.phash, image_features.phash),
                                small_64x64_bytes=COALESCE(
                                    excluded.small_64x64_bytes,
                                    image_features.small_64x64_bytes)
                            """,
                            (key[0], key[1], key[2], values.get("md5"),
                             values.get("width"), values.get("height"),
                             _encode_phash(phash),
                             values.get("small_64x64_bytes")),
                        )
                        if values.get("sig256") is not None:
                            self._conn.execute(
                                """
                                INSERT INTO image_signatures
                                    (rel_path, size, mtime_ns, sig256)
                                VALUES (?, ?, ?, ?)
                                ON CONFLICT(rel_path, size, mtime_ns) DO UPDATE SET
                                    sig256=excluded.sig256
                                """,
                                (key[0], key[1], key[2], values["sig256"]),
                            )
                    except (TypeError, ValueError, sqlite3.Error):
                        # 一条脏数据不能拖垮整批；事务继续写下一条。
                        self._conn.execute("ROLLBACK TO image_cache_row")
                        self._conn.execute("RELEASE image_cache_row")
                        continue
                    self._conn.execute("RELEASE image_cache_row")
                    rows += 1
            return rows
        except Exception:
            return 0

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None
            self.enabled = False

    def __enter__(self) -> "ImageCache":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()
