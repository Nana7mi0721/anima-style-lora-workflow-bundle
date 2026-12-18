"""Small shared helpers for crash-safe JSON writes."""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path


def atomic_write_text(path: Path, text: str, *, newline: str = "\n") -> Path:
    """Write text to a same-directory temp file, then atomically replace `path`.

    Windows can transiently lock the destination (antivirus / indexer), so
    `os.replace` is retried a few times on PermissionError.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline=newline) as fh:
            fh.write(text)
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                return path
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.05 * (attempt + 1))
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def backup_broken(path: Path) -> Path | None:
    """Move an unreadable JSON file aside so the next run starts clean."""
    try:
        target = path.with_suffix(path.suffix + ".broken")
        if target.exists():
            target = path.with_suffix(path.suffix + f".{int(time.time())}.broken")
        path.replace(target)
        return target
    except OSError:
        return None
