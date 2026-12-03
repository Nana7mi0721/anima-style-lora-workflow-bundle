"""Structured progress lines for long-running stages.

The host parses lines beginning with ``@@PROGRESS `` from the child's stderr;
stdout stays reserved for machine-readable command results.  Keep the payload
small and JSON-only::

    @@PROGRESS {"done": 42, "total": 200, "msg": "detect"}

``lib/run.js`` turns this into ``progress.done/total/percent/etaSeconds`` and
persists it in ``jobs.json`` so a detached run survives an editor restart.
"""

from __future__ import annotations

import json
import sys
import time

PREFIX = "@@PROGRESS "


def emit(done: int, total: int, msg: str = "", **extra) -> None:
    """Write one progress line to stderr (never stdout)."""
    payload = {"done": int(done), "total": int(total)}
    if msg:
        payload["msg"] = str(msg)
    payload.update(extra)
    print(PREFIX + json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
          file=sys.stderr, flush=True)


class Reporter:
    """Tiny counter with elapsed/ETA bookkeeping for a phase loop."""

    def __init__(self, total: int, msg: str = "", every: int = 1) -> None:
        self.total = max(0, int(total))
        self.msg = msg
        self.every = max(1, int(every))
        self.done = 0
        self.started = time.monotonic()
        self.last = 0.0

    def tick(self, n: int = 1, msg: str | None = None) -> dict:
        """Advance by *n*; emit when due and return the current snapshot."""
        self.done = min(self.total, self.done + max(0, int(n)))
        elapsed = max(0.0, time.monotonic() - self.started)
        eta = (elapsed / self.done) * (self.total - self.done) if self.done else None
        snapshot = {
            "done": self.done,
            "total": self.total,
            "percent": round((self.done / self.total) * 100, 1) if self.total else 100.0,
            "elapsedSeconds": round(elapsed, 1),
            "etaSeconds": round(eta, 1) if eta is not None else None,
        }
        if self.done >= self.total or self.done - self.last >= self.every:
            self.last = self.done
            emit(self.done, self.total, msg if msg is not None else self.msg,
                 percent=snapshot["percent"], etaSeconds=snapshot["etaSeconds"])
        return snapshot
