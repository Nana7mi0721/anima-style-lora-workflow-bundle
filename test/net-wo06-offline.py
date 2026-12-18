#!/usr/bin/env python
"""WO-06 offline checks: proxy cache, limiter/adapter, enrich routing/batching.

Everything here is fake-session based; no request leaves the process.

    python test/net-wo06-offline.py
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from animasl import config, enrich, fetch, net  # noqa: E402

failures: list[str] = []
checks = 0


def check(ok: bool, label: str, detail: str = "") -> None:
    global checks
    checks += 1
    print(("  ok   " if ok else "  FAIL ") + label + (f"  [{detail}]" if detail else ""))
    if not ok:
        failures.append(label)


class Resp:
    def __init__(self, status: int = 200):
        self.status_code = status


class ProbeSession:
    calls = 0

    def __init__(self):
        self.trust_env = True
        self.headers = {}
        self.proxies = {}

    def mount(self, *_a, **_k):
        pass

    def get(self, *_a, **_k):
        type(self).calls += 1
        return Resp(200)


class FailingSession:
    def __init__(self):
        self._animasl_cache_host = "danbooru.donmai.us"
        self._animasl_cache_proxy = "http://cache-proxy:7897"

    def get(self, *_a, **_k):
        raise ConnectionError("offline failure")


print("[net-wo06] proxy cache + adapter + limiter")
with tempfile.TemporaryDirectory(prefix="_wo06_net_") as tmp:
    old_runtime = os.environ.get("ANIMASL_RUNTIME")
    os.environ["ANIMASL_RUNTIME"] = tmp
    cached_cfg = config.Config.load(home=tmp, proxy_candidates=["http://cache-proxy:7897"])
    old_session = net.requests.Session
    try:
        net._PROBE_CACHE.clear()
        net._PROBE_CACHE["proxy"] = "__unset__"
        net.requests.Session = ProbeSession
        ProbeSession.calls = 0
        first = net.probe(cached_cfg, "https://yande.re/post.json")
        check(first == "http://cache-proxy:7897" and ProbeSession.calls == 1,
              "首次 probe 选出口并写 proxy_cache.json")
        cache_file = Path(tmp) / "proxy_cache.json"
        check(cache_file.exists(), "缓存文件落在 runtimeDir", str(cache_file))

        net._PROBE_CACHE.clear()
        net._PROBE_CACHE["proxy"] = "__unset__"
        ProbeSession.calls = 0
        second = net.probe(cached_cfg, "https://yande.re/post.json")
        check(second == first and ProbeSession.calls == 0,
              "同 host 第二次 probe 直接命中磁盘缓存（不重新试探）")

        data = json.loads(cache_file.read_text(encoding="utf-8"))
        data["hosts"]["yande.re"]["ts"] = time.time() - 31 * 60
        cache_file.write_text(json.dumps(data), encoding="utf-8")
        net._PROBE_CACHE.clear()
        net._PROBE_CACHE["proxy"] = "__unset__"
        ProbeSession.calls = 0
        third = net.probe(cached_cfg, "https://yande.re/post.json")
        check(third == first and ProbeSession.calls == 1,
              "超过 30 分钟的缓存会失效并重新 probe")

        net.proxy_cache_set(cached_cfg, "danbooru.donmai.us", "http://cache-proxy:7897")
        try:
            net.get_json(FailingSession(), "https://danbooru.donmai.us/posts.json",
                         retries=1, sleep=0)
        except RuntimeError:
            pass
        check(net.proxy_cache_get(cached_cfg, "danbooru.donmai.us") is None,
              "请求最终失败会失效该 host 的代理缓存")

        net.proxy_cache_set(cached_cfg, "yande.re", first)
        net.requests.Session = old_session
        s = net.session(cached_cfg, "https://yande.re/post.json")
        adapter = s.get_adapter("https://")
        check(adapter._pool_connections == 16 and adapter._pool_maxsize == 16,
              "session 使用 pool_connections=16 / pool_maxsize=16",
              f"{adapter._pool_connections}/{adapter._pool_maxsize}")
        net.requests.Session = ProbeSession

        cfg = config.Config.load(home=tmp, net={"rate_limit_per_sec": 100.0})
        bucket = net.limiter_for(cfg, "https://yande.re/post.json")
        check(net.limiter_for(cfg, "https://yande.re/x") is bucket,
              "同一 host 复用同一个令牌桶")
        done: list[int] = []

        def worker(i: int) -> None:
            bucket.acquire()
            done.append(i)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        check(sorted(done) == list(range(8)),
              "令牌桶在多线程 acquire 下不丢 token/不卡死")
    finally:
        net.requests.Session = old_session
        if old_runtime is None:
            os.environ.pop("ANIMASL_RUNTIME", None)
        else:
            os.environ["ANIMASL_RUNTIME"] = old_runtime

print("[net-wo06] net.concurrency")
with tempfile.TemporaryDirectory(prefix="_wo06_cfg_") as tmp:
    cfg_default = config.Config.load(home=tmp)
    check(cfg_default.get("net", {}).get("concurrency") == 4
          and fetch.concurrency(cfg_default) == 4,
          "默认 net.concurrency=4")
    cfg_one = config.Config.load(home=tmp, net={"concurrency": 1})
    check(fetch.concurrency(cfg_one) == 1, "net.concurrency=1 解析为串行")
    cfg_bad = config.Config.load(home=tmp, net={"concurrency": "nope"})
    check(fetch.concurrency(cfg_bad) == 4, "非法 concurrency 回落到 4")
    items = list(range(12))
    check(fetch._parallel_map(cfg_default, lambda i: i, items) == items,
          "_parallel_map 保持输入顺序（线程完成顺序不影响 rows）")

print("[net-wo06] fetch parallel ordering")
with tempfile.TemporaryDirectory(prefix="_wo06_fetch_") as tmp:
    cfg = config.Config.load(home=tmp, net={"concurrency": 4})
    ds = cfg.dataset("parallel")
    ds.ensure_dirs()
    posts = [{"id": i, "file_url": f"https://cdn.example/{i}.jpg",
              "file_ext": "jpg", "tag_string": f"tag{i}"} for i in range(1, 9)]
    original = (net.get_json, net.danbooru_session, net.download, net.proxy_label)
    state = {"active": 0, "peak": 0}
    lock = threading.Lock()

    def fake_json(_s, _url, params=None):
        return posts if int((params or {}).get("page") or 1) == 1 else []

    def fake_download(_s, _url, _dest):
        with lock:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
        time.sleep(0.04)
        with lock:
            state["active"] -= 1
        return True, 123

    net.get_json = fake_json
    net.danbooru_session = lambda _cfg: object()
    net.download = fake_download
    net.proxy_label = lambda: ""
    try:
        result = fetch.fetch_danbooru(cfg, ds, "test", limit=8)
    finally:
        net.get_json, net.danbooru_session, net.download, net.proxy_label = original
    check(1 < state["peak"] <= 4, "danbooru 下载实际并发且不超过 net.concurrency",
          f"peak={state['peak']}")
    check([row["post_id"] for row in result["rows"]] == list(range(1, 9)),
          "并行下载后 rows 仍按 API 顺序排列")

print("[net-wo06] md5 batching")
original_get = net.get_json
original_lookup = enrich.lookup
try:
    md5s = [f"{i:032x}" for i in range(65)]
    batches: list[list[str]] = []
    tag_calls: list[str] = []

    def fake_batch(_s, _url, params=None):
        tags = str((params or {}).get("tags") or "")
        tag_calls.append(tags)
        chunk = tags[4:].split(",")
        batches.append(chunk)
        return [{"id": i, "md5": md5, "tag_string": "1girl"} for i, md5 in enumerate(chunk)]

    net.get_json = fake_batch
    found = enrich.lookup_many(object(), md5s, batch_size=20)
    check([len(b) for b in batches] == [20, 20, 20, 5] and len(found) == 65,
          "batch 按 20/20/20/5 切块并回填整批 md5",
          str([len(b) for b in batches]))
    check(all(tag == "md5:" + ",".join(chunk) for tag, chunk in zip(tag_calls, batches)),
          "批量查询使用 posts.json?tags=md5:h1,h2,...")

    calls: list[str] = []

    def empty_batch(_s, _url, params=None):
        calls.append(str((params or {}).get("tags") or ""))
        return []

    def single(_s, md5):
        return {"id": len(calls), "md5": md5, "tag_string": "solo"}

    net.get_json = empty_batch
    enrich.lookup = single
    got = enrich.lookup_many(object(), ["a" * 32, "b" * 32], batch_size=20)
    check(len(calls) == 1 and got == {},
          "batch 端点返回合法空列表 [] 时不再退化成逐条单查")

    def failing_batch(_s, _url, params=None):
        calls.append("error")
        raise RuntimeError("network down")

    net.get_json = failing_batch
    calls.clear()
    failed = False
    try:
        enrich.lookup_many(object(), ["c" * 32, "d" * 32], batch_size=20)
    except RuntimeError:
        failed = True
    check(failed and calls == ["error"],
          "batch 网络异常原样抛出，不放大成 40 次单查")
finally:
    net.get_json = original_get
    enrich.lookup = original_lookup

print("[net-wo06] enrich yande routing")
home = tempfile.mkdtemp(prefix="_wo06_enrich_")
try:
    cfg = config.Config.load(home=home)
    ds = cfg.dataset("routing")
    ds.ensure_dirs()
    from PIL import Image
    Image.new("RGB", (8, 8), (1, 2, 3)).save(ds.images_dir / "0001.jpg")
    (ds.pipe_dir / "raw_posts.jsonl").write_text(
        json.dumps({"source": "yandere", "post_id": 12345,
                    "filename": "0001.jpg"}) + "\n", encoding="utf-8")

    old_session = enrich.net.danbooru_session
    old_md5 = enrich.lookup
    old_many = enrich.lookup_many
    old_yande = enrich.lookup_yande
    md5_calls: list[str] = []
    batch_calls: list[str] = []
    enrich.net.danbooru_session = lambda _cfg: object()
    enrich.lookup = lambda _s, md5: md5_calls.append(md5)
    enrich.lookup_many = lambda _s, md5s, batch_size=40: (
        batch_calls.extend(md5s), {})[1]
    enrich.lookup_yande = lambda _s, url, limit=5: (
        {"id": 99, "source": url, "tag_string": "1girl solo",
         "file_ext": "jpg", "created_at": "2024-01-01", "rating": "s"},
        "yande-url")
    try:
        result = enrich.cmd_enrich(ds, sleep=0)
    finally:
        enrich.net.danbooru_session = old_session
        enrich.lookup = old_md5
        enrich.lookup_many = old_many
        enrich.lookup_yande = old_yande
    check(result["hit"] == 1 and result["by_yande"] == 1,
          "yande 有帖号时命中 yande-url")
    check(not md5_calls and not batch_calls,
          "yande 有帖号时完全跳过 md5（单查与批查都没有发）",
          f"lookup={md5_calls} batch={batch_calls}")

    ds2 = cfg.dataset("fallback")
    ds2.ensure_dirs()
    Image.new("RGB", (8, 8), (4, 5, 6)).save(ds2.images_dir / "plain.jpg")
    (ds2.pipe_dir / "raw_posts.jsonl").write_text(
        json.dumps({"source": "yandere", "filename": "plain.jpg"}) + "\n",
        encoding="utf-8")
    seen: list[str] = []
    enrich.net.danbooru_session = lambda _cfg: object()
    enrich.lookup = lambda _s, md5: None
    enrich.lookup_many = lambda _s, md5s, batch_size=40: (
        seen.extend(md5s),
        {md5s[0]: {"id": 7, "md5": md5s[0], "tag_string": "1girl",
                   "file_ext": "jpg", "created_at": "2024-01-01", "rating": "s"}})[1]
    enrich.lookup_yande = lambda _s, url, limit=5: (None, "yande-none")
    try:
        result2 = enrich.cmd_enrich(ds2, sleep=0)
    finally:
        enrich.net.danbooru_session = old_session
        enrich.lookup = old_md5
        enrich.lookup_many = old_many
        enrich.lookup_yande = old_yande
    check(seen and result2["hit"] == 1,
          "yande 既无帖号也无 pixiv_id 时才回退 md5 批查")
finally:
    import shutil
    shutil.rmtree(home, ignore_errors=True)

print("")
if failures:
    print(f"[net-wo06] {len(failures)} 个失败：")
    for item in failures:
        print(f"  - {item}")
    raise SystemExit(1)
print(f"[net-wo06] {checks} 项通过，ALL OK")
