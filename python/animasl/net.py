"""HTTP helpers: proxy probing, sessions, booru credentials, retries.

The machine's shell proxy is not reliable: some shells export a dead
HTTPS_PROXY, and the local clash port is not always listening.  So we probe
candidate network paths once per process ("direct first") and remember the
winner.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlparse

from . import atomic

try:
    import requests
    from requests.adapters import HTTPAdapter
except Exception as exc:  # pragma: no cover
    raise SystemExit("[animasl] the 'requests' package is required for network stages") from exc

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

PROXY_CACHE_FILE = "proxy_cache.json"
PROXY_CACHE_TTL = 30 * 60
POOL_SIZE = 16

_PROBE_CACHE: dict[str, Any] = {"proxy": "__unset__"}
_PROBE_CACHE_LOCK = threading.RLock()


def _cfg_get(cfg, key: str, default: Any = None) -> Any:
    """Read one config value without assuming a concrete Config class."""
    try:
        return cfg.get(key, default) if cfg is not None else default
    except Exception:
        return default


def proxy_cache_path() -> Path:
    """Runtime path for the cross-process proxy probe cache."""
    try:
        from .config import runtime_dir
        return runtime_dir() / PROXY_CACHE_FILE
    except Exception:
        return Path.home() / ".animasl" / PROXY_CACHE_FILE


def _proxy_cache_ttl(cfg) -> float:
    """TTL in seconds.  `net.proxy_cache_ttl_minutes` is the preferred knob."""
    net_cfg = _cfg_get(cfg, "net", {})
    if isinstance(net_cfg, dict):
        value = net_cfg.get("proxy_cache_ttl_minutes")
        if value is not None:
            try:
                return max(0.0, float(value) * 60)
            except (TypeError, ValueError):
                return float(PROXY_CACHE_TTL)
        value = net_cfg.get("proxy_cache_ttl_seconds")
        if value is not None:
            try:
                return max(0.0, float(value))
            except (TypeError, ValueError):
                return float(PROXY_CACHE_TTL)
    value = _cfg_get(cfg, "proxy_cache_ttl_minutes")
    if value is not None:
        try:
            return max(0.0, float(value) * 60)
        except (TypeError, ValueError):
            return float(PROXY_CACHE_TTL)
    value = _cfg_get(cfg, "proxy_cache_ttl_seconds")
    if value is None:
        return float(PROXY_CACHE_TTL)
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return float(PROXY_CACHE_TTL)


def _load_proxy_cache() -> dict[str, dict]:
    path = proxy_cache_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    hosts = data.get("hosts") if isinstance(data, dict) else None
    if not isinstance(hosts, dict):
        return {}
    return {str(k): v for k, v in hosts.items() if isinstance(v, dict)}


def _save_proxy_cache(hosts: dict[str, dict]) -> None:
    path = proxy_cache_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps({"version": 1, "hosts": hosts},
                                  ensure_ascii=False, indent=2),
                       encoding="utf-8")
        tmp.replace(path)
    except Exception:
        pass                              # cache is an optimization; never break a fetch


def proxy_cache_get(cfg, host: str) -> str | None:
    """Cached proxy for `host` ('' = direct), or None when absent/expired."""
    host = (host or "").lower()
    if not host:
        return None
    with _PROBE_CACHE_LOCK:
        hosts = _load_proxy_cache()
        entry = hosts.get(host)
        if not isinstance(entry, dict):
            return None
        try:
            ts = float(entry.get("ts") or 0)
        except (TypeError, ValueError):
            ts = 0
        if time.time() - ts > _proxy_cache_ttl(cfg):
            hosts.pop(host, None)
            _save_proxy_cache(hosts)
            return None
        return str(entry.get("proxy") or "")


def proxy_cache_set(cfg, host: str, proxy: str) -> None:
    """Remember a successful probe for `host`."""
    host = (host or "").lower()
    if not host:
        return
    with _PROBE_CACHE_LOCK:
        hosts = _load_proxy_cache()
        hosts[host] = {"proxy": str(proxy or ""), "ts": time.time()}
        _save_proxy_cache(hosts)


def invalidate_proxy_cache(host: str = "", expected_proxy: str | None = None) -> None:
    """Drop a host's cached probe (all hosts when empty).

    `expected_proxy` avoids deleting a fresh answer written by another thread after
    a stale request failed.
    """
    with _PROBE_CACHE_LOCK:
        hosts = _load_proxy_cache()
        if host:
            host = host.lower()
            entry = hosts.get(host)
            if entry is None:
                _PROBE_CACHE.pop(f"proxy:{host}", None)
                return
            if expected_proxy is not None and str(entry.get("proxy") or "") != expected_proxy:
                return
            hosts.pop(host, None)
            _PROBE_CACHE.pop(f"proxy:{host}", None)
        else:
            hosts.clear()
            for key in [k for k in _PROBE_CACHE if k.startswith("proxy:")]:
                _PROBE_CACHE.pop(key, None)
        _PROBE_CACHE["proxy"] = "__unset__"
        _save_proxy_cache(hosts)


def _invalidate_session_proxy(s: Any, url: str = "") -> None:
    host = _host(url) if url else ""
    if not host:
        host = getattr(s, "_animasl_cache_host", "")
    if not host:
        return
    proxy = getattr(s, "_animasl_cache_proxy", None)
    invalidate_proxy_cache(str(host), str(proxy) if proxy is not None else None)


def _candidates(cfg) -> list[str]:
    cands = list(cfg.get("proxy_candidates") or [""])
    env_proxy = os.environ.get("ANIMASL_PROXY")
    if env_proxy:
        cands = [env_proxy] + [c for c in cands if c != env_proxy]
    return [c for c in cands if c is not None]


def _host(url: str) -> str:
    return (urlparse(url).hostname or "").lower()


def _needs_proxy(cfg, host: str) -> bool:
    """True when this host is known to reset direct connections (pawchive CDN)."""
    if os.environ.get("ANIMASL_FORCE_PROXY"):
        return True
    for pattern in (cfg.get("prefer_proxy_hosts") or []):
        pattern = str(pattern).lower()
        if host == pattern or host.endswith("." + pattern) or pattern in host:
            return True
    return False


def probe(cfg, probe_url: str, params: dict | None = None, timeout: int = 15) -> str:
    """Return the first proxy string that can reach `probe_url` ('' = direct).

    The winner is cached per host: pawchive's CDN resets direct connections
    (ConnectionResetError 10054) while yande.re is faster without a proxy, so a
    single global answer would be wrong for one of them.
    """
    host = _host(probe_url)
    cands = _candidates(cfg)
    if _needs_proxy(cfg, host):
        cands = [c for c in cands if c] + [""]      # proxies first, direct as last resort
    cache_key = f"proxy:{host}"
    cached = proxy_cache_get(cfg, host)
    if cached is not None:
        with _PROBE_CACHE_LOCK:
            _PROBE_CACHE[cache_key] = cached
            _PROBE_CACHE["proxy"] = cached
        return cached
    winner = ""
    found = False
    for cand in cands:
        proxies = {"http": cand, "https": cand} if cand else None
        s = requests.Session()
        adapter = HTTPAdapter(pool_connections=POOL_SIZE, pool_maxsize=POOL_SIZE)
        s.mount("http://", adapter)
        s.mount("https://", adapter)
        s.trust_env = False
        try:
            r = s.get(probe_url, params=params or {}, headers={"User-Agent": UA},
                      timeout=timeout, proxies=proxies)
            if r.status_code < 500:
                winner = cand
                found = True
                break
        except Exception:
            continue
    if not found:
        # 全部候选都 5xx/连不上：不要把"失败"缓存成直连，下一次还要重新探测。
        return winner
    proxy_cache_set(cfg, host, winner)
    with _PROBE_CACHE_LOCK:
        _PROBE_CACHE[cache_key] = winner
        _PROBE_CACHE["proxy"] = winner
    return winner


def session(cfg, probe_url: str = "https://yande.re/post.json",
            probe_params: dict | None = None, referer: str = "") -> requests.Session:
    proxy = probe(cfg, probe_url, probe_params)
    s = requests.Session()
    adapter = HTTPAdapter(pool_connections=POOL_SIZE, pool_maxsize=POOL_SIZE)
    s.mount("http://", adapter)
    s.mount("https://", adapter)
    s.trust_env = False
    if proxy:
        s.proxies.update({"http": proxy, "https": proxy})
    headers = {"User-Agent": UA, "Accept": "*/*"}
    if referer:
        headers["Referer"] = referer
    s.headers.update(headers)
    s._animasl_proxy = proxy or ""          # curl 兜底要用同一个出口
    s._animasl_curl_ua = str(cfg.get("curl_user_agent") or "")
    s._animasl_cache_host = _host(probe_url)
    s._animasl_cache_proxy = proxy or ""
    s._animasl_cfg = cfg                    # rate limiter / retry invalidation
    return s


class TokenBucket:
    """Small thread-safe token bucket (per host, refill by wall-clock time)."""

    def __init__(self, rate: float, capacity: float | None = None) -> None:
        self.rate = max(0.001, float(rate))
        self.capacity = max(1.0, float(capacity if capacity is not None else rate))
        self._tokens = self.capacity
        self._updated = time.monotonic()
        self._lock = threading.Lock()

    def acquire(self, tokens: float = 1.0, timeout: float | None = None) -> bool:
        """Block until `tokens` are available; returns False only on timeout."""
        tokens = max(0.0, float(tokens))
        started = time.monotonic()
        while True:
            with self._lock:
                now = time.monotonic()
                self._tokens = min(self.capacity,
                                   self._tokens + (now - self._updated) * self.rate)
                self._updated = now
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return True
                wait = (tokens - self._tokens) / self.rate
            if timeout is not None and time.monotonic() - started + wait > timeout:
                return False
            time.sleep(min(wait, 0.25))


_RATE_LIMITERS: dict[str, TokenBucket] = {}
_RATE_LIMITERS_LOCK = threading.Lock()
DEFAULT_RATE_PER_SEC = 3.0
HOST_RATE_PER_SEC = {
    "yande.re": 3.0,
    "danbooru.donmai.us": 2.0,
    "pawchive.pw": 2.0,
    "file.pawchive.pw": 2.0,
}


def _limiter_host(value: str) -> str:
    text = str(value or "").strip().lower()
    if "://" in text:
        return _host(text)
    return text.split("/", 1)[0].split(":", 1)[0]


def _limiter_rate(cfg, host: str) -> float:
    net_cfg = _cfg_get(cfg, "net", {})
    rate_cfg = net_cfg.get("rate_limit_per_sec") if isinstance(net_cfg, dict) else None
    if isinstance(rate_cfg, dict):
        for key, value in rate_cfg.items():
            if host == str(key).lower():
                try:
                    return max(0.001, float(value))
                except (TypeError, ValueError):
                    break
        if "default" in rate_cfg:
            try:
                return max(0.001, float(rate_cfg["default"]))
            except (TypeError, ValueError):
                pass
    elif rate_cfg is not None:
        try:
            return max(0.001, float(rate_cfg))
        except (TypeError, ValueError):
            pass
    for key, value in HOST_RATE_PER_SEC.items():
        if host == key or host.endswith("." + key):
            return value
    return DEFAULT_RATE_PER_SEC


def limiter_for(cfg, url_or_host: str = "") -> TokenBucket:
    """Return the thread-safe limiter for this host."""
    host = _limiter_host(url_or_host) or "default"
    rate = _limiter_rate(cfg, host)
    key = f"{host}|{rate:.3f}"
    with _RATE_LIMITERS_LOCK:
        bucket = _RATE_LIMITERS.get(key)
        if bucket is None:
            bucket = TokenBucket(rate)
            _RATE_LIMITERS[key] = bucket
        return bucket


rate_limiter = limiter_for


def acquire(cfg, url_or_host: str, tokens: float = 1.0,
            timeout: float | None = None) -> bool:
    """Block on the host bucket.  No cfg = no-op (useful for tiny fake sessions)."""
    if cfg is None:
        return True
    return limiter_for(cfg, url_or_host).acquire(tokens, timeout)


def acquire_session(s: Any, url: str, tokens: float = 1.0) -> bool:
    """Rate-limit one request made through a session created by `session()`."""
    return acquire(getattr(s, "_animasl_cfg", None), url, tokens=tokens)


def proxy_label() -> str:
    p = _PROBE_CACHE.get("proxy")
    if p == "__unset__":
        return "(未探测)"
    return p or "直连"


# --------------------------------------------------------------------------
# curl 兜底：Cloudflare 按 TLS/HTTP 指纹挑战 requests —— 实测 danbooru 的
# posts.json 与 cdn.donmai.us 都回 403 "Just a moment..."，而同一个代理下
# curl 正常 200。所以识别到挑战就改用 curl 子进程重试，不引入新依赖。
# 想关掉：设 ANIMASL_NO_CURL=1；想换二进制：设 ANIMASL_CURL=<路径>。
# --------------------------------------------------------------------------
CURL_BIN = os.environ.get("ANIMASL_CURL", "curl")
# 关键：**不要**把浏览器 UA 转给 curl。danbooru 的 Cloudflare 规则是
# "Chrome UA + 非浏览器 TLS 指纹 = 机器人" —— 实测同一代理下，带 Chrome UA 的
# curl 一样吃 403 "Just a moment..."，而 curl 默认 UA / 自报家门 UA 都是 200。
# 想换：设 ANIMASL_CURL_UA，或配置项 curl_user_agent。
CURL_UA = os.environ.get("ANIMASL_CURL_UA", "animasl/0.2 (+curl)")
_CHALLENGE_MARKERS = ("just a moment", "cf-chl", "cf_chl", "attention required",
                      "enable javascript and cookies", "checking your browser")
_curl_ok: bool | None = None


def looks_like_challenge(status: int, body: Any) -> bool:
    """403/503 且回的是 Cloudflare 拦截页（而不是真的没权限）。"""
    if status not in (403, 503):
        return False
    text = body if isinstance(body, str) else (body or b"").decode("utf-8", "replace")
    head = text[:4000].lower()
    if any(m in head for m in _CHALLENGE_MARKERS):
        return True
    return head.lstrip().startswith("<!doctype html") or head.lstrip().startswith("<html")


def curl_available() -> bool:
    global _curl_ok
    if _curl_ok is None:
        if os.environ.get("ANIMASL_NO_CURL"):
            _curl_ok = False
        else:
            try:
                subprocess.run([CURL_BIN, "--version"], capture_output=True,
                               timeout=20, check=True)
                _curl_ok = True
            except Exception:
                _curl_ok = False
    return _curl_ok


def curl_status(proxy: str, url: str, timeout: float = 8.0) -> int:
    """Bare reachability probe for the doctor matrix: proxy + url -> HTTP code (0 = failed).

    不设 UA/认证，只回答「这个出口能不能到」；socks5 在 curl 侧原生可用（requests 需要 pysocks）。
    """
    if not curl_available():
        return 0
    args = [CURL_BIN, "-sS", "-o", os.devnull, "-w", "%{http_code}", "-L",
            "--max-time", str(int(max(1, timeout)))]
    if proxy:
        args += ["-x", proxy]
    args.append(url)
    try:
        out = subprocess.run(args, capture_output=True, text=True, timeout=timeout + 10,
                             encoding="utf-8", errors="replace")
        code = (out.stdout or "").strip()
        return int(code) if code.isdigit() else 0
    except Exception:
        return 0


def _curl_quote(value: str) -> str:
    """Quote one value for a curl config file (`--config -`)."""
    return json.dumps(str(value), ensure_ascii=False)


def _curl_config(s: Any, url: str = "") -> str:
    """Secrets (proxy / credentials / cookies) go through stdin, not argv."""
    lines: list[str] = []
    proxy = getattr(s, "_animasl_proxy", "") or ""
    if proxy:
        lines.append(f"proxy = {_curl_quote(proxy)}")
    auth = getattr(s, "auth", None)
    if auth and len(auth) == 2 and auth[0]:
        lines.append(f"user = {_curl_quote(f'{auth[0]}:{auth[1]}')}")
    jar = getattr(s, "cookies", None)
    host = (urlparse(url).hostname or "") if url else ""
    if jar is not None and len(jar) > 0 and host:
        pairs = [f"{c.name}={c.value}" for c in jar
                 if not c.domain or host == (c.domain or "").lstrip(".")
                 or host.endswith("." + (c.domain or "").lstrip("."))]
        if pairs:
            lines.append(f"cookie = {_curl_quote('; '.join(pairs))}")
    return "\n".join(lines) + ("\n" if lines else "")


def _curl_args(s: Any, timeout: int, url: str = "", referer: str = "") -> list[str]:
    args = [CURL_BIN, "-sS", "-L", "--max-time", str(int(timeout)), "--retry", "2",
            "--globoff", "--config", "-"]
    headers = getattr(s, "headers", None) or {}
    ua = getattr(s, "_animasl_curl_ua", "") or CURL_UA
    args += ["-H", f"User-Agent: {ua}"]
    if referer:
        args += ["-H", f"Referer: {referer}"]
    for key in ("Referer", "Accept"):
        if key == "Referer" and referer:
            continue
        val = headers.get(key) if hasattr(headers, "get") else None
        if val is None and hasattr(headers, "items"):
            val = next((v for k, v in headers.items()
                        if str(k).lower() == key.lower()), None)
        if val:
            args += ["-H", f"{key}: {val}"]
    return args


def curl_get_json(s: Any, url: str, params: dict | None = None, timeout: int = 60) -> Any:
    full = url + ("?" + urlencode(params) if params else "")
    acquire_session(s, full)
    args = _curl_args(s, timeout, full) + [
        "-H", "Accept: application/json", "-w", "\n%{http_code}", "--", full,
    ]
    r = subprocess.run(args, input=_curl_config(s, full).encode("utf-8"),
                       capture_output=True, timeout=timeout + 60)
    if r.returncode != 0:
        raise RuntimeError(f"curl exit {r.returncode}: {r.stderr[:200]!r}")
    text = r.stdout.decode("utf-8", "replace").rstrip("\r\n")
    lines = text.splitlines()
    code = lines[-1].strip() if lines else ""
    body = "\n".join(lines[:-1])
    if not code.isdigit() or not code.startswith("2"):
        raise RuntimeError(f"curl HTTP {code or '?'}: {body[:200]!r}")
    return json.loads(body)


def curl_download(s: Any, url: str, dest: Path, timeout: int = 300,
                  referer: str = "") -> tuple[bool, int]:
    """curl 下载到 dest（失败即删掉半成品）。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    acquire_session(s, url)
    tmp = dest.with_suffix(dest.suffix + ".part")
    args = _curl_args(s, timeout, url, referer=referer) + [
        "-o", str(tmp), "-w", "\n%{http_code}", "--", url,
    ]
    try:
        r = subprocess.run(args, input=_curl_config(s, url).encode("utf-8"),
                           capture_output=True, timeout=timeout + 60)
    except Exception:
        tmp.unlink(missing_ok=True)
        return False, 0
    code = (r.stdout or b"").decode("utf-8", "replace").strip().splitlines()
    code = code[-1] if code else ""
    if r.returncode == 0 and code.startswith("2") and tmp.exists() and tmp.stat().st_size > 0:
        tmp.replace(dest)
        return True, dest.stat().st_size
    tmp.unlink(missing_ok=True)
    return False, 0


def retry_after_seconds(value: Any, default: float = 5.0) -> float:
    """Parse `Retry-After` (seconds or HTTP-date) and clamp to [1, 120]."""
    if value is None or str(value).strip() == "":
        return default
    text = str(value).strip()
    try:
        seconds = float(text)
    except (TypeError, ValueError):
        try:
            when = parsedate_to_datetime(text)
            seconds = when.timestamp() - time.time()
        except Exception:
            return default
    return max(1.0, min(120.0, seconds))


def get_json(s: requests.Session, url: str, params: dict | None = None,
             retries: int = 4, timeout: int = 60, sleep: float = 1.5) -> Any:
    last: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            acquire_session(s, url)
            r = s.get(url, params=params, timeout=timeout)
            if r.status_code == 429:
                wait = retry_after_seconds(r.headers.get("Retry-After"))
                time.sleep(wait)
                continue
            if looks_like_challenge(r.status_code, r.text) and curl_available():
                return curl_get_json(s, url, params, timeout)
            r.raise_for_status()
            return r.json()
        except Exception as exc:
            last = exc
            if attempt < retries:
                time.sleep(sleep * attempt)
    _invalidate_session_proxy(s, url)
    raise RuntimeError(f"GET {url} failed after {retries} attempts: {last}")



def danbooru_session(cfg) -> requests.Session:
    s = session(cfg, "https://danbooru.donmai.us/posts.json",
                {"tags": "rating:general", "limit": 1}, referer="https://danbooru.donmai.us/")
    login, key = danbooru_auth(cfg)
    if login and key:
        s.auth = (login, key)
    return s


def danbooru_auth(cfg) -> tuple[str, str]:
    """danbooru 凭据：配置层（设置页写的 runtime 配置）优先，其次环境变量。

    设置页把值写进 <home>/.animasl/animasl.config.json，插件 spawn 的子进程
    自然读得到；环境变量保留给"不想落盘"的用法。
    """
    login = str(cfg.get("danbooru_login") or "").strip() or os.environ.get("DANBOORU_LOGIN", "")
    key = str(cfg.get("danbooru_api_key") or "").strip() or os.environ.get("DANBOORU_API_KEY", "")
    return login.strip(), key.strip()


def load_cookies(path: str | Path) -> dict[str, str]:
    """Read a Netscape cookies.txt into a {name: value} dict."""
    jar: dict[str, str] = {}
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"[animasl] cookies file not found: {p}")
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("#HttpOnly_"):
            line = line[len("#HttpOnly_"):]
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) >= 7:
            jar[parts[5]] = parts[6]
    return jar


def load_cookie_jar(path: str | Path) -> "requests.cookies.RequestsCookieJar":
    """读 Netscape cookies.txt，**保留 domain 列**。

    与 load_cookies() 的区别：那份返回 {name: value} 裸字典，requests 会把它当
    "域为空"的 cookie —— 空域等于**任何主机都收到**，于是 exhentai 的登录 cookie
    会被发到 pawchive.pw（反之亦然）。一个文件里放多个站点的 cookie 时必须用这个。
    """
    jar: requests.cookies.RequestsCookieJar = requests.cookies.RequestsCookieJar()
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"[animasl] cookies file not found: {p}")
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if line.startswith("#HttpOnly_"):
            line = line[len("#HttpOnly_"):]
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 7:
            continue
        domain, flag, cpath, _secure, _expires, name, value = parts[:7]
        domain = domain.strip()
        # Netscape 第 2 列 TRUE = 域级 cookie（补前导点，子域也发）；
        # FALSE = Host-Only（保持裸域）。IP 不加点。
        if (flag or "").strip().upper() == "TRUE" and domain and not domain.startswith(".") \
                and not domain.replace(".", "").isdigit():
            domain = "." + domain
        jar.set(name, value, domain=domain or None, path=cpath.strip() or "/")
    return jar


def download(s: requests.Session, url: str, dest: Path, retries: int = 4,
             sleep: float = 0.6, chunk: int = 1 << 20, expected: int | None = None,
             referer: str = "") -> tuple[bool, int]:
    """Stream one file to `dest`; resumable-ish (skips a complete existing file)."""
    if dest.exists() and dest.stat().st_size > 0:
        size = dest.stat().st_size
        if expected is None or size == expected:
            return True, size
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            acquire_session(s, url)
            # pixiv 原图直链必须带 Referer，否则 403（danbooru 新帖 file_url 为 null 时
            # 只能回源到 source，这就是那条路的唯一通关条件）。
            hdrs = {"Referer": referer} if referer else None
            with s.get(url, stream=True, timeout=180, headers=hdrs) as r:
                # Cloudflare 挑战 → 交给 curl（cdn.donmai.us 实测 403 vs curl 200）
                if r.status_code in (403, 503) and curl_available() and looks_like_challenge(r.status_code, r.text):
                    ok, size = curl_download(s, url, dest, referer=referer)
                    if ok:
                        return True, size
                r.raise_for_status()
                cl_hdr = r.headers.get("Content-Length") if hasattr(r, "headers") else None
                ce_hdr = r.headers.get("Content-Encoding") if hasattr(r, "headers") else None
                expected_len = None
                if cl_hdr and not ce_hdr:
                    try:
                        expected_len = int(cl_hdr)
                    except (TypeError, ValueError):
                        expected_len = None
                total = 0
                with open(tmp, "wb") as fh:
                    for block in r.iter_content(chunk):
                        if block:
                            fh.write(block)
                            total += len(block)
            if total == 0:
                raise RuntimeError("empty body")
            if expected_len is not None and expected_len > 0 and total < expected_len:
                raise RuntimeError(f"truncated download ({total} < {expected_len} bytes)")
            tmp.replace(dest)
            return True, total
        except Exception as exc:
            if attempt < retries:
                time.sleep(sleep * attempt)
            else:
                if tmp.exists():
                    tmp.unlink(missing_ok=True)
                _invalidate_session_proxy(s, url)
                return False, 0
    return False, 0


def download_with_referer(s: requests.Session, url: str, dest: Path,
                          referer: str = "https://www.pixiv.net/") -> tuple[bool, int]:
    """带 Referer 下载（pixiv 直链唯一通关方式：不带 Referer 一律 403）。

    danbooru 的 `file_url` 对未过审/受限的新帖可能是 null，只能按 `source` 回源；
    而 pixiv 的 i.pximg.net 有防盗链，必须有 Referer 才给图。
    """
    return download(s, url, dest, referer=referer)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    atomic.atomic_write_text(path, payload, newline="\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out
