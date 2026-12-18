"""离线回归：图桶改造（rename / text / thumbs / exclude 的 work_set 与 names）。

    python test/curate-fixes-offline.py            # 跑完删临时数据集
    python test/curate-fixes-offline.py --keep     # 留着现场

覆盖的真实摩擦：成品被人工分进 clean/ watermark/ …，images/ 空着；老 rename 只认
00_raw，逼着把 153 张全扁平化再拆回去。这里钉住的断言：
  rename  桶内就地重排、编号跨桶连续且不重叠、文件不跨桶搬、rename_map 带 bucket 列
  rename  work_set 只重排一个桶；编号会撞上别的桶时拒绝而不是静默重号
  text    默认工作集 = 图桶（不是空的 images/）；work_set 只取该桶；00_raw 兜底
  thumbs  names 支持逗号 / 区间 / 通配；prune 永远按全量核对（过滤不误删）
  exclude names="@清单.txt" 逐行读（BOM / # 注释 / 空行 / 行内逗号）；文件不存在报清楚错误
"""

from __future__ import annotations

import contextlib
import csv
import hashlib
import io
import json
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

try:                                   # 控制台可能是 GBK，中文断言输出别乱码
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

KEEP = "--keep" in sys.argv
BUNDLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUNDLE / "python"))

from PIL import Image                                     # noqa: E402

from animasl import config as configmod                   # noqa: E402
from animasl import curate, state, text as textmod       # noqa: E402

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
    """跑一个阶段并吞掉它的日志（断言看返回值/文件；日志单独拿去做关键字检查）。"""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = fn(*args, **kwargs)
    return out, buf.getvalue()


def expect_exit(fn, *args, **kwargs) -> str:
    """跑一个应当以 SystemExit 拒绝的阶段，返回它给的错误文案。"""
    try:
        run(fn, *args, **kwargs)
    except SystemExit as exc:
        return str(exc)
    return ""


def png(path: Path, rgb=(120, 60, 30)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 48), rgb).save(path)


def names_of(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.iterdir() if p.suffix.lower() in curate.IMG_EXTS)


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


home = Path(tempfile.mkdtemp(prefix="animasl-curate-"))
cfg = configmod.Config.load(home=str(home))
ds = cfg.dataset("demo")
ds.ensure_dirs()
png(ds.root / "clean" / "a.png", (200, 40, 40))
png(ds.root / "clean" / "b.png", (40, 200, 40))
png(ds.root / "watermark" / "y.png", (40, 40, 200))
png(ds.root / "watermark" / "z.png", (200, 200, 40))
before_a = md5(ds.root / "clean" / "a.png")
print(f"[curate-fixes-offline] 临时数据集 {ds.root}")

# ===== rename：桶内就地重排 =================================================
print("\n-- rename：两个图桶、images/ 为空 --")
ret, out = run(curate.cmd_rename, ds)
check(ret["applied"] is False and "预演" in out, "rename 默认 dry-run")
check(not (ds.images_dir / "0001.png").exists()
      and names_of(ds.root / "clean") == ["a.png", "b.png"],
      "预演不动文件、不改名")
preview = ds.pipe_dir / "rename_map.preview.csv"
with open(preview, encoding="utf-8", newline="") as fh:
    prow = list(csv.DictReader(fh))
check(len(prow) == 4 and {r.get("bucket") for r in prow} == {"clean", "watermark"},
      "预演表 4 行、带 bucket 列")
check(not (ds.pipe_dir / "rename_map.csv").exists(), "预演不碰权威表 rename_map.csv")
ranges = {r["bucket"]: (r["first"], r["last"], r["count"]) for r in ret["ranges"]}
check(ranges == {"clean": (1, 2, 2), "watermark": (3, 4, 2)},
      "编号区间按桶给出且跨桶连续（clean 1-2 / watermark 3-4）")

ret, out = run(curate.cmd_rename, ds, apply=True)
check(sorted(names_of(ds.root / "clean")) == ["0001.png", "0002.png"]
      and sorted(names_of(ds.root / "watermark")) == ["0003.png", "0004.png"],
      "apply 后各桶内就地重排（a/b -> 0001/0002；y/z -> 0003/0004）")
check(md5(ds.root / "clean" / "0001.png") == before_a, "重排只改名、不改图内容")
check(names_of(ds.images_dir) == [], "文件没跨桶搬（images/ 仍为空）")
with open(ds.pipe_dir / "rename_map.csv", encoding="utf-8", newline="") as fh:
    rows = list(csv.DictReader(fh))
by_new = {r["new_name"]: r for r in rows}
check(len(rows) == 4 and "bucket" in rows[0], "rename_map 4 行 + bucket 列")
check(by_new["0001.png"]["old_name"] == "a.png" and by_new["0001.png"]["bucket"] == "clean",
      "rename_map: clean/a.png -> 0001.png")
check(by_new["0003.png"]["old_name"] == "y.png" and by_new["0003.png"]["bucket"] == "watermark",
      "rename_map: watermark/y.png -> 0003.png")
check("0001" in out and "0003" in out, "日志打印每个桶的编号区间")
st = state.load(ds)
check(st.get("0001.png").get("bucket") == "clean"
      and "a.png" in (st.get("0001.png").get("old_names") or []),
      "per_image.json 记住桶归属与旧名")

ret, out = run(curate.cmd_rename, ds, apply=True)
check(sorted(names_of(ds.root / "clean")) == ["0001.png", "0002.png"]
      and sorted(names_of(ds.root / "watermark")) == ["0003.png", "0004.png"],
      "重跑 rename 编号不变（幂等）")
st = state.load(ds)
check("0001.png" not in (st.get("0001.png").get("old_names") or []),
      "重跑同编号不会把新名当成旧名（old_names 不被污染）")

# ===== rename：workSet 只重排一个桶 + 跨桶撞号拒绝 ===========================
print("\n-- rename：workSet / 撞号保护 --")
png(ds.root / "watermark" / "new.png", (10, 90, 90))
msg = expect_exit(curate.cmd_rename, ds, work_set="watermark")
check("撞上" in msg, "work_set 重排会撞上别桶编号时拒绝（不是静默重号）")
check(sorted(names_of(ds.root / "watermark")) == ["0003.png", "0004.png", "new.png"],
      "拒绝时一个文件都没动")
ret, out = run(curate.cmd_rename, ds, apply=True, work_set="watermark", start=5)
check(sorted(names_of(ds.root / "watermark")) == ["0005.png", "0006.png", "0007.png"]
      and sorted(names_of(ds.root / "clean")) == ["0001.png", "0002.png"],
      "workSet=watermark 只重排该桶（clean 不动），start=5 避开别桶编号")
check(ret["ranges"] == [{"bucket": "watermark", "count": 3, "first": 5, "last": 7}],
      "workSet 只报选中桶的区间")

# ===== rename：00_raw -> images 默认编号撞上已有成品时必须拒绝 ==============
print("\n-- rename：00_raw 目标重名保护 --")
ds_rc = cfg.dataset("renameconflict")
ds_rc.ensure_dirs()
png(ds_rc.images_dir / "0001.png", (1, 1, 1))
png(ds_rc.raw_dir / "a.png", (2, 2, 2))
before_existing = md5(ds_rc.images_dir / "0001.png")
msg = expect_exit(curate.cmd_rename, ds_rc, apply=True)
check("覆盖" in msg and "start" in msg,
      f"00_raw 重排撞上 images/ 已有编号时拒绝（{msg.splitlines()[0] if msg else '未拒绝'}）")
check(md5(ds_rc.images_dir / "0001.png") == before_existing
      and (ds_rc.raw_dir / "a.png").exists(),
      "拒绝时已有成品与源图都没被动过")

# ===== text：工作集优先 =====================================================
print("\n-- text：默认工作集 = 图桶 --")
textmod.TEXTDET = home / "missing-textdet.py"        # 离线钩子：没有 ML 脚本就直接返回
textmod.INPAINT = home / "missing-inpaint.py"
ret, out = run(textmod.cmd_text, ds)
check(ret.get("failed") == 5 and "5 张图" in out, "text 默认工作集 = 全部图桶（5 张，不是空的 images/）")
ret, out = run(textmod.cmd_text, ds, work_set="clean")
check(ret.get("failed") == 2 and "2 张图" in out, "text workSet 只取该桶")

ds2 = cfg.dataset("rawonly")
ds2.ensure_dirs()
png(ds2.raw_dir / "r1.png", (90, 90, 90))
png(ds2.raw_dir / "r2.png", (90, 90, 90))
ret, out = run(textmod.cmd_text, ds2)
check(ret.get("failed") == 2 and "2 张图" in out, "没有图桶时 text 退回 00_raw（老行为）")

# ===== import：--move 时按目标文件取 mtime，侧车跟着移动 ====================
print("\n-- import：--move 源文件与侧车 --")
ds_imp = cfg.dataset("importmove")
ds_imp.ensure_dirs()
incoming = home / "incoming"
incoming.mkdir()
png(incoming / "pic.png", (7, 8, 9))
(incoming / "pic.txt").write_text("1girl, solo", encoding="utf-8")
ret, out = run(curate.cmd_import, ds_imp, str(incoming), move=True)
check(ret["count"] == 1 and ret["sidecars"] == 1,
      f"import --move 导入 1 图 + 1 侧车（{ret['count']}/{ret['sidecars']}）")
check(not (incoming / "pic.png").exists() and not (incoming / "pic.txt").exists(),
      "源图与侧车都已移走（不是复制）")
check((ds_imp.raw_dir / "pic.png").exists() and (ds_imp.raw_dir / "pic.txt").exists(),
      "目标目录有图与同名 txt")
check(bool(ret["rows"][0].get("created_at")), "import --move 不因源文件消失而崩溃，created_at 正常")

ds_no_unpack = cfg.dataset("nounpack")
ds_no_unpack.ensure_dirs()
zip_path = home / "pack.zip"
with zipfile.ZipFile(zip_path, "w") as zf:
    zf.writestr("inner.png", b"not-an-image")
ret_nu, _ = run(curate.cmd_import, ds_no_unpack, str(zip_path), unpack=False)
check(ret_nu["count"] == 0 and not list(ds_no_unpack.raw_dir.glob("*")),
      "import unpack=False 不解压压缩包")

bak = ds.pipe_dir / "orig_text"
png(bak / "0001.png", (30, 30, 30))
png(bak / "0005.png", (60, 60, 60))
ret, out = run(textmod.cmd_text_rollback, ds)
check(ret["count"] == 2, "text-rollback 能对上图桶里的图（不是只看 images/）")

# ===== thumbs：names 三种写法 + prune 全量语义 ==============================
print("\n-- thumbs：names 过滤 --")


def thumb_stems() -> list[str]:
    return sorted(p.stem for p in ds.thumbs_dir.glob("*.jpg"))


def clear_thumbs() -> None:
    for p in ds.thumbs_dir.glob("*.jpg"):
        p.unlink()


ret, out = run(curate.cmd_thumbs, ds)
check(ret["count"] == 5 and thumb_stems() == ["0001", "0002", "0005", "0006", "0007"],
      "thumbs 默认对全量图桶出图（5 张）")
clear_thumbs()
ret, out = run(curate.cmd_thumbs, ds, names="0001,0005")
check(ret["matched"] == 2 and ret["count"] == 2 and thumb_stems() == ["0001", "0005"],
      "names 逗号：只出命中那两张")
ret, out = run(curate.cmd_thumbs, ds, names="0001-0002")
check(ret["matched"] == 2 and thumb_stems() == ["0001", "0002", "0005"],
      "names 区间 0001-0012：0001/0002 命中")
ret, out = run(curate.cmd_thumbs, ds, names="000*")
check(ret["matched"] == 5 and "命中 5/5" in out, "names 通配 000*：5 张全命中")
ret, out = run(curate.cmd_thumbs, ds, names="0001.png", force=True)
check(ret["matched"] == 1, "names 允许带扩展名（按 stem 匹配）")
ret, out = run(curate.cmd_thumbs, ds, names="9999")
check(ret["matched"] == 0 and ret["count"] == 0 and "没有图命中" in out,
      "names 全落空时给提示、不报错")
run(curate.cmd_thumbs, ds, force=True)
(ds.thumbs_dir / "9999.jpg").write_bytes((ds.thumbs_dir / "0001.jpg").read_bytes())
ret, out = run(curate.cmd_thumbs, ds, names="0001", prune=True)
check(ret["pruned"] == 1 and "9999" not in thumb_stems(), "prune 清掉没有对应图的陈旧缩略图")
check("0002" in thumb_stems(), "prune 按全量核对：names 过滤不会误删别的图的缩略图")

# 缩略图：质量试探只在内存里做，每张成品只落盘一次（临时文件 + os.replace）
orig_write_bytes = Path.write_bytes
writes: list[Path] = []


def counting_write_bytes(self, data):
    writes.append(self)
    return orig_write_bytes(self, data)


Path.write_bytes = counting_write_bytes
try:
    ret, out = run(curate.cmd_thumbs, ds, force=True)
finally:
    Path.write_bytes = orig_write_bytes
check(ret["count"] == 5 and len(writes) == 5,
      f"thumbs 每张只写一次（5 张图 / 实际 {len(writes)} 次 write_bytes）")
check(all(p.suffix == ".tmp" for p in writes)
      and not list(ds.thumbs_dir.glob("*.tmp")),
      "thumbs 先写同目录临时文件再原子替换（没有残留 .tmp）")

# ===== exclude：@清单文件 ==================================================
print("\n-- exclude：names=@清单文件 --")
kill = home / "kill-list.txt"
kill.write_text("\ufeff# 手工淘汰（BOM + 注释 + 空行都要扛）\n\n0001\n0002.png,0005\n",
                encoding="utf-8")
ret, out = run(curate.cmd_exclude, ds, names="@" + str(kill), apply=True)
check(ret["moved"] == 3, "exclude @file：BOM/# 注释/空行/行内逗号都认（3 张）")
check(all((ds.excluded_dir / "user" / n).exists() for n in ("0001.png", "0002.png", "0005.png")),
      "淘汰的图进 _excluded/user/")
check(not (ds.root / "clean" / "0001.png").exists(), "清理后两个桶里都没有残留")
entries = {e.get("name"): e for e in state.load_user_deleted(ds)["entries"]}
check(entries.get("0001.png", {}).get("bucket") == "clean",
      "user_deleted.json 记住了桶归属（undo 能搬回原桶）")
png(ds.excluded_dir / "user" / "collision.png")
png(ds.root / "clean" / "collision.png")
ret_col, _out_col = run(curate.cmd_exclude, ds, names="collision", apply=True)
entry_col = next(e for e in state.load_user_deleted(ds)["entries"]
                 if e.get("name") == "collision.png")
check(ret_col["moved"] == 1
      and entry_col.get("archived", "").endswith("collision (2).png")
      and Path(entry_col["archived"]).is_file(),
      f"exclude 重名递增后缀后，user_deleted.json 记实际归档路径（{entry_col.get('archived')}）")
missing_msg = expect_exit(curate.cmd_exclude, ds, names="@" + str(home / "nope-list.txt"))
check("清单文件不存在" in missing_msg and "nope-list.txt" in missing_msg,
      "清单文件不存在时明确报错（列出试过的路径）")

# ===== imgcache：命中 / 失效 / 数据集隔离 / sqlite 缺失降级 =================
print("\n-- imgcache：SQLite 特征缓存 --")
from animasl import imgcache                              # noqa: E402

cache_ds = cfg.dataset("cachetest")
cache_ds.ensure_dirs()
cached_png = cache_ds.images_dir / "pic.png"
png(cached_png, (11, 22, 33))
before_key = cached_png.stat()
with imgcache.ImageCache(cache_ds) as cache:
    check(cache.enabled and cache.db_path == cache_ds.pipe_dir / "image_cache.sqlite",
          "缓存落在 <dataset>/_pipeline/image_cache.sqlite、WAL 可用")
    mode = cache._conn.execute("PRAGMA journal_mode").fetchone()[0]
    cols = [row[1] for row in cache._conn.execute("PRAGMA table_info(image_features)")]
    check(str(mode).lower() == "wal", f"journal_mode = WAL（{mode}）")
    check(cols == ["rel_path", "size", "mtime_ns", "md5", "width", "height",
                   "phash", "small_64x64_bytes"],
          f"特征表就是要求的五元组（{cols}）")
    check(cache.get(cached_png) is None, "未写过的文件是 miss")
    high_phash = (1 << 63) + 12345
    small = bytes(range(256)) * 16
    check(cache.set(cached_png, md5="deadbeef", width=64, height=48,
                    phash=high_phash, small_64x64_bytes=small), "set 写入成功")
    rec = cache.get(cached_png)
    check(rec and rec["md5"] == "deadbeef" and rec["width"] == 64
          and rec["height"] == 48 and rec["phash"] == high_phash
          and rec["small_64x64_bytes"] == small,
          "命中后五元组完整（含超过 2^63 的 pHash 有符号往返）")

    # mtime 变化 -> 键变化 -> miss
    os.utime(cached_png, ns=(before_key.st_atime_ns, before_key.st_mtime_ns + 1_000_000))
    check(cache.get(cached_png) is None, "mtime 变化后自动失效")
    cache.set(cached_png, md5="cafebabe")
    check(cache.get(cached_png)["md5"] == "cafebabe", "改 mtime 后重新写入可命中")

    # size 变化 -> 键变化 -> miss
    stale_key = cache._stat_key(cached_png)
    cached_png.write_bytes(cached_png.read_bytes() + b"x")
    check(cache.get(cached_png) is None, "size 变化后自动失效")
    cache._conn.execute(
        """
        CREATE TRIGGER reject_boom BEFORE INSERT ON image_features
        WHEN NEW.md5 = 'boom'
        BEGIN SELECT RAISE(ABORT, 'reject boom'); END
        """
    )
    try:
        written = cache.set_many([(cached_png, {"md5": "boom"})])
        stale_row = cache._conn.execute(
            "SELECT md5 FROM image_features WHERE rel_path=? AND size=? AND mtime_ns=?",
            stale_key,
        ).fetchone()
    finally:
        cache._conn.execute("DROP TRIGGER reject_boom")
    check(written == 0 and stale_row and stale_row[0] == "cafebabe",
          "set_many 单条写入失败只回滚该条，不丢失已被 DELETE 的旧缓存")

other_ds = cfg.dataset("cacheother")
other_ds.ensure_dirs()
other_png = other_ds.images_dir / "pic.png"
png(other_png, (99, 88, 77))
with imgcache.ImageCache(other_ds) as other_cache:
    check(other_cache.get(other_png) is None,
          "不同数据集即使相对路径相同也互不命中")
with imgcache.ImageCache(cache_ds) as cache_a, imgcache.ImageCache(other_ds) as cache_b:
    check(cache_a.db_path != cache_b.db_path,
          "每个数据集有独立的 image_cache.sqlite")

saved_sqlite = imgcache.sqlite3
imgcache.sqlite3 = None
try:
    fallback = imgcache.ImageCache(cache_ds)
    check(fallback.enabled is False and fallback.get(cached_png) is None,
          "sqlite 不可用时优雅降级为 miss")
    check(fallback.set(cached_png, md5="ignored") is False, "降级时 set 是 no-op")
    fallback.close()
finally:
    imgcache.sqlite3 = saved_sqlite

# ===== dedup：NumPy 向量化候选与缓存跨次复用 ==============================
print("\n-- dedup：向量化 pHash + 缓存复用 --")
import random                                             # noqa: E402
import numpy as np                                        # noqa: E402

rng = random.Random(20261203)
probe = np.array([0, 1, (1 << 64) - 1]
                 + [rng.getrandbits(64) for _ in range(24)], dtype=np.uint64)
check([int(x) for x in curate._popcount64(probe)]
      == [bin(int(v)).count("1") for v in probe],
      "16-bit lookup popcount 对 uint64 全范围正确")
bases = [rng.getrandbits(64) for _ in range(8)]
hashes = []
for i in range(48):
    value = bases[i // 6]                    # 每组 6 张：近邻 pHash
    for _ in range(i % 6):
        value ^= 1 << rng.randrange(64)
    hashes.append(value)
aspects = [rng.uniform(0.4, 2.2) for _ in range(48)]
got = curate._phash_candidates(hashes, aspects, 10, 0.02)
want = []
for i in range(len(hashes)):
    for j in range(i + 1, len(hashes)):
        if abs(aspects[i] - aspects[j]) > 0.02 * max(aspects[i], aspects[j]):
            continue
        dist = curate._hamming(hashes[i], hashes[j])
        if dist <= 10:
            want.append((i, j, dist))
check(got == want, f"向量化候选与旧双层循环逐对一致（{len(got)} 对）")
check(len(got) > 0, "向量化候选用例确实有命中（不是空集空转）")
check(curate._phash_candidates(hashes, aspects, 10, 0.02, block=7) == want,
      "分块大小不影响候选结果")
check(got == sorted(got), "候选顺序确定（i 外层、j 内层）")

dedup_ds = cfg.dataset("dedupcache")
dedup_ds.ensure_dirs()
png(dedup_ds.raw_dir / "x1.png", (10, 20, 30))
shutil.copyfile(dedup_ds.raw_dir / "x1.png", dedup_ds.raw_dir / "x2.png")
dedup_ds.pipe_dir.mkdir(parents=True, exist_ok=True)
(dedup_ds.pipe_dir / "raw_posts.jsonl").write_text(
    json.dumps({"filename": "x2.png", "source": "test", "tags": ["solo"]}) + "\n",
    encoding="utf-8",
)
png(dedup_ds.raw_dir / "y.png", (210, 20, 30))
ret, out = run(curate.cmd_dedup, dedup_ds)
check(ret["exact_groups"] == 1 and ret["dropped"] == 1,
      f"dedup 基本结论不变（exact=1, dropped=1；实际 {ret}）")
with open(dedup_ds.pipe_dir / "dedup_report.csv", encoding="utf-8", newline="") as fh:
    dedup_rows = list(csv.DictReader(fh))
check(dedup_rows and dedup_rows[0]["keep"] == "x2.png",
      f"精确重复按 rank 选有图源标签的 x2.png 为留存者（{dedup_rows[0]['keep'] if dedup_rows else '无'}）")

orig_stream = curate._stream_md5
orig_fp = curate._fingerprint_full


def should_not_call(*_args, **_kwargs):
    raise AssertionError("第二次 dedup 不应重新读文件/解码")


curate._stream_md5 = should_not_call
curate._fingerprint_full = should_not_call
try:
    ret2, _out2 = run(curate.cmd_dedup, dedup_ds)
finally:
    curate._stream_md5 = orig_stream
    curate._fingerprint_full = orig_fp
check(ret2["exact_groups"] == 1 and ret2["dropped"] == 1,
      "第二次 dedup 全部命中缓存（没有重新 md5 / 指纹）")

# ===== 收尾 ================================================================
print("\n" + ("[curate-fixes-offline] " + str(passed) + " 项通过，ALL OK" if not errors
             else f"[curate-fixes-offline] {passed} 项通过，{len(errors)} 项失败:"))
for item in errors:
    print(f"- {item}")
if KEEP:
    print(f"  现场保留在 {home}")
else:
    shutil.rmtree(home, ignore_errors=True)
sys.exit(0 if not errors else 1)
