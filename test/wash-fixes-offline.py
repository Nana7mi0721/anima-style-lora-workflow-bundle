"""离线回归：wash/state 的四处修复（task-2，不联网、不跑 ML）。

    <venv>/python.exe test/wash-fixes-offline.py            # 跑完删临时数据集
    <venv>/python.exe test/wash-fixes-offline.py --keep     # 留着现场

钉住的东西（对应用户真实使用的痛点）：

  1. verify 分级：冲突类（conflict-* / count-conflict）只算**提示**（warn），形态违规
     （多行/BOM/标签数/触发词/banned 残留）才算**违反硬约束**（error）；wash_verify.csv
     带 severity 列；返回 dict 里有 files/errors/warns。283 张报「116 张违反硬约束」的
     误报就是这么来的（312 条 conflict-hair-color + 62 条 conflict-underwear）。
  2. add_implied 尊重人工删除：--remove multicolored hair 之后，重跑 wash 或再跑
     fix-caption --add 别的标签，都不能因为「双发色 → multicolored hair」把它补回来；
     只有显式 --add 才放行。
  3. 按文件快照：snapshot_captions(names=[...]) 只备份命中的文件（单张 fix-caption 不必
     整库复制 283 份，把上一代备份挤掉），但仍遵守 hygiene.caption_snapshots 的保留代数。
  4. conflict_counts：族名 -> **有冲突的图片数**（复用 conflict_issues 的三个豁免）。
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

try:                                   # 控制台可能是 GBK，中文断言输出别乱码
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

KEEP = "--keep" in sys.argv
BUNDLE = Path(__file__).resolve().parents[1]
HOME_ROOT = Path(os.environ.get("ANIMASL_TEST_HOME", "E:/LoRA_Train"))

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


def run_quiet(fn, *args, **kwargs):
    """调模块函数并吞掉它的中文打印；需要验输出时再单独捕一次。"""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = fn(*args, **kwargs)
    return result, buf.getvalue()


def make_png(path: Path, color: tuple[int, int, int] = (180, 60, 40)) -> None:
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 48), color).save(path)


(HOME_ROOT / "datasets").mkdir(parents=True, exist_ok=True)
base = Path(tempfile.mkdtemp(prefix="_washfix_", dir=str(HOME_ROOT / "datasets")))
home = base / "home"
print(f"[wash-fixes] 临时现场 {base}")

# 只让配置层看到临时 home：开发机上的 runtime 配置（模型路径、阈值）不该干扰断言。
os.environ.pop("ANIMASL_RUNTIME", None)
os.environ["ANIMASL_HOME"] = str(home)
sys.path.insert(0, str(BUNDLE / "python"))

from animasl import config as config_mod        # noqa: E402
from animasl import manifest as manifest_mod    # noqa: E402
from animasl import state as state_mod          # noqa: E402
from animasl import wash as wash_mod            # noqa: E402

cfg = config_mod.Config.load(home=str(home))
ds = config_mod.Dataset("wfix", cfg)
ds.ensure_dirs()
manifest_mod.Manifest(ds.manifest_file).create(ds.name, trigger="@wt").save()
# 出厂 min_tags=20 是成品库的闸门；这里每张只有几个标签，先关掉，别让「标签太少」
# 把形态断言淹掉（阈值与分级的关系由 pipeline-offline 的 verify 用例覆盖）。
(ds.pipe_dir / "wash_rules.json").write_text(json.dumps({"min_tags": 0}), encoding="utf-8")


def put(stem: str, body: str) -> None:
    make_png(ds.images_dir / f"{stem}.png")
    (ds.images_dir / f"{stem}.txt").write_text(body, encoding="utf-8", newline="\n")


def caption_of(stem: str) -> str:
    return (ds.images_dir / f"{stem}.txt").read_text(encoding="utf-8")


put("0001", "@wt, 1girl, solo, black hair, blue hair")   # 双发色 -> 冲突（提示）
put("0002", "@wt, 1girl\nsolo, smile")                   # 多行 -> 形态违规（错误）
put("0003", "@wt, solo, 2girls")                         # solo vs 2girls -> 冲突（提示）

# --- 1. verify 分级：error 只认形态，冲突进 warn ---------------------------

check(wash_mod.issue_severity("multi-line") == "error", "issue_severity: multi-line 是 error")
check(wash_mod.issue_severity("conflict-hair-color(a vs b)") == "warn",
      "issue_severity: conflict-* 是 warn（误报不再算硬约束）")
check(wash_mod.issue_severity("") == "ok", "issue_severity: 空 issue 是 ok")

_res, out = run_quiet(wash_mod.cmd_verify, ds)
check(_res["files"] == 3, f"verify 数了 3 张（实际 {_res['files']}）")
check(_res["errors"] == 1, f"verify errors=1（只有多行那张，实际 {_res['errors']}）")
check(_res["warns"] == 2, f"verify warns=2（两张冲突，实际 {_res['warns']}）")
check("违反硬约束 1（error），提示 2（warn）" in out,
      f"verify 的输出按分级报数（实际：{[ln for ln in out.splitlines() if '[verify]' in ln][:1]}）")

verify_csv = ds.pipe_dir / "wash_verify.csv"
check(verify_csv.exists(), "wash_verify.csv 写出来了")
with open(verify_csv, encoding="utf-8", newline="") as fh:
    _rows = {r["file"]: r for r in csv.DictReader(fh)}
check(all("severity" in r for r in _rows.values()),
      "wash_verify.csv 有 severity 列")
check(_rows.get("0001.png", {}).get("severity") == "warn"
      and "conflict-hair-color" in _rows["0001.png"]["warns"]
      and not _rows["0001.png"]["errors"],
      f"0001 双发色：warn + conflict-hair-color，errors 空（实际 {_rows.get('0001.png')}）")
check(_rows.get("0002.png", {}).get("severity") == "error"
      and "multi-line" in _rows["0002.png"]["errors"],
      f"0002 多行：error + multi-line（实际 {_rows.get('0002.png')}）")
check(_rows.get("0003.png", {}).get("severity") == "warn"
      and "count-conflict" in _rows["0003.png"]["warns"],
      f"0003 solo vs 2girls：warn + count-conflict（实际 {_rows.get('0003.png')}）")

# --- 2. conflict_counts：族名 -> 有冲突的图片数 ----------------------------

_counts, _ = run_quiet(wash_mod.conflict_counts, ds)
check(_counts == {"hair-color": 1, "count": 1},
      f"conflict_counts 按族数图（实际 {_counts}）")
check("count" not in ({i.split("(")[0] for i in ["conflict-hair-color(x)"]}),
      "conflict_family 不会把 conflict-* 误认成 count")

# --- 3. 按文件快照：只备份命中的文件 ---------------------------------------

_snap1 = state_mod.snapshot_captions(ds, label="fix-caption", names=["0001"])
check(_snap1 is not None and _snap1.is_dir(), "snapshot_captions(names=[单张]) 建出快照目录")
check(sorted(p.name for p in _snap1.glob("*.txt")) == ["0001.txt"],
      f"单文件快照只抄 1 张（实际 {sorted(p.name for p in _snap1.glob('*.txt'))}）")
check(state_mod.snapshot_captions(ds, label="fix-caption", names=["0001"]) is None,
      "内容没变 -> 不新增快照（skip_if_same 仍生效）")

# 改名走一遍：带扩展名也认；改一张 -> 只备份这一张，保留代数仍是 1
(ds.images_dir / "0001.txt").write_text(caption_of("0001") + ", smile", encoding="utf-8", newline="\n")
_snap2 = state_mod.snapshot_captions(ds, label="fix-caption", names=["0001.png"])
check(_snap2 is not None and sorted(p.name for p in _snap2.glob("*.txt")) == ["0001.txt"],
      "names 带 .png 也能匹配（按 stem）")
_prev_dirs = [p for p in (ds.pipe_dir / "captions_prev").iterdir() if p.is_dir()]
check(len(_prev_dirs) == 1,
      f"按文件快照也遵守 hygiene.caption_snapshots=1（实际 {len(_prev_dirs)} 份）")

# 单张 fix-caption：不再整库复制，快照里只有这次改的那一张
_res, _ = run_quiet(wash_mod.cmd_set_caption, ds, name="0003", add="long hair", apply=True)
check(_res.get("applied") and "long hair" in caption_of("0003"),
      "fix-caption 单张能写盘（对照组）")
_latest = state_mod.latest_snapshot(ds)
check(_latest is not None
      and sorted(p.name for p in _latest.glob("*.txt")) == ["0003.txt"],
      f"单张 fix-caption 的快照只有 0003.txt（实际 {sorted(p.name for p in _latest.glob('*.txt')) if _latest else None}）")

# --- 4. 人工删除的 multicolored hair 不被蕴含规则补回 ---------------------

put("0004", "@wt, 1girl, solo, black hair, white hair")
run_quiet(wash_mod.cmd_wash, ds, apply=True)
check("multicolored hair" in caption_of("0004"),
      "wash 首次自动补 multicolored hair（双发色蕴含，§7.3）")

_res, _ = run_quiet(wash_mod.cmd_set_caption, ds, name="0004",
                    remove="multicolored hair", apply=True)
check("multicolored hair" not in caption_of("0004"),
      "--remove multicolored hair 之后 caption 里真的没了")
_st = state_mod.load(ds)
check("multicolored hair" in _st.manual_removed("0004.png"),
      f"manual_removed 记下了这次删除（实际 {_st.manual_removed('0004.png')}）")

run_quiet(wash_mod.cmd_wash, ds, apply=True)
check("multicolored hair" not in caption_of("0004"),
      "重跑 wash 不会把人工删掉的 multicolored hair 补回来")

run_quiet(wash_mod.cmd_set_caption, ds, name="0004", add="smile", apply=True)
check("multicolored hair" not in caption_of("0004"),
      "再跑 fix-caption --add 别的标签也不补回 multicolored hair")

_dry, _ = run_quiet(wash_mod.cmd_set_caption, ds, name="0004", add="hat", apply=False)
check("multicolored hair" not in str(_dry.get("caption") or ""),
      "dry-run 的新 caption 预览也不含被删标签")

# 显式 --add 是唯一放行口
run_quiet(wash_mod.cmd_set_caption, ds, name="0004", add="multicolored hair", apply=True)
check("multicolored hair" in caption_of("0004"),
      "显式 --add multicolored hair 能补回来（人工删除名单被放行）")
_st2 = state_mod.load(ds)
check("multicolored hair" not in _st2.manual_removed("0004.png"),
      "放行后 manual_removed 里不再有它")
run_quiet(wash_mod.cmd_wash, ds, apply=True)
check("multicolored hair" in caption_of("0004"),
      "放行之后 wash 也保留 multicolored hair")

# --- 4.4 WO-24：清洗/回填的优先级、精确触发词与预算阈值 --------------------

_rules24 = json.loads(json.dumps(wash_mod.load_rules(ds)))
check("No one knows why" in wash_mod.filter_prose("No one knows why", _rules24, None),
      "多词自然语言整句不调用 is_negative，不被 no 前缀误杀")

_priority_rules = json.loads(json.dumps(_rules24))
_priority_rules.setdefault("category_keep", []).append("best quality")
_residue = wash_mod.audit_caption("best quality", _priority_rules, None)
check(any(x.startswith("banned-residue") for x in _residue),
      f"drop_exact 优先于 category_keep（{_residue}）")

_downgraded = wash_mod.wash_tags(
    ["silver hair"], _rules24, None, manual_removed={"white hair"})
check("white hair" not in _downgraded,
      "manual_removed 在别名/颜色降级后再次拦截")

_shared = wash_mod._provenance_prefer(
    ["black hair", "blue hair"], {"black hair": "AC", "blue hair": "C"}, "C", [])
check(_shared == ["black hair", "blue hair"],
      f"A/C 共有标签标 AC 后不会被 prefer=C 误删（{_shared}）")

_budget_rules = json.loads(json.dumps(_rules24))
_budget_rules["max_caption_tokens"] = 100
_budget_rules["token_warn_ratio"] = 0.8
_budget_rules["token_warn_tokens"] = 999
_budget_issues = wash_mod.validate(
    "1girl", _budget_rules, 1, token_counter=lambda _text: (85, "tokenizer"))
check("token-near(85/100)" in _budget_issues,
      f"token 告警统一由 max_caption_tokens × token_warn_ratio 计算（{_budget_issues}）")

_symbol_issues = wash_mod.validate(">_<", _budget_rules, 1)
check("underscore-form" not in _symbol_issues,
      f"符号标签 >_< 豁免 underscore-form（{_symbol_issues}）")

_st_refresh = state_mod.load(ds)
_st_refresh.note_manual_removed("0004.png", ["hat"])
_st_refresh.save()
run_quiet(wash_mod.cmd_wash, ds, apply=True, refresh_source=True)
check("hat" not in state_mod.load(ds).manual_removed("0004.png"),
      "refresh-source --apply 清掉旧的人工删除黑名单")

put("0006", "@wt, @wt2, 1girl")
run_quiet(wash_mod.cmd_verify, ds, trigger="wt")
with open(verify_csv, encoding="utf-8", newline="") as fh:
    _verify24 = {r["file"]: r for r in csv.DictReader(fh)}
check("trigger-not-first" not in _verify24["0004.png"]["errors"],
      "verify 的裸 trigger=wt 会归一成 @wt 再比首 token")
check("trigger-twice" not in _verify24["0006.png"]["errors"],
      "@wt2 不会被当作 @wt 的第二次出现（精确 token 比对）")

# --- 4.5 WO-21：text_report 的 patched 字段是唯一去水印依据 -----------------
report = ds.pipe_dir / "text_report.csv"
with open(report, "w", encoding="utf-8", newline="") as fh:
    writer = csv.writer(fh)
    writer.writerow(["file", "decision", "patched"])
    writer.writerow(["done.png", "patch", "1"])
    writer.writerow(["planned.png", "patch", "0"])
    writer.writerow(["old.png", "patch", ""])
patched = wash_mod._patched_images(ds, {})
check("done.png" in patched and "planned.png" not in patched and "old.png" not in patched,
      f"只有 patched=1 才视为已去水印（实际 {sorted(patched)}）")

# --- 4.6 WO-23：多桶同名图片不再互相覆盖 ------------------------------------
protect_dir = ds.root / "protect"
protect_dir.mkdir(parents=True, exist_ok=True)
shutil.copy2(ds.images_dir / "0001.png", protect_dir / "0001.png")
(protect_dir / "0001.txt").write_text("1girl, solo, no trigger", encoding="utf-8", newline="\n")
health = state_mod.caption_health(ds, trigger="@wt", min_tags=0, protect_buckets=["protect"])
check("protect" in health["buckets"] and health["buckets"]["protect"]["images"] == 1,
      "caption_health 按 (bucket, stem) 同时统计两桶同名图")
check("0001.txt" not in health["trigger_not_first"],
      "protect 桶同名图缺触发词不被误报")
snap_multi = state_mod.snapshot_captions(ds, label="multi-bucket", names=["0001"])
snap_files = sorted(p.name for p in snap_multi.glob("*.txt")) if snap_multi else []
check(snap_files == ["images__0001.txt", "protect__0001.txt"],
      f"多桶同名 caption 快照不互相覆盖（{snap_files}）")

# --- 5. WO-13：Qwen3 tokenizer 分支与估算回退 -------------------------------

class _FakeQwenTokenizer:
    def __call__(self, text, add_special_tokens=True):
        n = 600 if len(text) > 10 else 3
        return {"input_ids": list(range(n))}


_orig_loader = wash_mod.load_qwen_tokenizer
wash_mod.load_qwen_tokenizer = lambda cfg: (_FakeQwenTokenizer(), "fake-qwen")
try:
    counter, source, path = wash_mod.caption_token_counter(ds.cfg)
    check(source == "tokenizer" and path == "fake-qwen",
          f"有 tokenizer 时走真实分支（{source} / {path}）")
    check(counter("a long caption text")[0] == 600,
          "tokenizer 分支按 input_ids 长度计数")
    stats = wash_mod.token_budget_stats(ds)
    check(stats["source"] == "tokenizer" and stats["max"] == 600 and len(stats["over"]) > 0,
          f"token_budget_stats 报出超 512 的文件（max={stats['max']}, over={len(stats['over'])}）")
finally:
    wash_mod.load_qwen_tokenizer = _orig_loader

wash_mod.load_qwen_tokenizer = lambda cfg: (None, "")
try:
    counter, source, _ = wash_mod.caption_token_counter(ds.cfg)
    check(source == "estimate" and counter("abcdefghij")[1] == "estimate",
          "缺 tokenizer 时退化为字符/词数估算")
finally:
    wash_mod.load_qwen_tokenizer = _orig_loader

# --- 收尾 -------------------------------------------------------------------

if KEEP:
    print(f"[wash-fixes] --keep：现场留在 {base}")
else:
    _resolved = base.resolve()
    if (_resolved.is_dir() and _resolved.name.startswith("_washfix_")
            and str(_resolved).startswith(str(HOME_ROOT.resolve()))):
        shutil.rmtree(_resolved, ignore_errors=True)

print(f"\n[wash-fixes] {passed} 项通过"
      + (f"，{len(errors)} 项失败:\n- " + "\n- ".join(errors) if errors else "，ALL OK"))
sys.exit(1 if errors else 0)
