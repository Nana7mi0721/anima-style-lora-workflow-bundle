"""离线回归：kanzarin / mikaze / mignon 三份复盘修复验收（不联网、不跑 ML）。

    python test/retro-fixes-offline.py
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
from PIL import Image

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BUNDLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUNDLE / "python"))
sys.path.insert(0, str(BUNDLE / "python" / "animasl" / "ml"))

from animasl import cli, config, curate, families, fetch, makecfg, manifest, net, state, text, wash  # noqa: E402
import textdet  # noqa: E402

passed = 0
errors: list[str] = []


def check(ok: bool, msg: str) -> None:
    global passed
    if ok:
        passed += 1
        print(f"  ok    {msg}")
    else:
        errors.append(msg)
        print(f"  FAIL  {msg}")


def run_quiet(fn, *args, **kwargs):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = fn(*args, **kwargs)
    return res, buf.getvalue()


def smooth(seed: int, size: int = 128, blur: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    big = rng.normal(128.0, 35.0, (size + blur, size + blur))
    out = np.zeros((size, size))
    for dy in range(blur):
        for dx in range(blur):
            out += big[dy:dy + size, dx:dx + size]
    return np.clip(out / blur / blur, 0, 255).astype(np.uint8)


def main() -> int:
    root = Path(tempfile.mkdtemp(prefix="animasl-retro-"))
    try:
        # ---- 1. families: 顶层 repeats + base 下限 + fanbox 二次子聚类 ----
        print("[1] families 修复（repeats 落盘 / base 下限 / fanbox 子聚类）")
        base_160, note_160 = families._effective_base_repeats(total_kept=163, max_k=8, base_repeats=0)
        check(base_160 >= 4 and "自动抬升" in note_160,
              f"大数据集 ≥100 且有差分时抬升 base 下限防退化为全 1（base={base_160}）")
        base_single, _ = families._effective_base_repeats(total_kept=163, max_k=1, base_repeats=0)
        check(base_single == 1, f"纯单图大数据集（max_k=1）保持 base=1（实际 {base_single}）")
        base_exp, _ = families._effective_base_repeats(total_kept=163, max_k=8, base_repeats=6)
        check(base_exp == 6, f"显式 base_repeats=6 生效（实际 {base_exp}）")

        cfg = config.Config.load(home=str(root))
        ds = cfg.dataset("fanbox_split")
        ds.ensure_dirs()
        yy, xx = np.mgrid[0:128, 0:128]
        img_a = np.clip(128 + 70 * np.sin(xx / 18.0) * np.cos(yy / 21.0), 0, 255).astype(np.uint8)
        img_b = np.clip(128 + 70 * np.cos((xx - yy) / 13.0), 0, 255).astype(np.uint8)
        Image.fromarray(img_a).save(ds.images_dir / "f1.png")
        img_a2 = img_a.copy()
        img_a2[:18, :18] = 240  # 小块表情/局部差分，全图相关系数仍 >> 0.40
        Image.fromarray(img_a2).save(ds.images_dir / "f2.png")
        Image.fromarray(img_b).save(ds.images_dir / "f3.png")
        net.write_jsonl(ds.pipe_dir / "raw_posts.jsonl", [
            {"source": "pawchive", "service": "fanbox", "post_id": 555, "filename": "f1.png"},
            {"source": "pawchive", "service": "fanbox", "post_id": 555, "filename": "f2.png"},
            {"source": "pawchive", "service": "fanbox", "post_id": 555, "filename": "f3.png"},
        ])
        res_fam, _ = run_quiet(families.cmd_families, ds, apply=False)
        check(res_fam["families"] == 2 and res_fam["buckets"] == {"diff2": 1, "diff1": 1},
              f"fanbox 一帖多画自动按 corr>=0.40 拆成 2 族（{res_fam['buckets']}）")
        fam_store = json.loads((ds.pipe_dir / "families.json").read_text(encoding="utf-8"))
        check(isinstance(fam_store.get("repeats"), dict) and fam_store["repeats"] == res_fam["repeats"],
              f"families.json 落盘顶层 repeats 键（{fam_store.get('repeats')}）")

        # ---- 2. makecfg: diff* 不误走 core ×8 / 告警 / repeats / bucket 三参 ----
        print("\n[2] makecfg 修复（diff* 回退公式 / 不匹配告警 / --repeats / bucket 三参）")
        p_diff = makecfg.plan(
            None,
            [{"name": "diff1", "count": 75, "path": Path(".")},
             {"name": "diff2", "count": 40, "path": Path(".")},
             {"name": "diff5", "count": 5, "path": Path(".")}],
            allow_out_of_band=True,
        )
        check(p_diff["repeats"]["diff5"] < p_diff["repeats"]["diff1"] and p_diff["repeats"]["diff5"] <= 2,
              f"diff* 桶不走 core ×8（实际 {p_diff['repeats']}）")
        p_diffb = makecfg.plan(
            None,
            [{"name": "diff1b", "count": 50, "path": Path(".")},
             {"name": "diff2b", "count": 20, "path": Path(".")},
             {"name": "diff5", "count": 5, "path": Path(".")}],
            allow_out_of_band=True,
        )
        check(p_diffb["repeats"]["diff5"] < p_diffb["repeats"]["diff1b"],
              f"含后缀 diff1b/diff2b 桶也按 1/√k 推算，不抬 diff5（实际 {p_diffb['repeats']}）")

        fr_miss, fr_warn = makecfg._families_repeats(
            ds, [{"name": "diff1b", "count": 10}, {"name": "diff2", "count": 4}],
        )
        check(fr_miss is None and "不符" in fr_warn,
              f"families.json 键集不符时返回显式警告（{fr_warn[:60]}）")

        # 旧版仅含 buckets[].repeats 的 families.json 也要兼容读出
        (ds.pipe_dir / "families.json").write_text(json.dumps({
            "buckets": {"diff1": {"families": 1, "repeats": 6}, "diff2": {"families": 1, "repeats": 4}},
        }), encoding="utf-8")
        fr_legacy, _ = makecfg._families_repeats(
            ds, [{"name": "diff1", "count": 1}, {"name": "diff2", "count": 2}],
        )
        check(fr_legacy == {"diff1": 6, "diff2": 4}, f"兼容旧版 buckets[].repeats（实际 {fr_legacy}）")

        parsed_reps = makecfg.parse_repeats_spec("diff1:4,diff2=3,diff5:1")
        check(parsed_reps == {"diff1": 4, "diff2": 3, "diff5": 1},
              f"parse_repeats_spec 解析冒号/等号写法（{parsed_reps}）")

        p_bkt = makecfg.plan(
            None, [{"name": "images", "count": 20, "path": Path("E:/x/images")}],
            resolution=1280, min_bucket_reso=640, max_bucket_reso=1024, bucket_reso_steps=16,
            allow_out_of_band=True,
        )
        ds_toml = makecfg._toml_dataset(p_bkt, Path("E:/x"), "demo")
        check("min_bucket_reso = 640" in ds_toml and "max_bucket_reso = 1024" in ds_toml
              and "bucket_reso_steps = 16" in ds_toml,
              "dataset.toml 正确写入 bucket 三参")
        diff_bkt = makecfg._config_diff(
            "", ds_toml.replace("bucket_reso_steps = 16", "bucket_reso_steps = 64"),
            "", ds_toml,
        )
        check(any("bucket_reso_steps" in line and "64 -> 16" in line for line in diff_bkt),
              f"_config_diff 能抓出 bucket 三参变化（{diff_bkt}）")

        # ---- 3. manifest 单调推进（done 不被 preview 覆盖）----
        print("\n[3] manifest 阶段标记只进不退")
        mf_path = root / "mf.json"
        mf = manifest.Manifest(mf_path).create("m", trigger="@m")
        mf.set_stage("text", "done")
        mf.set_stage("text", "preview")
        check(mf.stage_status("text") == "done" and bool(mf.stage("text").get("last_preview_at")),
              f"done 后跑 preview 保持 done 且记 last_preview_at（{mf.stage('text')}）")
        mf.invalidate_from("text")
        check(mf.stage_status("text") == "stale", "invalidate_from 仍可正常标 stale")

        # ---- 4. doctor 探测：datasets=0 / 空 venv / WMI 探针 ----
        print("\n[4] doctor 与 venv 陷阱防护")
        empty_home = root / "empty_home"
        empty_home.mkdir()
        home_warns = cli._doctor_home_check(config.Config.load(home=str(empty_home)))
        home_warn_text = "\n".join(home_warns)
        check("datasets" in home_warn_text and "cordis.patch.yml" in home_warn_text,
              "home 下 datasets=0 红旗告警并给出 cordis.patch.yml 修法")

        fake_venv = root / "fake_anima" / ".venv"
        (fake_venv / "Scripts").mkdir(parents=True)
        (fake_venv / "Lib" / "site-packages").mkdir(parents=True)
        fake_py = fake_venv / "Scripts" / "python.exe"
        fake_py.write_bytes(b"")
        check(config.venv_has_package(str(fake_py), "requests") is False,
              "空 .venv 被 venv_has_package 识别为无 requests")
        (fake_venv / "Lib" / "site-packages" / "requests").mkdir()
        check(config.venv_has_package(str(fake_py), "requests") is True,
              "含 requests 的 venv 通过 venv_has_package")
        wmi_ok, wmi_info = cli._probe_platform_machine(sys.executable, timeout=5.0)
        check(wmi_ok and bool(wmi_info), f"_probe_platform_machine 正常快速返回（{wmi_info}）")

        # ---- 5. 图片截断校验（fetch + curate）----
        print("\n[5] fetch / import 截断图完整性校验")
        good_jpg = root / "good.jpg"
        Image.fromarray(smooth(7, size=64)).save(good_jpg, format="JPEG", quality=90)
        raw_bytes = good_jpg.read_bytes()
        trunc_jpg = root / "trunc.jpg"
        trunc_jpg.write_bytes(raw_bytes[:max(64, len(raw_bytes) // 3)])
        ok_good, w_g, h_g, err_g = fetch.validate_image_file(good_jpg)
        ok_bad, _wb, _hb, err_bad = fetch.validate_image_file(trunc_jpg)
        check(ok_good and w_g == 64 and h_g == 64 and not err_g, "完好 JPEG 通过完整性校验")
        check(not ok_bad and bool(err_bad), f"截断 JPEG 被 validate_image_file 拦截（{err_bad[:60]}）")
        probe_bad = curate.probe_image(trunc_jpg)
        check(bool(probe_bad["error"]), f"curate.probe_image 同样能拦截断 JPEG（{probe_bad['error'][:60]}）")

        # ---- 6. text-rollback / exclude 范围匹配 + 黑 censor bar 防误杀 ----
        print("\n[6] text-rollback / exclude 范围匹配与黑审查条防误杀")
        ds_rb = cfg.dataset("rbtest")
        ds_rb.ensure_dirs()
        manifest.Manifest(ds_rb.manifest_file).create("rbtest", trigger="@rb").save()
        bk_dir = ds_rb.pipe_dir / "orig_text"
        bk_dir.mkdir(parents=True, exist_ok=True)
        for i in range(1, 6):
            p = ds_rb.images_dir / f"{i:04d}.png"
            Image.new("RGB", (32, 32), (10 * i, 20, 30)).save(p)
            shutil.copy2(p, bk_dir / p.name)
            p.write_bytes(b"patched")
        rb_res, _ = run_quiet(text.cmd_text_rollback, ds_rb, names="0002-0004", apply=True)
        check(rb_res["restored"] == 3 and (ds_rb.images_dir / "0001.png").read_bytes() == b"patched"
              and (ds_rb.images_dir / "0003.png").read_bytes() != b"patched",
              f"text-rollback 支持区间 names='0002-0004'（恢复 {rb_res['restored']} 张）")

        ex_res, _ = run_quiet(curate.cmd_exclude, ds_rb, names="0002-0003", reason="user", apply=True)
        check(ex_res["moved"] == 2 and (ds_rb.excluded_dir / "user" / "0002.png").exists()
              and (ds_rb.excluded_dir / "user" / "0003.png").exists(),
              f"exclude 支持区间 names='0002-0003'（移出 {ex_res['moved']} 张）")

        # 带 1px 亮边的纯黑 censor bar 也要被判 suspected-censor-bar
        cb_img = np.full((120, 120, 3), 230, dtype=np.uint8)
        cb_img[30:90, 20:100] = 5
        cb_mask = np.zeros((120, 120), dtype=bool)
        cb_mask[29:91, 19:101] = True  # 故意多包 1px 亮边界
        cb_reason = textdet._false_positive_reason(cb_img, cb_mask)
        check(cb_reason == "suspected-censor-bar",
              f"带 1px 抗锯齿边的纯黑 censor bar 被识为 suspected-censor-bar（实际 {cb_reason}）")

        # ---- 7. wash / fix-caption / verify / state diff 修复 ----
        print("\n[7] wash 水印解耦 / 坏符号 / onomatopoeia / fix-caption --raw / verify")
        ds_w = cfg.dataset("washtest")
        ds_w.ensure_dirs()
        manifest.Manifest(ds_w.manifest_file).create("washtest", trigger="@w_ok").save()
        (ds_w.pipe_dir / "wash_rules.json").write_text(json.dumps({
            "min_tags": 0,
            "ignore_issues": ["conflict-hair-length"],
        }), encoding="utf-8")
        Image.new("RGB", (32, 32), (100, 100, 100)).save(ds_w.images_dir / "0001.png")
        (ds_w.images_dir / "0001.txt").write_text(
            "@w_ok, 1girl, solo, speech bubble, onomatopoeia, watermark, signature, :<=",
            encoding="utf-8",
        )
        # 模拟 text 阶段修补过 0001.png
        curate.write_csv(ds_w.pipe_dir / "text_report.csv", [
            {"file": "0001.png", "decision": "patch", "patched": 1},
        ])
        run_quiet(wash.cmd_wash, ds_w, apply=True)
        c1 = (ds_w.images_dir / "0001.txt").read_text(encoding="utf-8")
        check("speech bubble" in c1 and "sound effects" in c1,
              f"修补图保留 speech bubble & sound effects（onomatopoeia 已归一）：{c1}")
        check("watermark" not in c1 and "signature" not in c1,
              f"修补图仍正常清除 watermark/signature：{c1}")
        check("@w ok" not in c1 and c1.startswith("@w_ok, "),
              f"下划线触发词 @w_ok 经 wash 后不被拆成空格版 @w ok：{c1}")
        check(":<=" not in c1, f"坏符号 :<= 被自动清除：{c1}")

        # 首次无基线 diff 状态标注
        diff_no_base = state.caption_diff(ds_w, prev=None, before=None)
        check(all(r["status"] == "initial-no-baseline" for r in diff_no_base)
              and "首次无基线" in state.diff_line(ds_w, diff_no_base, None),
              "首次无基线 diff 标注 initial-no-baseline 与提示文案")

        # fix-caption 计数准确 + --raw 纯文本不触发 wash 规则链
        (ds_w.images_dir / "0001.txt").write_text(
            "@w_ok, 1girl, solo, black hair, white hair, text",
            encoding="utf-8",
        )
        raw_res, raw_out = run_quiet(
            wash.cmd_set_caption, ds_w, name="0001", add="speech bubble", raw=True, apply=True,
        )
        raw_cap = (ds_w.images_dir / "0001.txt").read_text(encoding="utf-8")
        check("text" in raw_cap and "multicolored hair" not in raw_cap and "speech bubble" in raw_cap,
              f"fix-caption --raw 不重跑 wash 规则链：{raw_cap}")
        check("5 -> 6 个内容标签" in raw_out,
              f"fix-caption 精确报内容标签数 5 -> 6（实际行：{[l for l in raw_out.splitlines() if '个内容标签' in l]}）")

        # 非 raw 模式给出附带改动告警
        _nonraw, nonraw_out = run_quiet(
            wash.cmd_set_caption, ds_w, name="0001", add="smile", raw=False, apply=False,
        )
        check("wash 规则链附带改动" in nonraw_out and "--raw" in nonraw_out,
              "fix-caption 默认模式规则链额外改标签时打印 --raw 告警")

        # verify: 触发词含空格报错 + 下划线触发词不误报 underscore-form + ignore_issues 生效 + rating_tags 不进 unknown
        Image.new("RGB", (32, 32), (80, 80, 80)).save(ds_w.images_dir / "0002.png")
        (ds_w.images_dir / "0001.txt").write_text(
            "@w_ok, explicit, 1girl, solo, short hair, long hair", encoding="utf-8",
        )
        (ds_w.images_dir / "0002.txt").write_text(
            "@w ok, 1girl, solo", encoding="utf-8",
        )
        vres, vout = run_quiet(wash.cmd_verify, ds_w)
        check("trigger-has-space" in vout, "verify 拦截含空格的触发词 @w ok")
        check("underscore-form" not in vout, "下划线触发词 @w_ok 不误报 underscore-form")
        check("ignore_issues" in vout and "conflict-hair-length" in vout and vres["warns"] == 0,
              f"verify 按项目 wash_rules.json ignore_issues 忽略 conflict-hair-length（warns={vres['warns']}）")
        check("explicit(" not in vout, "verify 不再把保留的评级词 explicit 记成 unknown")

        # drop_rating_tags=True 可丢弃评级词
        run_quiet(wash.cmd_wash, ds_w, apply=True, rules_over={"drop_rating_tags": True})
        c1_dr = (ds_w.images_dir / "0001.txt").read_text(encoding="utf-8")
        check("explicit" not in c1_dr, f"--drop-rating 正常丢弃评级词 explicit：{c1_dr}")
    finally:
        shutil.rmtree(root, ignore_errors=True)

    print(f"\n[retro-fixes-offline] {passed} 项通过"
          + (f"，{len(errors)} 项失败:\n- " + "\n- ".join(errors) if errors else "，ALL OK"))
    return 1 if errors else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(1)
