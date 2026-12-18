"""Anima Base v1.0 调研文档落地回归：洗标红线 / 画风词 / 训练配置联动。

全部离线，不需要 GPU / torch / 词典库。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from animasl import cli, makecfg, wash  # noqa: E402


ok = 0
fail = 0


def check(cond, msg):
    global ok, fail
    if cond:
        ok += 1
        print(f"  ok    {msg}")
    else:
        fail += 1
        print(f"  FAIL  {msg}")


def main() -> int:
    rules = wash.load_rules(None)
    rules["min_tags"] = 1
    rules["max_tags"] = 60

    print("\n[1] wash 形态红线")
    check("comma-space" in wash.validate("1girl,2girls", rules, 2),
          "逗号后漏空格被拦截")
    check("comma-space" not in wash.validate("1girl, 2girls", rules, 2),
          "标准 `, ` 不误报")
    check(any(x.startswith("non-ascii") for x in wash.validate("1girl, 中文", rules, 2)),
          "CJK 非英文被拦截")
    check(not any(x.startswith("non-ascii") for x in wash.validate("1girl, smile, ♪", rules, 3)),
          "符号标签 ♪ 不被 non-ascii 误杀")
    check("weight-syntax" in wash.validate("1girl, (smile:1.5)", rules, 2),
          "推理加权括号被拦截")
    check("weight-syntax" not in wash.validate("1girl, hatsune miku (racing)", rules, 2),
          "角色名原样括号不误报")
    check("escaped-parenthesis" in wash.validate(r"1girl, hikari \(blue archive\)", rules, 2),
          "训练文本里的反斜杠括号被拦截")
    long_line = ", ".join(f"tag{i}" for i in range(600))
    check(any(x.startswith("token-budget") for x in wash.validate(long_line, rules, 600)),
          "双通道 512 token 预算被拦截")

    nl_rules = dict(rules)
    nl_rules["keep_natural_language"] = True
    mixed = "@t, 1girl, solo. A Girl with blue hair."
    check("uppercase" not in wash.validate(mixed, nl_rules, 2),
          "Tags+NL 模式不把自然语言大写误报为 uppercase")
    check("trailing-punctuation" not in wash.audit_caption(mixed, nl_rules),
          "Tags+NL 模式允许句尾句号")
    check("trailing-punctuation" in wash.audit_caption("1girl, solo.", rules),
          "纯标签模式仍拦截句尾句号")

    print("\n[2] 归一化与画风词黑名单")
    check(wash.normalize_tag(r"hikari \(blue archive\)") == "hikari (blue archive)",
          "训练文本反斜杠括号归一为原样括号")
    import json
    alias_rules = json.loads(json.dumps(wash.DEFAULT_RULES))
    alias_rules["kind"] = "character"
    wash._apply_kind_rules(alias_rules)
    alias_out = wash.wash_tags(["anime screencap", "1girl"], alias_rules, None)
    check("anime screenshot" in alias_out, "anime screencap 归一为 anime screenshot")

    style_rules = wash.load_rules(None)
    style_rules["kind"] = "style"
    wash._apply_kind_rules(style_rules)
    out = wash.wash_tags(
        ["rating:safe", "painterly", "cel shading", "1girl"],
        style_rules, None,
    )
    check("safe" in out, "rating:safe 归一为 safe（不是丢弃）")
    check("painterly" not in out and "cel shading" not in out,
          "画风 LoRA 的共性画风/媒介词被剥离")
    nl_text = wash.assemble(["@t", "1girl"], "A girl with blue hair.",
                            {**nl_rules, "nl_separator": "|||"})
    check("|||" in nl_text, "Tags+NL 用 keep_tokens_separator `|||` 分隔")

    print("\n[3] makecfg 训练配置联动")
    p = makecfg.plan(None, [{"name": "images", "count": 30, "path": Path(".")}],
                     kind="style")
    check(abs(p["learning_rate"] - 3.2e-5) < 1e-12,
          f"style half-alpha 默认 LR 3.2e-5（实际 {p['learning_rate']:g}）")
    p2 = makecfg.plan(None, [{"name": "images", "count": 30, "path": Path(".")}],
                      kind="style", shuffle_tags=True, nl_mode=True)
    paths = {"dit": "D", "qwen3": "Q", "vae": "V", "output_dir": "O",
             "trainer_py": "T", "venv_activate": "A"}
    stage1 = makecfg._toml_stage1(p2, paths, Path("cfg"), "demo")
    dataset = makecfg._toml_dataset(p2, Path("E:/x"), "demo")
    check("cache_text_encoder_outputs = false" in stage1,
          "shuffle/NL 模式自动关闭 TE Cache")
    check("shuffle_caption = true" in dataset and "caption_tag_dropout_rate = 0.1" in dataset,
          "dataset.toml 打开洗牌与 dropout")
    check("caption_dropout_rate = 0.05" in dataset,
          "洗牌模式追加 caption_dropout_rate = 0.05")
    check('keep_tokens_separator = "|||"' in dataset,
          "NL 模式写入 keep_tokens_separator")
    p3 = makecfg.plan(None, [{"name": "protect", "count": 10, "path": Path(".")},
                             {"name": "images", "count": 10, "path": Path(".")}],
                      allow_out_of_band=True)
    check(p3["repeats"].get("protect") == 2 and p3["repeats"].get("images") == 6,
          f"10 主图 + 10 保护图按主桶 base=6 配平为 r=2（实际 {p3['repeats']}）")
    p_mix = makecfg.plan(None, [{"name": "diff1", "count": 20, "path": Path(".")},
                                {"name": "diff2", "count": 10, "path": Path(".")},
                                {"name": "protect", "count": 10, "path": Path(".")}],
                         kind="style")
    check(p_mix["repeats"].get("diff1") == 3 and p_mix["repeats"].get("diff2") == 2,
          f"diff1+diff2+protect：diff_ks 只按主桶计算（{p_mix['repeats']}）")
    check(p_mix["protect_repeats"] == 2,
          f"diff1+diff2+protect：保护桶按 22% 配平（r={p_mix['protect_repeats']}）")
    p_main = makecfg.plan(None, [{"name": "main", "count": 40, "path": Path(".")},
                                 {"name": "protect", "count": 10, "path": Path(".")}],
                          kind="style")
    check(p_main["repeats"].get("main") == 3,
          f"main+protect：主桶 repeats 不再被 protect 抢 core（{p_main['repeats']}）")
    check(p_main["protect_repeats"] == 3,
          f"main+protect：保护桶按 22% 配平（r={p_main['protect_repeats']}）")
    check(wash.is_protect_bucket("protect", style_rules)
          and not wash.is_protect_bucket("images", style_rules),
          "保护桶识别正确")
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="anima-v1-mask-"))
    bucket = tmp / "images"
    bucket.mkdir()
    (bucket / "0001.png").write_bytes(b"png")
    masks = tmp / "masks_loss"
    masks.mkdir()
    (masks / "0001.png").write_bytes(b"png")
    p4 = makecfg.plan(None, [{"name": "images", "count": 1, "path": bucket}],
                      kind="style", masked_loss=True)
    p4["masks_loss_dir"] = masks.as_posix()
    stage1_mask = makecfg._toml_stage1(p4, paths, Path("cfg"), "demo")
    dataset_mask = makecfg._toml_dataset(p4, Path("E:/x"), "demo")
    check("masked_loss = true" in stage1_mask, "masked_loss 写入 stage1.toml")
    check("conditioning_data_dir" in dataset_mask
          and masks.as_posix() in dataset_mask,
          "masked_loss 在对应 subset 写 conditioning_data_dir")
    bucket_partial = tmp / "images_partial"
    bucket_partial.mkdir()
    (bucket_partial / "0001.png").write_bytes(b"png")
    (bucket_partial / "0002.png").write_bytes(b"png")
    p5 = makecfg.plan(None, [{"name": "images_partial", "count": 2,
                              "path": bucket_partial}],
                      kind="style", masked_loss=True)
    p5["masks_loss_dir"] = masks.as_posix()
    stage1_partial = makecfg._toml_stage1(p5, paths, Path("cfg"), "demo")
    dataset_partial = makecfg._toml_dataset(p5, Path("E:/x"), "demo")
    check("conditioning_data_dir" not in dataset_partial,
          "部分图片缺 masks_loss 时不写 conditioning_data_dir")
    check("masked_loss = true" not in stage1_partial,
          "没有 subset 完整覆盖 masks_loss 时不写 masked_loss=true")

    print("\n[5] WO-17/18 v0.3 配参规则")
    protect_split = makecfg.plan(
        None,
        [{"name": "diff1", "count": 100, "path": Path(".")},
         {"name": "protect", "count": 30, "path": Path(".")}],
        kind="style", repeats={"diff1": 4},
    )
    check(protect_split["protect_repeats"] == 4,
          f"100 主图×4 + 30 protect -> r_prot=4（{protect_split['protect_repeats']}）")
    check(abs(protect_split["p_actual"] - 0.2308) < 0.001,
          f"保护切片实际占比≈23.1%（{protect_split['p_actual']:.4f}）")
    check("保护切片" in protect_split["repeats_warn"] and "> 3" in protect_split["repeats_warn"],
          "r_prot>3 触发扩图告警")
    check(makecfg.diff_repeats(4, 5) == 1 and makecfg.diff_repeats(8, 6) == 2,
          "k>4 截断：floor(2*base/k)（base4/k5=1，base8/k6=2）")

    p8 = makecfg.plan(None, [{"name": "images", "count": 30, "path": Path(".")}],
                      kind="style", vram_tier="8g")
    p12 = makecfg.plan(None, [{"name": "images", "count": 30, "path": Path(".")}],
                       kind="style", vram_tier="12g")
    check(p8["resolution"] == 768 and p8["shuffle_tags"] is False,
          f"8g 档默认 768 且 TE Cache 开启（{p8['resolution']}/{p8['shuffle_tags']}）")
    check(p12["resolution"] == 1024 and p12["shuffle_tags"] is True
          and p12["caption_dropout_rate"] == 0.05,
          f"12g 档默认 1024 + 动态洗牌/丢弃（{p12['resolution']}/{p12['shuffle_tags']}）")

    stage1_default = makecfg._toml_stage1(p8, paths, Path("cfg"), "demo")
    check("max_train_steps" in stage1_default and "max_train_epochs" not in stage1_default,
          "默认步数制只写 max_train_steps，不写 max_train_epochs")
    check('save_every_n_steps = ' in stage1_default
          and "save_every_n_epochs" not in stage1_default,
          "默认步数制只写 save_every_n_steps")
    check('sigmoid_scale = 1.3' in stage1_default
          and 'discrete_flow_shift = 1.0' in stage1_default
          and 'weighting_scheme = "none"' in stage1_default,
          "detail 预设写入正确 RF 键名")
    check('lr_scheduler = "constant_with_warmup"' in stage1_default
          and 'betas=(0.9,0.99)' in stage1_default,
          "默认 constant_with_warmup + AdamW betas")
    for bad_key in ("timestep_sampling", "noise_offset", "min_snr_gamma",
                    "debiased_estimation_loss", "flux_shift",
                    "network_reg_dims", "network_reg_lrs"):
        check(bad_key not in stage1_default, f"不生成 Anima 无效键 {bad_key}")

    p_epoch = makecfg.plan(None, [{"name": "images", "count": 30, "path": Path(".")}],
                           kind="style", epochs=10)
    stage1_epoch = makecfg._toml_stage1(p_epoch, paths, Path("cfg"), "demo")
    check(p_epoch["train_mode"] == "epoch"
          and "max_train_epochs = 10" in stage1_epoch
          and "max_train_steps" not in stage1_epoch,
          "显式 --epochs 切回 epoch 模式且不写 max_train_steps")

    p_light = makecfg.plan(None, [{"name": "images", "count": 30, "path": Path(".")}],
                           kind="style", rf_preset="lighting")
    stage1_light = makecfg._toml_stage1(p_light, paths, Path("cfg"), "demo")
    check('sigmoid_scale = 1.2' in stage1_light and 'discrete_flow_shift = 2.0' in stage1_light,
          "lighting 预设写入 1.2 / 2.0")
    p_hot = makecfg.plan(None, [{"name": "images", "count": 30, "path": Path(".")}],
                         kind="style", lr=1e-4, dim=16, alpha=16, max_steps=5000)
    check(p_hot["u_eff"] > 0.25 and "灾难性遗忘" in p_hot["budget_warn"],
          f"U_eff>0.25 触发遗忘红灯（{p_hot['u_eff']:.2f}）")
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)

    print("\n[4] CLI 参数")
    parser = cli.build_parser()
    a = parser.parse_args(["makecfg", "--dataset", "d", "--shuffle-tags", "--nl-mode"])
    check(a.shuffle_tags is True and a.nl_mode is True, "makecfg --shuffle-tags/--nl-mode")
    b = parser.parse_args(["wash", "--dataset", "d", "--nl-mode"])
    check(b.nl_mode is True, "wash --nl-mode")
    c = parser.parse_args(["makecfg", "--dataset", "d", "--masked-loss"])
    check(c.masked_loss is True, "makecfg --masked-loss")

    print("\n[4.5] WO-21 配参热修")
    p_clo = makecfg.plan(None, [{"name": "images", "count": 80, "path": Path(".")}],
                         kind="clothing")
    check(p_clo["learning_rate"] >= 5e-5,
          f"clothing <100 自动 LR 不因旧下界 8e-5 崩溃（{p_clo['learning_rate']:g}）")
    p_came = makecfg.plan(None, [{"name": "images", "count": 20, "path": Path(".")}],
                          kind="style", optimizer="came", alpha_mode="full")
    check("自动推算值" in p_came["lr_warn"],
          f"style <30 + came + full 自动 LR 只告警不退出（{p_came['lr_warn']}）")
    try:
        makecfg.plan(None, [{"name": "images", "count": 30, "path": Path(".")}],
                     kind="style", lr=2e-4, dim=16, alpha=16)
        explicit_raised = False
    except SystemExit:
        explicit_raised = True
    check(explicit_raised, "显式 --lr 越界仍然 SystemExit 拦下")

    tmp2 = Path(tempfile.mkdtemp(prefix="anima-v1-maskmulti-"))
    complete = tmp2 / "complete"
    partial = tmp2 / "partial"
    complete.mkdir()
    partial.mkdir()
    (complete / "0001.png").write_bytes(b"png")
    (partial / "0002.png").write_bytes(b"png")
    (partial / "0003.png").write_bytes(b"png")
    masks2 = tmp2 / "masks_loss"
    masks2.mkdir()
    (masks2 / "0001.png").write_bytes(b"png")
    (masks2 / "0002.png").write_bytes(b"png")
    p_multi = makecfg.plan(
        None,
        [{"name": "complete", "count": 1, "path": complete},
         {"name": "partial", "count": 2, "path": partial}],
        kind="style", masked_loss=True,
    )
    p_multi["masks_loss_dir"] = masks2.as_posix()
    stage1_multi = makecfg._toml_stage1(p_multi, paths, Path("cfg"), "demo")
    dataset_multi = makecfg._toml_dataset(p_multi, Path("E:/x"), "demo")
    check("masked_loss = true" not in stage1_multi
          and "conditioning_data_dir" not in dataset_multi,
          "任一桶缺掩膜时全局关闭 masked_loss 与 conditioning（即使另一桶完整）")
    import shutil as _shutil
    _shutil.rmtree(tmp2, ignore_errors=True)

    print("\n[4.6 WO-24 配参与结构边界]")
    tmp3 = Path(tempfile.mkdtemp(prefix="anima-v1-wo24-"))
    base3 = tmp3 / "dataset"
    for name in ("images", "thumbs", "masks", "orig_text"):
        (base3 / name).mkdir(parents=True)
    (base3 / "images" / "0001.png").write_bytes(b"png")
    (base3 / "images" / "folder.png").mkdir()
    (base3 / "thumbs" / "thumb.png").write_bytes(b"png")
    _subs24 = makecfg.collect_subsets(None, None, base3, dedup_mode="none")
    check([s["name"] for s in _subs24] == ["images"] and _subs24[0]["count"] == 1,
          f"collect_subsets 排除 thumbs/masks/orig_text 且只数文件（{_subs24}）")

    class _PipeOnly:
        pipe_dir = tmp3 / "_pipeline"

    _PipeOnly.pipe_dir.mkdir()
    (_PipeOnly.pipe_dir / "families.json").write_text(
        json.dumps({"repeats": {"diff1": 3, "diff2": 2}}), encoding="utf-8")
    _fam_reps, _fam_msg = makecfg._families_repeats(
        _PipeOnly,
        [{"name": "diff1", "count": 20, "path": Path(".")},
         {"name": "diff2", "count": 40, "path": Path(".")},
         {"name": "protect", "count": 10, "path": Path(".")}])
    check(_fam_reps == {"diff1": 3, "diff2": 2} and "不符" not in _fam_msg,
          f"_families_repeats 先排除 protect 再对键集（{_fam_reps} / {_fam_msg}）")

    p_rank24 = makecfg.plan(
        None,
        [{"name": "images", "count": 20, "path": Path(".")},
         {"name": "protect", "count": 200, "path": Path(".")}],
        kind="style")
    check(p_rank24["network_dim"] == 16,
          f"rank_for 用主画风 n_eff 而非含保护桶的总数（rank={p_rank24['network_dim']}）")

    p_short24 = makecfg.plan(
        None, [{"name": "images", "count": 30, "path": Path(".")}],
        kind="style", max_steps=10)
    _stage_short24 = makecfg._toml_stage1(p_short24, paths, Path("cfg"), "demo")
    check("lr_warmup_steps = 10" in _stage_short24,
          "lr_warmup_steps 不超过 total_steps")

    _paths24 = dict(paths)
    _paths24["venv_activate"] = "E:/LoRA_Train/trainer/venv/Scripts/Activate.bat"
    _bat_win24 = makecfg._bat(p8, _paths24, Path("cfg"), "demo")
    check(r'E:\LoRA_Train\trainer\venv\Scripts\Activate.bat' in _bat_win24,
          ".bat 的 venv_activate 使用 Windows 反斜杠")

    _rat24 = makecfg._rationale(p8, "demo", Path("cfg"))
    check("anima_wash" not in _rat24 and "anima_stage(stage:\"wash\"" in _rat24,
          "rationale.md 不再引用不存在的 anima_wash")
    _shutil.rmtree(tmp3, ignore_errors=True)

    print(f"\n[anima-v1-offline] {ok} 项通过，{fail} 项失败")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
