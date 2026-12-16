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
    check(abs(p["learning_rate"] - 2e-5) < 1e-12,
          f"style 默认 LR 从 2e-5 起步（实际 {p['learning_rate']:g}）")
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
    check('keep_tokens_separator = "|||"' in dataset,
          "NL 模式写入 keep_tokens_separator")
    p3 = makecfg.plan(None, [{"name": "protect", "count": 10, "path": Path(".")},
                             {"name": "images", "count": 10, "path": Path(".")}],
                      allow_out_of_band=True)
    check(p3["repeats"].get("protect") == 1,
          f"保护切片固定 num_repeats=1（实际 {p3['repeats']}）")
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

    print(f"\n[anima-v1-offline] {ok} 项通过，{fail} 项失败")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
