"""animasl command line -- one subcommand per pipeline stage.

    python -m animasl.cli status   --dataset arata
    python -m animasl.cli fetch    --dataset arata --source yandere --tags "asabu202"
    python -m animasl.cli dedup    --dataset arata --apply
    ...

Every stage writes its report into <dataset>/_pipeline/ and records its state in
the dataset manifest, so the agent can always ask `status` what is done.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from . import audit as auditmod
from . import autotag
from . import config as cfgmod
from . import curate, dicts, enrich, fetch, makecfg, manifest, net, wash

# A4：词典超过这么多天没更新就在 doctor 里报警（danbooru 每月新增上千标签）
_DICT_STALE_DAYS = 90


def _ds(args) -> cfgmod.Dataset:
    cfg = cfgmod.Config.load(home=getattr(args, "home", None))
    return cfg.dataset(args.dataset)


def _apply(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--apply", action="store_true",
                        help="真正写盘 / 移动文件（默认只出报告）")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="anima", description="Anima style LoRA 数据流水线")
    p.add_argument("--home", help="LoRA_Train 根目录（默认读 animasl.config.json）")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name: str, help_: str, required: bool = True):
        sp = sub.add_parser(name, help=help_)
        sp.add_argument("--dataset", required=required, help="数据集名（datasets/<name>）")
        return sp

    sp = add("init", "初始化数据集目录与 manifest")
    sp.add_argument("--trigger", default="", help="触发词，如 @asabu202")
    sp.add_argument("--kind", default="style", choices=sorted(makecfg.KINDS),
                    help="训练目标类型")
    sp.add_argument("--force", action="store_true",
                    help="manifest 已存在时就地更新触发词/类型（阶段记录保留）")
    sp.add_argument("--reset", action="store_true",
                    help="真·重建：丢掉全部阶段记录、从零开始（会二次确认）")
    sp.add_argument("--yes", action="store_true", help="配合 --reset 确认重建")

    sp = add("status", "查看数据集各阶段进度（不给 --dataset 则列出全部）", required=False)
    sp.add_argument("--json", action="store_true")
    sp.add_argument("--rebuild", action="store_true", help="重建词典缓存")

    sp = add("fetch", "从 booru / 归档站下载原图与标签")
    sp.add_argument("--source", required=True,
                    choices=["yandere", "danbooru", "pawchive", "exhentai"])
    sp.add_argument("--tags", default="", help="yandere/danbooru：搜索标签（空格分隔）")
    sp.add_argument("--creator", default="", help="pawchive：创作者 id")
    sp.add_argument("--service", default="patreon", help="pawchive：patreon/fanbox/discord")
    sp.add_argument("--gallery", default="", help="exhentai：gid/token")
    sp.add_argument("--limit", type=int, default=0)
    sp.add_argument("--cookies", default="", help="cookies.txt（Netscape 格式）")
    sp.add_argument("--title-filter", default="", help="pawchive：标题子串过滤")
    sp.add_argument("--include-cover", action="store_true",
                    help="pawchive：连封面 file（cover.jpeg，不是作品）一起抓；默认跳过")
    sp.add_argument("--archive-mode", default="auto", choices=["auto", "zip", "http"],
                    help="pawchive：auto=先直连 CDN、失败再走帖子 ZIP；zip=强制 ZIP+Range；http=只直连")
    sp.add_argument("--families", action="store_true",
                    help="yandere：保留整族（parent + 若干 child），默认只留最新一张")
    sp.add_argument("--take", default="",
                    help="yandere --families 的取法：整数，或 \"max(2,n//2)\"（默认每族 2~一半）")
    sp.add_argument("--min-id", type=int, default=0,
                    help="yandere：只收 id >= min-id 的帖子")
    sp.add_argument("--since", default="",
                    help="yandere：只收 created_at >= since（YYYY-MM-DD）")
    sp.add_argument("--dry-run", action="store_true")

    sp = add("import", "把本地文件/压缩包导入 00_raw")
    sp.add_argument("--src", required=True)
    sp.add_argument("--move", action="store_true")
    sp.add_argument("--no-unpack", action="store_true")
    sp.add_argument("--dry-run", action="store_true")

    sp = add("enrich", "按 md5（查不到再用 pixiv_id）去 danbooru 反查原帖，把权威标签补进 raw_posts.jsonl")
    sp.add_argument("--limit", type=int, default=0, help="最多查几张（0=全部）")
    sp.add_argument("--force", action="store_true",
                    help="已有标签的也重查 / 覆盖同键旧行")
    sp.add_argument("--no-pixiv", action="store_true",
                    help="md5 查不到时不再用文件名里的 pixiv_id 兜底")
    _apply(sp)

    sp = add("dedup", "md5 + pHash/SSIM 去重")
    sp.add_argument("--phash-distance", type=int, default=4)
    sp.add_argument("--ssim", type=float, default=0.995)
    sp.add_argument("--include-images", action="store_true")
    sp.add_argument("--work-set", default="", help="只处理这些图桶（逗号分隔）；默认自动发现")
    _apply(sp)

    sp = add("screen", "低质量 / 过老 / 草图筛选")
    sp.add_argument("--min-short-side", type=int, default=0)
    sp.add_argument("--min-bytes", type=int, default=0)
    sp.add_argument("--earliest", default="", help="早于此日期(YYYY-MM-DD)的剔除")
    sp.add_argument("--include-images", action="store_true")
    sp.add_argument("--work-set", default="", help="只处理这些图桶（逗号分隔）；默认自动发现")
    _apply(sp)

    sp = add("thumbs", "生成缩略图（视觉子代理只能看这个；图桶优先，否则 00_raw）")
    sp.add_argument("--max-side", type=int, default=1536)
    sp.add_argument("--include-images", action="store_true")
    sp.add_argument("--prune", action="store_true", help="删掉没有对应原图的陈旧缩略图")
    sp.add_argument("--names", default="",
                    help="只生成这些图：0001,0002 / 0001-0012 / 0001*（省略=全部）")
    sp.add_argument("--work-set", default="", help="只处理这些图桶（逗号分隔）；默认自动发现")

    sp = add("text", "检测图中文字并修补（rfdetr + lama）")
    sp.add_argument("--warn-ratio", type=float, default=0.0)
    sp.add_argument("--drop-ratio", type=float, default=0.0)
    sp.add_argument("--dilate", type=int, default=6)
    sp.add_argument("--device", default="")
    sp.add_argument("--classes", default="text,onomatopoeia")
    sp.add_argument("--limit", type=int, default=0)
    sp.add_argument("--detect-only", action="store_true")
    sp.add_argument("--inpaint-only", action="store_true")
    sp.add_argument("--thresholds", default="",
                    help="检测类别阈值，如 text=0.15,onomatopoeia=0.12（默认 text=0.30,onomatopoeia=0.25）")
    sp.add_argument("--patch-small", action="store_true",
                    help="连水印等小面积文字也修补（默认只有 >8%% 的大段文字才修补）")
    sp.add_argument("--work-set", default="", help="只处理这些图桶（逗号分隔）；默认自动发现")
    sp.add_argument("--keep-masks", action="store_true",
                    help="修补后保留掩膜（默认清掉本次用过的；失败的掩膜始终保留）")
    sp.add_argument("--masks-tag", default="",
                    help="可选的掩膜轮次子目录名（如 t015），隔离不同阈值轮次避免互相覆盖")
    sp.add_argument("--export-loss-masks", action="store_true",
                    help="只检测并导出 masks_loss/（255=正常 loss，0=屏蔽文字），不改原图")
    _apply(sp)

    sp = add("text-rollback", "把 text 阶段修补过的图从 orig_text/ 恢复成修补前（撤销不可逆的误检修补）")
    sp.add_argument("--names", default="",
                    help="只恢复这些图（支持 0001,0002 / 0001-0012 / 0001*）；省略则全部对得上的")
    _apply(sp)

    sp = add("rename", "重排编号为 0001…（下载后、洗标前；认图桶，桶内就地重排）")
    sp.add_argument("--start", type=int, default=1)
    sp.add_argument("--digits", type=int, default=4)
    sp.add_argument("--work-set", default="", help="只处理这些图桶（逗号分隔）；默认自动发现")
    _apply(sp)

    sp = add("autotag", "原生自动打标（PixAI Tagger v1.0 / Camie v2；默认 dry-run）")
    sp.add_argument("--backend", default="pixai-v1",
                    choices=["pixai-v1", "camie-v2", "pixai-onnx"])
    sp.add_argument("--general-thr", type=float, default=0.35)
    sp.add_argument("--character-thr", type=float, default=0.50)
    sp.add_argument("--rating-thr", type=float, default=0.41)
    sp.add_argument("--drop-categories", default="",
                    help="整类丢弃，逗号分隔；省略按数据集 kind 自动"
                         "（style=style,copyright,meta；character=character,copyright,meta）")
    sp.add_argument("--only-missing", action=argparse.BooleanOptionalAction, default=True,
                    help="跳过已有非空 caption 或已有 booru 权威标签的图（默认开）")
    sp.add_argument("--overwrite", action="store_true",
                    help="忽略已有 caption / booru 标签，全部重新打标")
    sp.add_argument("--limit", type=int, default=0)
    sp.add_argument("--work-set", default="", help="只处理这些图桶（逗号分隔）；默认自动发现")
    _apply(sp)

    sp = add("families", "差分家族：跨源合并 + 同图去重 + 按族建 diff<k> 桶（默认 dry-run）")
    sp.add_argument("--work-set", default="", help="只处理这些图桶（逗号分隔）；默认自动发现")
    sp.add_argument("--phash-distance", type=int, default=6, help="同图判重的 pHash 汉明距离")
    sp.add_argument("--ssim", type=float, default=0.995, help="同图判重的 SSIM 阈值")
    sp.add_argument("--corr", type=float, default=0.85, help="跨源同族合并的灰度相关系数阈值")
    sp.add_argument("--base-repeats", type=int, default=0,
                    help="显式指定 √k 加权基数 C（0=自动，大数据集 ≥100 张有差分时自动抬升下限防退化为全 1）")
    sp.add_argument("--split-corr", type=float, default=0.0,
                    help="声明家族内二次子聚类阈值（如 0.40 拆分一帖多画；0=fanbox 自动按 0.40 拆分，<0 关闭）")
    sp.add_argument("--rebuild", action="store_true",
                    help="忽略已有 families.json，重新分组")
    _apply(sp)

    sp = add("wash", "洗标：规则引擎规范化 + 七槽位排序")
    sp.add_argument("--trigger", default="")
    sp.add_argument("--no-images", action="store_true", help="处理 00_raw 而不是图桶")
    sp.add_argument("--rules", default="", help="额外规则 JSON 文件")
    sp.add_argument("--refresh-source", action="store_true",
                    help="按图源标签整体重洗（连人工删除名单都不看）")
    sp.add_argument("--refresh-booru", action="store_true",
                    help="按图源标签重来，但**仍尊重**人工删除名单（比 --refresh-source 温和）")
    sp.add_argument("--drop-marks", action="store_true",
                    help="外部标识整族（watermark/signature/artist name/…）当 banned 丢；"
                         "只适用于已经去过签名的图（clean/ 那种桶）")
    sp.add_argument("--drop-rating", action="store_true",
                    help="丢弃评级词（safe/sensitive/questionable/explicit/nsfw/general）；默认按约定保留")
    sp.add_argument("--prefer", default="", choices=["", "A", "C", "a", "c"],
                    help="并集里同一冲突族出现多个取值时留哪一侧：A=图源标签 C=既有 caption")
    sp.add_argument("--min-tags", type=int, default=0, help="少于这么多标签记 too-few-tags")
    sp.add_argument("--max-tags", type=int, default=0, help="多于这么多标签记 too-many-tags")
    sp.add_argument("--nl-mode", action="store_true",
                    help="Tags + 自然语言混合模式：保留散文尾巴并用 `|||` 与标签分隔"
                         "（训练时配 makecfg --nl-mode）")
    sp.add_argument("--work-set", default="",
                    help="只处理这些图桶（逗号分隔，如 clean 或 clean,latest）；默认自动发现")
    sp.add_argument("--keep-snapshots", type=int, default=-1,
                    help="caption 快照保留代数（默认取 hygiene.caption_snapshots，出厂 1；0 = 不留）")
    _apply(sp)

    sp = add("review-list", "列出需要看图补全的图")
    sp = add("apply-review", "把视觉子代理的结果合并回 caption")
    sp.add_argument("--payload", required=True, help="子代理返回的 JSON")
    sp.add_argument("--trigger", default="", help="覆盖触发词（默认取 manifest.trigger）")
    _apply(sp)

    sp = add("fix-caption", "增量修 caption（默认过 wash 规则链；加 --raw 仅做纯文本增删不重洗）")
    sp.add_argument("--name", default="", help="单张：图片名或编号（0001 / 0001.jpg / 旧文件名）")
    sp.add_argument("--names", default="",
                    help="批量：0001,0002 / 0001-0012 / 0001*（一次 load 一次 save）")
    sp.add_argument("--add", default="", help="补标签，逗号分隔")
    sp.add_argument("--remove", default="", help="删标签，逗号分隔；记入人工删除名单，重跑 wash 不复活")
    sp.add_argument("--set", default="", help="整条替换成这段 caption")
    sp.add_argument("--trigger", default="")
    sp.add_argument("--raw", action="store_true",
                    help="纯文本增删模式：只按字面增删/替换标签并保触发词置首，不重跑 wash 规则链（避免清掉人工核对的标签）")
    _apply(sp)

    sp = add("verify", "校验全部 caption 是否违反硬约束")
    sp.add_argument("--online", action="store_true")
    sp.add_argument("--sample", type=int, default=0)
    sp.add_argument("--trigger", default="", help="覆盖触发词（默认取 manifest.trigger）")
    sp.add_argument("--work-set", default="", help="只处理这些图桶（逗号分隔）；默认自动发现")

    sp = add("exclude", "把图移到 _excluded/ 并记进人工排除名单（不再出现在后续阶段）")
    sp.add_argument("--names", default="", help="图片名/编号/旧名，逗号分隔；省略则列出清单")
    sp.add_argument("--reason", default="user", help="排除原因（决定 _excluded/ 子目录名）")
    sp.add_argument("--note", default="", help="备注，记进账本")
    sp.add_argument("--undo", action="store_true", help="把清单里的图搬回来并销账")
    sp.add_argument("--missing", action="store_true",
                    help="图已经不在了（被外部删掉/移走）：只补账本，不搬文件")
    sp.add_argument("--work-set", default="", help="只在这些图桶里找（逗号分隔）")
    _apply(sp)

    sp = add("conflicts", "统计 caption 的冲突族（只读；status 的冲突行用它）", required=True)
    sp.add_argument("--trigger", default="", help="覆盖触发词（默认取 manifest.trigger）")
    sp.add_argument("--work-set", default="", help="只处理这些图桶（逗号分隔）；默认自动发现")
    sp.add_argument("--json", action="store_true", help="输出 JSON（status 工具解析用）")

    sp = add("dict-check", "查一批标签在词典里的真实存在性与 category/post_count（消灭编造标签）",
             required=False)
    sp.add_argument("--tags", default="", help="逗号或空格分隔的标签；省略则读数据集 caption 里的全部标签")
    sp.add_argument("--limit", type=int, default=0, help="最多检查多少个不同的标签")

    sp = add("synonyms", "从 danbooru 拉一份活跃别名表（chinese_dress→qipao 这类），"
                         "让 dict-check / wash 认得出非规范写法", required=False)
    sp.add_argument("--apply", action="store_true",
                    help="落盘到配置里的 tag_aliases（默认 dry-run 只报能拉到多少条）")
    sp.add_argument("--refresh", action="store_true", help="已有别名表也重拉")
    sp.add_argument("--limit", type=int, default=0, help="最多拉多少条（调试用）")

    sp = add("makecfg", "生成训练配置三件套")
    sp.add_argument("--name", default="")
    sp.add_argument("--kind", default="style", choices=sorted(makecfg.KINDS))
    sp.add_argument("--subdirs", default="", help="逗号分隔的子目录，可带 repeats：latest:3,before:1")
    sp.add_argument("--repeats", default="", help="显式 per-桶 repeats，如 diff1:4,diff2:3,diff4:2（覆盖自动推算/families.json）")
    sp.add_argument("--dim", type=int, default=0)
    sp.add_argument("--lr", type=float, default=0.0)
    sp.add_argument("--epochs", type=int, default=0)
    sp.add_argument("--resolution", type=int, default=None,
                    help="训练分辨率（省略按 --vram-tier：8g=768，12g/24g=1024）")
    sp.add_argument("--vram-tier", default="", choices=["", "8g", "12g", "24g"],
                    help="显存档位（默认读配置 makecfg.vram_tier，未配置=8g）")
    sp.add_argument("--alpha", type=int, default=0,
                    help="network_alpha（0=自动；style 默认 half=dim//2）")
    sp.add_argument("--alpha-mode", default="half", choices=["half", "full"],
                    help="alpha 自动模式：half=dim//2（默认，32/16），full=dim（32/32）")
    sp.add_argument("--optimizer", default="adamw8bit", choices=["adamw8bit", "came"],
                    help="优化器：adamw8bit（默认）/ came")
    sp.add_argument("--scheduler", default="constant_with_warmup",
                    choices=["constant_with_warmup", "cosine"],
                    help="学习率调度器（默认 constant_with_warmup）")
    sp.add_argument("--rf-preset", default="detail", choices=["detail", "lighting"],
                    help="Rectified Flow 时间步预设：detail（默认）/ lighting")
    sp.add_argument("--max-steps", type=int, default=0,
                    help="显式总步数（0=自动；与 --epochs 二选一）")
    sp.add_argument("--save-every-n-steps", type=int, default=0,
                    help="步数制存盘间隔（0=自动：clip(round50(S/8),200,500)）")
    sp.add_argument("--min-bucket-reso", type=int, default=640, help="dataset.toml 的 min_bucket_reso（默认 640）")
    sp.add_argument("--max-bucket-reso", type=int, default=0, help="dataset.toml 的 max_bucket_reso（0=跟随 resolution）")
    sp.add_argument("--bucket-reso-steps", type=int, default=0, help="dataset.toml 的 bucket_reso_steps（0=自动：batch=1 -> 32，batch>=2 -> 64；必须是 16 的倍数）")
    sp.add_argument("--batch", type=int, default=1)
    sp.add_argument("--grad-accum", type=int, default=0, help="梯度累积（0=自动：N_eff<=80 -> 2，>80 -> 4）")
    sp.add_argument("--dataset-dir", default="")
    sp.add_argument("--trigger", default="")
    sp.add_argument("--force", action="store_true")
    sp.add_argument("--allow-out-of-band", action="store_true",
                    help="明知 LR 超出该 rank 的建议区间也照写（默认报错让你确认）")
    sp.add_argument("--shuffle-tags", action="store_true",
                    help="开启标签洗牌 + caption_tag_dropout_rate=0.1；自动关闭 TE Cache"
                         "（训练器要求三者互斥，不能同时缓存）")
    sp.add_argument("--masked-loss", action="store_true",
                    help="启用训练器 masked_loss：读取 <dataset>/masks_loss/ 并在 "
                         "stage1 写 masked_loss=true、subset 写 conditioning_data_dir")
    sp.add_argument("--nl-mode", action="store_true",
                    help="Tags + NL 混合模式：keep_tokens_separator=\"|||\"，洗牌只动标签段；"
                         "自动关闭 TE Cache")
    sp.add_argument("--keep-backups", type=int, default=-1,
                    help="训练配置的 .bak 保留代数（默认取 hygiene.makecfg_backups，出厂 1；0 = 不留）")
    sp.add_argument("--dedup-mode", default=None,
                    choices=["fingerprint", "content", "none"],
                    help="跨桶去重方式：fingerprint=(大小,前256KB md5)，认硬链接但对"
                         "「同一张图不同编码」无效；content=感知哈希，认得出不同编码；none=不跨桶去重")
    sp.add_argument("--phash-distance", type=int, default=4,
                    help="--dedup-mode content 的汉明距离阈值（默认 4，与 dedup 阶段一致）")
    _apply(sp)

    sp = add("audit", "训练后 CPU 静态体检（L1/L2/L3/L4）并可选导出四维验图矩阵")
    sp.add_argument("--weights", default="",
                    help="权重文件或目录（省略自动扫描 <output_dir>/<name>_lora/*.safetensors）")
    sp.add_argument("--base-model", default="",
                    help="底模 DiT safetensors（用于计算相对扰动比 ρ_l；省略跳过）")
    sp.add_argument("--export-eval-matrix", action="store_true",
                    help="导出 _pipeline/eval_matrix.json（14 项标准验图配置）")

    sp = add("doctor", "检查环境：python / torch / rfdetr / 模型 / 代理 / 词典", required=False)
    sp.add_argument("--proxies", action="store_true",
                    help="额外跑一遍「HTTP 客户端 × 代理候选」实测矩阵（每个候选 ~10s）")
    sp = add("config", "查看配置分层与每个键的来源（设置页读写的就是 runtime 层）", required=False)
    sp.add_argument("--json", action="store_true", help="输出 JSON（设置页用）")
    sub.add_parser("dict", help="词典缓存信息")
    return p


def _list_datasets(cfg: cfgmod.Config) -> int:
    root = cfg.datasets_dir
    if not root.exists():
        print(f"[status] 没有数据集目录：{root}")
        return 0
    rows = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        if entry.name.startswith(("_", ".")):
            continue          # `_smoke` 这类测试夹具 / 隐藏目录不是数据集，别混进清单
        ds = cfg.dataset(entry.name)
        m = manifest.Manifest(ds.manifest_file)
        stages = m.data.get("stages", {})
        done = [k for k, v in stages.items() if (v or {}).get("status") == "done"]
        rows.append((entry.name, len(ds.raw_images()), len(ds.images()), len(done), done))
    print(f"{'数据集':<22}{'00_raw':>7}{'images':>7}  已完成阶段")
    for name, raw, imgs, _, done in rows:
        print(f"{name:<22}{raw:>7}{imgs:>7}  {','.join(done)}")
    return 0


_IMG_NAME = re.compile(r"\.(?:png|jpe?g|webp|gif|bmp|avif)$", re.I)


def _names(path: Path) -> list[str]:
    try:
        return os.listdir(path)
    except OSError:
        return []


def _count(path: Path, keep) -> int:
    return sum(1 for name in _names(path) if keep(name))


def _dir_bytes(path: Path) -> int:
    total = 0
    try:
        entries = list(os.scandir(path))
    except OSError:
        return 0
    for entry in entries:
        try:
            if entry.is_dir(follow_symlinks=False):
                total += _dir_bytes(Path(entry.path))
            elif entry.is_file():
                total += entry.stat().st_size
        except OSError:
            continue
    return total


def _dataset_facts(ds) -> dict:
    """Same fields as lib/run.js:datasetFacts(), but read-only and outside Node."""
    root = ds.root
    pipe = ds.pipe_dir
    reports = []
    for name in _names(pipe):
        if not name.endswith(".csv"):
            continue
        full = pipe / name
        try:
            stat = full.stat()
            if stat.st_size == 0:
                rows = 0
            else:
                text = full.read_text(encoding="utf-8", errors="replace")
                rows = max(0, text.count("\n") - 1)
            modified = datetime.fromtimestamp(stat.st_mtime, timezone.utc).strftime("%Y-%m-%d %H:%M")
        except OSError:
            continue
        reports.append({"name": name, "rows": rows, "modified": modified})
    reports.sort(key=lambda row: row["modified"], reverse=True)

    skip = {"00_raw", "thumbs", "masks", "orig_text", "masks_loss"}
    buckets = []
    bucket_images = 0
    bucket_captions = 0
    try:
        entries = list(os.scandir(root))
    except OSError:
        entries = []
    for entry in entries:
        if not entry.is_dir() or entry.name.startswith(("_", ".")) or entry.name in skip:
            continue
        files = _names(Path(entry.path))
        images = sum(1 for name in files if _IMG_NAME.search(name))
        if not images:
            continue
        captions = sum(1 for name in files if name.endswith(".txt"))
        buckets.append({"name": entry.name, "images": images, "captions": captions})
        bucket_images += images
        bucket_captions += captions
    buckets.sort(key=lambda bucket: (bucket["name"] != "images", bucket["name"]))

    data_bytes = 0
    for bucket in buckets:
        bucket["bytes"] = _dir_bytes(root / bucket["name"])
        data_bytes += bucket["bytes"]

    disk = {
        "total": _dir_bytes(root),
        "data": data_bytes,
        "raw": _dir_bytes(root / "00_raw"),
        "pipeline": _dir_bytes(pipe),
        "thumbs": _dir_bytes(pipe / "thumbs"),
        "masks": _dir_bytes(pipe / "masks"),
        "origText": _dir_bytes(pipe / "orig_text"),
        "snapshots": _dir_bytes(pipe / "captions_prev"),
        "excluded": _dir_bytes(root / "_excluded"),
    }
    return {
        "root": str(root),
        "raw": _count(root / "00_raw", lambda name: bool(_IMG_NAME.search(name))),
        "images": _count(root / "images", lambda name: bool(_IMG_NAME.search(name))),
        "captions": _count(root / "images", lambda name: name.endswith(".txt")),
        "thumbs": _count(pipe / "thumbs", lambda name: name.endswith(".jpg")),
        "strays": _count(root, lambda name: bool(_IMG_NAME.search(name))),
        "reports": reports[:10],
        "buckets": buckets,
        "bucketImages": bucket_images,
        "bucketCaptions": bucket_captions,
        "disk": disk,
    }


def _status(ds, as_json: bool = False, rebuild: bool = False) -> int:
    if rebuild:
        # `status --rebuild` 重建词典 SQLite 缓存（tags.json 改了但签名没变时的手动出口）。
        dicts.load(ds.cfg, rebuild=True)
    if as_json:
        print(json.dumps(_dataset_facts(ds), ensure_ascii=False))
        return 0
    m = manifest.Manifest(ds.manifest_file)
    counts = {
        "00_raw": len(ds.raw_images()),
        "images": len(ds.images()) if ds.images_dir.exists() else 0,
        "captions": len(list(ds.images_dir.glob("*.txt"))) if ds.images_dir.exists() else 0,
    }
    print(f"数据集 {ds.name}  ({ds.root})")
    print(f"  触发词 {m.trigger or '(未设置)'}   类型 {m.cfg('kind', 'style')}")
    marks = {"done": "✔", "running": "…", "failed": "✘", "stale": "↻", "preview": "▷"}
    for stage in manifest.STAGES:
        st = m.stage_status(stage)
        mark = marks.get(st, "·")
        at = m.stage(stage).get("at", "")
        tail = f"   [{st}{' ' + at if at else ''}]" if st in ("preview", "stale", "failed") else ""
        print(f"  {mark} {stage:<8} {manifest.STAGE_DOC.get(stage, '')}{tail}")
    print("  图例：✔ 已完成   ▷ 只跑过 dry-run（没写盘，要 --apply 才算完）"
          "   ↻ 上游改过需重跑   ✘ 失败   · 未跑")
    print(f"  图片：00_raw {counts['00_raw']}，images {counts['images']}，"
          f"caption {counts['captions']}")
    thumbs = sorted(ds.thumbs_dir.glob("*.jpg")) if ds.thumbs_dir.exists() else []
    print(f"  缩略图 {len(thumbs)} 张（{ds.thumbs_dir}）"
          + ("　—— 看图复核只能看这个，别直接读原图" if thumbs else ""))
    for f in sorted(ds.pipe_dir.glob("*.csv")):
        n = sum(1 for _ in f.open(encoding="utf-8"))
        print(f"  报告 {f.name}（{max(0, n - 1)} 行）")
    return 0


_CATEGORY_NAME = {0: "general", 1: "artist", 3: "copyright", 4: "character", 5: "meta"}


def _near_tags(td, tag: str, cache: dict, limit: int = 3) -> list[str]:
    """词典里的形近标签（前缀桶 + difflib；383k 条全表 difflib 太慢）。"""
    import difflib

    key = wash.lookup_key(tag)
    if len(key) < 3:
        return []
    prefix = key[:3]
    pool = cache.get(prefix)
    if pool is None:
        pool = td.prefix(prefix)
        cache[prefix] = pool
    if not pool:
        return []
    scored = sorted(pool, key=lambda n: abs(len(n) - len(key)))[:80]
    hits = difflib.get_close_matches(key, scored, n=limit * 3, cutoff=0.6)
    # 只留下"确实有人用"的候选：`amber_t(22 posts)` / `sparf(16)` 这种形近噪声
    # 会把真正有用的同族提示挤掉，对判断毫无帮助。没有像样的候选就返回空，
    # 让调用方改走同族提示（`*_hair` 里高频的前几个）——那才是能直接改对的东西。
    return [h for h in hits if td.posts(h) >= 5_000][:limit]


_FAMILY_SUFFIXES = ("_hair", "_eyes", "_legwear", "_thighhighs", "_dress", "_uniform",
                    "_background", "_ornament", "_ribbon", "_skirt", "_swimsuit")


def _family_hint(td, tag: str, cache: dict, limit: int = 5) -> tuple[str, list[str]]:
    """`silver_hair` 这类"色名编错了"的标签，前缀桶找不到答案 —— 按同族高频词给路子。

    真实场景：模型写 `silver_hair`，danbooru 上根本没有这个色名（它有 white_hair /
    grey_hair）。`difflib` 拿 silver 去比 white 永远不中，但告诉 agent
    「同族 `*_hair` 里高频的是 white_hair / grey_hair …」它立刻就能改对。
    """
    key = wash.lookup_key(tag)
    for suf in _FAMILY_SUFFIXES:
        if not key.endswith(suf) or len(key) <= len(suf):
            continue
        bucket = cache.get(suf)
        if bucket is None:
            bucket = td.ending(suf, min_posts=50_000, limit=400)
            cache[suf] = bucket
        head = key[: -len(suf)].split("_")[-1] if "_" in key[: -len(suf)] else key[: -len(suf)]
        # 同族里"修饰词跟它沾边"的优先（white/grey 之于 silver 是语义替换，只能靠 agent 判断）
        near = [n for n in bucket if head[:3] in n]
        return suf, (near[:limit] or bucket[:limit])
    return "", []


def _split_caption_tags(text: str) -> list[str]:
    """caption 里按逗号切标签。

    真实数据踩过：早先这里也按空白切，于是 `amiya (arknights)`（它在 caption 里的空格形
    正好就是词典键 `amiya_(arknights)`）被拆成 `amiya` + `(arknights)` 两条"查不到"的
    假标签，报出一屏并不存在的问题标签，而真正的问题标签被埋掉。**caption 的分隔符只有逗号。**
    """
    import re as _re

    return [c.strip() for c in _re.split(r"[,，、;；]+", text or "") if c.strip()]


def _dict_check(cfg, tags: str, limit: int = 0, ds=None) -> int:
    """逐个标签查词典：存在吗 / category / post_count；不存在的给形近候选。

    为什么要它：真实使用里 agent 凭印象补了几个 danbooru 上并不存在的标签
    （`see through`、`fate`、`erect nipples` 这类），只能等 verify --online 才发现。
    补标签之前先查这里，成本是一次词典加载。
    """
    counts: dict[str, int] = {}
    chunks = _split_caption_tags(tags or "")
    source = "命令行"
    if chunks:
        counts = {t: 0 for t in chunks}
    elif ds is not None:
        source = f"数据集 {ds.name} 的全部 caption"
        for f in (ds.images() or ds.raw_images()):
            txt = f.with_suffix(".txt")
            if not txt.exists():
                continue
            for t in _split_caption_tags(txt.read_text(encoding="utf-8", errors="replace")):
                if not t.startswith("@"):
                    counts[t] = counts.get(t, 0) + 1
    wanted = sorted(t for t in counts if not t.startswith("@"))
    if not wanted:
        print("[dict-check] 没有要查的标签：用 --tags 给一批，或 --dataset 让它在 caption 里收集")
        return 0
    td = dicts.load_query(cfg, wanted)

    # 别名表：词典里查不到、但 wash 会归一成现行形的写法（照写也没问题）
    rules = wash.load_rules(ds) if ds is not None else wash.load_rules(None)
    aliases = dict(rules.get("aliases") or {})
    for extra in (rules.get("alias_extra") or []):
        if extra.get("from"):
            aliases.setdefault(extra["from"], extra.get("to"))
    drops = set(rules.get("drop_exact") or [])
    # 评级词（safe/sensitive/explicit/nsfw…）是 Anima 打标器的 rating 值，不是 danbooru 标签，
    # 本来就不在词典里。每次都让用户自己判断「这两个不用管」是纯噪音 —— 内置白名单，
    # 只在报告里单独列一行。
    rating: set[str] = set()
    for t in (rules.get("rating_tags") or []):
        if isinstance(t, str) and t.strip():
            rating.add(t.strip().lower())
            rating.add(wash.lookup_key(t.strip().lower()))

    ok: list[tuple[str, str, int]] = []
    zombie: list[str] = []
    missing: list[str] = []
    rating_hit: list[str] = []
    aliasable: list[tuple[str, str]] = []
    near_cache: dict = {}
    for raw_tag in wanted:
        key = wash.lookup_key(raw_tag)
        rec = td.record(key)
        if rec is None and (key in rating or raw_tag.strip().lower() in rating):
            rating_hit.append(raw_tag)
            continue
        if rec is None:
            tgt = aliases.get(raw_tag) or aliases.get(raw_tag.replace("_", " "))
            if isinstance(tgt, list):
                tgt = " + ".join(str(x) for x in tgt)
            if tgt:
                aliasable.append((raw_tag, str(tgt)))
            elif raw_tag in drops:
                aliasable.append((raw_tag, "会被 drop_exact 丢弃"))
            else:
                # danbooru 官方别名表（`animasl synonyms` 拉的 tag_aliases）：
                # 这是英文历史写法唯一的归一通路，本地 csv 的 other_names 里没有。
                canon, why = dicts.resolve(td, key)
                if why == "alias":
                    aliasable.append((raw_tag, f"{canon}（danbooru 别名）"))
                elif why == "deprecated":
                    zombie.append(raw_tag)
                else:
                    missing.append(raw_tag)
        elif int(rec.get("post_count") or 0) <= 0:
            zombie.append(raw_tag)
        else:
            ok.append((raw_tag, _CATEGORY_NAME.get(int(rec.get("category") or 0),
                                                  str(rec.get("category"))),
                       int(rec.get("post_count") or 0)))

    show = limit or 30
    counts_of = lambda t: f"×{counts[t]} 张" if counts.get(t) else ""  # noqa: E731
    print(f"[dict-check] 查 {len(wanted)} 个标签（{source}；词典 {td.size()} 条）")
    print(f"  存在 {len(ok)}　别名可归一 {len(aliasable)}　词典里没有 {len(missing)}　"
          f"post_count=0（幻觉标签）{len(zombie)}"
          + (f"　评级词（约定保留）{len(rating_hit)}" if rating_hit else ""))
    for name, cat, posts in sorted(ok, key=lambda r: -r[2])[:show]:
        print(f"  ✓ {name:<38} {cat:<10} {posts:>10,} posts")
    if len(ok) > show:
        print(f"  … 另有 {len(ok) - show} 个存在（省略；要看全部就调大 limit）")
    if rating_hit:
        print(f"\n  · 评级词 {len(rating_hit)} 个（Anima 打标器的 rating 值，不是 danbooru 标签，"
              f"约定保留、无需处理）：" + "、".join(sorted(rating_hit)))
    if aliasable:
        print(f"\n  ↪ 词典里没有，但别名表会归一成现行形（可以照写）：")
        for name, tgt in sorted(aliasable, key=lambda kv: -counts.get(kv[0], 0)):
            print(f"      {name:<38}{counts_of(name):<8}→ {tgt}")
    if zombie:
        print(f"\n  ! post_count=0（danbooru 上没有这张图 -> 按指南 §7.7 属幻觉标签，禁止写）：")
        for name in zombie[:20]:
            print(f"      {name:<38}{counts_of(name)}")
    if missing:
        print(f"\n  ! 词典里没有（别写；或者这已经不是现行形）：")
        for name in sorted(missing, key=lambda t: -counts.get(t, 0))[:20]:
            cands = _near_tags(td, name, near_cache)
            line = f"      {name:<38}{counts_of(name):<8}"
            if cands:
                line += "最接近：" + "、".join(
                    f"{c}({td.posts(c):,})" if td.posts(c) else c for c in cands)
            else:
                suf, fam = _family_hint(td, name, near_cache)
                words = [w for w in name.split() if td.record(wash.lookup_key(w))]
                if fam:
                    line += f"同族 {suf} 里的高频真实标签：" + "、".join(
                        f"{c}({td.posts(c):,})" for c in fam)
                elif len(words) >= 2:
                    line += f"整条不存在（但 {'、'.join(words)} 单独存在 —— 像多词标签被拆开了）"
                else:
                    line += "词典里找不到形近项 —— 确认拼写，或先按画面事实换一个真实标签"
            print(line)
    if missing or zombie:
        print("\n  下一步：把存在的那些直接写进 caption；不存在的换成上面的候选，或走 review-list 看图"
              "补一个真实存在的标签（补完用 wash 重洗 + verify 复核）。")
    elif aliasable:
        print(f"  ✓ 没有幻觉标签；上面 {len(aliasable)} 个写法会被别名表归一成现行形。")
    else:
        print(f"  ✓ 全部存在，没有幻觉标签。")
    return 0


def _walk_leaves(node: dict, prefix: str = "") -> list[tuple[str, object]]:
    """Flatten a config tree into (dotted key, leaf value) rows."""
    rows: list[tuple[str, object]] = []
    for key, value in (node or {}).items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            rows.extend(_walk_leaves(value, path + "."))
        else:
            rows.append((path, value))
    return rows


def _origin_of(path: str, layers: dict) -> str:
    """Which layer supplies a dotted key (later layers win)."""
    def has(layer: dict) -> bool:
        node = layer
        for part in path.split("."):
            if not isinstance(node, dict) or part not in node:
                return False
            node = node[part]
        return True

    for name in ("env", "runtime", "bundle"):
        if has(layers[name]):
            return name
    return "defaults"


def _config_report(home: str | None, as_json: bool) -> int:
    layers = cfgmod.layers({"home": home} if home else None)
    paths = {
        "home": layers["merged"].get("home"),
        "bundle_config": str(cfgmod.CONFIG_FILE),
        "runtime_config": str(cfgmod.runtime_config_file()),
        "runtime_dir_exists": cfgmod.runtime_config_file().parent.is_dir(),
        "runtime_config_exists": cfgmod.runtime_config_file().is_file(),
    }
    if as_json:
        print(json.dumps({"paths": paths, "layers": layers}, ensure_ascii=False, indent=2))
        return 0
    print(f"[config] home            {paths['home']}")
    print(f"[config] bundle 层       {paths['bundle_config']}")
    print(f"[config] runtime 层      {paths['runtime_config']}"
          f"{'' if paths['runtime_config_exists'] else '（还没有这个文件，设置页保存时才创建）'}")
    if layers["env"]:
        print(f"[config] 环境覆盖        {', '.join(sorted(layers['env']))}")
    print(f"{'键':<34}{'来源':<10}值")
    for key, value in _walk_leaves(layers["merged"]):
        shown = json.dumps(value, ensure_ascii=False)
        if len(shown) > 72:
            shown = shown[:69] + "..."
        print(f"{key:<34}{_origin_of(key, layers):<10}{shown}")
    return 0


def main(argv: list[str] | None = None) -> int:
    # 中文 Windows 控制台默认 GBK，而进度行里有 ✓/✗/→ 这类 GBK 编码不了的符号：
    # 插件 spawn 时设了 PYTHONIOENCODING=utf-8，手跑 CLI 时没有 ⇒ print 直接抛
    # UnicodeEncodeError，一个符号掀翻整个阶段。保留控制台自己的编码，
    # 只把编不出的字符替换掉。
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError, OSError):
            pass
    args = build_parser().parse_args(argv)
    cmd = args.cmd

    if cmd == "dict":
        cfg = cfgmod.Config.load(home=getattr(args, "home", None))
        td = dicts.load(cfg)
        print(f"[dict] {td.size()} 个标签，别名 {len(td.alias_to_canonical)} 条")
        return 0

    if cmd == "doctor":
        return _doctor(getattr(args, "home", None), proxies=bool(getattr(args, "proxies", False)))

    if cmd == "config":
        return _config_report(getattr(args, "home", None), bool(getattr(args, "json", False)))

    if cmd == "status" and not getattr(args, "dataset", None):
        cfg = cfgmod.Config.load(home=getattr(args, "home", None))
        if getattr(args, "rebuild", False):
            dicts.load(cfg, rebuild=True)
        return _list_datasets(cfg)

    if cmd == "status":
        cfg = cfgmod.Config.load(home=getattr(args, "home", None))
        # 只读：状态命令不能顺手 mkdir 数据集目录（DSH 的 anima_status 会频繁调它）。
        return _status(cfg.dataset(args.dataset), bool(getattr(args, "json", False)),
                       rebuild=bool(getattr(args, "rebuild", False)))

    if cmd == "dict-check" and getattr(args, "tags", ""):
        cfg = cfgmod.Config.load(home=getattr(args, "home", None))
        return _dict_check(cfg, args.tags, getattr(args, "limit", 0), None)
    if cmd == "dict-check" and not getattr(args, "dataset", None):
        cfg = cfgmod.Config.load(home=getattr(args, "home", None))
        return _dict_check(cfg, "", getattr(args, "limit", 0), None)

    if cmd == "synonyms":
        cfg = cfgmod.Config.load(home=getattr(args, "home", None))
        return dicts.cmd_synonyms(cfg, apply=bool(getattr(args, "apply", False)),
                                  refresh=bool(getattr(args, "refresh", False)),
                                  limit=int(getattr(args, "limit", 0) or 0))

    ds = _ds(args)
    # 只读命令（conflicts / dict-check）不创建空目录；其余阶段需要 _pipeline 等落点。
    if cmd not in ("conflicts", "dict-check"):
        ds.ensure_dirs()

    if cmd == "conflicts":
        m = manifest.ensure(ds)
        fn = getattr(wash, "conflict_counts", None)
        if fn is None:
            print("[conflicts] 当前 wash 模块没有 conflict_counts（安装副本与源码版本不一致？）")
            return 1
        fam = fn(ds, work_set=_work_set(args), trigger=args.trigger or m.trigger) or {}
        rows = sorted(((str(k), int(v)) for k, v in fam.items()), key=lambda kv: -kv[1])
        total = sum(v for _, v in rows)
        if args.json:
            print(json.dumps({"total": total, "counts": dict(rows)}, ensure_ascii=False))
        else:
            detail = "、".join(f"{k} {v}" for k, v in rows)
            print(f"[conflicts] 提示 {total} 条" + (f"：{detail}" if rows else "（无）")
                  + "　—— 只是提示，不是硬约束；分级细节见 wash_verify.csv")
        return 0

    if cmd == "dict-check":
        return _dict_check(ds.cfg, getattr(args, "tags", ""), getattr(args, "limit", 0), ds)

    if cmd == "init":
        if args.trigger and any(ch.isspace() for ch in str(args.trigger).strip()):
            print(f"[init] ⚠️ 触发词 {args.trigger!r} 含有空格！训练器按逗号切分后会导致 token 分裂，"
                  f"强烈建议改为下划线形式（如 {str(args.trigger).strip().replace(' ', '_')}）")
        core_trigger = str(args.trigger or "").strip().lstrip("@")
        if 0 < len(core_trigger) <= 3:
            print(f"[init] ⚠️ 触发词 @{core_trigger} 过短（≤3 字符）：Qwen3 的词元长度平滑效应"
                  f"会让短触发词在不同上下文下漂移（调研文档建议中等长度），"
                  f"且发版前应先在 Anima Style Explorer / AnimaDex 查底模是否已有原生 @画师绑定。")
        existing = ds.manifest_file.exists()
        if existing and not (args.force or args.reset):
            print(f"[init] manifest 已存在：{ds.manifest_file}")
            print("       --force 就地更新触发词/类型（阶段记录保留）；--reset 从零重建")
            return 0
        if existing and args.reset:
            # 真·重建会丢阶段记录，所以要求显式二次确认（--reset 已是一次，环境变量兜第二次）
            if not args.yes:
                m_old = manifest.Manifest(ds.manifest_file)
                done = [k for k, v in (m_old.data.get("stages") or {}).items()
                        if (v or {}).get("status") == "done"]
                print(f"[init] --reset 会丢掉全部阶段记录（当前已完成：{', '.join(done) or '无'}）")
                print("       确认请加 --yes，或改用 --force 只更新触发词/类型")
                return 0
            m = manifest.Manifest(ds.manifest_file).create(
                ds.name, trigger=args.trigger, source="manual")
            m.set_cfg("kind", args.kind)
            m.set_stage("init", "done")
            m.save()
            print(f"[init] 已从零重建 -> {ds.manifest_file}\n"
                  f"       触发词 {args.trigger or '(无)'}   类型 {args.kind}")
            return 0
        if existing:                       # --force：就地更新，阶段记录保留
            m = manifest.ensure(ds)
            old_kind = m.cfg("kind")
            old_trigger = m.trigger
            if args.trigger:
                m.data["trigger"] = args.trigger
            m.set_cfg("kind", args.kind)
            m.save()
            print(f"[init] 已就地更新 -> {ds.manifest_file}")
            print(f"       触发词 {old_trigger or '(无)'} -> {args.trigger or '(不变)'}"
                  if args.trigger else f"       触发词 {old_trigger or '(无)'}（不变）")
            print(f"       类型 {old_kind or '(未设)'} -> {args.kind}；阶段记录保留")
            return 0
        m = manifest.Manifest(ds.manifest_file).create(
            ds.name, trigger=args.trigger, source="manual")
        m.set_cfg("kind", args.kind)
        m.set_stage("init", "done")
        m.save()
        print(f"[init] {ds.root}\n       manifest -> {ds.manifest_file}")
        if args.trigger:
            print(f"       触发词 {args.trigger}")
        return 0

    if cmd == "fetch":
        cfg = ds.cfg
        if args.source == "yandere":
            res = fetch.fetch_yandere(cfg, ds, args.tags, limit=args.limit, dry_run=args.dry_run,
                                      families=args.families, take=args.take,
                                      min_id=args.min_id, since=args.since)
        elif args.source == "danbooru":
            res = fetch.fetch_danbooru(cfg, ds, args.tags, limit=args.limit, dry_run=args.dry_run)
        elif args.source == "pawchive":
            res = fetch.fetch_pawchive(cfg, ds, args.creator, service=args.service, limit=args.limit,
                                       dry_run=args.dry_run, cookies_file=args.cookies,
                                       title_filter=args.title_filter,
                                       include_cover=args.include_cover,
                                       archive_mode=args.archive_mode)
        else:
            res = fetch.fetch_exhentai(cfg, ds, args.gallery, limit=args.limit,
                                       dry_run=args.dry_run, cookies_file=args.cookies)
        n = fetch.write_posts(ds, (res or {}).get("rows") or [], dry_run=args.dry_run)
        if n:
            print(f"[fetch] 元数据 {n} 条 -> {ds.pipe_dir / 'raw_posts.jsonl'}"
                  f"（rename 的 post_id/tags、wash 的基础标签都读这里）")
        _mark(ds, "fetch", _applied(args))
        return 0

    if cmd == "import":
        curate.cmd_import(ds, args.src, unpack=not args.no_unpack, move=args.move,
                          dry_run=args.dry_run)
        _mark(ds, "import", _applied(args))
        return 0

    if cmd == "enrich":
        enrich.cmd_enrich(ds, limit=args.limit, apply=args.apply, force=args.force,
                          no_pixiv=args.no_pixiv)
        _mark(ds, "enrich", _applied(args))
        return 0

    if cmd == "dedup":
        curate.cmd_dedup(ds, phash_distance=args.phash_distance, ssim_threshold=args.ssim,
                         apply=args.apply, include_images=args.include_images,
                         work_set=_work_set(args))
        _mark(ds, "dedup", _applied(args))
        return 0

    if cmd == "screen":
        over = {}
        if args.min_short_side:
            over["min_short_side"] = args.min_short_side
        if args.min_bytes:
            over["min_bytes"] = args.min_bytes
        if args.earliest:
            over["earliest_date"] = args.earliest
        curate.cmd_screen(ds, rules=over, apply=args.apply, include_images=args.include_images,
                          work_set=_work_set(args))
        _mark(ds, "screen", _applied(args))
        return 0

    if cmd == "thumbs":
        curate.cmd_thumbs(ds, max_side=args.max_side, include_images=args.include_images,
                          prune=args.prune, work_set=_work_set(args), names=args.names)
        return 0

    if cmd == "text":
        from . import text as textmod
        over = {}
        if args.warn_ratio:
            over["text_warn_ratio"] = args.warn_ratio
        if args.drop_ratio:
            over["text_drop_ratio"] = args.drop_ratio
        if args.patch_small:
            over["patch_min_ratio"] = 0.0002
        if args.thresholds:
            over["thresholds"] = args.thresholds
        textmod.cmd_text(ds, apply=args.apply, rules_over=over, dilate=args.dilate,
                         device=args.device, classes=args.classes, limit=args.limit,
                         detect_only=args.detect_only, inpaint_only=args.inpaint_only,
                         keep_masks=True if args.keep_masks else None,
                         work_set=_work_set(args),
                         masks_tag=args.masks_tag,
                         export_loss_masks=args.export_loss_masks)
        _mark(ds, "text", _applied(args) and not args.detect_only
              and not args.export_loss_masks)
        return 0

    if cmd == "text-rollback":
        from . import text as textmod
        textmod.cmd_text_rollback(ds, names=args.names, apply=args.apply)
        _mark(ds, "text-rollback", _applied(args))
        return 0

    if cmd == "rename":
        curate.cmd_rename(ds, start=args.start, digits=args.digits, apply=args.apply,
                          work_set=_work_set(args))
        _mark(ds, "rename", _applied(args))
        return 0

    if cmd == "autotag":
        autotag.cmd_autotag(
            ds, backend=args.backend, general_thr=args.general_thr,
            character_thr=args.character_thr, rating_thr=args.rating_thr,
            drop_categories=args.drop_categories, only_missing=args.only_missing,
            overwrite=args.overwrite, limit=args.limit, apply=args.apply,
            work_set=_work_set(args),
        )
        _mark(ds, "autotag", _applied(args))
        return 0

    if cmd == "families":
        try:
            from . import families as familiesmod
        except ImportError:
            print("[families] 当前安装副本没有 families 模块（源码落后于安装副本？）")
            return 1
        fn = getattr(familiesmod, "cmd_families", None)
        if fn is None:
            print("[families] families 模块没有 cmd_families（版本不一致）")
            return 1
        fn(ds, apply=args.apply, work_set=_work_set(args),
           phash_distance=args.phash_distance, ssim=args.ssim, corr=args.corr,
           rebuild=args.rebuild, base_repeats=args.base_repeats,
           split_corr=args.split_corr)
        _mark(ds, "families", _applied(args))
        return 0

    if cmd == "wash":
        extra = json.loads(Path(args.rules).read_text(encoding="utf-8")) if args.rules else {}
        extra = dict(extra or {})
        if args.min_tags:
            extra["min_tags"] = args.min_tags
        if args.max_tags:
            extra["max_tags"] = args.max_tags
        if args.drop_rating:
            extra["drop_rating_tags"] = True
        if args.nl_mode:
            extra["keep_natural_language"] = True
            extra["nl_separator"] = "|||"
        wash.cmd_wash(ds, apply=args.apply, trigger=args.trigger, rules_over=extra or None,
                      include_images=not args.no_images, refresh_source=args.refresh_source,
                      work_set=_work_set(args), refresh_booru=args.refresh_booru,
                      drop_marks=args.drop_marks, prefer=args.prefer,
                      keep_snapshots=None if args.keep_snapshots < 0 else args.keep_snapshots)
        _mark(ds, "wash", _applied(args))
        return 0

    if cmd == "review-list":
        wash.cmd_review_list(ds)
        return 0

    if cmd == "apply-review":
        # 触发词走 wash.resolve_trigger（显式参数 > manifest），别再用 rules["trigger"]（永远是空）
        wash.cmd_apply_review(ds, args.payload, apply=args.apply, trigger=args.trigger)
        _mark(ds, "review", _applied(args))
        return 0

    if cmd == "fix-caption":
        wash.cmd_set_caption(ds, args.name, add=args.add, remove=args.remove,
                             set_text=args.set, trigger=args.trigger, apply=args.apply,
                             names=args.names, raw=args.raw)
        _mark(ds, "fix-caption", _applied(args))
        return 0

    if cmd == "verify":
        wash.cmd_verify(ds, online=args.online, sample=args.sample, trigger=args.trigger,
                        work_set=_work_set(args))
        return 0

    if cmd == "exclude":
        curate.cmd_exclude(ds, names=args.names, reason=args.reason, apply=args.apply,
                           undo=args.undo, missing=args.missing, note=args.note,
                           work_set=_work_set(args))
        return 0

    if cmd == "makecfg":
        subdirs = [s.strip() for s in args.subdirs.split(",") if s.strip()] or None
        repeats = {}
        if subdirs:
            clean = []
            for s in subdirs:
                if ":" in s:
                    n, r = s.split(":", 1)
                    repeats[n.strip()] = int(r)
                    clean.append(n.strip())
                else:
                    clean.append(s)
            subdirs = clean
        if getattr(args, "repeats", ""):
            repeats.update(makecfg.parse_repeats_spec(args.repeats))
        m = manifest.ensure(ds)
        trigger = args.trigger or m.trigger
        makecfg.cmd_makecfg(ds, name=args.name or ds.name, trigger=trigger, kind=args.kind,
                            subdirs=subdirs, dim=args.dim or None, lr=args.lr or None,
                            epochs=args.epochs or None, resolution=args.resolution,
                            batch=args.batch, grad_accum=args.grad_accum,
                            repeats=repeats or None, apply=args.apply,
                            dataset_dir=args.dataset_dir or None, force=args.force,
                            dedup_mode=(args.dedup_mode or str(
                                ((ds.cfg.get("dedup") or {}).get("mode") or "fingerprint"))),
                            phash_distance=args.phash_distance,
                            allow_out_of_band=args.allow_out_of_band,
                            keep_backups=None if args.keep_backups < 0 else args.keep_backups,
                            min_bucket_reso=args.min_bucket_reso,
                            max_bucket_reso=args.max_bucket_reso,
                            bucket_reso_steps=args.bucket_reso_steps,
                            shuffle_tags=args.shuffle_tags, nl_mode=args.nl_mode,
                            masked_loss=args.masked_loss, vram_tier=args.vram_tier,
                            alpha=args.alpha, alpha_mode=args.alpha_mode,
                            optimizer=args.optimizer, scheduler=args.scheduler,
                            rf_preset=args.rf_preset, max_steps=args.max_steps,
                            save_every_n_steps=args.save_every_n_steps)
        _mark(ds, "config", _applied(args))
        return 0

    if cmd == "audit":
        res = auditmod.cmd_audit(ds, weights=args.weights or None,
                                 base_model=args.base_model or None,
                                 export_eval_matrix=args.export_eval_matrix)
        _mark(ds, "audit", True, **res)
        return 0

    return 1


def _applied(args) -> bool:
    """这一跑到底写盘了没有。

    两类子命令的开关语义相反：fetch/import 默认真下载/真导入，用 --dry-run 退出；
    其余阶段默认只出报告，要 --apply 才写盘。dry-run 跑完绝不能把阶段标成 done，
    否则 status 会撒谎，agent 会跳过 apply。
    """
    if hasattr(args, "dry_run"):
        return not args.dry_run
    return bool(getattr(args, "apply", False))


def _work_set(args) -> list[str] | None:
    """--work-set 的解析：逗号分隔的图桶名 → list；没给就 None（各阶段自动发现）。"""
    raw = str(getattr(args, "work_set", "") or "").strip()
    if not raw:
        return None
    return [x.strip() for x in re.split(r"[,，]", raw) if x.strip()]


def _mark(ds, stage: str, applied: bool = True, **info) -> None:
    """applied=False 时只记 `preview`（跑过一遍、没写盘），不声称完成。"""
    m = manifest.ensure(ds)
    m.set_stage(stage, "done" if applied else "preview", **info)
    m.save()


def _proxy_matrix(cfg, url: str = "https://danbooru.donmai.us/posts.json?limit=1",
                  timeout: float = 8.0) -> int:
    """C3：同一个 URL 分别用 python-requests 与 curl 打一遍每个代理候选。

    为什么要矩阵：真实使用里踩到的正是「curl + 7897 能用、python requests + 7897 超时、
    7890 不可用、socks5 在 requests 侧缺依赖但 curl 原生支持」——只看一行"代理候选"看不出来。
    """
    import requests

    cands = [p for p in (cfg.get("proxy_candidates") or [""])]
    if "" not in cands:
        cands.insert(0, "")
    label = {p: ("直连" if not p else p) for p in cands}
    print(f"  代理矩阵        目标 {url}")
    print(f"  {'候选':<34}{'requests':<24}curl")
    for cand in cands:
        # --- requests ---
        rq = "?"
        try:
            proxies = {"http": cand, "https": cand} if cand else None
            r = requests.get(url, proxies=proxies, timeout=timeout, verify=True)
            note = "（Cloudflare 挑战页）" if r.status_code in (403, 503) else ""
            rq = f"HTTP {r.status_code}{note}"
        except Exception as exc:
            name = type(exc).__name__
            if "InvalidSchema" in name:
                rq = "✗ socks5 需 pysocks"
            elif "ProxyError" in name:
                rq = "✗ ProxyError"
            elif "Timeout" in name:
                rq = "✗ 超时"
            else:
                rq = f"✗ {name}"
        # --- curl ---
        cu = "✗ 无 curl"
        if net.curl_available():
            code = net.curl_status(cand, url, timeout=timeout)
            cu = f"HTTP {code}" if code else "✗ 失败"
        print(f"  {label[cand]:<34}{rq:<24}{cu}")
    print("        用法：requests 走通的那档会被自动选中；它挂了才由 curl 兜底重放。")
    print("        socks5 只在 curl 侧可用（requests 需要 pysocks；curl 原生支持）。")
    return 0


def _ml_hint(ml_py: str, stderr: str) -> None:
    """ML 解释器缺依赖时给可执行的修法 —— 直接贴 traceback 头等于没说。"""
    lines = [l for l in stderr.strip().splitlines() if l.strip()]
    last = lines[-1] if lines else "(没有输出)"
    venv = cfgmod.runtime_dir() / "venv"
    print(f"  ML 依赖         失败 {last[:150]}")
    print("                  「文字检测与修补」阶段会起不来。修法（任选）：")
    if "No module named 'rfdetr'" in last:
        print(f"                    1) 已有能 import rfdetr 的 venv：整个目录搬到 {venv}，")
        print("                       或把设置项 ml_python 指过去")
        print(f"                    2) 新建：uv venv --python <带 torch 的解释器> {venv}")
        print(f"                       再往 {venv / 'Lib' / 'site-packages' / '_ref.pth'} 写一行")
        print("                       <那个解释器的 Lib/site-packages 绝对路径>（这样 torch 复用现成的）")
        print(f"                       再 uv pip install --python {venv / 'Scripts' / 'python.exe'} rfdetr supervision")
    elif "No module named 'torch'" in last:
        print("                    该解释器里没有 torch：把设置项 ml_python 指向带 torch 的")
        print(f"                    `.animasl/venv`（推荐 {venv}），或任意已装 torch 的解释器。")
    else:
        print("                    把设置项 ml_python 指向带 torch+rfdetr 的解释器，见 README「ML 依赖」。")


EXTERNAL_SKILLS = ("anima-style-lora-caption", "anima-lora-config")


def _skill_roots(cfg=None) -> list[Path]:
    """DSH 会扫描的本地 skill 根目录（按优先级去重，doctor 只读）。"""
    roots: list[Path] = []
    explicit = os.environ.get("ANIMASL_SKILLS_DIR")
    if explicit:
        roots.append(Path(explicit).expanduser())
    dsh_home = Path(os.environ.get("DSH_HOME") or (Path.home() / ".dsh")).expanduser()
    roots.append(dsh_home / "skills-anima-lora")     # cordis.patch.yml 的默认 customSkillDirs
    roots.append(dsh_home / "skills")                # skill-filesystem 的用户根
    roots.append(Path.home() / ".agents" / "skills")
    roots.append(cfgmod.BUNDLE_ROOT / "skills")      # 随包提供的 3 个 skill
    bases = [Path.cwd()]
    if cfg is not None:
        bases.append(Path(cfg.home))
    for base in bases:
        roots.append(base / ".dsh" / "skills")
        roots.append(base / ".agents" / "skills")
    seen: set[str] = set()
    out: list[Path] = []
    for root in roots:
        try:
            key = str(root.resolve())
        except Exception:
            key = str(root)
        if key in seen:
            continue
        seen.add(key)
        out.append(root)
    return out


def _external_skill_status(cfg=None, roots: list[Path] | None = None
                           ) -> list[tuple[str, Path | None]]:
    """外部 skill 是否装好：返回 [(name, SKILL.md 路径或 None)]。"""
    search = roots if roots is not None else _skill_roots(cfg)
    found: list[tuple[str, Path | None]] = []
    for name in EXTERNAL_SKILLS:
        hit = None
        for root in search:
            candidate = Path(root) / name / "SKILL.md"
            if candidate.is_file():
                hit = candidate
                break
        found.append((name, hit))
    return found


def _external_skill_report(cfg=None) -> list[str]:
    """doctor 的「外部 Skill」段（拆出来是为了离线断言输出形态）。"""
    lines = ["  外部 Skill      DSH 会从项目 .dsh/skills、用户 skills 与 customSkillDirs 查找"]
    missing = []
    for name, hit in _external_skill_status(cfg):
        if hit is not None:
            lines.append(f"    {name:<28} OK   {hit}")
        else:
            missing.append(name)
            lines.append(f"    {name:<28} 缺失")
    if missing:
        lines.append(f"    ⚠️ 缺 {len(missing)}/{len(EXTERNAL_SKILLS)} 个外部 skill："
                     "从对应插件/仓库安装到 $DSH_HOME/skills 或 ~/.agents/skills；"
                     "也可用 ANIMASL_SKILLS_DIR 指向包含这些目录的路径（本包自带的 3 个 skill 用 "
                     "`npm run install:skills` 安装）")
    return lines


def _probe_platform_machine(py: str, timeout: float = 5.0) -> tuple[bool, str]:
    """Fast check for Windows Python 3.13 WMI/CIM hang in `platform.machine()` (mikaze #2)."""
    try:
        out = subprocess.run(
            [py, "-c", "import platform; print(platform.machine())"],
            capture_output=True, text=True, timeout=timeout,
            encoding="utf-8", errors="replace",
        )
        line = (out.stdout or "").strip().splitlines()
        if out.returncode == 0 and line:
            return True, line[-1]
        return False, (out.stderr or f"exit {out.returncode}").strip()[:120]
    except subprocess.TimeoutExpired:
        return False, f"TIMEOUT>{timeout:g}s"
    except Exception as exc:
        return False, str(exc)[:120]


def _doctor_home_check(cfg) -> list[str]:
    """Red-flag check when `home/datasets` has 0 datasets (mikaze #1)."""
    ds_root = Path(cfg.datasets_dir)
    if not ds_root.is_dir():
        return [
            f"  ⚠️ home 警告     {ds_root} 目录不存在（datasets=0）！",
            f"                  当前 home={cfg.home}，可能是未设 ANIMASL_HOME 落到了用户目录。",
            "                  修法：在 cordis.patch.yml 的 dsh-anima-style-lora.config.home 改为你的数据盘路径"
            "（如 E:/LoRA_Train），或设环境变量 ANIMASL_HOME。",
        ]
    ds_dirs = [p for p in ds_root.iterdir() if p.is_dir() and not p.name.startswith(("_", "."))]
    if not ds_dirs:
        return [
            f"  ⚠️ home 警告     {ds_root} 下 datasets 数为 0！",
            f"                  当前 home={cfg.home}，若你的数据在 E:/LoRA_Train，请在 cordis.patch.yml "
            "配置 config.home 或设置环境变量 ANIMASL_HOME。",
        ]
    return []


def _doctor_empty_venv_check(cfg) -> list[str]:
    """Detect the empty `.venv` trap (`uv run --no-sync` creating a bare venv)."""
    lines: list[str] = []
    checks: list[tuple[str, Path]] = [
        ("runtime venv", cfgmod.runtime_dir() / "venv" / "Scripts" / "python.exe"),
    ]
    legacy_dir = str(cfg.get("anima_lora_dir") or "").strip()
    if legacy_dir:
        checks.insert(0, ("anima_lora/.venv（遗留）",
                          Path(legacy_dir) / ".venv" / "Scripts" / "python.exe"))
    for label, venv_py in checks:
        if venv_py.is_file() and not cfgmod.venv_has_package(str(venv_py), "torch") \
                and not cfgmod.venv_has_package(str(venv_py), "requests"):
            lines.append(
                f"  ⚠️ 空 venv 陷阱  检测到 {label}（{venv_py}）几乎为空（无 torch/requests/.pth）——"
                "常见于 `uv run --no-sync` 误建；请删除空 .venv 或写入 .pth 指向实际 site-packages"
            )
    return lines


def _doctor(home: str | None = None, proxies: bool = False) -> int:
    cfg = cfgmod.Config.load(home=home)
    print(f"animasl {__import__('animasl').__version__}")
    print(f"  home            {cfg.home}")
    for line in _doctor_home_check(cfg):
        print(line)
    print(f"  bundle          {cfgmod.BUNDLE_ROOT}")
    print(f"  runtime         {cfgmod.runtime_dir()}")
    print(f"  数据集用 python  {cfgmod.find_python(cfg)}")
    ml_py = cfgmod.find_ml_python(cfg)
    print(f"  ML python       {ml_py}")
    for line in _doctor_empty_venv_check(cfg):
        print(line)
    for key, path in (("trainer", Path(cfg.trainer_dir) / "anima_train_network.py"),
                      ("koharu", Path(cfg.koharu_dir)),
                      ("tag dict", Path(cfg.tag_dict)),
                      ("danbooru general", Path(cfg.danbooru_general))):
        print(f"  {key:<15} {'OK ' if Path(path).exists() else '缺失'} {path}")
    models = Path(cfg.models_dir)
    print(f"  {'models':<15} {'OK ' if models.is_dir() else '缺失'} {models}")
    for label, rel in (
        ("DiT 底模", "diffusion_models/anima-base-v1.0.safetensors"),
        ("Qwen3 编码器", "text_encoders/qwen_3_06b_base.safetensors"),
        ("VAE", "vae/qwen_image_vae.safetensors"),
    ):
        p = models / rel
        print(f"  {label:<15} {'OK ' if p.exists() else '缺失'} {p}")
    tagger_dir = models / "taggers" / "pixai-tagger-v1.0"
    print(f"  {'PixAI 打标器':<11} {'OK ' if tagger_dir.is_dir() else '缺失（autotag 需要；可手动下载）'} {tagger_dir}")
    if not models.is_dir():
        legacy_dir = str(cfg.get("anima_lora_dir") or "").strip()
        if legacy_dir:
            legacy_models = Path(legacy_dir) / "models"
            if legacy_models.is_dir():
                print(f"                  ⚠️ 检测到旧目录 {legacy_models}；运行 scripts/migrate-models.ps1 迁移，"
                      f"或把设置项 models_dir 指过去。")
    for which, label in (("layout", "rfdetr 文字检测"), ("inpaint", "lama 修补")):
        model = cfgmod.find_model(cfg, which)
        print(f"  {label:<13} {'OK ' if model else '缺失'} {model or ''}")
    wmi_ok, wmi_info = _probe_platform_machine(ml_py, timeout=5.0)
    if not wmi_ok and wmi_info.startswith("TIMEOUT"):
        print(f"  ⚠️ WMI 卡死告警  {ml_py} 的 platform.machine() 超时（{wmi_info}）！")
        print("                  这不是显卡/驱动问题：Python 3.13 在 Windows 上经 WMI/CIM 查架构，"
              "会导致 import torch 无限挂起。")
        print("                  修法：textdet.py/inpaint.py 已内置绕过；如需全局修复，"
              "可在该 venv 的 Lib/site-packages/sitecustomize.py 中覆写 platform.machine() 返回 'AMD64'。")
    else:
        if wmi_ok:
            print(f"  platform 探测   OK  {wmi_info}")
        code = ("import torch, rfdetr;"
                "from importlib.metadata import version;"
                "print(torch.__version__, torch.cuda.is_available(), version('rfdetr'))")
        try:
            out = subprocess.run([ml_py, "-c", code], capture_output=True, text=True, timeout=180,
                                 encoding="utf-8", errors="replace")
            ok = [l for l in (out.stdout or "").strip().splitlines() if l.strip()]
            if ok:
                print(f"  ML 依赖         {ok[-1]}")
            else:
                _ml_hint(ml_py, out.stderr or "")
        except Exception as exc:
            print(f"  ML 依赖         探测失败 {exc}")
    cands = cfg.get("proxy_candidates") or [""]
    print(f"  代理候选        直连 + {', '.join(cands[1:])}")
    print(f"  curl 兜底       {'可用 ' + net.CURL_BIN if net.curl_available() else '不可用（装 curl 或设 ANIMASL_CURL）'}"
          f"  UA={net.CURL_UA}")
    reachable_proxies: list[str] = []
    for host in ("pawchive.pw", "yande.re", "danbooru.donmai.us"):
        url = f"https://{host}/"
        try:
            s = net.session(cfg, url, {})
            r = s.get(url, timeout=12)
            via = net.proxy_label()
            if via and via not in ("直连", "(未探测)") and via not in reachable_proxies:
                reachable_proxies.append(via)
            extra = "（Cloudflare 挑战页，不算 API 不可用）" if net.looks_like_challenge(
                r.status_code, r.text) else ""
            print(f"  {host:<20} HTTP {r.status_code}  via {via}{extra}")
        except Exception as exc:
            print(f"  {host:<20} 不可达  {type(exc).__name__}: {str(exc)[:70]}")
    print(f"  可用代理汇总    {', '.join(reachable_proxies) if reachable_proxies else '（本次探测均直连或未命中代理；如代理端口改了请调 proxy_candidates）'}")
    print("  各源 UA 要求    pawchive/n1/n2/file: 需代理 + 自报非浏览器 UA（浏览器 UA 会 403）；"
          "danbooru: 需代理 + curl 兜底且禁止浏览器 UA；yande.re: 直连/代理常规 UA；exhentai: 需代理 + 登录 cookies")
    if proxies:
        _proxy_matrix(cfg)
    try:
        td = dicts.load(cfg)
        # A4：不只报「OK」，还报**生成日期 / 落后多少天**——旧版只显示「词典 OK」，
        # 真实使用里本地 tags.json 停在 9 月、缺 8132 条却毫无提示。
        extra = ""
        raw_dict = str(cfg.get("tag_dict") or "").strip()
        src = Path(raw_dict) if raw_dict else None
        if src is not None and src.is_file():
            mtime = src.stat().st_mtime
            age = int((time.time() - mtime) // 86400)
            extra = (f"；源 {src.name} 更新于 "
                     f"{time.strftime('%Y-%m-%d', time.localtime(mtime))}（{age} 天前）")
            if age > _DICT_STALE_DAYS:
                extra += (f"  ⚠️ 已 {age} 天未更新：danbooru 每月新增上千标签，"
                          "建议 git pull 词典仓库后重建 tags.json")
        print(f"  词典            {td.size()} 个标签{extra}")
    except Exception as exc:
        print(f"  词典            加载失败 {exc}")

    # 各图源的账号：yande.re 完全不需要；danbooru 只有多标签查询需要；pawchive 公开接口不需要
    # （受限帖要 cookie）；exhentai 必须有登录态。这里只报告"有没有配、配在哪一层"，
    # 不打印密钥本身。取值顺序与运行期一致：设置页写的配置层 > 环境变量。
    login, key = net.danbooru_auth(cfg)
    if login and key:
        src = "设置页" if str(cfg.get("danbooru_login") or "").strip() else "环境变量"
        print(f"  凭据 danbooru    OK  {src}：{login[:2]}*** + API key（多标签查询可用）")
    else:
        print("  凭据 danbooru    未配置：匿名只能单标签且限速极严；多标签要在 danbooru 个人设置页"
              "拿 API key，填进设置页或设 DANBOORU_LOGIN + DANBOORU_API_KEY")

    ck = str(cfg.get("cookies_file") or "")
    jar_domains: dict[str, int] = {}
    if ck and Path(ck).is_file():
        try:
            jar = net.load_cookie_jar(ck)
            for c in jar:
                jar_domains[(c.domain or "(空)")] = jar_domains.get((c.domain or "(空)"), 0) + 1
        except Exception:
            jar_domains = {}

    exh_cfg = [k for k in ("exhentai_member_id", "exhentai_pass_hash", "exhentai_igneous")
               if str(cfg.get(k) or "").strip()]
    exh_env = [k for k in ("EXHENTAI_MEMBER_ID", "EXHENTAI_PASS_HASH", "EXHENTAI_IGNEOUS")
               if os.environ.get(k)]
    if exh_cfg:
        print(f"  凭据 exhentai    OK  设置页：{len(exh_cfg)}/3 项（ipb_member_id / ipb_pass_hash / igneous）")
    elif exh_env:
        print(f"  凭据 exhentai    OK  环境变量：{', '.join(exh_env)}")
    elif any("exhentai" in d for d in jar_domains):
        print(f"  凭据 exhentai    OK  cookies.txt（{sum(v for k, v in jar_domains.items() if 'exhentai' in k)} 条 .exhentai.org）")
    else:
        print("  凭据 exhentai    未配置（exhentai 必须登录态：设置页填三项 / cookies.txt / EXHENTAI_* 环境变量）")

    if ck and Path(ck).is_file():
        st = Path(ck).stat()
        domains = "、".join(f"{d}×{n}" for d, n in sorted(jar_domains.items())) or "解析不到 cookie 行"
        print(f"  凭据 cookies     OK  {ck}（{st.st_size} B，"
              f"{time.strftime('%Y-%m-%d', time.localtime(st.st_mtime))}；{domains}）")
    elif ck:
        print(f"  凭据 cookies     路径不存在 {ck}")
    else:
        print("  凭据 cookies     未配置（pawchive 公开接口不需要；受限帖 / exhentai 需要；"
              "设置页填 cookies_file，或用 fetch 的 cookies= 临时指定 Netscape cookies.txt）")

    # A5：根目录散图对工具隐形（mignon 复盘：196 张成品躺在根下、status 报 images=0、
    # makecfg 直接「没有找到任何图片」）。doctor 里直接报「桶结构 + 根目录散图」，
    # 开工前就能发现，而不是等 makecfg 崩。
    ds_root = Path(cfg.datasets_dir)
    if ds_root.is_dir():
        print("  数据集          桶结构 / 根目录散图")
        seen_ds = False
        for entry in sorted(ds_root.iterdir(), key=lambda p: p.name):
            if not entry.is_dir() or entry.name.startswith(("_", ".")):
                continue
            d = cfgmod.Dataset(entry.name, cfg)
            if not d.exists():
                continue
            seen_ds = True
            counts = d.bucket_counts()
            desc = "、".join(f"{name} {n}" for name, n in counts.items()) or "（无图桶）"
            strays = d.stray_images()
            tail = ""
            if strays:
                tail = (f"  ⚠️ 根目录散图 {len(strays)} 张未识别"
                        "（mv 进图桶，或直接跑 rename 自动并入 images/）")
            print(f"    {entry.name:<16} {desc}{tail}")
        if not seen_ds:
            print("    （还没有已 init 的数据集）")

    # WO-10：persona 路由的外部 skill 不在本仓库里（本包只带 pipeline/source/curate
    # 三个）。缺了它们，「补标 / 自动打标 / 训练配置」这几步会悄悄没有可用流程，
    # 所以 doctor 明确报出每个 skill 是否装好、装在哪个根目录下。
    for line in _external_skill_report(cfg):
        print(line)
    return 0



if __name__ == "__main__":
    raise SystemExit(main())
