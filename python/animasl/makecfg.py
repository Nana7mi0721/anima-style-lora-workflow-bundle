"""Training-config generator -- the three-file set for Anima-Standalone-Trainer.

  train_configs/<name>/<name>_lora_stage1.toml   trainer config
  train_configs/<name>/dataset_<name>.toml       dataset config
  train_configs/<name>/train_<name>.bat          launcher
  train_configs/<name>/rationale.md              why these numbers

The decision tables come from the user's own guides
(`Anima_LoRA_调参指南.md` and the `anima-lora-config` skill):
rank by effective image count, rank<->LR coupling, repeats by data size,
epochs from the target exposure, save interval from the step count.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from pathlib import Path

from . import curate, dicts, state, wash

# 「这一代是什么时候生成的」是元数据，不是配置内容。比对「内容有没有变」时先把它抹掉，
# 否则光是时间戳往前走一秒，就会让每个文件都算"变了" —— 反复跑 makecfg 白堆备份
# （真实使用里 6 次 = 30 个 .bak，其中 toml/bat 0 行不同）。
_STAMP_RX = re.compile(r"\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}:\d{2}")


def _no_stamp(text: str) -> str:
    """抹掉生成时间，用于「内容是否真的变了」的比对。"""
    return _STAMP_RX.sub("<生成时间>", text)

KINDS = {
    # Anima Base v1.0 收敛极快：社区/官方复盘建议画风 LoRA 从 2e-5 起步，
    # 出现画风外溢再降到 1e-5。旧表 5e-5~1e-4 对 8GB 小数据集过猛，容易吃画师串。
    "style": {"name": "画师风格", "rank_band": {16: (2e-5, 1.5e-4), 32: (1e-5, 1e-4),
                                                64: (1e-5, 8e-5)},
              "lr": 2e-5, "lr_high": 2e-5, "exposure": (10, 30)},
    "character": {"name": "人物/角色", "rank_band": {8: (8e-5, 1.5e-4), 16: (8e-5, 1.5e-4),
                                                     32: (5e-5, 1e-4), 64: (3e-5, 8e-5)},
                  "lr": 1e-4, "lr_high": 1e-4, "exposure": (10, 25)},
    "object": {"name": "物体/概念", "rank_band": {16: (8e-5, 1.5e-4), 32: (5e-5, 1e-4)},
               "lr": 1e-4, "lr_high": 1e-4, "exposure": (10, 25)},
    "scene": {"name": "场景", "rank_band": {32: (5e-5, 1e-4), 64: (3e-5, 8e-5)},
              "lr": 5e-5, "lr_high": 8e-5, "exposure": (10, 30)},
    "clothing": {"name": "服装", "rank_band": {16: (8e-5, 1.5e-4), 32: (5e-5, 1e-4)},
                 "lr": 7e-5, "lr_high": 7e-5, "exposure": (10, 25)},
}

# 无触发词保护切片：这些桶只做内容/构图保护，不学触发词，训练权重固定 1 次。
PROTECT_BUCKET_NAMES = frozenset({"protect", "protect_slice", "reg", "regularization"})


def rank_for(kind: str, count: int) -> int:
    if kind in ("style", "scene"):
        if count < 30:
            return 16
        if count < 200:
            return 32
        return 32
    if count < 100:
        return 16
    return 32


def repeats_for(count: int) -> int:
    if count < 20:
        return 6
    if count < 50:
        return 3
    if count < 100:
        return 2
    return 1


def _fingerprint(p: Path) -> tuple:
    """(大小, 前 256KB 的 md5)：够用来认出硬链接/副本，又不至于把 1000 张图算一分钟。"""
    h = hashlib.md5()
    with open(p, "rb") as fh:
        h.update(fh.read(262144))
    return (p.stat().st_size, h.hexdigest())


def dedupe_subsets(subsets: list[dict], verbose: bool = True,
                   mode: str = "fingerprint", phash_distance: int = 4) -> list[dict]:
    """跨桶去重，mode 决定「什么算同一张」：

    - `fingerprint`（默认）：(大小, 前 256KB md5)。认硬链接/副本，对差分图安全
      （差分图任何一块像素不同、大小也不同），但对「同一张图的不同编码/重存」完全无效。
    - `content`：感知哈希，hamming <= phash_distance 判同。认得出不同编码，代价是每张图
      多开一次 PIL —— 几百张仍然是一两秒的事。
    - `none`：只数文件，不做跨桶去重。

    复盘痛点 5：上一次真实使用里 `images/` 与 `clean/`+`watermark/` 指向同一批图（硬链接），
    makecfg 把 142 张数成 284 张 ⇒ repeats/epochs/steps 全错。这里按内容去重，
    整桶都是副本的直接跳过（并在输出里说清楚）。"""
    mode = mode if mode in ("fingerprint", "content", "none") else "fingerprint"
    seen: dict[tuple, str] = {}
    seen_ph: list[tuple[int, str]] = []
    kept: list[dict] = []
    for s in subsets:
        path = s.get("path")
        uniq = dup = 0
        if path is not None and Path(path).exists():
            for f in sorted(Path(path).iterdir()):
                if not f.is_file() or f.suffix.lower() not in curate.IMG_EXTS:
                    continue
                if mode == "none":
                    uniq += 1
                    continue
                owner = None
                if mode == "content":
                    ph = curate._phash(f)
                    if ph is not None:
                        for old_ph, old_owner in seen_ph:
                            if curate._hamming(old_ph, ph) <= phash_distance:
                                owner = old_owner
                                break
                    if owner is None:
                        if ph is not None:
                            seen_ph.append((ph, s["name"]))
                        uniq += 1
                    else:
                        dup += 1
                        if verbose:
                            print(f"[makecfg] ! {s['name']}/{f.name} 与 {owner} 里的图是同一张"
                                  f"（内容近似，可能是不同编码/重存）——只算一次")
                    continue
                fp = _fingerprint(f)
                owner = seen.get(fp)
                if owner is None:
                    seen[fp] = s["name"]
                    uniq += 1
                else:
                    dup += 1
                    if verbose:
                        print(f"[makecfg] ! {s['name']}/{f.name} 与 {owner} 里的图内容相同"
                              f"（硬链接/副本）——只算一次")
        s = dict(s, count=uniq, dup=dup)
        if dup and not uniq:
            if verbose:
                print(f"[makecfg] ! 图桶 {s['name']} 整桶都是别的桶的副本，本次**跳过**"
                      f"（想同时训练两个版本就改文件名，别用硬链接）")
            continue
        kept.append(s)
    return kept


def collect_subsets(ds, subdirs: list[str] | None, base: Path | None = None,
                    dedup_mode: str = "fingerprint",
                    phash_distance: int = 4) -> list[dict]:
    """[{name, path, count}] -- only directories that actually exist and hold images."""
    base = base or ds.root
    if subdirs:
        out = []
        for spec in subdirs:
            name = spec.split(":")[0]
            path = base / name
            out.append({"name": name, "path": path,
                        "count": len([p for p in path.iterdir()
                                      if p.suffix.lower() in curate.IMG_EXTS])
                        if path.exists() else 0})
        return out
    out = []
    for p in sorted(base.iterdir()) if base.exists() else []:
        # 00_raw 是下载暂存区（`rename` 会把图搬进图桶），两边都数会凭空翻倍。
        # 图桶统一走 ds.bucket_dirs()：跳过 `_`/`.` 前缀、thumbs、masks，且要求真的含图。
        if p.is_dir() and not p.name.startswith(("_", ".")) and \
                p.name not in ("meta", "00_raw", "masks_loss"):
            n = len([f for f in p.iterdir() if f.suffix.lower() in curate.IMG_EXTS])
            if n:
                out.append({"name": p.name, "path": p, "count": n})
    if len(out) > 1 and dedup_mode != "none":
        out = dedupe_subsets(out, mode=dedup_mode, phash_distance=phash_distance)
    return out


_DIFF_BUCKET_RX = re.compile(r"^diff(\d+)(?:[a-zA-Z_-][a-zA-Z0-9_-]*)?$")


def _diff_k(name: str) -> int | None:
    """识别 diff<k> 或 diff<k><后缀>（如 diff1b / diff2_clean），返回 k；不是则返回 None。"""
    m = _DIFF_BUCKET_RX.fullmatch(str(name or "").strip())
    if not m:
        return None
    k = int(m.group(1))
    return k if k > 0 else None


def parse_repeats_spec(spec: str) -> dict[str, int]:
    """解析 `diff1:4,diff2:3` 或 `diff1=4,diff2=3` 为 `{bucket: repeats}`。"""
    out: dict[str, int] = {}
    for chunk in re.split(r"[,，]+", str(spec or "").strip()):
        chunk = chunk.strip()
        if not chunk:
            continue
        sep = ":" if ":" in chunk else ("=" if "=" in chunk else "")
        if not sep:
            raise SystemExit(
                f"[makecfg] --repeats 格式错误：{chunk!r}（需要 桶名:次数，如 diff1:4,diff2:3）"
            )
        name, val = chunk.split(sep, 1)
        name = name.strip()
        try:
            rep = int(val.strip())
        except ValueError as exc:
            raise SystemExit(
                f"[makecfg] --repeats 的次数必须是整数：{chunk!r}"
            ) from exc
        if not name or rep < 1:
            raise SystemExit(
                f"[makecfg] --repeats 桶名不能为空且次数必须 >= 1：{chunk!r}"
            )
        out[name] = rep
    return out


def plan(ds, subsets: list[dict], kind: str = "style", trigger: str = "",
         dim: int | None = None, lr: float | None = None, epochs: int | None = None,
         resolution: int = 1280, batch: int = 1, grad_accum: int = 1,
         repeats: dict[str, int] | None = None,
         allow_out_of_band: bool = False,
         min_bucket_reso: int = 640, max_bucket_reso: int = 0,
         bucket_reso_steps: int = 64,
         shuffle_tags: bool = False, nl_mode: bool = False,
         masked_loss: bool = False) -> dict:
    kind = kind if kind in KINDS else "style"
    k = KINDS[kind]
    total = sum(s["count"] for s in subsets)
    if total == 0:
        raise SystemExit("[makecfg] 没有找到任何图片，先跑 rename/wash")

    min_bres = int(min_bucket_reso or 640)
    max_bres = int(max_bucket_reso or resolution)
    step_bres = int(bucket_reso_steps or 64)
    if min_bres <= 0 or max_bres <= 0 or step_bres <= 0 or min_bres > max_bres:
        raise SystemExit(
            f"[makecfg] bucket 分辨率参数非法：min={min_bres}, max={max_bres}, steps={step_bres}"
        )

    rk = dim or rank_for(kind, total)
    # per-subset repeats: differentiated weighting when several folders are used
    reps: dict[str, int] = {}
    auto_repeats_note = ""
    if repeats:
        reps = {k2: int(v) for k2, v in repeats.items()}
    elif len(subsets) == 1:
        reps[subsets[0]["name"]] = repeats_for(total)
    else:
        diff_ks = {s["name"]: _diff_k(s["name"]) for s in subsets}
        if all(v is not None for v in diff_ks.values()):
            # kanzarin B2：桶名全是 diff<k>（或 diff<k>b）时不存在 "core" 桶概念，
            # 绝不能把 subsets[-1]（如 diff5）按 core 抬到 ×8 —— 直接按 1/√k 权重算。
            max_k = max(int(v) for v in diff_ks.values() if v is not None)
            base = repeats_for(total)
            if max_k >= 2 and base < 2:
                base = min(8, max(4, math.ceil(math.sqrt(max_k))))
            for s in subsets:
                kv = int(diff_ks[s["name"]] or 1)
                reps[s["name"]] = max(1, int(round(base / math.sqrt(kv))))
            auto_repeats_note = (
                f"diff* 差分桶按 1/√k 公式自动推算 repeats（base={base}，未启用 core 桶放大）；"
                f"如需精确指定请传 --repeats 或 --subdirs name:repeats"
            )
        else:
            base = repeats_for(total)
            core = next((s["name"] for s in subsets
                         if s["name"].lower() in ("core", "latest", "before")), subsets[-1]["name"])
            for s in subsets:
                reps[s["name"]] = base if s["name"] == core else 1
            # balance: core x repeat close to the largest other product, never below 1
            biggest_other = max([s["count"] for s in subsets if s["name"] != core] or [0])
            core_count = max([s["count"] for s in subsets if s["name"] == core] or [1])
            if biggest_other > core_count * reps[core]:
                reps[core] = min(8, math.ceil(biggest_other / max(core_count, 1)))
    # 保护切片永远只过 1 遍：它的作用是防止底模遗忘，不是学画风。
    try:
        protect_names = {str(x).strip().lower()
                         for x in (wash.load_rules(ds).get("protect_buckets") or ())}
    except Exception:
        protect_names = set()
    protect_names = protect_names or set(PROTECT_BUCKET_NAMES)
    for s in subsets:
        if s["name"].lower() in protect_names:
            reps[s["name"]] = 1

    per_epoch = sum(s["count"] * reps.get(s["name"], 1) for s in subsets) / max(batch * grad_accum, 1)
    exposure = sum(k["exposure"]) / 2
    total_steps = exposure * total / max(batch * grad_accum, 1)
    # epochs：自动推导时取偶，让 save_every_n_epochs 正好落在某个 epoch 上；显式给的值
    # 一律照用 —— 但「为了对齐调过」必须说出来（真实使用里 3 被静默改成 4，用户以为没传进去）。
    ep_note = ""
    auto_ep = epochs is None
    ep = epochs if epochs is not None else max(2, int(round(total_steps / max(per_epoch, 1))))
    if auto_ep and ep % 2:
        ep_note = f"epochs 自动推导 {ep} -> {ep + 1}（取偶，让 save_every_n_epochs 对齐）"
        ep += 1

    save_target = 300 if total_steps < 2000 else 500
    save_every = max(1, min(ep, int(round(save_target / max(per_epoch, 1)))))
    # 间隔必须整除 epochs：3 epoch 每 2 存一次，最后一个 checkpoint 永远不会出现。
    # 宁可降到 1，也不要静默少存一个。
    if save_every > 1 and ep % save_every:
        aligned = max([d for d in range(1, save_every + 1) if ep % d == 0] or [1])
        note2 = f"save_every_n_epochs {save_every} -> {aligned}（必须整除 epochs {ep}）"
        ep_note = f"{ep_note}；{note2}" if ep_note else note2
        save_every = aligned

    lr_use = lr or (k["lr_high"] if total >= 100 else k["lr"])
    band = k["rank_band"].get(rk)
    warn = ""
    if band:
        lo, hi = band
        if not (lo <= lr_use <= hi):
            # 真实使用里这条被静默收紧成区间下限（5e-05 -> 8e-05），用户根本没看见。
            # 现在改成报错：要么按区间取值，要么显式 --allow-out-of-band 说明你知道自己在干什么。
            if not allow_out_of_band:
                raise SystemExit(
                    f"[makecfg] LR {lr_use:g} 不在 Rank {rk}（{k['name']}）的建议区间 {lo:g}~{hi:g}。\n"
                    f"          直接用区间内的值（如 {lo:g}~{hi:g}，或按类型默认 {k['lr']:g}），\n"
                    f"          或加 --allow-out-of-band 明确表示「我知道，照写」。")
            warn = (f"LR {lr_use:g} 超出 Rank {rk} 的建议区间 {lo:g}~{hi:g}"
                    f"（--allow-out-of-band 已放行，未改动）")
    return {
        "kind": kind, "kind_name": k["name"], "trigger": trigger,
        "count": total, "subsets": subsets, "repeats": reps,
        "network_dim": rk, "network_alpha": rk, "learning_rate": lr_use,
        "max_train_epochs": ep, "steps_per_epoch": round(per_epoch, 1),
        "total_steps": int(per_epoch * ep), "target_exposure": exposure,
        "resolution": resolution,
        "min_bucket_reso": min_bres,
        "max_bucket_reso": max_bres,
        "bucket_reso_steps": step_bres,
        "batch_size": batch, "gradient_accumulation_steps": grad_accum,
        "save_every_n_epochs": save_every, "lr_warn": warn,
        "epochs_note": ep_note,
        "auto_repeats_note": auto_repeats_note,
        "shuffle_tags": bool(shuffle_tags), "nl_mode": bool(nl_mode),
        "masked_loss": bool(masked_loss),
        "masks_loss_dir": ((Path(ds.root) / "masks_loss").as_posix()
                           if ds is not None else ""),
    }


def _subset_mask_status(p: dict, subset: dict) -> tuple[list[Path], list[Path]]:
    """Return (images, images missing a masks_loss PNG) for one subset."""
    masks_root = Path(p.get("masks_loss_dir") or "")
    try:
        images = [img for img in Path(subset["path"]).iterdir()
                  if img.is_file() and img.suffix.lower() in curate.IMG_EXTS]
    except OSError:
        images = []
    missing = [img for img in images
               if not (masks_root / f"{img.stem}.png").is_file()]
    return images, missing


def _masked_loss_active(p: dict) -> bool:
    """masked_loss is only effective when at least one subset has full mask coverage."""
    if "masked_loss_active" in p:
        return bool(p["masked_loss_active"])
    active = False
    if p.get("masked_loss"):
        active = any(images and not missing
                     for images, missing in
                     (_subset_mask_status(p, s) for s in p.get("subsets", [])))
    p["masked_loss_active"] = active
    return active


def _toml_stage1(p: dict, paths: dict, cfg_dir: Path, name: str) -> str:
    out_name = f"{name}_style_lora" if p["kind"] == "style" else f"{name}_lora"
    cache_te = "false" if (p.get("shuffle_tags") or p.get("nl_mode")) else "true"
    return f"""# Anima LoRA stage-1 training config -- generated by animasl
# dataset: {name}   kind: {p['kind_name']}   images: {p['count']}
# rank {p['network_dim']} / lr {p['learning_rate']:g} / {p['max_train_epochs']} epochs
#   ~{p['steps_per_epoch']} steps/epoch -> ~{p['total_steps']} steps
#   target exposure {p['target_exposure']:g} per image

[model_arguments]
dit_path = "{paths['dit']}"
qwen3_path = "{paths['qwen3']}"
vae_path = "{paths['vae']}"

[dataset_arguments]
dataset_config = "{cfg_dir.as_posix()}/dataset_{name}.toml"
cache_latents_to_disk = true
cache_text_encoder_outputs = {cache_te}
cache_text_encoder_outputs_to_disk = {cache_te}

[training_arguments]
output_dir = "{paths['output_dir']}"
output_name = "{out_name}"
save_model_as = "safetensors"
save_precision = "bf16"
max_train_epochs = {p['max_train_epochs']}
save_every_n_epochs = {p['save_every_n_epochs']}
# 优化器/调度器状态只有几十 MB：中断后可以从 state-*.pt 真续训，不用从权重重启丢动量
save_state = true
logging_dir = "{cfg_dir.as_posix()}/logs"
log_with = "tensorboard"
learning_rate = {p['learning_rate']:g}
text_encoder_lr = 0
llm_adapter_lr = 0
optimizer_type = "AdamW8bit"
optimizer_args = ["weight_decay=0.01"]
lr_scheduler = "cosine"
lr_warmup_steps = {min(100, max(20, p['total_steps'] // 20))}
max_grad_norm = 1.0
mixed_precision = "bf16"
gradient_checkpointing = true
gradient_accumulation_steps = {p['gradient_accumulation_steps']}
flash_attn = true
max_data_loader_n_workers = 0
persistent_data_loader_workers = false
seed = 42
 {f"masked_loss = true" if _masked_loss_active(p) else ""}

[anima_arguments]
timestep_sample_method = "logit_normal"
discrete_flow_shift = 3.0

[network_arguments]
network_module = "networks.lora_anima"
network_dim = {p['network_dim']}
network_alpha = {p['network_alpha']}
network_train_unet_only = true
"""


def _toml_dataset(p: dict, cfg_dir: Path, name: str) -> str:
    res = p["resolution"]
    min_bres = p.get("min_bucket_reso", 640)
    max_bres = p.get("max_bucket_reso", res)
    step_bres = p.get("bucket_reso_steps", 64)
    shuffled = bool(p.get("shuffle_tags") or p.get("nl_mode"))
    lines = [
        "# dataset config -- generated by animasl",
        f"# {p['count']} images across {len(p['subsets'])} subset(s)",
        "",
        "[general]",
        "enable_bucket = true",
        "bucket_no_upscale = true",
        f"min_bucket_reso = {min_bres}",
        f"max_bucket_reso = {max_bres}",
        f"bucket_reso_steps = {step_bres}",
        f"shuffle_caption = {'true' if shuffled else 'false'}",
        "keep_tokens = 1",
    ]
    if shuffled:
        lines.append("caption_tag_dropout_rate = 0.1")
    if p.get("nl_mode"):
        lines.append('keep_tokens_separator = "|||"')
    lines += [
        "",
        "[[datasets]]",
        f"resolution = [{res}, {res}]",
        f"batch_size = {p['batch_size']}",
        'caption_extension = ".txt"',
    ]
    for s in p["subsets"]:
        lines += [
            "",
            "[[datasets.subsets]]",
            f'image_dir = "{s["path"].as_posix()}"',
            f'num_repeats = {p["repeats"].get(s["name"], 1)}',
        ]
        if p.get("masked_loss"):
            images, missing = _subset_mask_status(p, s)
            if images and not missing:
                masks_root = Path(p.get("masks_loss_dir") or "")
                lines.append(f'conditioning_data_dir = "{masks_root.as_posix()}"')
            elif missing:
                print(f"[makecfg] ! masks_loss 缺少 {len(missing)}/{len(images)} 张"
                      f"（{s['name']}），本次不写 conditioning_data_dir")
    return "\n".join(lines) + "\n"


def _bat(p: dict, paths: dict, cfg_dir: Path, name: str) -> str:
    return f"""@echo off
rem generated by animasl -- {name} ({p['kind_name']}, {p['count']} images)
cd /d "%~dp0"
call "{paths['venv_activate']}"
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python "{paths['trainer_py']}" --config_file "{cfg_dir.as_posix()}/{name}_lora_stage1.toml"
pause
"""


def _resume_bat(p: dict, paths: dict, cfg_dir: Path, name: str) -> str:
    """续训模板：把「中断后怎么接、怎么不覆盖旧权重」写进文件里。

    真实使用里踩的两个坑：① 没开 save_state，中断后只能从权重重启，丢了优化器动量；
    ② 续训不改 --output_name，新的 checkpoint 与旧的 epoch-1 权重同名，直接盖掉。
    """
    out_name = f"{name}_style_lora" if p["kind"] == "style" else f"{name}_lora"
    return f"""@echo off
rem generated by animasl -- 续训模板 {name}
rem
rem 用法（两种，二选一）：
rem   1) 真续训（推荐，带优化器/调度器状态，不丢动量）：
rem      把 <state-XXXXXX.pt> 换成 output_dir 里最新的 state-*.pt
rem   2) 只带权重（没有 state 时才用，动量会丢）：
rem      把 --resume 那行换成 --network_weights "<某个 .safetensors>"
rem
rem 注意：--max_train_epochs 是**总**轮数（不是"再训几轮"）；
rem       不改 --output_name 的话，新的 -000001 会把旧 checkpoint 覆盖掉，这里已经改了。
cd /d "%~dp0"
call "{paths['venv_activate']}"
set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python "{paths['trainer_py']}" --config_file "{cfg_dir.as_posix()}/{name}_lora_stage1.toml" ^
  --resume "<state-XXXXXX.pt>" ^
  --save_state ^
  --output_name "{out_name}_resume" ^
  --max_train_epochs {p['max_train_epochs']}
pause
"""


def _rationale(p: dict, name: str, cfg_dir: Path) -> str:
    rows = "\n".join(
        f"| {s['name']} | {s['count']} | {p['repeats'].get(s['name'], 1)} | "
        f"{s['count'] * p['repeats'].get(s['name'], 1)} |" for s in p["subsets"])
    warn = f"\n> ⚠️ {p['lr_warn']}\n" if p["lr_warn"] else ""
    rep_warn = f"\n> ⚠️ {p['repeats_warn']}\n" if p.get("repeats_warn") else ""
    note = f"\n> ℹ️ {p['repeats_note']}\n" if p.get("repeats_note") else ""
    min_bres = p.get("min_bucket_reso", 640)
    max_bres = p.get("max_bucket_reso", p["resolution"])
    step_bres = p.get("bucket_reso_steps", 64)
    return f"""# {name} 训练配置说明（自动生成）

- 目标类型：**{p['kind_name']}**，有效图片 **{p['count']}** 张
- Rank / Alpha：**{p['network_dim']} / {p['network_alpha']}**（按有效图片数选）
- 学习率：**{p['learning_rate']:g}**（AdamW8bit + cosine；已按 Rank–LR 联动表校验）
- 训练长度：**{p['max_train_epochs']} epoch** × {p['steps_per_epoch']} steps/epoch ≈ **{p['total_steps']} steps**
  （目标曝光 {p['target_exposure']:g} 次/图）
- 保存间隔：每 **{p['save_every_n_epochs']}** epoch（≈{p['save_every_n_epochs'] * p['steps_per_epoch']:.0f} steps）
- 分辨率：{p['resolution']}（bucket {min_bres}~{max_bres}，step {step_bres}，不上采样），batch {p['batch_size']} × accum {p['gradient_accumulation_steps']}
- 文本编码：{('shuffle_caption=true / caption_tag_dropout_rate=0.1 / TE Cache=off' + ('（NL 模式，keep_tokens_separator=|||）' if p.get('nl_mode') else '')) if (p.get('shuffle_tags') or p.get('nl_mode')) else 'shuffle_caption=false / TE Cache=on'}
- 损失遮罩：{'masked_loss=true（masks_loss/，255=正常 loss / 0=屏蔽文字）' if _masked_loss_active(p) else '未启用（默认全图计算 loss）'}
- 触发词：{p['trigger'] or '（未设置——记得在 caption 里置首）'}

| subset | 图片数 | repeats | 有效样本 |
|---|---:|---:|---:|
{rows}
{warn}{rep_warn}{note}
## 生成后的检查清单

- [ ] 每张 caption 都有触发词且在首位（`protect/` 保护切片除外；`anima_wash --trigger`）
- [ ] 固有属性（发色/瞳色/标志特征）描述一致
- [ ] 变化因素（服装/姿势/场景/镜头）逐张写出
- [ ] 没有质量词/审美词堆砌
- [ ] 中断续训用同目录的 `resume_{name}.bat`（改 `--output_name`，别覆盖旧权重）
- [ ] 与既有配置相比只改了一个变量（首轮）——调整时按 调参指南 §8 一次一步

生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}
"""


def _toml_kv(text: str) -> dict[str, str]:
    """Flat `key = value` map of a toml file (enough to diff two configs)."""
    out: dict[str, str] = {}
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or line.startswith(("#", "[")) or "=" not in line:
            continue
        key, _, value = line.partition("=")
        out[key.strip()] = value.strip()
    return out


def _config_rows(stage1_text: str, dataset_text: str) -> dict[str, str]:
    """把「真正影响训练的东西」摊平成可 diff 的键值表。

    stage1 的扁平 key 之外，dataset toml 的 [general] / [[datasets]] / [[datasets.subsets]]
    也必须算进来 —— 「10 个桶改成 7 个桶」或「bucket_reso_steps 64 -> 16」都体现在这里。
    """
    rows = {f"stage1.{k}": v for k, v in _toml_kv(stage1_text).items()}
    section = ""
    subset = ""
    for line in (dataset_text or "").splitlines():
        line = line.strip()
        if line.startswith("[[datasets.subsets]]"):
            section = "subset"
            subset = "?"
            continue
        if line.startswith("[[datasets]]"):
            section = "datasets"
            subset = ""
            continue
        if line.startswith("[general]"):
            section = "general"
            subset = ""
            continue
        if line.startswith("["):
            section = ""
            subset = ""
            continue
        if not section or not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if section == "subset":
            if key == "image_dir":
                # 绝对前缀每次都可能不同，只比最后一段（桶名）
                bucket = Path(value.strip('"')).name or subset
                subset = bucket
                rows[f"dataset.subset[{bucket}].dir"] = bucket
            else:
                rows[f"dataset.subset[{subset}].{key}"] = value
        elif section == "general" and key in ("min_bucket_reso", "max_bucket_reso", "bucket_reso_steps"):
            rows[f"dataset.general.{key}"] = value
        elif section == "datasets" and key in ("resolution", "batch_size"):
            rows[f"dataset.{key}"] = value
    return rows


def _config_diff(old_s1: str, old_ds: str, new_s1: str, new_ds: str) -> list[str]:
    """逐键 diff 新旧两份配置（stage1 + dataset），新增/移除/改动都列出来。"""
    old = _config_rows(old_s1, old_ds)
    new = _config_rows(new_s1, new_ds)
    out: list[str] = []
    for key in sorted(set(old) | set(new)):
        if key not in old:
            out.append(f"  + {key}: {new[key]}（新增）")
        elif key not in new:
            out.append(f"  - {key}: {old[key]}（移除）")
        elif old[key] != new[key]:
            out.append(f"  {key}: {old[key]} -> {new[key]}")
    return out


def _preflight(ds, p: dict, cfg_dir: Path, name: str, stage1_text: str,
               dataset_text: str = "", old_stage1: str = "",
               old_dataset: str = "") -> str:
    """C2：写盘前把「这次配置的依据」落成 preflight.txt —— 图片数、caption 合规率、
    词典外标签、rank/LR/epoch/steps 推导、与上一版配置的差异。

    为什么需要：makecfg 会静默决定 rank/LR/epoch，真实使用里 LR 被悄悄改了而没人看见。
    """
    lines = [f"# makecfg preflight — {name}",
             f"# {time.strftime('%Y-%m-%d %H:%M:%S')}   kind={p['kind']}({p['kind_name']})",
             ""]
    lines.append(f"图片      {p['count']} 张")
    for s in p["subsets"]:
        lines.append(f"          {s['name']:<14} {s['count']:>5} 张 × {p['repeats'].get(s['name'], 1)}")
    if p.get("repeats_warn"):
        lines.append(f"          ⚠️ {p['repeats_warn']}")
    if p.get("repeats_note"):
        lines.append(f"          ℹ️ {p['repeats_note']}")
    # A1：根目录散图对 makecfg 隐形（collect_subsets 只扫子目录）。这里明确报数 + 去处，
    # 免得「图片 N 张」看不见根下那批散图还以为全齐了。
    strays = ds.stray_images()
    if strays:
        lines.append(f"根目录    ⚠️ 还有 {len(strays)} 张散图不在任何图桶/子集里"
                     "（makecfg 只扫子目录，未计入上面的图片数）")
        lines.append("          -> 先 mv 进图桶，或跑 rename（会自动把根目录散图并入 images/）")
    health: dict = {}
    unknown: list[str] = []
    zombie: list[str] = []
    nl_missing = 0
    ignored_issues: set[str] = set()
    try:
        rules = wash.load_rules(ds)
        ignored_issues = {str(x).strip() for x in (rules.get("ignore_issues") or []) if str(x).strip()}
        health = state.caption_health(ds, trigger=p.get("trigger") or "",
                                      min_tags=int(rules.get("min_tags") or 20),
                                      max_tags=int(rules.get("max_tags") or 45),
                                      protect_buckets=sorted(wash.protect_bucket_names(rules)))
        over_n = len(health["over_max"])
        under_n = len(health["under_min"])
        over_label = (f"{over_n} 张（已按 wash_rules.json ignore_issues 忽略）"
                      if "too-many-tags" in ignored_issues and over_n
                      else (f"{over_n} 张（例：{', '.join(health['over_max'][:8])}"
                            + (" …" if over_n > 8 else "") + "）" if over_n else "0"))
        under_label = (f"{under_n} 张（已按 wash_rules.json ignore_issues 忽略）"
                       if "too-few-tags" in ignored_issues and under_n
                       else (f"{under_n} 张（例：{', '.join(health['under_min'][:8])}"
                             + (" …" if under_n > 8 else "") + "）" if under_n else "0"))
        lines.append(f"caption   有 txt {health['captions']} / 图 {health['images']}"
                     f"；缺 txt {len(health['missing_txt'])}；空 {len(health['empty'])}"
                     f"；孤立 txt {len(health['orphan_txt'])}")
        lines.append(f"          标签数（不含触发词）min {health['min_tags']} / avg {health['avg_tags']}"
                     f" / max {health['max_tags']}；低于下限 {under_label}"
                     f"；高于上限 {over_label}")
        lines.append(f"          触发词不在首位 {len(health['trigger_not_first'])}"
                     f"；出现两次以上 {health.get('trigger_twice', 0)}")
        td = dicts.load(ds.cfg)
        rating_set = {str(x).strip().lower() for x in (rules.get("rating_tags") or [])}
        desc_wl = {str(x).strip().lower() for x in (rules.get("descriptor_whitelist") or [])}
        seen: set[str] = set()
        # 图桶才是成品落点：images/ 在桶化之后是空的，只读它会把「标签统计」永远数成 0。
        work = ds.work_images() or ds.images() or ds.raw_images()
        for f in work:
            txt = f.with_suffix(".txt")
            if not txt.exists():
                continue
            body = txt.read_text(encoding="utf-8", errors="replace")
            if p.get("nl_mode") and "|||" not in body:
                nl_missing += 1
            tag_body = body.split("|||", 1)[0] if "|||" in body else body
            for tag in tag_body.split(","):
                tag = tag.strip()
                if tag and not tag.startswith("@"):
                    seen.add(tag)
        for tag in sorted(seen):
            low = tag.strip().lower()
            if low in rating_set or low in desc_wl:
                continue
            key = wash.lookup_key(tag)
            rec = td.meta.get(key)
            if rec is None:
                unknown.append(tag)
            elif int(rec.get("post_count") or 0) <= 0:
                zombie.append(tag)
        lines.append(f"标签       {len(seen)} 个不同；词典里没有 {len(unknown)}"
                     f"；post_count=0（幻觉）{len(zombie)}")
        if unknown:
            lines.append("          词典里没有：" + ", ".join(unknown[:12])
                         + (" …" if len(unknown) > 12 else ""))
        if zombie:
            lines.append("          post_count=0：" + ", ".join(zombie[:12])
                         + (" …" if len(zombie) > 12 else ""))
        token_stats = wash.token_budget_stats(ds)
        token_label = ("Qwen3 tokenizer" if token_stats["source"] == "tokenizer"
                       else "字符/词数估算（未找到 Qwen3 tokenizer）")
        lines.append(f"token     {token_label}：最长 {token_stats['max']}"
                     f"（{token_stats['max_file'] or '-'}）；"
                     f">512 {len(token_stats['over'])} 张；>450 {len(token_stats['near'])} 张")
        if token_stats["over"]:
            lines.append("          ⚠️ 超过 512 token：" + ", ".join(token_stats["over"][:8])
                         + (" …" if len(token_stats["over"]) > 8 else ""))
        if token_stats["source"] != "tokenizer":
            lines.append("          -> 把 Qwen3 tokenizer 放到 <models_dir>/text_encoders/<模型>/ "
                         "可做精确校验（当前是保守估算）")
        if _masked_loss_active(p):
            lines.append(f"masked    true（masks_loss {p.get('masked_loss_count', 0)} 张；"
                         "255=正常 loss，0=屏蔽文字区域）")
            missing = p.get("count", 0) - int(p.get("masked_loss_count", 0))
            if missing > 0:
                lines.append(f"          ⚠️ 仍有 {missing} 张图没有对应掩膜；"
                             "训练器可能因 conditioning 图缺失报错")
        elif p.get("masked_loss"):
            lines.append(f"masked    false（masks_loss {p.get('masked_loss_count', 0)} 张，"
                         "但 subset 覆盖不完整，本次不写 masked_loss/conditioning）")
        elif p.get("masked_loss_count"):
            lines.append(f"masked    false（检测到 {p['masked_loss_count']} 张 masks_loss；"
                         "要启用请加 --masked-loss）")
    except Exception as exc:                      # 体检归体检，别挡住出配置
        lines.append(f"（caption/标签体检跳过：{exc}）")

    min_bres = p.get("min_bucket_reso", 640)
    max_bres = p.get("max_bucket_reso", p["resolution"])
    step_bres = p.get("bucket_reso_steps", 64)
    lines += ["",
              f"rank      {p['network_dim']} / alpha {p['network_alpha']}"
              f"（由图片数 {p['count']} + kind 决定）",
              f"LR        {p['learning_rate']:g}"
              + (f"  ⚠️ {p['lr_warn']}" if p["lr_warn"] else "（在 Rank 建议区间内）"),
              f"epochs    {p['max_train_epochs']}（目标曝光 {p['target_exposure']:g}/图）"
              f" -> ~{p['steps_per_epoch']} steps/epoch，共 ~{p['total_steps']} steps"
              + (f"  ⚠️ {p['epochs_note']}" if p.get("epochs_note") else ""),
              f"保存      save_every_n_epochs = {p['save_every_n_epochs']}",
              f"分辨率    {p['resolution']}（bucket {min_bres}~{max_bres} step {step_bres}）  batch {p['batch_size']}"
              f" × grad-accum {p['gradient_accumulation_steps']}"]
    if p.get("shuffle_tags") or p.get("nl_mode"):
        mode = "tags+NL (`|||` 分隔)" if p.get("nl_mode") else "纯标签"
        lines.append(f"洗牌      shuffle_caption=true / caption_tag_dropout_rate=0.1 / TE cache=off"
                     f"（{mode}模式）")
    else:
        lines.append("洗牌      shuffle_caption=false / TE cache=on")
    if p.get("nl_mode"):
        lines.append(f"NL 分隔    keep_tokens_separator=\"|||\"；缺分隔符 {nl_missing} 张"
                     + ("  ⚠️ 这些 caption 会退化成纯标签洗牌" if nl_missing else ""))
    eff_under = health.get("under_min") if "too-few-tags" not in ignored_issues else []
    eff_over = health.get("over_max") if "too-many-tags" not in ignored_issues else []
    if eff_under or eff_over or unknown or zombie:
        lines += ["", "⚠️ 上面有需要你拍板的项：标签数越界 / 词典里查不到的标签。"
                      "训练前建议先 wash + dict-check 收拾干净。"]

    # 「十个桶改成七个桶」这种变化只存在于 dataset toml 的 [[datasets.subsets]] 里。
    # 旧的 _toml_kv 跳过了所有 [ 开头的行，于是永远报「（无）」—— 差异段必须比两个文件。
    old_s1_path = cfg_dir / f"{name}_lora_stage1.toml"
    old_ds_path = cfg_dir / f"dataset_{name}.toml"
    old_s1 = old_stage1 or (old_s1_path.read_text(encoding="utf-8", errors="replace")
                            if old_s1_path.exists() else "")
    old_ds = old_dataset or (old_ds_path.read_text(encoding="utf-8", errors="replace")
                             if old_ds_path.exists() else "")
    if old_s1 or old_ds:
        diff = _config_diff(old_s1 or stage1_text, old_ds or dataset_text,
                            stage1_text, dataset_text)
        lines += ["", "与上一版配置的差异：" + ("（无）" if not diff else f"{len(diff)} 处")]
        lines += diff
    return "\n".join(lines) + "\n"


def _prune_backup_generations(cfg_dir: Path, keep: int = 1) -> int:
    """训练配置的 `.bak<时分>` 按**代**保留，默认只留最新一代（`hygiene.makecfg_backups`）。

    一次 makecfg 只会给四件套（stage1 / dataset / bat / rationale）各留一份备份 —— 它们共享同一个
    6 位时分后缀，是**同一代**（`preflight.txt` 是报告，原地刷新、不进备份）。
    真实使用里反复调参跑了 6 次就堆出 6 代 × 5 = 30 个文件（其中 25 个只是同一个配置的
    不同注脚：`146→142`、`269→251 steps/epoch` 这种一行之差），目录里 35 个文件只有 5 个
    在用。按代清理之后，最多只多留 4 个（上一代），要更多就把 keep 调大、一个都别留就设 0。
    """
    baks = [p for p in cfg_dir.glob("*.bak*") if p.is_file()]
    if not baks:
        return 0
    generations: dict[str, list[Path]] = {}
    for p in baks:
        suffix = p.suffix[4:] if p.suffix.startswith(".bak") else ""
        generations.setdefault(suffix or "?", []).append(p)
    order = sorted(generations, key=lambda g: (max(x.stat().st_mtime for x in generations[g]), g))
    removed = 0
    for gen in (order[:-keep] if keep > 0 else order):
        for p in generations[gen]:
            try:
                p.unlink()
                removed += 1
            except OSError:
                continue
    return removed


def _families_repeats(ds, subsets: list[dict]):
    """diff<k> 桶的 per-桶 repeats 来自 families 阶段（按族实际张数加权）。

    返回 (repeats_dict, 说明或警告文字)；不适用时 (None, "" 或 警告)。
    同时兼容新版顶层 `repeats` 键与旧版 `buckets[name].repeats` 嵌套格式。
    用户手工拆出 diff1b/diff2b 或增删桶导致键集不符时返回 (None, warning)，
    由调用方显式打告警并交给 plan() 的 1/√k 回退公式（不再静默走 core ×8）。
    """
    path = ds.pipe_dir / "families.json"
    if not path.exists():
        return None, ""
    names = [s["name"] for s in subsets]
    if not names or not any(_diff_k(n) is not None for n in names):
        return None, ""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, ""
    reps = data.get("repeats") or {}
    if not reps and isinstance(data.get("buckets"), dict):
        reps = {
            k: v["repeats"]
            for k, v in data["buckets"].items()
            if isinstance(v, dict) and v.get("repeats") is not None
        }
    all_strict_diff = all(n.startswith("diff") and n[4:].isdigit() for n in names)
    if all_strict_diff and set(names) == set(reps.keys()):
        out = {n: max(1, int(reps[n])) for n in names}
        return out, (f"per-桶 repeats 取自 _pipeline/families.json（diff<k> 桶，按族实际张数加权；"
                     f"想重算就跑 families）")
    warn = (
        f"_pipeline/families.json 的 repeats 键集（{sorted(reps.keys()) or '空'}）与当前子集"
        f"（{sorted(names)}）不符，已回退自动权重（未用过期值）；如需精确 per-桶权重请用 "
        f"--repeats 或 --subdirs name:repeats 显式指定"
    )
    return None, warn


def cmd_makecfg(ds, name: str | None = None, trigger: str = "", kind: str = "style",
                subdirs: list[str] | None = None, dim: int | None = None,
                lr: float | None = None, epochs: int | None = None,
                resolution: int = 1280, batch: int = 1, grad_accum: int = 1,
                repeats: dict[str, int] | None = None, apply: bool = False,
                dataset_dir: str | None = None, force: bool = False,
                dedup_mode: str = "fingerprint", phash_distance: int = 4,
                allow_out_of_band: bool = False,
                keep_backups: int | None = None,
                min_bucket_reso: int = 640, max_bucket_reso: int = 0,
                bucket_reso_steps: int = 64,
                shuffle_tags: bool = False, nl_mode: bool = False,
                masked_loss: bool = False) -> dict:
    name = name or ds.name
    cfg = ds.cfg
    base = Path(dataset_dir) if dataset_dir else ds.root

    subsets = collect_subsets(ds, subdirs, base, dedup_mode=dedup_mode,
                              phash_distance=phash_distance)
    subsets = [s for s in subsets if s["count"] > 0]
    if not subsets:
        raise SystemExit(f"[makecfg] {base} 下没有找到含图片的子目录")
    missing = [s["name"] for s in subsets if not s["path"].exists()]
    if missing:
        raise SystemExit(f"[makecfg] 子目录不存在: {missing}")

    repeats_note = ""
    repeats_warn = ""
    if repeats is None:
        fam_reps, fam_msg = _families_repeats(ds, subsets)
        if fam_reps:
            repeats = fam_reps
            repeats_note = fam_msg
        elif fam_msg:
            repeats_warn = fam_msg

    p = plan(ds, subsets, kind=kind, trigger=trigger, dim=dim, lr=lr, epochs=epochs,
             resolution=resolution, batch=batch, grad_accum=grad_accum, repeats=repeats,
             allow_out_of_band=allow_out_of_band,
             min_bucket_reso=min_bucket_reso, max_bucket_reso=max_bucket_reso,
             bucket_reso_steps=bucket_reso_steps,
             shuffle_tags=shuffle_tags, nl_mode=nl_mode, masked_loss=masked_loss)
    masks_dir = ds.root / "masks_loss"
    mask_count = 0
    try:
        mask_count = sum(1 for pth in masks_dir.iterdir()
                         if pth.is_file() and pth.suffix.lower() == ".png")
    except OSError:
        mask_count = 0
    p["masked_loss_count"] = mask_count
    if masked_loss and mask_count == 0:
        print(f"[makecfg] ! --masked-loss 已开启，但 {masks_dir} 里没有 PNG 掩膜；"
              "训练器可能因缺 conditioning 图报错")
    elif not masked_loss and mask_count:
        print(f"[makecfg] ℹ️ 检测到 {mask_count} 张 masks_loss 掩膜；"
              "要启用损失遮罩请加 --masked-loss")
    if not repeats_note and p.get("auto_repeats_note"):
        repeats_note = p["auto_repeats_note"]
    p["repeats_note"] = repeats_note
    p["repeats_warn"] = repeats_warn

    models = Path(cfg.models_dir)
    paths = {
        "dit": (models / "diffusion_models" / "anima-base-v1.0.safetensors").as_posix(),
        "qwen3": (models / "text_encoders" / "qwen_3_06b_base.safetensors").as_posix(),
        "vae": (models / "vae" / "qwen_image_vae.safetensors").as_posix(),
        "output_dir": (Path(cfg.output_dir) / f"{name}_lora").as_posix(),
        "trainer_py": (Path(cfg.trainer_dir) / "anima_train_network.py").as_posix(),
        "venv_activate": (Path(cfg.trainer_dir) / "venv" / "Scripts" / "Activate.bat").as_posix(),
    }
    for key in ("dit", "qwen3", "vae"):
        if not Path(paths[key]).exists():
            print(f"[makecfg] ! 模型缺失 {key}: {paths[key]}")
    if not Path(paths["trainer_py"]).exists():
        raise SystemExit(f"[makecfg] 找不到训练脚本 {paths['trainer_py']}")

    cfg_dir = Path(cfg.configs_dir) / name
    stage1 = _toml_stage1(p, paths, cfg_dir, name)
    dataset_toml = _toml_dataset(p, cfg_dir, name)
    bat = _bat(p, paths, cfg_dir, name)
    rationale = _rationale(p, name, cfg_dir)
    resume = _resume_bat(p, paths, cfg_dir, name)
    old_stage1 = old_dataset = ""
    old_path = cfg_dir / f"{name}_lora_stage1.toml"
    if old_path.exists():
        old_stage1 = old_path.read_text(encoding="utf-8", errors="replace")
    old_ds_path = cfg_dir / f"dataset_{name}.toml"
    if old_ds_path.exists():
        old_dataset = old_ds_path.read_text(encoding="utf-8", errors="replace")
    p["repeats_note"] = repeats_note
    preflight = _preflight(ds, p, cfg_dir, name, stage1, dataset_toml,
                           old_stage1, old_dataset)

    print(f"[makecfg] {name}  {p['kind_name']}  {p['count']} 张  "
          f"rank {p['network_dim']}  lr {p['learning_rate']:g}  "
          f"{p['max_train_epochs']} epoch ≈ {p['total_steps']} steps")
    if p.get("shuffle_tags") or p.get("nl_mode"):
        print(f"    {'NL 混合' if p.get('nl_mode') else '标签洗牌'}模式："
              f"shuffle_caption=true / caption_tag_dropout_rate=0.1 / TE cache=off")
    if p.get("epochs_note"):
        print(f"    ⚠️ {p['epochs_note']}")
    for s in p["subsets"]:
        print(f"    {s['name']:<12} {s['count']:>5} 张 × {p['repeats'].get(s['name'], 1)}")
    if repeats_warn:
        print(f"    ⚠️ {repeats_warn}")
    if repeats_note:
        print(f"    ℹ️ {repeats_note}")
    if p["lr_warn"]:
        print(f"    ⚠️ {p['lr_warn']}")

    if not apply:
        print(f"[makecfg] 预演模式（加 --apply 写盘）-> {cfg_dir}")
        print(preflight.rstrip())
        return {"plan": p, "written": [], "preflight": preflight}

    cfg_dir.mkdir(parents=True, exist_ok=True)
    targets = {
        cfg_dir / f"{name}_lora_stage1.toml": stage1,
        cfg_dir / f"dataset_{name}.toml": dataset_toml,
        cfg_dir / f"train_{name}.bat": bat,
        cfg_dir / f"resume_{name}.bat": resume,
        cfg_dir / "rationale.md": rationale,
    }
    stamp = time.strftime("%H%M%S")
    written: list[Path] = []
    unchanged: list[str] = []
    backups: list[str] = []
    for path, text in targets.items():
        old = path.read_text(encoding="utf-8", errors="replace") if path.exists() else None
        if old is not None and _no_stamp(old) == _no_stamp(text):
            # 内容一模一样就别动它（只有生成时间不同也算没变）：反复跑 makecfg 只为看一眼时，
            # 不该每次都留一份副本。
            unchanged.append(path.name)
            continue
        if old is not None and not force:
            backup = path.with_suffix(path.suffix + f".bak{stamp}")
            path.rename(backup)
            backups.append(backup.name)
        path.write_text(text, encoding="utf-8", newline="\n")
        written.append(path)

    # preflight.txt 是**报告**（跟 wash_report.csv 一样），不是配置：原地覆盖刷新，
    # 既不进 .bak 备份、也不占一代 —— 它每次都会因为「与上一版配置的差异」这段而变，
    # 若把它算进「代」，反复跑 makecfg 就会白堆备份（真实使用里 6 次 = 30 个 .bak）。
    report_path = cfg_dir / "preflight.txt"
    report_old = report_path.read_text(encoding="utf-8", errors="replace") if report_path.exists() else None
    report_changed = report_old is None or _no_stamp(report_old) != _no_stamp(preflight)
    if report_changed:
        report_path.write_text(preflight, encoding="utf-8", newline="\n")

    keep_backups = keep_backups if keep_backups is not None else \
        state.hygiene(ds, "makecfg_backups", 1)
    pruned = _prune_backup_generations(cfg_dir, int(keep_backups))
    if backups:
        print(f"    (备份上一代 {len(backups)} 个 -> .bak{stamp}*)")
    if unchanged:
        print(f"    (未变动的 {len(unchanged)} 个配置保持原样：{'、'.join(sorted(unchanged))})")
    if kept := [p.name for p in cfg_dir.glob("*.bak*") if p.is_file()]:
        print(f"[makecfg] 备份：保留 {len(kept)} 个（{int(keep_backups)} 代）"
              + (f"，本次清理 {pruned} 个" if pruned else "")
              + "；要更多历史用 keepBackups:N，不要备份用 keepBackups:0")
    if written:
        print(f"[makecfg] 已写入 {len(written)} 个配置 -> {cfg_dir}")
        if report_changed:
            print(f"[makecfg] preflight.txt 已刷新（报告类覆盖写，不备份、不占代）")
    elif report_changed:
        print(f"[makecfg] 配置与现有文件完全一致，只刷新了 preflight.txt -> {cfg_dir}")
    else:
        print(f"[makecfg] 配置与现有文件完全一致，未写盘 -> {cfg_dir}")
    print(f"[makecfg] 依据与差异见 {report_path}")
    return {"plan": p, "written": [str(t) for t in written],
            "unchanged": sorted(unchanged), "backups": backups,
            "backups_pruned": pruned, "preflight": preflight,
            "preflight_written": report_changed}
