"""Zero-GPU post-training audit for Anima LoRA checkpoints.

The audit is deliberately static: it only needs ``safetensors`` + ``numpy`` and
never loads the 2B DiT.  BF16 checkpoints (``save_precision="bf16"``) use a
pure-numpy decoder; torch is only an optional last resort for exotic dtypes.
Four levels are checked:

  L1  hard hygiene      NaN/Inf, _orig_mod. keys, llm_adapter keys, coverage,
                        dead layers, final_layer / high-rank modulation layers
  L2  QR-core norms     exact Frobenius norm per layer, early/late balance,
                        optional relative perturbation vs the base DiT
  L3  spectral rank     effective rank / top-energy concentration / 99% rank
  L4  checkpoint track  cosine between adjacent checkpoints + norm growth ->
                        SATURATION_KNEE and 2-3 A/B candidates

``--export-eval-matrix`` writes the standard 14-item four-block eval matrix.
"""

from __future__ import annotations

import csv
import json
import math
import re
import time
from pathlib import Path

import numpy as np

ANIMA_BLOCKS = 28
ANIMA_LINEARS = 280

BLOCK_RX = re.compile(r"blocks_(\d+)_")
STEP_RX = re.compile(r"(?:[-_](?:step|epoch)?|-)(\d+)$")

REPORT_FIELDS = [
    "checkpoint", "step", "verdict", "blocks", "linears", "global_norm",
    "early_late_ratio", "median_r_eff", "median_e1", "cos_prev",
    "norm_ratio", "saturation_knee", "fails", "warnings",
]

EVAL_NEGATIVE = "worst quality, low quality, blurry, jpeg artifacts, watermark"

_NUMPY_DTYPES = {
    "F64": np.float64, "F32": np.float32, "F16": np.float16,
    "I64": np.int64, "U64": np.uint64, "I32": np.int32, "U32": np.uint32,
    "I16": np.int16, "U16": np.uint16, "I8": np.int8, "U8": np.uint8,
    "BOOL": bool, "C64": np.complex64,
}


def _load_safetensors_numpy(path: Path) -> dict:
    """纯 numpy 读 safetensors，含 BF16 原生解码（不依赖 torch）。

    ``safetensors.numpy`` 没有 BF16 dtype；这里用底层 ``deserialize`` 拿到
    raw bytes，把 BF16 的 uint16 位模式左移 16 位后按 float32 解释。
    """
    from safetensors import deserialize
    out: dict[str, np.ndarray] = {}
    for key, spec in deserialize(Path(path).read_bytes()):
        dtype = str(spec["dtype"])
        shape = tuple(int(v) for v in spec["shape"])
        raw = spec["data"]
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16)
            arr = (u16.astype(np.uint32) << 16).view(np.float32)
        elif dtype in _NUMPY_DTYPES:
            arr = np.frombuffer(raw, dtype=_NUMPY_DTYPES[dtype])
        else:
            raise TypeError(f"unsupported safetensors dtype: {dtype}")
        out[str(key)] = arr.reshape(shape)
    return out


def _load_weights(path: Path) -> dict:
    try:
        from safetensors.numpy import load_file
    except Exception as exc:  # pragma: no cover - depends on runtime
        raise SystemExit(
            "[audit] 需要 safetensors + numpy（纯 CPU）。修法：pip install safetensors numpy"
        ) from exc
    try:
        return load_file(str(path))
    except Exception as numpy_exc:
        # safetensors.numpy 不支持 BF16（save_precision="bf16" 的 LoRA 检查点
        # 会抛 "data type 'bfloat16' not understood"）；先用纯 numpy 解码兜底，
        # 彻底避免 audit 在没有 torch 的通用 Python 环境里失败。
        try:
            return _load_safetensors_numpy(path)
        except Exception as native_exc:
            # 最后再尝试 torch（兼容非 BF16 的特殊 dtype）；没有 torch 时保留原始错误。
            try:
                from safetensors.torch import load_file as load_file_torch

                tensors = load_file_torch(str(path))
                return {k: v.detach().float().cpu().numpy() for k, v in tensors.items()}
            except Exception as torch_exc:
                raise SystemExit(
                    f"[audit] 读不出权重 {path}: {numpy_exc}"
                    f"（numpy 原生兜底失败：{native_exc}；torch 兜底失败：{torch_exc}）"
                ) from numpy_exc


def _as_scalar(value) -> float | None:
    try:
        arr = np.asarray(value)
        if arr.size == 0:
            return None
        return float(arr.reshape(-1)[0])
    except Exception:
        return None


def _block_of(layer: str) -> int | None:
    match = BLOCK_RX.search(layer)
    return int(match.group(1)) if match else None


def _layer_info(tensors: dict) -> tuple[dict, list[str], list[str], list[str]]:
    """Parse one checkpoint into {layer: {...}} plus raw key hygiene lists."""
    down: dict[str, np.ndarray] = {}
    up: dict[str, np.ndarray] = {}
    alphas: dict[str, float] = {}
    nan_keys: list[str] = []
    orig_mod: list[str] = []
    llm_adapter: list[str] = []

    for key, value in tensors.items():
        low = str(key).lower()
        if "llm_adapter" in low:
            llm_adapter.append(str(key))
        if "_orig_mod." in str(key):
            orig_mod.append(str(key))
        try:
            arr = np.asarray(value)
        except Exception:
            continue
        if arr.dtype.kind in ("f", "c"):
            if not np.isfinite(arr).all():
                nan_keys.append(str(key))
        if key.endswith(".lora_down.weight"):
            down[key[: -len(".lora_down.weight")]] = arr
        elif key.endswith(".lora_up.weight"):
            up[key[: -len(".lora_up.weight")]] = arr
        elif key.endswith(".alpha"):
            alpha = _as_scalar(arr)
            if alpha is not None:
                alphas[key[: -len(".alpha")]] = alpha

    layers: dict[str, dict] = {}
    for name in sorted(set(down) & set(up)):
        a = np.asarray(down[name], dtype=np.float64)
        b = np.asarray(up[name], dtype=np.float64)
        if a.ndim != 2 or b.ndim != 2 or b.shape[1] != a.shape[0]:
            continue
        rank = int(a.shape[0])
        if rank <= 0:
            continue
        alpha = float(alphas.get(name, rank))
        scale = alpha / rank
        try:
            _qb, rb = np.linalg.qr(b, mode="reduced")
            _qa, ra_t = np.linalg.qr(a.T, mode="reduced")
            m = scale * (rb @ ra_t.T)
            norm = float(np.linalg.norm(m))
            singular = np.linalg.svd(m, compute_uv=False)
        except np.linalg.LinAlgError:
            continue
        total_energy = float(np.sum(singular ** 2))
        if total_energy > 0:
            p = (singular ** 2) / total_energy
            p = p[p > 0]
            reff = float(np.exp(-np.sum(p * np.log(p))))
            e1 = float((singular[0] ** 2) / max(total_energy, 1e-12))
            cum = np.cumsum(singular ** 2) / total_energy
            k99 = int(np.searchsorted(cum, 0.99) + 1)
            k99_ratio = float(k99 / rank)
        else:
            reff, e1, k99_ratio = 0.0, 0.0, 1.0
        layers[name] = {
            "block": _block_of(name),
            "mlp": "mlp" in name,
            "modulation": ("modulation" in name) or ("adaln" in name),
            "final": "final_layer" in name,
            "rank": rank,
            "alpha": alpha,
            "scale": scale,
            "norm": norm,
            "r_eff": reff,
            "e1": e1,
            "k99_ratio": k99_ratio,
            "A": a,
            "B": b,
        }
    return layers, nan_keys, orig_mod, llm_adapter


def _median(values) -> float | None:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return None
    return float(np.median(vals))


def _base_lookup(base_tensors: dict, layer: str):
    """Find the corresponding base DiT weight for a LoRA layer name."""
    name = layer
    if name.startswith("lora_unet_"):
        name = name[len("lora_unet_"):]
    want = name.lower().replace("_", ".")
    for key, value in base_tensors.items():
        normalized = str(key).lower().replace("_", ".")
        if normalized.endswith(want + ".weight"):
            return np.asarray(value, dtype=np.float64)
    return None


def _scan_checkpoint(path: Path, base_tensors: dict | None = None) -> dict:
    tensors = _load_weights(path)
    layers, nan_keys, orig_mod, llm_adapter = _layer_info(tensors)

    blocks = sorted({info["block"] for info in layers.values() if info["block"] is not None})
    linears = [name for name, info in layers.items() if info["block"] is not None]
    dead = [name for name, info in layers.items() if info["norm"] <= 1e-12]
    final_layers = [name for name, info in layers.items() if info["final"]]
    mod_high = [name for name, info in layers.items()
                if info["modulation"] and info["rank"] > 4]
    warnings: list[str] = []
    fails: list[str] = []
    if not layers:
        fails.append("NO_VALID_LORA_LAYERS")
    if nan_keys:
        fails.append(f"NAN_INF: {', '.join(nan_keys[:4])}")
    if orig_mod:
        fails.append(f"ORIG_MOD: {', '.join(orig_mod[:4])}")
    if llm_adapter:
        fails.append(f"LLM_ADAPTER: {', '.join(llm_adapter[:4])}")
    if len(blocks) != ANIMA_BLOCKS:
        warnings.append(f"BLOCK_COVERAGE_WARN: {len(blocks)}/{ANIMA_BLOCKS} blocks")
    if len(linears) != ANIMA_LINEARS:
        warnings.append(f"LINEAR_COUNT_WARN: {len(linears)}/{ANIMA_LINEARS} linears")
    if dead:
        warnings.append(f"DEAD_LAYER: {', '.join(dead[:4])}")
    if final_layers:
        warnings.append(f"FINAL_LAYER: {', '.join(final_layers[:4])}")
    if mod_high:
        warnings.append(f"ADALN_RANK_WARN: {', '.join(mod_high[:4])}")

    early = [info["norm"] for info in layers.values()
             if info["block"] is not None and 0 <= info["block"] <= 7]
    late = [info["norm"] for info in layers.values()
            if info["block"] is not None and 20 <= info["block"] <= 27]
    early_late = (float(np.mean(early)) / float(np.mean(late))
                  if early and late and float(np.mean(late)) > 0 else None)
    if early_late is not None and early_late > 1.15:
        warnings.append(f"COMP_LOCK_WARN: early/late={early_late:.2f} > 1.15")

    global_norm = math.sqrt(sum(info["norm"] ** 2 for info in layers.values()))
    middle = [info["r_eff"] for info in layers.values()
              if info["block"] is not None and 8 <= info["block"] <= 27]
    median_reff = _median(middle)
    if median_reff is not None and median_reff < 3.999:
        warnings.append(f"RANK_COLLAPSE_WARN: median R_eff={median_reff:.2f} < 4.0")
    high_e1 = [name for name, info in layers.items() if info["e1"] > 0.60]
    if high_e1:
        warnings.append(f"MEMORIZATION_WARN: E1>0.60 in {len(high_e1)} layers")
    compressed = [info for info in layers.values()
                  if info["block"] is not None and 8 <= info["block"] <= 27
                  and info["k99_ratio"] < 0.35]
    if compressed:
        warnings.append(f"COMPRESSION_HINT: {len(compressed)} layers K99/r<0.35")

    rho_values: list[float] = []
    rho_late: list[float] = []
    rho_mlp: list[float] = []
    if base_tensors:
        for name, info in layers.items():
            base = _base_lookup(base_tensors, name)
            if base is None or base.ndim != 2:
                continue
            if base.shape[0] != info["B"].shape[0] or base.shape[1] != info["A"].shape[1]:
                continue
            base_norm = float(np.linalg.norm(base))
            if base_norm <= 0:
                continue
            rho = info["norm"] / base_norm
            rho_values.append(rho)
            if info["block"] is not None and 14 <= info["block"] <= 27:
                rho_late.append(rho)
            if info["mlp"]:
                rho_mlp.append(rho)
        median_rho = _median(rho_values)
        if median_rho is not None and median_rho < 0.002:
            warnings.append(f"UNDERFIT_WARN: median rho={median_rho:.4%} < 0.2%")
        late_rho = _median(rho_late)
        mlp_rho = _median(rho_mlp)
        if (late_rho is not None and late_rho > 0.06) or \
                (mlp_rho is not None and mlp_rho > 0.06):
            warnings.append(
                f"BURN_RISK_WARN: blocks14-27={late_rho if late_rho is None else f'{late_rho:.2%}'} / "
                f"MLP={mlp_rho if mlp_rho is None else f'{mlp_rho:.2%}'} > 6%"
            )

    verdict = "FAIL" if fails else ("WARN" if warnings else "PASS")
    return {
        "path": path,
        "name": path.name,
        "step": _step_of(path),
        "layers": layers,
        "blocks": len(blocks),
        "linears": len(linears),
        "global_norm": global_norm,
        "early_late_ratio": early_late,
        "median_r_eff": median_reff,
        "median_e1": _median([info["e1"] for info in layers.values()
                              if info["block"] is not None and 8 <= info["block"] <= 27]),
        "median_rho": _median(rho_values),
        "verdict": verdict,
        "fails": fails,
        "warnings": warnings,
    }


def _step_of(path: Path) -> int | None:
    match = STEP_RX.search(path.stem)
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def _trace_delta(prev: dict, cur: dict) -> tuple[float, float]:
    """Exact tr(ΔW1^T ΔW2) via tr((B1^T B2)(A2 A1^T)), plus both norms."""
    trace = 0.0
    norm1_sq = 0.0
    norm2_sq = 0.0
    common = set(prev["layers"]) & set(cur["layers"])
    for name in common:
        left = prev["layers"][name]
        right = cur["layers"][name]
        a1, b1, s1 = left["A"], left["B"], left["scale"]
        a2, b2, s2 = right["A"], right["B"], right["scale"]
        if b1.shape[0] != b2.shape[0] or a1.shape[1] != a2.shape[1]:
            continue
        try:
            cross = np.trace((b1.T @ b2) @ (a2 @ a1.T))
        except Exception:
            continue
        trace += float(s1 * s2 * cross)
        norm1_sq += float(left["norm"] ** 2)
        norm2_sq += float(right["norm"] ** 2)
    if norm1_sq <= 0 or norm2_sq <= 0:
        return 0.0, 0.0
    return trace / (math.sqrt(norm1_sq) * math.sqrt(norm2_sq)), math.sqrt(norm2_sq) / math.sqrt(norm1_sq)


def _resolve_weights(ds, weights: str | None) -> list[Path]:
    if weights:
        target = Path(weights)
        if target.is_dir():
            files = sorted(target.glob("*.safetensors"))
        elif target.is_file():
            files = [target]
        else:
            raise SystemExit(f"[audit] --weights 不存在：{target}")
        if not files:
            raise SystemExit(f"[audit] --weights 目录里没有 .safetensors：{target}")
        files.sort(key=lambda p: (_step_of(p) is None, _step_of(p) or 0, p.name))
        return files

    out_dir = Path(ds.cfg.output_dir) / f"{ds.name}_lora"
    files = sorted(out_dir.glob("*.safetensors")) if out_dir.exists() else []
    if not files:
        root = Path(ds.cfg.output_dir)
        files = sorted(root.rglob(f"{ds.name}*.safetensors")) if root.exists() else []
    if not files:
        raise SystemExit(
            f"[audit] 没找到权重：{out_dir}/*.safetensors\n"
            f"        可用 --weights <文件或目录> 显式指定"
        )
    files.sort(key=lambda p: (_step_of(p) is None, _step_of(p) or 0, p.name))
    return files


def _eval_item(item_id: str, block: str, name: str, prompt: str, *, cfg: float,
               steps: int = 30, sampler: str = "euler", scheduler: str = "simple",
               loras: list[dict] | None = None, note: str = "") -> dict:
    return {
        "id": item_id, "block": block, "name": name, "prompt": prompt,
        "negative": EVAL_NEGATIVE, "width": 896, "height": 1152,
        "steps": steps, "cfg": cfg, "sampler": sampler, "scheduler": scheduler,
        "seed": 20261218,
        "loras": loras or [],
        "note": note,
    }


def build_eval_matrix(dataset: str, trigger: str = "", kind: str = "style") -> dict:
    """Build the 14-item A/B/C/D matrix; never inject untrained score_9."""
    t = (trigger or "").strip()
    prefix = f"{t}, " if t else ""
    nl_prefix = f"{t}. " if t else ""
    kind = str(kind or "style").strip().lower()
    lora_name = f"{dataset}_style_lora" if kind == "style" else f"{dataset}_lora"
    lora_role = "style" if kind == "style" else kind
    tag_prompt = f"{prefix}1girl, solo, upper body, looking at viewer, detailed background"
    nl_prompt = (f"{nl_prefix}A girl standing in a cold-toned wide-angle city street at dusk, "
                 "soft rim light, cinematic composition")
    two_prompt = f"{prefix}2girls, full body, wide shot, standing, outdoors, detailed background"
    style_lo = [{"name": lora_name, "weight": 1.0, "role": lora_role}]

    items = [
        _eval_item("A1", "A", "纯 Tag 风格召回", tag_prompt, cfg=4.0,
                   sampler="er_sde", loras=list(style_lo), note="标准画风召回基线"),
        _eval_item("A2", "A", "纯 NL 离轴广角冷色调压测", nl_prompt, cfg=4.0,
                   sampler="er_sde", loras=list(style_lo),
                   note="纯自然语言，检验泛化与色调漂移"),
        _eval_item("A3", "A", "无触发词原生 @artist 保留探针",
                   "@artist, 1girl, solo, upper body, looking at viewer, detailed background",
                   cfg=4.0, sampler="er_sde", loras=list(style_lo),
                   note="不填训练触发词；@artist 为底模原生画师占位，观察是否被压制"),
        _eval_item("A4", "A", "双人远景稳定性探针", two_prompt, cfg=4.0,
                   sampler="er_sde", loras=list(style_lo), note="检查人物裂变/多人稳定性"),
        _eval_item("B1", "B", "P1 扫描 CFG 2.5（Tag）", tag_prompt, cfg=2.5,
                   sampler="er_sde", loras=list(style_lo)),
        _eval_item("B2", "B", "P1 扫描 CFG 2.5（NL）", nl_prompt, cfg=2.5,
                   sampler="er_sde", loras=list(style_lo)),
        _eval_item("B3", "B", "P2 扫描 CFG 5.0（Tag）", tag_prompt, cfg=5.0,
                   sampler="er_sde", loras=list(style_lo)),
        _eval_item("B4", "B", "P2 扫描 CFG 5.0（NL）", nl_prompt, cfg=5.0,
                   sampler="er_sde", loras=list(style_lo)),
        _eval_item("C1", "C", "画风 0.75 + 角色 LoRA 0.80 叠层",
                   tag_prompt, cfg=4.0, sampler="er_sde",
                   loras=[{"name": lora_name, "weight": 0.75, "role": lora_role},
                          {"name": "<character_lora>", "weight": 0.80, "role": "character"}]),
        _eval_item("C2", "C", "画风 0.90 + 角色 LoRA 0.80 叠层",
                   tag_prompt, cfg=4.0, sampler="er_sde",
                   loras=[{"name": lora_name, "weight": 0.90, "role": lora_role},
                          {"name": "<character_lora>", "weight": 0.80, "role": "character"}]),
        _eval_item("D1", "D", "画风 LoRA + euler 30 步（Tag）", tag_prompt, cfg=4.0,
                   loras=list(style_lo)),
        _eval_item("D2", "D", "画风 LoRA + euler 30 步（NL）", nl_prompt, cfg=4.0,
                   loras=list(style_lo)),
        _eval_item("D3", "D", "画风 LoRA + Turbo v0.2 12 步（Tag）", tag_prompt,
                   cfg=1.0, steps=12,
                   loras=list(style_lo) + [{"name": "turbo_lora_v0.2", "weight": 1.0,
                                            "role": "turbo"}]),
        _eval_item("D4", "D", "画风 LoRA + Turbo v0.2 12 步（NL）", nl_prompt,
                   cfg=1.0, steps=12,
                   loras=list(style_lo) + [{"name": "turbo_lora_v0.2", "weight": 1.0,
                                            "role": "turbo"}]),
    ]
    return {
        "dataset": dataset,
        "trigger": t,
        "negative": EVAL_NEGATIVE,
        "seed": 20261218,
        "note": "四个正交区块：A 风格/泛化/原生保留，B CFG 宽容度，C 叠层，D 画风 LoRA 在 euler 与 Turbo 下的推理对照。禁止混入未训练的质量标签。",
        "items": items,
    }


def _write_summary(ds, rows: list[dict], files: list[Path], base_model: str | None) -> Path:
    path = ds.pipe_dir / "audit_summary.md"
    lines = [
        "# Anima LoRA 训练后静态体检",
        "",
        f"- 数据集：`{ds.name}`",
        f"- 权重：{len(files)} 档",
        f"- 底模扰动对照：{base_model or '未提供（跳过 ρ_l）'}",
        f"- 生成时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
    ]
    bad = [row for row in rows if row["verdict"] == "FAIL"]
    warned = [row for row in rows if row["verdict"] == "WARN"]
    lines.append("## 结论")
    lines.append("")
    if bad:
        lines.append(f"**{len(bad)} 档硬门禁 FAIL**：这些权重不应直接进入实机跑批。")
    elif warned:
        lines.append(f"**{len(warned)} 档有 WARN**：可继续，但优先按告警排查。")
    else:
        lines.append("**全部档位通过静态门禁（PASS）**。")
    lines.append("")
    lines.append("| checkpoint | step | verdict | blocks | linears | norm | early/late | R_eff | E1 | cos_prev | norm× |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        def fmt(value, pattern="{:.3f}"):
            return "-" if value is None or (isinstance(value, float) and not math.isfinite(value)) else pattern.format(value)
        lines.append(
            f"| {row['checkpoint']} | {row['step'] if row['step'] is not None else '-'} | "
            f"{row['verdict']} | {row['blocks']} | {row['linears']} | "
            f"{fmt(row['global_norm'])} | {fmt(row['early_late_ratio'], '{:.2f}')} | "
            f"{fmt(row['median_r_eff'], '{:.2f}')} | {fmt(row['median_e1'])} | "
            f"{fmt(row['cos_prev'], '{:.4f}')} | {fmt(row['norm_ratio'], '{:.2f}')} |"
        )
    lines += ["", "## 硬门禁 FAIL", ""]
    any_fail = False
    for row in rows:
        for text in row.get("fails", []):
            any_fail = True
            lines.append(f"- `{row['checkpoint']}` — {text}")
    if not any_fail:
        lines.append("- （无）")
    lines += ["", "## 告警", ""]
    any_warn = False
    for row in rows:
        for text in row["warnings"]:
            any_warn = True
            lines.append(f"- `{row['checkpoint']}` — {text}")
    if not any_warn:
        lines.append("- （无）")
    lines += ["", "## 推荐 A/B 验图档位", ""]
    recommended = [row["checkpoint"] for row in rows if row.get("recommended")]
    if recommended:
        lines.append("优先送验图：" + "、".join(f"`{name}`" for name in recommended[:3]))
    else:
        lines.append("未检测到 SATURATION_KNEE；可先取最后 2–3 档做常规 A/B。")
    lines += ["", "## 说明", "",
              "- 静态范数/谱秩只是筛选器，不能替代验图；阈值按 `loraspectra` / `lora-inspector` 的工程启发初值。",
              "- `cos_prev` 与 `norm×` 只在多档输入时计算；`norm×` 相对首个非退化档。"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def cmd_audit(ds, weights: str | None = None, base_model: str | None = None,
              export_eval_matrix: bool = False) -> dict:
    ds.ensure_dirs()
    files = _resolve_weights(ds, weights)
    base_tensors = _load_weights(Path(base_model)) if base_model else None

    prev: dict | None = None
    first_norm: float | None = None
    multi_tier = len(files) > 1
    rows: list[dict] = []
    print(f"[audit] {len(files)} 档权重；纯 CPU（safetensors + numpy）")
    for path in files:
        print(f"  扫描 {path.name}")
        cur = _scan_checkpoint(path, base_tensors=base_tensors)
        cos_prev = None
        norm_ratio = None
        if prev is not None:
            cos_prev, _ratio_prev = _trace_delta(prev, cur)
            if first_norm is None and prev["global_norm"] > 1e-12:
                first_norm = prev["global_norm"]
        if first_norm is None and cur["global_norm"] > 1e-12:
            first_norm = cur["global_norm"]
        if multi_tier and first_norm and cur["global_norm"] > 1e-12:
            norm_ratio = cur["global_norm"] / first_norm
        # 连续两档都保持高余弦才判 SATURATION_KNEE，避免单档随机波动误报。
        prev_cos_prev = rows[-1]["cos_prev"] if rows else None
        knee = bool(prev_cos_prev is not None and prev_cos_prev > 0.985
                    and cos_prev is not None and cos_prev > 0.985
                    and norm_ratio is not None and norm_ratio > 2.0)
        row = {
            "checkpoint": cur["name"],
            "step": cur["step"],
            "verdict": cur["verdict"],
            "blocks": cur["blocks"],
            "linears": cur["linears"],
            "global_norm": cur["global_norm"],
            "early_late_ratio": cur["early_late_ratio"],
            "median_r_eff": cur["median_r_eff"],
            "median_e1": cur["median_e1"],
            "cos_prev": cos_prev,
            "norm_ratio": norm_ratio,
            "saturation_knee": knee,
            "fails": list(cur["fails"]),
            "warnings": list(cur["warnings"]),
            "recommended": False,
        }
        rows.append(row)
        prev = cur

    # SATURATION_KNEE 前后各留一档作为 A/B 候选（最多 3 个）
    eligible = [i for i, row in enumerate(rows) if row["verdict"] != "FAIL"]
    knee_indices = [i for i in eligible if rows[i]["saturation_knee"]]
    if knee_indices:
        candidates: set[int] = set()
        for idx in knee_indices:
            for cand in (idx - 1, idx, idx + 1):
                if cand in eligible:
                    candidates.add(cand)
        for idx in sorted(candidates)[:3]:
            rows[idx]["recommended"] = True
    if not knee_indices or not any(row["recommended"] for row in rows):
        for idx in eligible[-3:]:
            rows[idx]["recommended"] = True

    ds.ensure_dirs()
    report = ds.pipe_dir / "audit_report.csv"
    with open(report, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=REPORT_FIELDS)
        writer.writeheader()
        for row in rows:
            out = {}
            for key in REPORT_FIELDS:
                value = row.get(key)
                if value is None:
                    out[key] = ""
                elif isinstance(value, (list, tuple)):
                    out[key] = "; ".join(str(item) for item in value)
                elif isinstance(value, float):
                    out[key] = f"{value:.6g}"
                else:
                    out[key] = value
            writer.writerow(out)
    summary = _write_summary(ds, rows, files, base_model)
    print(f"  报告 {report}")
    print(f"       {summary}")

    matrix_path = None
    if export_eval_matrix:
        from . import manifest
        mf = manifest.ensure(ds)
        trigger = mf.trigger
        kind = str(mf.cfg("kind", "style") or "style")
        matrix = build_eval_matrix(ds.name, trigger, kind)
        matrix_path = ds.pipe_dir / "eval_matrix.json"
        matrix_path.write_text(json.dumps(matrix, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")
        print(f"  验图矩阵 {matrix_path}（{len(matrix['items'])} 项）")

    fail_count = sum(1 for row in rows if row["verdict"] == "FAIL")
    warn_count = sum(1 for row in rows if row["verdict"] == "WARN")
    return {
        "files": len(files),
        "fail": fail_count,
        "warn": warn_count,
        "report": str(report),
        "summary": str(summary),
        "eval_matrix": str(matrix_path) if matrix_path else "",
    }
