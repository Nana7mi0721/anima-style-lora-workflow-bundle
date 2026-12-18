"""audit 阶段的离线自测：合成微型 safetensors，验证 L1/L2/L3/L4 与验图矩阵。

不依赖 GPU / torch / E:/LoRA_Train；临时数据集落在系统 temp 下。
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

BUNDLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUNDLE / "python"))

from safetensors.numpy import save_file  # noqa: E402

from animasl import audit, config, manifest  # noqa: E402

checks = 0
errors: list[str] = []

LAYER_NAMES = [
    "self_attn_q_proj", "self_attn_k_proj", "self_attn_v_proj", "self_attn_o_proj",
    "cross_attn_q_proj", "cross_attn_k_proj", "cross_attn_v_proj", "cross_attn_o_proj",
    "mlp_fc1", "mlp_fc2",
]


def check(ok: bool, msg: str) -> None:
    global checks
    checks += 1
    print(("  ok   " if ok else "  FAIL ") + msg)
    if not ok:
        errors.append(msg)


def orth(dim: int, rank: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(dim, rank)))
    return np.ascontiguousarray(q, dtype=np.float32)


def make_tensors(*, dim: int = 8, rank: int = 4, scale: float = 1.0,
                 rank_collapse: bool = False, early_boost: float = 1.0) -> dict:
    tensors: dict[str, np.ndarray] = {}
    for block in range(28):
        for idx, name in enumerate(LAYER_NAMES):
            layer = f"lora_unet_blocks_{block}_{name}"
            b = orth(dim, rank, block * 100 + idx + 1) * scale
            a = orth(dim, rank, block * 100 + idx + 5001).T
            if early_boost != 1.0 and block <= 7:
                b = b * early_boost
            if rank_collapse and block >= 8:
                b = b.copy()
                b[:, 1:] = 0.0
                a = a.copy()
                a[1:, :] = 0.0
            tensors[layer + ".lora_down.weight"] = np.ascontiguousarray(a, dtype=np.float32)
            tensors[layer + ".lora_up.weight"] = np.ascontiguousarray(b, dtype=np.float32)
            tensors[layer + ".alpha"] = np.array(float(rank), dtype=np.float32)
    return tensors


def save(path: Path, tensors: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path))


def save_bf16(path: Path, tensors: dict) -> None:
    """手写 BF16 safetensors（不依赖 torch），验证纯 numpy 解码兜底。"""
    import struct

    header: dict[str, dict] = {}
    chunks: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        a = np.ascontiguousarray(arr, dtype=np.float32)
        bits = (a.view(np.uint32) >> 16).astype(np.uint16)
        raw = bits.tobytes()
        header[name] = {
            "dtype": "BF16",
            "shape": list(a.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
        chunks.append(raw)
    blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
    blob += b" " * ((8 - len(blob) % 8) % 8)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + b"".join(chunks))


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="audit-offline-"))
    try:
        home = tmp / "home"
        cfg = config.Config.load(home=str(home))
        ds = cfg.dataset("demo")
        ds.ensure_dirs()
        m = manifest.ensure(ds)
        m.data["trigger"] = "@demo_style"
        m.save()

        weights = tmp / "weights"
        normal = make_tensors()
        save(weights / "normal.safetensors", normal)
        nan = {k: v.copy() for k, v in normal.items()}
        first = next(iter(nan))
        nan[first].flat[0] = np.nan
        save(weights / "nan.safetensors", nan)
        orig = dict(normal)
        orig["_orig_mod.__audit_probe__"] = np.zeros((1,), dtype=np.float32)
        save(weights / "orig_mod.safetensors", orig)
        llm = dict(normal)
        llm["lora_unet_llm_adapter_0_proj.lora_down.weight"] = np.zeros((4, 8), dtype=np.float32)
        llm["lora_unet_llm_adapter_0_proj.lora_up.weight"] = np.zeros((8, 4), dtype=np.float32)
        save(weights / "llm_adapter.safetensors", llm)
        save(weights / "rank_collapse.safetensors", make_tensors(rank_collapse=True))
        save(weights / "early_heavy.safetensors", make_tensors(early_boost=2.0))

        print("\n[L1/L2/L3 单档]")
        normal_scan = audit._scan_checkpoint(weights / "normal.safetensors")
        check(normal_scan["blocks"] == 28 and normal_scan["linears"] == 280,
              f"正常权重覆盖 28 blocks / 280 linears（{normal_scan['blocks']}/{normal_scan['linears']}）")
        check(normal_scan["verdict"] == "PASS",
              f"正常权重 PASS（{normal_scan['verdict']}：{normal_scan['warnings']}）")
        check(abs((normal_scan["median_r_eff"] or 0) - 4.0) < 0.01,
              f"满秩微型层 R_eff≈4（{normal_scan['median_r_eff']:.3f}）")

        print("\n[BF16 权重兼容]")
        bf16_path = weights / "normal_bf16.safetensors"
        save_bf16(bf16_path, normal)
        bf16_loaded = audit._load_weights(bf16_path)
        check(bf16_loaded["lora_unet_blocks_0_self_attn_q_proj.lora_down.weight"].dtype == np.float32,
              "BF16 权重用纯 numpy 解码为 float32")
        bf16_scan = audit._scan_checkpoint(bf16_path)
        check(bf16_scan["blocks"] == 28 and bf16_scan["linears"] == 280,
              f"BF16 权重可读且覆盖完整（{bf16_scan['blocks']}/{bf16_scan['linears']}）")
        check(not bf16_scan["fails"],
              f"BF16 权重无 L1 FAIL（{bf16_scan['fails']}）")

        nan_scan = audit._scan_checkpoint(weights / "nan.safetensors")
        check(nan_scan["verdict"] == "FAIL" and any("NAN_INF" in x for x in nan_scan["fails"]),
              f"NaN 触发 L1 FAIL（{nan_scan['fails']}）")
        orig_scan = audit._scan_checkpoint(weights / "orig_mod.safetensors")
        check(orig_scan["verdict"] == "FAIL" and any("ORIG_MOD" in x for x in orig_scan["fails"]),
              f"_orig_mod. 触发 L1 FAIL（{orig_scan['fails']}）")
        llm_scan = audit._scan_checkpoint(weights / "llm_adapter.safetensors")
        check(llm_scan["verdict"] == "FAIL" and any("LLM_ADAPTER" in x for x in llm_scan["fails"]),
              f"llm_adapter 键触发 L1 FAIL（{llm_scan['fails']}）")
        rank_scan = audit._scan_checkpoint(weights / "rank_collapse.safetensors")
        check(any("RANK_COLLAPSE_WARN" in x for x in rank_scan["warnings"]),
              f"块 8–27 秩塌缩触发 L3 WARN（{rank_scan['warnings']}）")
        check(any("MEMORIZATION_WARN" in x for x in rank_scan["warnings"]),
              "秩塌缩同时触发首位能量集中 MEMORIZATION_WARN")
        early_scan = audit._scan_checkpoint(weights / "early_heavy.safetensors")
        check(any("COMP_LOCK_WARN" in x for x in early_scan["warnings"]),
              f"浅层偏重触发 L2 COMP_LOCK_WARN（{early_scan['early_late_ratio']:.2f}）")

        print("\n[L4 轨迹 + eval matrix]")
        traj = tmp / "traj"
        # 同一方向、逐步放大：cos≈1，第三步 norm 2.1× -> SATURATION_KNEE
        save(traj / "demo-000001.safetensors", make_tensors())
        save(traj / "demo-000002.safetensors", make_tensors())
        save(traj / "demo-000003.safetensors", make_tensors(scale=2.1))
        result = audit.cmd_audit(ds, weights=str(traj), export_eval_matrix=True)
        check(result["files"] == 3, f"轨迹 3 档（{result['files']}）")
        report = Path(result["report"])
        check(report.is_file(), "写出 audit_report.csv")
        rows = report.read_text(encoding="utf-8").splitlines()
        check(len(rows) == 4, f"报告 1 表头 + 3 档（{len(rows)} 行）")
        import csv
        with open(report, encoding="utf-8", newline="") as fh:
            parsed = list(csv.DictReader(fh))
        check(parsed[-1]["saturation_knee"].lower() == "true",
              f"第三步标记 SATURATION_KNEE（{parsed[-1]['saturation_knee']}）")
        summary = Path(result["summary"]).read_text(encoding="utf-8")
        check("SATURATION" in summary or "推荐" in summary, "audit_summary.md 有推荐段")
        check("demo-000003.safetensors" in summary, "推荐档位包含轨迹末档")

        matrix_path = Path(result["eval_matrix"])
        check(matrix_path.is_file(), "导出 _pipeline/eval_matrix.json")
        matrix = json.loads(matrix_path.read_text(encoding="utf-8"))
        check(len(matrix["items"]) == 14, f"验图矩阵 14 项（{len(matrix['items'])}）")
        blocks = {}
        for item in matrix["items"]:
            blocks[item["block"]] = blocks.get(item["block"], 0) + 1
        check(blocks == {"A": 4, "B": 4, "C": 2, "D": 4},
              f"A/B/C/D = 4/4/2/4（{blocks}）")
        check(all(item["negative"] == audit.EVAL_NEGATIVE for item in matrix["items"]),
              "负向提示词全部统一")
        raw = matrix_path.read_text(encoding="utf-8")
        check("score_9" not in raw, "验图矩阵没有混入未训练的 score_9")
        by_id = {item["id"]: item for item in matrix["items"]}
        check(all(any(l["name"] == "demo_style_lora" for l in item["loras"])
                  for item in matrix["items"]),
              "全部 14 项都挂载画风 LoRA")
        check(all(by_id[i]["sampler"] == "er_sde"
                  for i in ("A1", "A2", "A3", "A4", "B1", "B2", "B3", "B4", "C1", "C2")),
              "A/B/C 区统一 er_sde 采样器")
        check(all(by_id[i]["sampler"] == "euler" for i in ("D1", "D2", "D3", "D4")),
              "D 区对照 euler 采样器")
        check(by_id["A2"]["prompt"].startswith("@demo_style. ")
              and "painterly" not in by_id["A2"]["prompt"],
              "A2 带触发词前缀且不含画风词")
        check("@artist" in by_id["A3"]["prompt"] and "@demo_style" not in by_id["A3"]["prompt"],
              "A3 为无触发词原生 @artist 探针")
        check(all(any(l["name"] == "turbo_lora_v0.2" for l in by_id[i]["loras"])
                  and any(l["name"] == "demo_style_lora" for l in by_id[i]["loras"])
                  for i in ("D3", "D4")),
              "D3/D4 同时挂画风 LoRA 与 Turbo LoRA")
        no_trigger = {"A3"}
        missing_trigger = [item["id"] for item in matrix["items"]
                           if item["id"] not in no_trigger and "@demo_style" not in item["prompt"]]
        check(matrix["trigger"] == "@demo_style"
              and all("@demo_style" in item["prompt"]
                      for item in matrix["items"] if item["id"] not in no_trigger)
              and "@demo_style" not in by_id["A3"]["prompt"],
              f"触发词自动填入（仅 A3 无触发词；缺：{missing_trigger}）")
        check(any("turbo_lora_v0.2" in l["name"] for item in matrix["items"] for l in item["loras"]),
              "D 区块含 Turbo LoRA v0.2 占位")
        check(any(l["weight"] == 0.75 for item in matrix["items"] for l in item["loras"])
              and any(l["weight"] == 0.90 for item in matrix["items"] for l in item["loras"]),
              "C 区块含 0.75 / 0.90 两档画风权重")

        print("\n[SATURATION_KNEE 连续两档]")
        traj2 = tmp / "traj_knee"
        save(traj2 / "demo-000001.safetensors", make_tensors())
        save(traj2 / "demo-000002.safetensors", make_tensors(scale=-1.0))
        save(traj2 / "demo-000003.safetensors", make_tensors(scale=-2.1))
        knee_partial = audit.cmd_audit(ds, weights=str(traj2))
        with open(knee_partial["report"], encoding="utf-8", newline="") as fh:
            knee_rows = list(csv.DictReader(fh))
        check(knee_rows[2]["saturation_knee"].lower() != "true",
              "单档高余弦不误报 SATURATION_KNEE")
        save(traj2 / "demo-000004.safetensors", make_tensors(scale=-2.2))
        knee_full = audit.cmd_audit(ds, weights=str(traj2))
        with open(knee_full["report"], encoding="utf-8", newline="") as fh:
            knee_rows2 = list(csv.DictReader(fh))
        check(knee_rows2[3]["saturation_knee"].lower() == "true",
              "连续两档高余弦 + norm>2 才标 SATURATION_KNEE")

        print("\n[FAIL 原因输出]")
        fail_result = audit.cmd_audit(ds, weights=str(weights / "nan.safetensors"))
        with open(fail_result["report"], encoding="utf-8", newline="") as fh:
            fail_rows = list(csv.DictReader(fh))
        check(fail_result["fail"] == 1 and "NAN_INF" in fail_rows[0].get("fails", ""),
              f"audit_report.csv 保留 FAIL 原因（{fail_rows[0].get('fails', '')}）")
        fail_summary = Path(fail_result["summary"]).read_text(encoding="utf-8")
        check("NAN_INF" in fail_summary and "硬门禁 FAIL" in fail_summary,
              "audit_summary.md 写出硬门禁 FAIL 详情")
        check("优先送验图" not in fail_summary,
              "FAIL 档位不进入 A/B 推荐")
        check(fail_rows[0].get("norm_ratio", "") == "",
              "单档输入不计算 norm_ratio")

        print("\n[WO-24 排序、E1 与空层]")
        order_dir = tmp / "order"
        save(order_dir / "asabu202_style_lora.safetensors", normal)
        save(order_dir / "demo-00000300.safetensors", normal)
        order_result = audit.cmd_audit(ds, weights=str(order_dir))
        with open(order_result["report"], encoding="utf-8", newline="") as fh:
            order_rows = list(csv.DictReader(fh))
        check(order_rows[0]["checkpoint"] == "demo-00000300.safetensors"
              and audit._step_of(Path("asabu202_style_lora.safetensors")) is None,
              "步数只取尾部后缀，asabu202 不会误排到 step00000300 之前")

        rank32 = {
            "lora_unet_blocks_0_self_attn_q_proj.lora_down.weight":
                np.eye(32, dtype=np.float32),
            "lora_unet_blocks_0_self_attn_q_proj.lora_up.weight":
                np.diag(np.array([2.0] + [1.0] * 31, dtype=np.float32)),
            "lora_unet_blocks_0_self_attn_q_proj.alpha": np.array(32.0, dtype=np.float32),
        }
        rank32_layers, _, _, _ = audit._layer_info(rank32)
        rank32_info = rank32_layers["lora_unet_blocks_0_self_attn_q_proj"]
        check(abs(rank32_info["e1"] - (4.0 / 35.0)) < 1e-6,
              f"Rank 32/E1 按奇异值平方能量占比计算（实际 {rank32_info['e1']:.6f}）")

        empty_path = weights / "empty_layers.safetensors"
        save_file({"unrelated": np.zeros((1,), dtype=np.float32)}, str(empty_path))
        empty_scan = audit._scan_checkpoint(empty_path)
        check(empty_scan["verdict"] == "FAIL"
              and "NO_VALID_LORA_LAYERS" in empty_scan["fails"],
              f"没有成对 LoRA 层时硬门禁 FAIL（{empty_scan['fails']}）")

        matrix_char = audit.build_eval_matrix("demo", "@demo", "character")
        check(all(any(lo["name"] == "demo_lora" for lo in item["loras"])
                  for item in matrix_char["items"]),
              "非 style 类型验图矩阵按 makecfg 规则命名 <name>_lora")

        print(f"\n[audit-offline] {checks - len(errors)}/{checks} 项通过")
        if errors:
            print("[audit-offline] 失败项：")
            for item in errors:
                print("  - " + item)
            return 1
        print("[audit-offline] ALL OK")
        return 0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
