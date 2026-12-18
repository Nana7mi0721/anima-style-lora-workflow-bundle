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
        try:
            import torch
            from safetensors.torch import save_file as save_torch

            bf16_path = weights / "normal_bf16.safetensors"
            save_torch(
                {k: torch.tensor(v, dtype=torch.bfloat16) for k, v in normal.items()},
                str(bf16_path),
            )
            bf16_scan = audit._scan_checkpoint(bf16_path)
            check(bf16_scan["blocks"] == 28 and bf16_scan["linears"] == 280,
                  f"BF16 权重可读且覆盖完整（{bf16_scan['blocks']}/{bf16_scan['linears']}）")
            check(not bf16_scan["fails"],
                  f"BF16 权重无 L1 FAIL（{bf16_scan['fails']}）")
        except ImportError:
            print("  skip  torch 不可用，跳过 BF16 用例")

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
        no_trigger = {"A2", "A3", "B2", "B4", "D2", "D4"}
        missing_trigger = [item["id"] for item in matrix["items"]
                           if item["id"] not in no_trigger and "@demo_style" not in item["prompt"]]
        check(matrix["trigger"] == "@demo_style"
              and all("@demo_style" in item["prompt"]
                      for item in matrix["items"] if item["id"] not in no_trigger),
              f"触发词自动填入（A2 纯 NL / A3 无触发词除外；缺：{missing_trigger}）")
        check(any("turbo_lora_v0.2" in l["name"] for item in matrix["items"] for l in item["loras"]),
              "D 区块含 Turbo LoRA v0.2 占位")
        check(any(l["weight"] == 0.75 for item in matrix["items"] for l in item["loras"])
              and any(l["weight"] == 0.90 for item in matrix["items"] for l in item["loras"]),
              "C 区块含 0.75 / 0.90 两档画风权重")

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
