"""Offline regression for the native autotag stage (no model, no network).

The real ML script is replaced with a tiny JSONL mock so these assertions stay
millisecond-fast while still exercising the dataset semantics:

  * style category/copyright/meta tags never reach the caption;
  * ``--only-missing`` skips images with a caption or authoritative booru tags;
  * a single-image OOM is recorded and does not abort the batch;
  * ``--apply`` snapshots existing captions and writes ``per_image.json`` facts.
"""

from __future__ import annotations

import csv
import io
import contextlib
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

KEEP = "--keep" in sys.argv
BUNDLE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BUNDLE / "python"))

from animasl import autotag  # noqa: E402
from animasl import config as cfgmod  # noqa: E402
from animasl import manifest  # noqa: E402
from animasl import state as pstate  # noqa: E402

_tagger_spec = importlib.util.spec_from_file_location(
    "animasl_tagger_test", BUNDLE / "python" / "animasl" / "ml" / "tagger.py")
_tagger = importlib.util.module_from_spec(_tagger_spec)
assert _tagger_spec.loader is not None
_tagger_spec.loader.exec_module(_tagger)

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
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = fn(*args, **kwargs)
    return result, buf.getvalue()


def test_tagger_metadata() -> None:
    """Cover both PixAI ONNX export layouts and the transformers fallbacks."""
    data = {
        "num_classes": 4,
        "categories": [
            {"name": "general", "offset": 0, "count": 2,
             "tags": ["1girl", "long_hair"]},
            {"name": "rating", "offset": 2, "count": 2,
             "tags": ["rating:g", "rating:s"]},
        ],
    }
    tags, splits, img_size = _tagger._parse_pixai_onnx_metadata(data)
    check(tags == ["1girl", "long_hair", "rating:g", "rating:s"]
          and splits == [("general", 2, 0), ("rating", 2, 2)]
          and img_size == 1008,
          f"PixAI ONNX tags.json（categories 数组）解析（{tags}, {splits}, {img_size}）")

    tags_dict, splits_dict, _ = _tagger._parse_pixai_onnx_metadata({
        "general": {"offset": 0, "count": 1, "tags": ["solo"]},
        "rating": {"offset": 1, "count": 1, "tags": ["rating:e"]},
    })
    check(tags_dict == ["solo", "rating:e"] and splits_dict == [("general", 1, 0),
                                                                 ("rating", 1, 1)],
          f"PixAI ONNX tags.json（dict 形式）解析（{tags_dict}, {splits_dict}）")

    cfg_tags, cfg_splits = _tagger._parse_pixai_config({
        "tags": ["solo", "explicit"],
        "tags_split": [["general", 1], ["rating", 1]],
        "img_size": 1008,
    })
    check(cfg_tags == ["solo", "explicit"] and cfg_splits == [("general", 1),
                                                               ("rating", 1)],
          f"PixAI config.json 解析（{cfg_tags}, {cfg_splits}）")

    tmp = Path(tempfile.mkdtemp(prefix="_tagger_meta_"))
    try:
        check(not _tagger._pixai_local_ready(tmp), "PixAI 空目录不误判为可本地加载")
        (tmp / "config.json").write_text("{}", encoding="utf-8")
        check(not _tagger._pixai_local_ready(tmp), "PixAI 只有 config 也不误判为完整")
        (tmp / "model.safetensors").write_bytes(b"")
        check(_tagger._pixai_local_ready(tmp), "PixAI config + 权重才认本地完整")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    class _Logits:
        logits = "model-output-logits"

    check(_tagger._unwrap_logits(_Logits()) == "model-output-logits"
          and _tagger._unwrap_logits({"logits": "dict-logits"}) == "dict-logits"
          and _tagger._unwrap_logits(("tuple-logits",)) == "tuple-logits",
          "PixAI 模型输出兼容 ModelOutput / dict / tuple")

    import numpy as np
    from PIL import Image

    class _OnnxInput:
        type = "tensor(float16)"

    class _OnnxSession:
        def get_inputs(self):
            return [_OnnxInput()]

    check(_tagger._onnx_input_dtype(_OnnxSession(), np) is np.float16,
          "ONNX 输入 dtype 按 session 声明选择 FP16")
    camie = object.__new__(_tagger.CamieBackend)
    camie.np = np
    camie.input_dtype = np.float16
    camie.img_size = 32
    pixels = camie._preprocess(Image.new("RGB", (32, 32), (120, 80, 40)))
    check(pixels.dtype == np.float16 and pixels.shape == (1, 3, 32, 32),
          f"Camie 预处理按模型 dtype 投喂（{pixels.dtype}/{pixels.shape}）")


def main() -> int:
    test_tagger_metadata()
    home = Path(tempfile.mkdtemp(prefix="_autotag_"))
    try:
        cfg = cfgmod.Config.load(home=str(home))
        ds = cfg.dataset("demo")
        for sub in ("images", "00_raw", "_pipeline"):
            (ds.root / sub).mkdir(parents=True, exist_ok=True)

        mf = manifest.Manifest(ds.manifest_file).create("demo", trigger="@test", source="manual")
        mf.set_cfg("kind", "style")
        mf.set_stage("init", "done")
        mf.save()

        for name in ("0001.png", "0002.png", "0003.png", "0004.png"):
            (ds.images_dir / name).write_bytes(b"png")
        (ds.images_dir / "0002.txt").write_text("existing caption", encoding="utf-8")
        (ds.pipe_dir / "raw_posts.jsonl").write_text(
            json.dumps({"filename": "0003.png", "tags": ["1girl", "solo"]}) + "\n",
            encoding="utf-8",
        )

        mock = home / "mock_tagger.py"
        mock.write_text(
            "import argparse, json, sys\n"
            "p = argparse.ArgumentParser()\n"
            "p.add_argument('--batch-manifest')\n"
            "p.add_argument('--backend'); p.add_argument('--model-dir')\n"
            "p.add_argument('--device'); p.add_argument('--general-thr')\n"
            "p.add_argument('--character-thr'); p.add_argument('--rating-thr')\n"
            "a = p.parse_args()\n"
            "items = json.load(open(a.batch_manifest, encoding='utf-8'))\n"
            "for i, item in enumerate(items, 1):\n"
            "    name = str(item['image'])\n"
            "    if name.endswith('0004.png'):\n"
            "        rec = {'id': str(item['id']), 'status': 'oom', 'error': 'CUDA out of memory'}\n"
            "    else:\n"
            "        rec = {'id': str(item['id']), 'status': 'ok', 'seconds': 0.01, 'categories': {\n"
            "            'general': {'1girl': 0.95, 'long_hair': 0.80, '>_<': 0.75},\n"
            "            'character': {'some_character': 0.70},\n"
            "            'Style': {'anime_coloring': 0.91},\n"
            "            'copyright': {'some_series': 0.60},\n"
            "            'meta': {'highres': 0.55},\n"
            "            'rating': {'rating:e': 0.93},\n"
            "        }}\n"
            "    print(json.dumps(rec, ensure_ascii=False), flush=True)\n"
            "    print('@@PROGRESS ' + json.dumps({'done': i, 'total': len(items), 'msg': 'tag'}), file=sys.stderr, flush=True)\n",
            encoding="utf-8",
        )
        autotag.TAGGER = mock
        autotag.cfgmod.find_ml_python = lambda cfg: sys.executable  # type: ignore[assignment]

        res, out = run_quiet(autotag.cmd_autotag, ds, apply=True)
        check(res.get("ok") == 1 and res.get("skipped") == 2 and res.get("oom") == 1,
              f"批次统计：ok=1 skipped=2 oom=1（实际 {res}）")

        caption = (ds.images_dir / "0001.txt").read_text(encoding="utf-8")
        check("1girl" in caption and "long hair" in caption and "some character" in caption
              and "explicit" in caption,
              f"保留 general/character/rating 标签（实际 {caption!r}）")
        check("anime coloring" not in caption and "some series" not in caption
              and "highres" not in caption,
              f"style 数据集不泄漏 style/copyright/meta 标签（实际 {caption!r}）")
        check("rating:" not in caption and "rating " not in caption,
              f"rating 以裸值写入 caption（实际 {caption!r}）")
        check(">_<" in caption,
              f"符号标签的下划线保持原样（实际 {caption!r}）")

        with open(ds.pipe_dir / "autotag_report.csv", encoding="utf-8", newline="") as fh:
            report = {row["file"]: row for row in csv.DictReader(fh)}
        check(report["0002.png"]["status"] == "skipped-txt", "已有非空 caption 的图被跳过")
        check(report["0003.png"]["status"] == "skipped-booru", "已有 booru 权威标签的图被跳过")
        check(report["0001.png"]["rating"] == "explicit", "rating:e -> explicit")
        check(report["0001.png"]["dropped_cats"].startswith("style:1"),
              f"报告记录被丢弃类别（{report['0001.png']['dropped_cats']}）")
        check(report["0004.png"]["status"] == "oom", "单图 OOM 被记录且不中断批次")

        # rating 只有在显式 drop 时才剥离；默认必须保留
        _res_drop, _ = run_quiet(
            autotag.cmd_autotag, ds, drop_categories="style,copyright,meta,rating",
            overwrite=True, apply=True)
        caption_drop = (ds.images_dir / "0001.txt").read_text(encoding="utf-8")
        check("explicit" not in caption_drop,
              f"显式 drop rating 时不写评级（实际 {caption_drop!r}）")

        st = pstate.State.load(ds)
        check(st.get("0001.png").get("caption_source") == "autotag",
              "per_image.json 记 caption_source=autotag")
        check("oom" in out or "完成" in out, "完成日志可见")

        # Second pass with overwrite: now 0001/0002 have captions, so the
        # pre-write snapshot must contain them.
        res2, _ = run_quiet(autotag.cmd_autotag, ds, overwrite=True, apply=True)
        snap_root = ds.pipe_dir / "captions_prev"
        snaps = sorted(p for p in snap_root.iterdir() if p.is_dir()) if snap_root.exists() else []
        check(bool(snaps) and (snaps[-1] / "0001.txt").exists(),
              f"apply 前生成 caption 快照（{snaps[-1].name if snaps else '无'}）")
        check(res2.get("written", 0) >= 1, "overwrite 模式会重写已有 caption")

        # 大数据集回归：stdout 的 JSONL 结果不能被日志限长逻辑裁掉
        big = home / "big_tagger.py"
        big.write_text(
            "import argparse, json\n"
            "p = argparse.ArgumentParser(); p.add_argument('--batch-manifest'); p.parse_known_args()\n"
            "for i in range(1, 501): print(json.dumps({'id': str(i), 'status': 'ok'}), flush=True)\n",
            encoding="utf-8",
        )
        big_manifest = home / "big_batch.json"
        big_manifest.write_text("[]", encoding="utf-8")
        big_results, big_error = autotag._run_batch(
            sys.executable, big, big_manifest, [])
        check(len(big_results) == 500 and not big_error,
              f"500 张的 JSONL 结果全部保留（实际 {len(big_results)} 条，error={big_error!r}）")

        print(f"\n[autotag-offline] {passed} 项通过"
              + (f"，{len(errors)} 项失败:\n- " + "\n- ".join(errors) if errors else "，ALL OK"))
        return 1 if errors else 0
    finally:
        if KEEP:
            print(f"[autotag-offline] --keep：现场留在 {home}")
        else:
            resolved = home.resolve()
            if resolved.is_dir() and resolved.name.startswith("_autotag_"):
                shutil.rmtree(resolved, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
