# `anima-style-lora-caption` 全量审查报告

- **审查基线**：仓库 `anima-style-lora-caption`（commit `9835b99916f862e84d65c5daffd2943dd06654e1`，共 26 个文件 / 6,420 行）
- **基线测试**：`python3 -m unittest discover -s tests -v` — 14/14 通过（0.587s）
- **审查方式**：全量静态代码审查 + 规则 SSOT 交叉一致性校验 + 定向边界探针实测复现

---

## 一、总体评价

插件整体架构清晰，SSOT（`rules/`）与端到端 6 阶段 CLI 流水线设计成熟，在原子落盘（`mkstemp` + `fsync` + `os.replace`）、在线 3 态隔离（`VALID`/`INVALID`/`UNVERIFIED`）、SQLite 缓存、声明式 `overrides.json` 与分级裁剪（`trim_tiers`）等工程设计上非常扎实。

但在全量深挖后，共发现 **5 个 P0 阻断级缺陷**、**6 个 P1 逻辑/契约缺陷** 与 **3 组 P2 工程卫生与健壮性问题**。其中多个 P0 缺陷属于**跨脚本联动的系统性问题**（单个脚本的单元测试绿灯，但真实端到端数据流一跑即爆），建议按本文的根治方案一次性闭环修复并补齐回归测试。

| 优先级 | 编号 | 核心问题摘要 | 影响范围 | 验证状态 |
|---|---|---|---|---|
| **P0** | P0-1 | `infer_slot()` 无法返回槽位 `4` 且缺失 NSFW 槽位 `3` 词库，导致轻量预设 100% 死代码且 `tag_table.csv` 反噬降级结构化字段 | `common.py`, `build_tag_table.py`, `parse_descriptions.py`, `slots.json` | 静态+实测确认 |
| **P0** | P0-2 | `parse_descriptions.py` 将 `speech bubble`/`sound effects` 误判为 `watermark.present=true`，导致纯漫画无水印图在 Gate 1 必报 `watermark_mismatch` | `parse_descriptions.py`, `merge_captions.py`, `validate_captions.py` | 实测复现 |
| **P0** | P0-3 | `validate_captions.py --online` 缺少 `--char-roster`，将 Animadex 解析出的标准角色名全判 `INVALID` 并阻断写回 | `validate_captions.py`, `lookup_chars.py` | 静态确认 |
| **P0** | P0-4 | `build_tag_table.py` 按未清洗原串入表且 `merge_captions.py` 的 `KEEP` 分支绕过 `normalize_token()`，噪声/标点/中文直通成品；`parse_descriptions.py` 未拆分 `;` 多词目标 | `build_tag_table.py`, `merge_captions.py`, `parse_descriptions.py` | 实测复现 |
| **P0** | P0-5 | 多子目录数据集或同 stem 不同后缀图全链路按裸 `stem` 索引，引发静默覆盖与跨目录错配写回 | 全部 6 个阶段脚本 | 静态确认 |
| **P1** | P1-1 | `rules/slots.json` 缺失 `hetero`/`yuri`/`yaoi`/`bisexual`，`merge_captions.py` 与 `validate_captions.py` 规则打架；`build_tag_table.py` 漏判 `1girl+1boy` | `slots.json`, `merge_captions.py`, `validate_captions.py`, `build_tag_table.py` | 实测复现 |
| **P1** | P1-2 | `validate_captions.py` 对非 `@` 裸词触发词 100% 误报 `stray_at_symbol` | `validate_captions.py` | 静态确认 |
| **P1** | P1-3 | `two-source` 模式下 C 源幻觉可注入关系词顶掉 B 源 `solo`，且 `open mouth` 会无条件覆盖 B 源 `closed mouth` | `merge_captions.py` | 实测复现 |
| **P1** | P1-4 | 角色前缀剥离无保护词过滤，遇到 `aqua_(konosuba)`/`red_(pokemon)` 等角色名会破坏 `aqua hair`/`red eyes` 等正常标签 | `common.py`, `merge_captions.py` | 静态确认 |
| **P1** | P1-5 | `workflow.md` 提示词要求未命中角色写 `"unknown"`，但 `parse_descriptions.py` 未过滤 `"unknown"` 导致污染槽位 1 | `workflow.md`, `parse_descriptions.py`, `prompt_templates.json` | 静态确认 |
| **P1** | P1-6 | `--valid-dict` 参数链路在 Stage 3/4 断裂；`apply_captions.py --apply` 省略 `--validation-report` 可静默绕过门禁 | `merge_captions.py`, `validate_captions.py`, `apply_captions.py` | 静态确认 |
| **P2** | P2-1~3 | 规则/文档漂移、在线别名建议串行无批处理、SQLite `IN` 未分块、同秒备份覆盖、每词重复构 `set` 等 | 多文件 | 静态确认 |

---

## 二、P0 阻断级缺陷（必须优先根治）

### P0-1：`infer_slot()` 永远无法返回槽位 `"4"` 且缺失 NSFW 槽位 `"3"` 词库

**定位**：
- `scripts/common.py:394-439`（`infer_slot`）
- `scripts/build_tag_table.py:126-141`（`_choose_preset`）、`237-239`、`319`
- `scripts/parse_descriptions.py:325-326`（`parse_single_stem`）
- `rules/slots.json`

**问题根因与连锁反应**：
1. `common.infer_slot()` 在没有 `tag_table_slots` 时，全函数仅能返回 `"1"`、`"3"`、`"5"`、`"6"`、`"7"` 或 `default_slot="2"`，**没有任何分支能返回 `"4"`**；同时 `rules/slots.json` 的 `pose_tokens` 未包含性行为/生殖器/体液词（`sex`、`vaginal`、`pussy`、`penis`、`cum`、`missionary`、`cowgirl position` 等），导致来自 Source A/C 的这些词也全部落入槽位 `"2"`（与 `Anima_style_LoRA_打标指南.md:122` 规定的槽位 3 矛盾）。
2. 在 `build_tag_table.py:237-239` 中，`present_slots` 完全由 `infer_slot()` 填充，因此 `"4"` 永远在 `missing_slots` 中。这导致 `_choose_preset()` 中的两个轻量分支：
   - `missing_set <= {"5", "6"}` → `"composition_only"`
   - `missing_set <= {"1", "5", "6"}` → `"people_and_composition"`
   以及 `priority = "skip"` **在数学上恒为不可达死代码**——文档重点宣传的“缺口驱动轻量预设”实际从未生效。
3. 更严重的反噬：`build_tag_table.py:319` 将 `indoors`、`bedroom`、`white background`、`sex`、`cum` 全部以 `slot="2"` 写入 `tag_table.csv`。随后当 `parse_descriptions.py --tag-table tag_table.csv` 解析子代理输出的 `"SCENE": ["indoors"]` 或 `"ACTS": ["sex"]` 时，`parse_descriptions.py:325-326` 对 `SCENE`/`ACTS`/`FLUIDS` 调用了 `infer_slot(..., tag_table_slots=tag_table_slots)`，结果 `tag_table.csv` 里自动推导出的错误 `"2"` **反过来覆盖了子代理明确填好的槽位 4 / 槽位 3**。

**根治方案**：
1. 在 `rules/slots.json` 中补齐两个 SSOT 词库：
   - `slot3_nsfw_tokens`（覆盖常见性行为、体位、生殖器、体液标签，与 `merge_captions.py` 的 `DEFAULT_POSE_ORDER` 后半段收敛为单一事实源）；
   - `slot4_scene_tokens`（覆盖高频地点、背景、家具、自然环境与道具词，如 `indoors`/`outdoors`/`simple background`/`white background`/`bedroom`/`classroom`/`blue sky`/`cloud`/`window`/`bed`/`couch` 等，辅以 `endswith(" background")` 规则）。
2. 在 `common.infer_slot()` 中接入上述两个词库，使其完整支持 `1..7` 全部槽位。
3. 在 `parse_descriptions.py:325` 中，将 `SCENE`、`ACTS`、`FLUIDS` 加入字段槽位优先白名单（与 `POSE`、`COMPOSITION`、`WATERMARK`、`TEXT`、`LIGHTING` 保持一致），杜绝自动生成的 `tag_table.csv` 默认槽位覆盖视觉结构化字段。

---

### P0-2：`parse_descriptions.py` 水印台账被场景文字污染，击穿 `speech bubble` 解耦机制

**定位**：
- `scripts/parse_descriptions.py:341-344`
- `scripts/merge_captions.py:360-362, 652-655`
- `scripts/validate_captions.py:90-94, 272-280`

**问题根因与复现结果**：
`parse_descriptions.py:341-344` 直接以槽位 7 非空来判定水印是否存在：
```python
"watermark": {
    "present": bool(slots.get("7")),
    "tokens": list(slots.get("7", [])),
},
```
而 `TEXT` 字段（`speech bubble`、`thought bubble`、`sound effects`）同样映射到槽位 `"7"`。当一张漫画/插画**无水印但有对话框或拟声词**时，实测复现结果如下：
1. `parse_descriptions.py` 输出 `"watermark": {"present": true, "tokens": ["speech bubble", "sound effects"]}`；
2. `merge_captions.py:361` 读到 `watermark.present == True`，无法清除 Source A/C 残留的误标 `watermark`；
3. `validate_captions.py:90-91` 将 `supplement.json` 作为 `--watermark-ledger` 加载后，得到 `expected = True`，但 `has_wm = bool(tok_set & wm_tokens)` 为 `False`（因 `speech bubble` 不在 `watermark_tokens` 中），最终触发 Gate 1 硬错误：
   `{'watermark_mismatch': [{'stem': '0001', 'expected': True, 'actual': False}]}`。

（现有 `test_14` 因手工构造 `sup_rec` 和 `ledger.json`，跳过了 `parse_descriptions.py` 而未能捕获此 Bug。）

**根治方案**：
1. `parse_descriptions.py:341-344` 必须按 `rules["slots"]["watermark_tokens"]` 与 `rules["slots"]["scene_text_tokens"]` 拆分统计：
   ```python
   wm_set = set(rules.get("slots", {}).get("watermark_tokens", []))
   st_set = set(rules.get("slots", {}).get("scene_text_tokens", []))
   slot7 = list(slots.get("7", []))
   wm_hits = [t for t in slot7 if t in wm_set]
   st_hits = [t for t in slot7 if t in st_set]
   ```
   将 `"watermark": {"present": bool(wm_hits), "tokens": wm_hits}` 与 `"scene_text": st_hits` 明确分离。
2. 在 `common.py` 中抽离统一的 `extract_watermark_present(record, rules)` 供 `merge_captions.py` 与 `validate_captions.py` 共用，防止两处判定逻辑再次分叉。

---

### P0-3：`validate_captions.py --online` 缺少 `--char-roster`，阻断 Animadex 标准角色名写回

**定位**：
- `scripts/validate_captions.py:385-388, 520-541`
- `scripts/lookup_chars.py:255-256`
- `references/Anima_style_LoRA_打标指南.md:170`

**问题根因**：
Stage 1.5b（`lookup_chars.py`）的核心价值是从 Animadex 获取 Anima 偏好的角色写法（去掉版权括号并采用 Animadex 拼写，例如 `katou_megumi_(saekano)` → `katou megumi`、`gotou_hitori` → `gotoh hitori`）。但 Stage 4 的 `validate_online()` 仅跳过了 `@trigger`、`r"\(" in t` 与 `whitelist`：
```python
to_check = sorted(
    t for t in unique_tokens
    if not t.startswith("@") and r"\(" not in t and t not in whitelist
)
```
这些经用户签字确认的 Animadex 角色名不含 `\(`，会被送往 Danbooru `tags.json` 校验。由于 Danbooru 词条名为 `katou_megumi_(saekano)` / `gotou_hitori`，查询 `katou_megumi` / `gotoh_hitori` 必返回 `absent`（`INVALID`），导致 `validate_captions.py` 退出码为 1 并触发 `apply_captions.py` 阻断写回。

**根治方案**：
为 `validate_captions.py` 新增 `--char-roster` 参数（与 `merge_captions.py` 和 `apply_captions.py` 对齐），复用 `common.py` 公共函数加载已确认的 `anima_tag` 集合（小写归一化），在 `validate_online()` 中显式豁免并在报告 `online` 字段中记录 `skipped_roster_chars`。

---

### P0-4：`build_tag_table.py` 未清洗入表 + `merge_captions.py` `KEEP` 分支绕过 `normalize_token()` + `parse_descriptions.py` 未拆分分号多词

**定位**：
- `scripts/build_tag_table.py:82-91`（`_is_char_candidate`）、`220-237`、`288-320`
- `scripts/merge_captions.py:443-473`（`_process_raw_token`）
- `scripts/parse_descriptions.py:313-319`

**问题根因与复现结果**：
当自动打标初稿中出现 `(white shirt), slightly smile, smile., 中文噪声` 时，实测复现：
1. `build_tag_table.py:221-226` 在调用 `normalize_token()` **之前**就将原始 `norm_key(raw)` 计入 `tag_counts` 和 `char_counts`：
   - `_is_char_candidate()` 仅判断 `"(" in raw_tag` 且不以 `_DISAMBIG_NON_CHAR` 结尾，导致 `(white shirt)` 被误判为 `CHARACTER`；
   - `slightly smile`、`smile.`、`中文噪声` 未命中规则表，全部以 `action=KEEP` 写入 `tag_table.csv`。
2. `merge_captions.py:443-473` 先查 `tag_table`，命中 `KEEP` 后直接 `return [(common.norm_key(low), slot_override)]`，**完全绕过了 `common.normalize_token()`**（连 `vision_fix.json`、`strip_char_prefixes`、中文过滤、标点剥离、口语清洗全部跳过），最终产出：
   `@myart, 1girl, (white shirt), solo, slightly smile, smile., 中文噪声`。
3. 相反地，`parse_descriptions.py:313-319` 是在 `normalize_token()` 之后查 `tag_table`，且第 317-318 行对 `NORMALIZE` 未做 `;` 拆分（`tok = norm_key(tbl_entry["target"])`），若用户在 `tag_table.csv` 中自定义多词拆分（`foo -> bar;baz`），`parse_descriptions.py` 会直接把 `"bar;baz"` 当成单个合法 token 写入 `supplement.json`。

**根治方案**：
1. **统一“先清洗、后查动作表”的管线契约**：
   - `build_tag_table.py` 中，先识别元数据已知的 `artist`/`copyright`/`character` 及合法后缀括号角色词（正则收紧为 `^[^()]+[\s_](?:\\)?\([^()]+\)$`，拒绝整串被括号包裹的 `(white shirt)`）；其余词调用 `normalize_token()` 后判定去留——被清洗丢弃的中文/纯标点/口语垃圾在 `tag_table.csv` 中直接标 `DELETE`，发生变换的标 `NORMALIZE`。
   - `merge_captions.py` 的 `KEEP` 分支不再绕过 `normalize_token()`，或统一改为先 `normalize_token()` 再应用 `tag_table.csv` 的显式 `DELETE` / `NORMALIZE` / `CHARACTER` / `slot` 覆写（仅保留 `tag_table` 对已清洗 token 的最终裁决权）。
2. `parse_descriptions.py:317-318` 补齐 `;` 多词拆分逻辑，并与 `merge_captions.py` 共享同一套 `apply_tag_table_entry()` 辅助函数。

---

### P0-5：递归扫描多子目录数据集时全链路按裸 `stem` 索引，引发静默覆盖与错配写回

**定位**：
- `scripts/make_thumbs.py:74, 80`
- `scripts/build_tag_table.py:169, 188, 277`
- `scripts/parse_descriptions.py:373`
- `scripts/merge_captions.py:751`
- `scripts/validate_captions.py:150, 154`
- `scripts/apply_captions.py:158-166`

**问题根因**：
Anima / Kohya 训练数据集常按子目录组织（如 `10_artist/0001.png` 与 `2_bonus/0001.png`），或同一目录下偶发同名不同后缀（`0001.png` 与 `0001.jpg`）。全链路 6 个脚本均使用 `iter_images(..., recursive=True)`，但所有索引 key 与中间文件名均使用裸 `img.stem`：
- `make_thumbs.py` 将所有子目录拍平写入 `dst / f"{stem}.jpg"`，后者被静默跳过；
- `build_tag_table.py` 写入 `per_image_updates[stem]` 后者覆盖前者；
- `apply_captions.py:161-166` 会将同一份 `staged_dir/0001.txt` 写回至两个不同子目录的 `0001.txt`，造成跨图标签严重错配且无任何告警。

**根治方案**：
- **短期强护栏（必做）**：在 `common.py` 新增 `collect_dataset_images(root, recursive=True)`，一旦检测到重复 `stem`（跨子目录或同目录不同后缀）立即抛出 `ValueError` 并列出全部冲突路径，在 6 个脚本入口统一 fail-fast。
- **长期根治（推荐）**：若需原生支持多子目录同名图，全链路改用相对路径无后缀键（如 `rel_stem = str(img.relative_to(dataset).with_suffix("")).replace("\\", "/")`）做 JSON/CSV 主键，扁平落盘目录（`thumbs/`、`descriptions/`、`staged_captions/`）镜像子目录结构。

---

## 三、P1 逻辑漏洞与契约缺陷

### P1-1：`rules/slots.json` 缺失性向关系词，引发合并与校验自相矛盾

**定位**：
- `rules/slots.json:382-407`（`conflict_exemptions.multi_person_tokens`）
- `scripts/merge_captions.py:37-42, 196-221`
- `scripts/validate_captions.py:31-50`
- `scripts/build_tag_table.py:104-109`

**问题根因与复现结果**：
- `rules/slots.json` 的 `multi_person_tokens` 漏掉了 `"hetero"`、`"yuri"`、`"yaoi"`、`"bisexual"`。
- `validate_captions.py:41` 将 `slots.json` 与硬编码的 `ALWAYS_MULTI_PEOPLE` 取并集，因此把这 4 个词视为多人词；而 `merge_captions.py:199, 213` 仅在 `slots.json` 缺键时才使用 fallback 常量，因此实际忽略了这 4 个词。
- 实测复现：输入 `["1girl", "solo", "hetero"]` 时，`merge_captions.py` 的 `_reconcile_people()` 认为不是多人图，保留了 `solo`，输出 `@myart, 1girl, solo, hetero`——随后 `validate_captions.py` 直接报 `people_contradiction` 硬错误。
- 此外，`build_tag_table.py:104-108` 不仅缺失这 4 个词，还完全漏掉了 `1girl + 1boy` / `1girl + 1other` / `1boy + 1other` 的双人豁免，导致双人图在 Stage 1.5 误报发色/瞳色冲突。

**根治方案**：
1. 在 `rules/slots.json` 的 `conflict_exemptions.multi_person_tokens` 补齐 `"hetero"`、`"yuri"`、`"yaoi"`、`"bisexual"`。
2. 将 `is_multi_person(token_set, rules)` 统一收敛到 `scripts/common.py`，删除 `build_tag_table.py`、`merge_captions.py`、`validate_captions.py` 各自维护的 3 份重复实现。

---

### P1-2：`validate_captions.py` 对非 `@` 裸词触发词必然误报 `stray_at_symbol`

**定位**：`scripts/validate_captions.py:212-217`

**问题根因**：
`Anima_style_LoRA_打标指南.md:135` 与 `target_types.md:9` 明确允许角色/服装/物体/场景 LoRA 使用不带 `@` 的裸词触发词（如 `--trigger mychar`）。但 `validate_captions.py:215-217` 写死：
```python
at_indices = [i for i, t in enumerate(tokens) if "@" in t]
if at_indices != [0]:
    errors["stray_at_symbol"].append({"stem": stem, "indices": at_indices})
```
当 `trigger` 不含 `@` 时，`at_indices` 为 `[]`，`[] != [0]` 恒成立，100% 触发 Gate 1 硬错误。

**根治方案**：
```python
expected_at = [0] if trigger_low.startswith("@") else []
if at_indices != expected_at:
    errors["stray_at_symbol"].append({"stem": stem, "indices": at_indices})
```

---

### P1-3：`two-source` 模式下 C 源幻觉可覆盖 B 源事实

**定位**：`scripts/merge_captions.py:256-257, 609-631`

**问题根因与复现结果**：
在 `two-source` 模式（B 为骨、C 冲突判 C 幻觉）中实测输入：B 源 `["1girl", "solo", "closed mouth"]`，C 源幻觉 `"1girl, hetero, open mouth"`，合并结果产出 `@myart, 1girl, solo, hetero, open mouth`：
1. 第 626 行仅拦截了 `PEOPLE_COUNT_RE` 与 `("solo", "solo focus")`，未拦截 `hetero`/`yuri`/`couple`/`faceless male` 等 Slot 1 关系词；配合 P1-1 修复后，C 源幻觉的 `hetero` 甚至会触发 `_reconcile_people()` 把 B 源的 `solo` 删掉。
2. 第 256-257 行的 `MOUTH_EXCLUSIVE` 在合并后无条件保留 `open mouth`、丢弃 `closed mouth`，导致 C 源幻觉 `open mouth` 覆盖了 B 源明确确认的 `closed mouth`。

**根治方案**：
1. `two-source` 合并 C 源时，若 `buckets["1"]` 已由 B 源填充，拦截 C 源中所有属于 `slot1_people`（含关系词）的 token，仅允许补充角色名。
2. 对互斥对（如 `open mouth`/`closed mouth`），在合入 C 源时先检查 B 源 `b_all` 是否已包含其互斥项，若已包含则直接丢弃 C 源项。

---

### P1-4：角色前缀剥离无保护机制，常见词角色名会破坏正常标签

**定位**：`scripts/common.py:329-337`、`scripts/merge_captions.py:489, 536-542`

**问题根因**：
`merge_captions.py:536-542` 将 `char_roster` 中所有角色的短名提取进 `strip_prefixes`，并在 `_process_raw_token()` 中无条件传给 `normalize_token()`（甚至作用于权威 Source A）。当角色名与常见颜色或属性词重合时（例如高频动漫角色 `aqua_(konosuba)`、`red_(pokemon)`、`silver_(pokemon)`、`blue_(pokemon)`、`black`、`white`），`aqua hair`、`aqua eyes`、`red dress` 会被剥成残废的 `hair`、`eyes`、`dress`（随后再被父标签折叠删掉）。同时，真正容易出现 `"kanne brown eyes"` 口语前缀的 `parse_descriptions.py` 反而未传入 `strip_char_prefixes`。

**根治方案**：
1. 角色前缀剥离仅作用于 B 源（`parse_descriptions.py`）和 C 源初稿，不作用于权威 A 源。
2. `normalize_token()` 在执行前缀剥离前，若原词 `t` 已命中 `valid_dict`、`conflict_groups`、`aliases`、`color_downgrade`、`pose_tokens`、`composition_tokens` 等合法词表，直接跳过剥离；并过滤掉单色词/高频形容词前缀（如 `aqua`/`red`/`blue`/`green`/`white`/`black`/`pink`/`silver`/`gold`）。

---

### P1-5：`workflow.md` 与 `parse_descriptions.py` 对未知角色占位词 `"unknown"` 契约不一致

**定位**：
- `assets/workflow.md:116`（要求未命中角色写 `"unknown"` 或留空）
- `rules/prompt_templates.json:8`（要求写 `'other: <brief traits>'` 或 `'uncertain'`）
- `scripts/parse_descriptions.py:305-309`（仅过滤 `other:` / `other` / `uncertain`，未过滤 `unknown`）

**问题根因**：
子代理严格按 `workflow.md:116` 写出 `"CHARACTER": ["unknown"]` 时，`parse_descriptions.py` 会将 `"unknown"` 放行写入槽位 1，随后污染最终 caption 并在 Gate 2 在线校验中因 `unknown` 无效而报错。

**根治方案**：
- 提示词（`workflow.md` 与 `prompt_templates.json`）统一指令：未命中确认名录时输出空数组 `[]`，不确定描述写入 `NOTE`。
- `parse_descriptions.py:307` 将占位词过滤集合扩展为 `{"other", "uncertain", "unknown", "none", "n/a", "na"}`。

---

### P1-6：`--valid-dict` 能力链条断裂，且 `apply_captions.py --apply` 可省略报告绕过门禁

**定位**：
- `assets/normalization.md:51`
- `scripts/merge_captions.py`（无 `--valid-dict`）
- `scripts/validate_captions.py:255`（无 `--valid-dict`）
- `scripts/apply_captions.py:26-29, 145`

**问题根因**：
1. `normalization.md:51` 说明否定式防护支持 `neg_keep.txt` + `valid_dict` 双保险，但只有 `parse_descriptions.py` 实现了 `--valid-dict`；`merge_captions.py` 与 `validate_captions.py` 均未接通，导致非 `neg_keep.txt` 中的合法 Danbooru `no *` 标签在 Stage 3 被删、在 Stage 4 报 `invalid_negative_tokens`。
2. `apply_captions.py --apply` 未强制校验 `--validation-report` 必须提供，传入 `--apply` 而不传 `--validation-report` 时 `_check_validation_gate(None, ...)` 直接返回空列表放行，违背 `SKILL.md` §6 红线 8。

**根治方案**：
1. 在 `common.py` 统一实现 `load_valid_dict(path)`，并在 `parse_descriptions.py`、`merge_captions.py`、`validate_captions.py` 三处统一提供 `--valid-dict` 参数。
2. `apply_captions.py` 在 `--apply` 模式下强制要求 `--validation-report` 存在且通过门禁（仅当显式传入 `--skip-validation-gate` 时才允许跳过）。

---

## 四、P2 规则漂移、健壮性与工程卫生

### P2-1：规则 SSOT 与文档小漂移清单
1. **`rules/prompt_templates.json:28` vs `assets/workflow.md:94`**：`composition_only` 预设缺少 `"TEXT"` 字段；且 `prompt_templates.json:80-98` 示例使用小写键，而 `presets`/`field_definitions`/`workflow.md` 使用大写键（建议统一为大写或全小写）。
2. **未文档化的 `MARK_EXCLUSIVE`**：`merge_captions.py:63, 258-259` 硬编码 `("logo", "watermark")`，当两者共存时静默删除 `watermark`，与 `Anima_style_LoRA_打标指南.md:204`（`watermark, <颜色词>, signature, logo` 共存模板）冲突。若确需互斥应迁移至 `rules/parent_fold.json` 并写入文档，否则建议移除。
3. **`rules/slots.json` 细节缺口**：`slot1_people` 缺少 `"no humans"` 与 `"faceless female"`（导致 `infer_slot("no humans")` 误判为 Slot 2，而 `test_pipeline.py:458` 期望它在 Slot 1）；`conflict_groups.hair_color` 仍保留已被 `vision_fix.json:117` 降级为 `white hair` 的 `"silver hair"`。
4. **内部残留与未定义缩写**：`SKILL.md:70` / `workflow.md:174` 的 `DSH teammate` 未在任何文档中解释；`merge_captions.py:651` 注释残留 `(mikaze #3)`；`tests/test_pipeline.py:805` 传了 CLI 不存在的 `trim_mode="report"`。

### P2-2：网络请求、缓存与安全卫生
1. **别名建议无批处理**（`validate_captions.py:485-503`）：对每个 `INVALID` 标签逐个串行请求 `tag_aliases.json`，无缓存且未合并查询，无效词较多时易触发 Danbooru 限流。
2. **SQLite `IN` 参数未分块**（`validate_captions.py:314-319`）：大数据集唯一标签超过 999 时，在旧版 SQLite 上可能触发 `too many SQL variables`，建议按 500 条分批查询。
3. **`RosterCache` 无 TTL 且缓存未确认模糊匹配**（`lookup_chars.py:231-266`）：`confirmed=False` 的模糊结果被永久缓存，建议仅缓存 `confirmed=True` 或增加 TTL；同时对 `anima_tag` 统一 `.lower()`。
4. **`curl` 凭据与 HTTP 重试策略**（`common.py:551-583`）：`curl -u user:key` 会在进程列表暴露 API Key，建议改用 `curl -K -` 通过 `stdin` 传入；`urllib` 遇 400/401/403/404 等非可重试 4xx 错误时应立即失败而非盲目重试 3 次（仅对 429/5xx/网络超时重试）。

### P2-3：文件安全与边界校验
1. **写回前缺少 pre-flight 校验 & 同秒备份碰撞**（`apply_captions.py:49-50, 204`）：若 `staged_dir` 第 50 个文件格式损坏，前 49 个目标文件已被覆写后才在 `_post_write_verify` 报错，建议在写回循环前先对 `staged_dir` 做一轮预检；备份目录若同秒已存在应追加序号后缀避免覆盖。
2. **非递归复检与颜文字误报**（`validate_captions.py:150, 197`）：`captions_dir.glob("*.txt")` 不支持直接对多子目录数据集复检；第 197 行 `endswith((".", ",", ";", ":"))` 会对位于末尾的合法颜文字 `;_;` 误报 `trailing_punctuation`。
3. **热路径重复构造集合**（`common.py:354, 410-423`、`merge_captions.py:182`、`validate_captions.py:55`）：`load_rules()` 返回的列表在每次 `normalize_token()` / `infer_slot()` / `_is_banned()` 调用中都被重复转为 `set`，建议在 `load_rules()` 阶段一次性转为 `frozenset`。

---

## 五、建议修复顺序与新增回归测试清单

建议按以下 3 步顺序推进，每步落地后补齐对应回归测试再进入下一步：

1. **第一批（SSOT 与槽位/校验核心闭环）**：修复 **P0-1**（`slots.json` 补齐槽位 3/4 + `infer_slot` + `parse_descriptions` 槽位保护）、**P0-2**（水印与场景文字拆分）、**P0-3**（`validate_captions.py --char-roster`）、**P1-1**（统一 `is_multi_person` + 补齐关系词）、**P1-2**（裸词触发词校验）。
2. **第二批（数据清洗与合并防污染）**：修复 **P0-4**（统一清洗与 `tag_table.csv` 执行顺序 + `;` 多词拆分 + 收紧角色候选正则）、**P0-5**（重复 `stem` fail-fast 或相对路径索引）、**P1-3**（`two-source` 防 C 源篡改 B 源）、**P1-4**（角色前缀剥离保护常见词与 A 源）、**P1-5**（过滤 `"unknown"`）、**P1-6**（补齐 `--valid-dict` 与 `apply_captions.py` 强门禁）。
3. **第三批（P2 工程打磨）**：收敛规则文档漂移、SQLite 分块与 HTTP 重试优化、`apply_captions.py` pre-flight 预检。

**必补回归用例（针对本次暴露的测试盲区）**：
- `parse_descriptions` → `merge_captions` → `validate_captions` 端到端链路测试：仅含 `speech bubble` + `sound effects`（无水印）的完整流转，断言 `watermark.present is False` 且 `watermark_mismatch` 为 0。
- `build_tag_table` 对含 `indoors`/`bedroom`/`sex`/`cum` 的 A 源图能正确产出 `composition_only` / `people_and_composition` 预设，且不把 `SCENE`/`ACTS` 降级回 Slot 2。
- `lookup_chars`（Animadex 产出 `katou megumi`）→ `merge_captions` → `validate_captions --online --char-roster` 端到端放行测试。
- 含 `(white shirt)`、`slightly smile`、`smile.`、中文噪声的脏初稿经 `build_tag_table` → `merge_captions --tag-table` 清洗归零测试。
- 裸词触发词（`--trigger mychar`）、`two-source` C 源注入 `hetero`/`open mouth`、`aqua_(konosuba)` 角色名共存 `aqua hair`、`CHARACTER: ["unknown"]`、以及多子目录同名 `stem` 碰撞 fail-fast 测试。
