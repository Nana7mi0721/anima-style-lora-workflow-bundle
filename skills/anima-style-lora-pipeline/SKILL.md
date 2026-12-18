---
name: anima-style-lora-pipeline
description: Anima 风格 LoRA 数据集流水线的总纲：阶段顺序与推进条件、anima_status/anima_stage/anima_job/anima_doctor 四个工具的用法、每阶段该产出什么文件、哪里必须停下来问用户、失败与续跑怎么处理。用户要求"做一个 Anima 风格 LoRA 数据集""跑 anima 流水线""从下载到训练配置走一遍"时使用；单点问题（只下载、只洗标）直接看对应的专项 skill。
---

# SKILL：Anima 风格 LoRA 数据集流水线

目标产物：`<home>/datasets/<name>/` 下一套筛干净的图片 + 合规 caption，外加 `train_configs/<name>/` 的训练配置四件套（stage1 / dataset / train bat / rationale）、`resume_<name>.bat` 与 `preflight.txt`。

## §1 目录契约

```
<home>/datasets/<name>/
  00_raw/            下载/导入的原始图（只读，不动；**不算图桶**）
  images/            默认图桶：图片 + 同名 .txt caption（0001.png + 0001.txt）★ caption 唯一权威副本
  clean/ watermark/  可选图桶：根下**任何含图的子目录**都自动算一个桶（自己分的 clean/watermark/latest 都行）
  _pipeline/
    manifest.json    阶段状态（每个 stage: pending/preview/done/stale/failed + 时间戳）+ 触发词
    per_image.json   ★ 每张图的只追加状态（旧名、写过的标签、人工删掉的标签、所在桶、看图结果、历史）
    user_deleted.json ★ 人工淘汰账本（谁、为什么、归档到哪、能不能搬回）
    rename_map.csv   新名↔旧名↔post_id↔tags_full 对照表（★ 只追加；预演写 rename_map.preview.csv）
    rename_map.<a>-<b>.csv  每批的快照（只留最近 5 份，自动清理）
    captions_prev/   写 caption 之前自动留的快照（默认只留最近 1 代，内容没变就不新建）+ wash_diff.csv（本次 vs 上次的逐张差异）
    dedup_report.csv / screen_report.csv / text_report.csv / wash_report.csv / review_todo.csv / wash_verify.csv / autotag_report.csv
                     （报告类全部**覆盖写**，一个阶段固定一份，不随跑批次数增长）
    thumbs/          ≤1536px 缩略图（视觉子代理唯一允许看的输入；**可再生，复核完可整删**）
    masks/           文字检测的掩膜（修补成功后默认清掉本次用过的；keepMasks:true 才留）；orig_text/ 是修补前的原图备份（**可删，删了就不能回退**）
    wash_rules.json  可选，数据集级洗标规则覆盖（minTags/maxTags/prefer/unknown_policy 都可写这里）
  masks_loss/        text --export-loss-masks 导出的训练遮罩（255=正常 loss，0=屏蔽文字区域；makecfg --masked-loss 使用）
  _excluded/         被剔除的图（按 reason 分子目录），永不删
```

### 图桶：`images/` 不是唯一落点

真实使用里出现过 `clean/`（109 张已修水印）+ `watermark/`（33 张未修）、而 `images/` 是空的布局 —— 成品 caption 全在子目录里，工具只数 `images/` 时 `anima_status` 报 `raw=0 images=0 captions=0`，`verify`/`thumbs`/`fix-caption` 对 142 条成品视而不见，`makecfg` 还会把同一张图算两遍。

现在的规则：**根下任何含图的子目录都自动算图桶**（跳过 `_`/`.` 前缀与 `00_raw`/`thumbs`/`masks`/`orig_text`；空目录不算），`images/` 排最前；caption 与图**同目录**；所有阶段默认扫全部桶。只想处理某个子集就传 `workSet:"clean,watermark"`——**给错名字会报错并列出自动发现的桶**（不会静默变成空集）。`makecfg` 另按内容指纹跨桶去重（见下节「跨桶去重的指纹」），整桶都是副本时跳过并说明原因。

`text` / `text-rollback` 与 `rename` **也认图桶**：前两者的工作集是 `work_images(workSet) or raw_images()`（图桶优先——桶布局下 `images/` 经常是空的，只扫 `00_raw` 会一张都找不到）；`rename` 在 `00_raw/` 还有待整理的图时把它们搬进 `images/`，`00_raw/` 空了就在**桶内就地重排、不跨桶搬文件**，编号**跨桶连续**（`clean 0001…0109`、`watermark 0110…0142`）——因为 `thumbs/`、`masks/`、`orig_text/` 都按 stem 扁平命名，各桶从 0001 重号会互相踩。`rename_map.csv` 多一列 `bucket`，只想重排某个桶就传 `workSet:"clean"`。**根目录散图**（直接躺在数据集根下、不在任何图桶里的裸图）对 `discover_buckets` 隐形——`anima_status` / `anima_doctor` / `makecfg` 的 preflight 现在都会报「根目录散图 N 张未识别」；`00_raw` 与所有图桶都为空时，`rename` 会把这些散图**当作待整理素材直接并入 `images/`**（dry-run 只预演，`apply` 才搬，同名 `.txt` 边车跟着走）。

### 保护切片：`protect/` / `reg/`（无触发词）

Anima 过拟合会压死底模原生 `@artist`。建议把 20%~25% 的干净、内容多样的无关二次元插画放进 `protect/`（或 `reg/`、`protect_slice/`、`regularization/`）桶：`wash` 自动**不插触发词**，`verify` 不查触发词位置。`makecfg` v0.3 会按主画风桶的加权有效曝光把保护桶自动配平到 **22%**：`r_prot = max(1, round(0.22/0.78 × W_main / N_prot))`；`r_prot > 3` 会在 preflight 告警（保护图太少、有背诵风险），并把实际占比 `p_actual` 用于总步数 `1/(1-p_actual)` 补偿。保护切片的 caption 仍要详实打标，只是不加 `@my_style`；桶名可在 `wash_rules.json` 的 `protect_buckets` 里改。

### 差分家族与 `diff<k>` 桶（families）

一张画常出 3~15 个差分（表情、服装、裁切），同一族的图内容几乎全同，repeats 必须按「族」摊而不是按张数硬堆。`families` 阶段把这件事固化成一条命令：

```
anima_stage(stage:"families", dataset:"X")              # dry-run：只算不搬，仍然写两份报告
anima_stage(stage:"families", dataset:"X", apply:true)  # 建 diff<k>/ 桶、整族搬进去、删同族重复
```

四步：①**声明家族 + 异质子聚类**——yande.re 用 `parent_id` 链到根（同一棵 parent 树 = 一族）；**Fanbox 帖常含多幅不同画作，不再盲目把整个 `post_id` 合并为一族**，`service=="fanbox"` 默认按 256×256 灰度相关系数 `>= 0.40` 自动拆分子族（其余源可用 `splitCorr:0.40` 开启，存在低相关异质帖时也会打印告警）；没有元数据的图各自成族。②**跨源合并**——同一族在 yande.re 与 pawchive 各有一份时，`corr >= 0.85` 且分属不同声明家族就并成一族。③**同图去重**——同族内「同分辨率 + pHash ≤ 6 + SSIM ≥ `ssim`（默认 0.995）+ 三道局部差闸」判同一张，只留体积最大那份，**不传递**，apply 时落选者连 `.txt` 进 `_excluded/duplicates-family/`。④**按族建桶**——桶名 `diff<k>`，`k` = 该族去重后的实际张数；repeats 分段计算：`k≤4` 用 `max(1, round(base/√k))`，`k>4` 用 `max(1, floor(2·base/k))`（单族组权锁 ≤2.0×，避免 base=4/k=5 反弹到 2.50×）。当总张数 ≥ 100 且存在多图差分族时，默认 `repeats_for=1` 会让 `round(1/√k)` 全部退化成 1，引擎会**自动抬升基数 `base` 下限**（`min(8, max(4, ceil(√max_k)))`）以保留差分权重比例，亦可用 `baseRepeats` 显式指定基数 `C`。k>4 的族会在报告与终端提示在 curate 阶段剪至 ≤4 张。

桶名就是 k 的好处：**一个桶里所有族的张数相同**，`makecfg` 会直接读取 `_pipeline/families.json` 顶层的 `repeats` 键。若手工拆出 `diff1b`/`diff2b` 或增删桶导致键集不符，`makecfg` 会打印显式告警并按 `1/√k` 公式回退（绝不再误把 `subsets[-1]` 当 `core` 抬到 ×8）；亦可用 `makecfg` 的 `repeats:"diff1:4,diff2:3"` 或 `subdirs:"diff1:4,diff2:3"`（`subdirs` 可与 `stage:"makecfg"` 正常同传且优先级高于 `families.json`）精确覆盖。

报告写两份，**dry-run 也写**（预演也要能看结论）：`_pipeline/families_report.csv`（`family, declared_sources, size_before, size_after, bucket, repeats, members`，人看）与 `_pipeline/families.json`（含顶层 `repeats` 键供 `makecfg` 读取，`rebuild:false` 时下次直接复用；改了分桶规则才传 `rebuild:true`）。先看 `size_before → size_after` 与 `bucket` 列，再决定要不要 apply。

> **分桶搬迁或改分辨率后必清缓存清单**：把图从 `images/` 搬进 `diff*` 或调整分辨率后，务必清理旧缓存目录/文件：`images/latent_cache/`、`images/cache_text_encoder/`、`_pipeline/image_cache.sqlite`、`_pipeline/masks/`，避免训练器沿用旧路径/旧分辨率的缓存。

### 跨桶去重的指纹：认硬链接，不认重编码

`makecfg` 自动发现桶后会**跨桶去重**，默认 `dedupMode:"fingerprint"`：指纹 = `(文件大小, 前 256KB 的 md5)`（262144 字节）。

- **认什么**：硬链接、`cp` 出来的副本、改过名的同一份字节——整桶都是副本时跳过该桶并提示「想同时训练两个版本就改文件名，别用硬链接」。代价极低（每张只读 256KB）。
- **对差分图安全**：差分图任何一块像素都不同，字节大小也几乎不可能撞，指纹必然不同，不会误删。
- **认不出什么**：**同一张图的不同编码 / 重存**（JPEG 重压、缩放、换格式）——大小和字节全变，指纹完全不同，这类会被当两张不同的图收进配置。要用视觉判定：`families` 阶段的同图去重（SSIM ≥ `ssim` + 三道局部差闸），或 `makecfg` 换 `dedupMode:"content"`（pHash 汉明距离 ≤ `phashDistance`，默认 4；代价是每张图多开一次 PIL）。

「md5 全量 0 对重复」不等于「没有重复」：ruzhai 283 张 md5 一对都没撞，但同族里仍有 6 对是只差一块的真差分（配对表见 curate skill §1）——md5 没撞只说明字节不同，不说明图不同。

`anima_status` 会多打一行 `图桶: clean 109图/109caption、watermark 33图/33caption`——**看到这行就不要再去数 `images/` 了**。

`<home>` 默认 `E:/LoRA_Train`，可用插件配置或 `--home` 覆盖。训练配置落在 `<home>/train_configs/<name>/`（`<name>_lora_stage1.toml` + `dataset_<name>.toml` + `train_<name>.bat` + `rationale.md` + `resume_<name>.bat` + `preflight.txt`）。

### 状态文件的所有权（谁写、谁读——真实使用里全靠这个）

一次真实跑批的教训：**技术卡点都顺，成本全花在「谁覆盖谁」上**（72 张图里靠临时脚本救了 3 次场）。所以规矩写死：

| 文件 | 谁写 | 谁读 | 规矩 |
|---|---|---|---|
| `<桶>/<stem>.txt` | `wash` / `apply-review` / `fix-caption` | **所有下游**（`verify`、`makecfg`、你自己） | **caption 的唯一权威副本**，与图同目录。要改 caption 走 `fix-caption`，不要手改文件再重跑 `wash`（重跑会按图源重建） |
| `_pipeline/per_image.json` | `rename` / `wash` / `apply-review` / `fix-caption` / `exclude` | 引擎自己 + 你排查时 | **只追加**：`old_names`/`merged_tags` 取并集，`history` 保留最近 30 次，`bucket` 记它在哪个桶。它是"这张图经历过什么"的账本，不删记录 |
| `_pipeline/rename_map.csv` | `rename` | `wash`（按 `old_name` 回查 booru 标签） | **只追加**，多批次共存；每批另留 `rename_map.<first>-<last>.csv` 快照。**不要读它的 `tags_full` 当标签来源**（那是抓取当时的快照，可能已被清洗） |
| `raw_posts.jsonl` | `fetch` / `import` / `enrich` | `rename`（写进对照表）、`wash`（图源标签 A） | 只追加，按 `(filename, post_id)` 去重合并。**行键是文件名**：`enrich` 补的行必须落在 `rename_map.csv` 的 `old_name` 上，否则 `wash` 静默读不到（它自己按这条选键） |
| `_pipeline/user_deleted.json` | `exclude` / `fix-caption`（`remove`） | `wash`（防复活）、`verify` | 人工淘汰账本：`name`/`old_names`/`archived`/`bucket`/`reason`/`at`，`restored_at` 表示已搬回。**手删图要发 `exclude`，别直接删文件**（否则下一轮只会告诉你"少了几张"） |
| `_pipeline/captions_prev/` + `wash_diff.csv` | `wash` / `apply-review` / `fix-caption` | 人 | 写 caption **前**自动快照（最近 1 代；内容没变就不新建），写完后出逐张差异（新增/删除/清空）。"这次到底改了什么"不用自己 diff |
| `manifest.json` | 每个阶段 | `anima_status`、`wash.resolve_trigger` | 触发词/类型的权威来源 |

**推论**：`wash` 默认**不会复活**你删掉的图源标签（它拿 `per_image.json` 的 `merged_tags` 与当前 caption 比对，差值视为人工删除，再并上 `user_deleted.json` 的名单）。三级开关：默认（差集 + 手删名单）→ `refreshBooru:true`（只忽略手删名单）→ `refreshSource:true`（连手删名单都不看，**会复活**）。这条就是"手工改完 caption 一重跑全回来"那个坑的修法。

### 空间与冗余：跑批会不会堆垃圾

**账本与报告几乎不长**：`per_image.json` 约 2.6KB/图（`history` 每张只留最近 30 次）、`rename_map.csv` 约 100B/图、各 `*_report.csv` 一次跑批原地覆盖。所以 142 张的数据集把 22 个阶段来回跑十几遍，`_pipeline/` 里的账本加起来仍是几百 KB。

**真正占空间的是三类有意的副本**（都用"能不能删"来权衡）：

| 目录 | 量级（实测） | 能不能删 |
|---|---|---|
| `_pipeline/orig_text/` | 与"被判为有文字需要修补"的图同量级（142 张的数据集里 10.8MB；200 张大图可能上 GB） | **可以整删**（`verify` 通过后）—— 它是 `text` 修补前的原图备份，修补不可逆，删了就无法回退。同一文件名只备份第一次，重复跑不叠加 |
| `_pipeline/thumbs/` | 约为原图的 10~20%（142 张 = 32MB） | **可以整删**，它只喂视觉子代理；下次要看图会按需重建。`prune:true` 清掉没有对应原图的 |
| `_excluded/` | 淘汰图的实际体积（`redash` 里 138MB > 在用的 110MB） | 是**移动**不是复制（不占双份），但会一直留着当证据；确认不要了就归档到数据集外 |
| `_excluded/duplicates-family/` | `families` 判成同族重复的那几张（每个差分族通常 1~2 张，正是「同一幅画的不同编码/重存」里体积较小的那份） | 同上，**移动**不是复制。确认没把真差分误删（对照落选理由里的 SSIM 与局部差）就归档 |
| `_pipeline/masks/` | 几十 KB/张 | 默认**修补成功后就把本次用过的清掉**（要留着 `--inpaint-only` 重跑就传 `keepMasks:true`；失败/未修补的掩膜始终保留） |

**上限已内置**（都在配置段 `hygiene` 里，设置页「空间与备份」分组可改）：caption 快照留 **1** 代（内容与上一版逐字节相同就**不新建**）、`rename_map.<a>-<b>.csv` 批次快照留 **3** 份、`train_configs/<name>/*.bak<时分>` 留 **1 代**（一次 `apply` 的四件套算同一代，不按文件数翻倍；`preflight.txt` 是报告，原地刷新、不进备份）、`masks/` 修补成功后清掉。清理时会打印一行说明（`[rename] 清理了 N 份过老的批次快照…`、`备份：保留 1 个（1 代），本次清理 5 个`）。**一次跑批本身不会留下无上限增长的东西**。

按次覆盖：`wash` 的 `keepSnapshots`、`makecfg` 的 `keepBackups`、`text` 的 `keepMasks`（传 `0` = 这次不留）。`makecfg` 还会**逐文件比对内容**：四件套（stage1 / dataset / bat / rationale）全同就打印「配置与现有文件完全一致，未写盘」，不再生成一代只差几行注释的 `.bak`（`rationale.md` 里的「生成时间」不算内容变化）；**`preflight.txt` 是报告不是配置**，原地覆盖刷新、不进备份也不占一代 —— 真实使用里这里曾 6 次 `apply` 攒出 6 代 × 5 = 30 个文件，其中 toml/bat 0 行不同，只差 preflight 的几行注释。

`anima_status` 最后一行就是这件事的体检结果，直接告诉你哪块能回收：

```
占用: 共 2.1G ｜ 数据 2.0G（clean 1.6G、watermark 494M） ｜ _pipeline 33M（thumbs 32M） ｜ _excluded 0B
　可回收/可归档: thumbs 32M（看图子代理用的缩略图，删掉下次按需重建）
```

**注意 `00_raw/` 与 `_excluded/` 不同**：`import` 默认是**复制**（`move:true` 才是移动），所以素材目录里的原文件通常还在——审计占用时别忘了它。

## §2 阶段表与 I/O 契约

**22 个阶段**。最后一列是「重跑会覆盖什么」——决定你能不能放心重跑；标 `只追加` 的多跑一次只是浪费，标 `覆盖` 的会抹掉人工修改。

| 阶段 | 工具调用 | 输入 | 产出 | 重跑会覆盖什么 |
|---|---|---|---|---|
| init | `anima_stage(stage:"init", dataset:"X")` | — | 目录骨架 + manifest | 不重建已存在的 manifest（`force:true` 就地改触发词/类型并保留阶段记录；`reset:true`+`yes:true` 才推倒重来） |
| fetch | `anima_stage(stage:"fetch", dataset:"X", source:"yandere", tags:"artist_name", limit:250)` | 图源 | `00_raw/*` + raw_posts.jsonl | 只追加：同名文件跳过，元数据按 `(filename, post_id)` 去重合并。**默认就下载**，`dryRun:true` 只列清单 |
| import | `anima_stage(stage:"import", dataset:"X", src:"D:/下载/xxx")` | 素材目录/压缩包 | `00_raw/*`（zip/rar/7z 自动解） | 只追加（重名加 `__n`）。**`src` 不能是数据集目录本身或它的上级**，会被拒绝；非图文件会报"跳过 N 个"，不进 `00_raw` |
| enrich | `anima_stage(stage:"enrich", dataset:"X")` → `apply:true` | `images/`（没重排就是 `00_raw/`） | raw_posts.jsonl + enrich_report.csv（含 `by` 列） | 只追加（按 `(filename, post_id)` 合并；`force:true` 才重查已有标签的图）。**默认 dry-run 只查不写**，但**仍会发请求**——就是给你看命中率。**必须在 `text` 修补之前跑**（改过像素 md5 就对不上）；md5 不中时用文件名里的 pixiv id 兜一次（只认同名同页/单帖 p0，`noPixiv:true` 可关） |
| families | `anima_stage(stage:"families", dataset:"X")` → `apply:true` | 图桶（`workSet` 限定）+ raw_posts.jsonl | `diff<k>/` 桶 + families_report.csv + families.json | **默认 dry-run：只算不搬，但仍然写报告**（`_pipeline/families_report.csv` + `families.json`）；`apply:true` 才建 `diff<k>/` 桶、整族搬进去，并把同族重复移进 `_excluded/duplicates-family/`。`rebuild:true` 忽略已有 json 重新分组 |
| dedup | `anima_stage(stage:"dedup", dataset:"X")` → `apply:true` | `00_raw/`（`includeImages:true` 连图桶） | dedup_report.csv | 覆盖报告；apply 时把重复图**移动**到 `_excluded/duplicates/` |
| screen | `stage:"screen"` → 视觉复核 → `apply:true` | `00_raw/`（`includeImages:true` 连图桶） | screen_report.csv + review_queue.csv | 覆盖报告；apply 时移入 `_excluded/<reason>/` |
| thumbs | `anima_stage(stage:"thumbs", dataset:"X")` | 图桶（没有才用 `00_raw/`） | `_pipeline/thumbs/*.jpg` | 覆盖已有缩略图（**不吃 apply**，写盘是默认行为）；已是最新的跳过，`prune:true` 清掉没有对应图的陈旧缩略图 |
| text | `anima_stage(stage:"text", dataset:"X")` → `apply:true` | 图桶（`workSet` 限定；没有桶才用 `00_raw/`，`includeImages:true` 已退役） | 修补后的图 + text_report.csv + `masks/`（成功后清掉本次用过的） | **⚠️ 修补不可逆**：apply 就地改写图片（修补前备份在 `_pipeline/orig_text/`），并让 `wash` 及之后全部失效。要留掩膜重跑 `--inpaint-only` 就传 `keepMasks:true` |
| text-rollback | `anima_stage(stage:"text-rollback", dataset:"X")` → `apply:true`（`names` 只恢复某几张） | 图桶 | 用 `_pipeline/orig_text/` 里的原图覆盖回去；恢复后 `wash` 及之后全部标 stale | **text 补坏了的唯一后路**。RF-DETR 会把纯白 censor bar（大面积平坦色块）与裸露皮肤/肢体（抬起的小腿＋黑高跟鞋）误判成文字，LaMa 一补就不可逆——真实使用里那两张是人工重下原始字节救回来的，其实备份一直躺着。所以跑 `text --apply` 前先 `detectOnly:true` + 看图确认 |
| rename | `anima_stage(stage:"rename", dataset:"X", apply:true)`；`workSet:"clean"` 只重排某个桶 | `00_raw/` 或图桶 | 桶内 `0001.ext`（**编号跨桶连续**）+ rename_map.csv（多一列 `bucket`）+ per_image.json | `rename_map.csv` **只追加**（按 `old_name` 去重，本次为准）+ 本批快照；预演只写 `rename_map.preview.csv`，不碰权威表；同名 `.txt` 边车跟着搬 |
| autotag | `anima_stage(stage:"autotag", dataset:"X", backend:"pixai-v1")` → `apply:true` | 图桶（`workSet` 限定） | `_pipeline/autotag_report.csv`；apply 后 `<桶>/<stem>.txt` + per_image.json（`caption_source="autotag"`） | **默认 dry-run 只出报告**；apply 覆盖已有 caption（`onlyMissing` 默认跳过已有非空 caption / booru 权威标签的图，`onlyMissing:false` 或 `overwrite:true` 才重打）；写前自动快照 caption。`kind=style` 默认丢 `style,copyright,meta`，`kind=character` 默认丢 `character,copyright,meta`；`backend` 可选 `pixai-v1`（默认）/`camie-v2`/`pixai-onnx` |
| wash | `anima_stage(stage:"wash", dataset:"X", trigger:"@xxx")` → `apply:true` | 图桶里的 `*.txt` + raw_posts.jsonl（经 rename_map 的 `old_name` 回查） | 每个桶里的 `NNNN.txt` + wash_report.csv + review_todo.csv + wash_diff.csv + captions_prev/（留 1 代） | 覆盖 caption（**幂等**：同输入重跑结果一致）。默认不复活人工删掉的图源标签（`refreshBooru` / `refreshSource` 逐级放宽）；写盘前自动快照（内容没变就不新建，`keepSnapshots:0` 可完全不留）、写盘后出本次 vs 上次的差异。形态闸门除单行/小写/下划线/标签数外，还查 **`, ` 逗号空格 / non-ascii / weight-syntax / escaped-parenthesis / 512 token 预算**；`kind=style` 自动剥离 `style_tags_drop` 里的画风/媒介词；`--nl-mode` 用 `\|\|\|` 分隔 Tags+NL |
| review-list | `anima_stage(stage:"review-list", dataset:"X")` | wash_report.csv | review_todo.csv | 覆盖清单 |
| apply-review | `anima_stage(stage:"apply-review", dataset:"X", payload:"...json", apply:true)` | 视觉子代理的补标 JSON | 回填后的 caption | 覆盖这些图的 caption；触发词从 manifest 取（不会丢）；`item.remove` 里的标签进人工删除名单 |
| fix-caption | `anima_stage(stage:"fix-caption", dataset:"X", name:"0007", add:"…", apply:true)` | `<桶>/<stem>.txt` | 改好的 caption | **只动点名目标（支持批量 `names` 区间/通配）**：默认重跑 wash 规则链（若规则链额外改动了其他标签会醒目告警）；**若只想纯文本增删不重洗，传 `raw:true`** |
| exclude | `anima_stage(stage:"exclude", dataset:"X", names:"0007,0012", reason:"user", apply:true)` | 图桶里的图 | 图+同名 txt 移到 `_excluded/<reason>/` + user_deleted.json | **淘汰专用**（`names` 支持区间 `0001-0012` / 通配 `0001*` / `@清单文件`）：`undo:true` 按账本搬回原桶、`missing:true` 给手删图补账、无参数列清单 |
| verify | `anima_stage(stage:"verify", dataset:"X")` / `online:true` | 图桶里的 `*.txt` | wash_verify.csv | 覆盖报告（**只读**）。查形态 + 内容闸门 + **触发词位置与无空格校验** + **冲突族** + **水印区一致性**；支持 `wash_rules.json` 的 `ignore_issues` 项目级白名单 |
| dict-check | `anima_stage(stage:"dict-check", dataset:"X")` / `tags:"a, b"` | caption 或显式标签 | 终端输出（不写盘） | 不存在时给**形近候选**或**同族高频标签**；被 danbooru 别名表能归一的会注明（`chinese_dress → qipao`、`onomatopoeia → sound effects`） |
| synonyms | `anima_stage(stage:"synonyms", apply:true)` | —（走网络） | `tag_aliases` 那份 json（41k 条，落盘一次） | 拉 danbooru **活跃别名表**；默认 dry-run 只报条数，已有表就跳过（`refresh:true` 重拉）。**新机器/首次做打标前跑一次** |
| makecfg | `anima_stage(stage:"makecfg", dataset:"X", kind:"style", trigger:"@xxx", subdirs:"diff1:4,diff2:3")` | 图桶 + manifest | `train_configs/X/` 四件套（stage1 / dataset / train bat / rationale）+ `resume_<name>.bat` + **preflight.txt** | v0.3：`vramTier`（8g 默认 768+TE Cache；12g/24g 1024+洗牌+dropout 0.05）、`alphaMode`（默认 half 32/16）、`optimizer`（AdamW8bit `betas=(0.9,0.99)` / CAME）、`scheduler`（默认 constant_with_warmup）、`rfPreset`（detail 1.3/1.0，lighting 1.2/2.0）；默认步数制只写 `max_train_steps`/`save_every_n_steps`，显式 `epochs` 才写 `max_train_epochs`/`save_every_n_epochs`；保护桶按 22% 有效曝光自动配平（r>3 告警）；`U_eff` 预算写进 preflight/rationale。四件套内容全同不写盘；`preflight.txt` 原地刷新；`diff*` 桶 k>4 用 `floor(2·base/k)` |
| audit | `anima_stage(stage:"audit", dataset:"X", exportEvalMatrix:true)`（可传 `weights` / `baseModel`） | 训练产出的 `*.safetensors` | `_pipeline/audit_report.csv` + `audit_summary.md`（+ `eval_matrix.json`） | **纯 CPU、只读权重**。L1 硬门禁（NaN/Inf、`_orig_mod.`、`llm_adapter`、28 blocks/280 linears、DEAD_LAYER、final_layer/高秩 modulation）；L2 QR-Core Frobenius 范数、早/深层比 >1.15 告警、可选 `baseModel` 算 ρ_l；L3 SVD 有效秩 <4 / E1>0.60 / K99 压缩提示；L4 多档 `cos_prev>0.985` 且 `norm>2×` 标 SATURATION_KNEE 并推荐 2–3 个 A/B 档位。`weights` 省略时自动扫描 `output_dir/<name>_lora/*.safetensors` |

顺序不是死板的：`text` 必须在 `rename` 前（rename 后文件名与 raw_posts.jsonl 的对应关系会断，text 报告就不好回溯）；`wash` 必须在 `rename` 后（caption 文件名跟新编号走）；`thumbs` 可以在 `screen` 前先跑一遍用于人工看；**`enrich` 要在 `text` 之前**（修补改像素 ⇒ md5 变了对不上原帖；local 图源没有 booru 标签时它是唯一的 A 源）。

**`enrich` 命中率低是常态，不是故障**：实测 redash 的 72 张图 md5 只中 3 张，200 张 pixiv 原图里 46 张能解析出 illust id 的只有 6 张在 danbooru 有帖。只发 pixiv 的画师在 booru 上就是没有 ⇒ **A 源稀薄时把力气放到 B 源（看图）**，别反复重跑 `enrich`。命中的那几张是白捡的权威标签，照收。

**yande.re 源别指望 `enrich`**：实测 ruzhai 的 205 张 yande 原图都带 md5，反查 danbooru 仍是 0 命中——两个站存的是各自那份字节，同一幅画在两边 md5 天然不同，`md5:<hex>` 查不到是必然。跨源找「同一张图」要用**视觉匹配**：`families` 的 256×256 灰度去均值签名，`corr >= 0.85` 才合并成同一族（同一张图重编码实测 corr 0.9925~1.0000，不同图 p95 分块差 90+，两类分得很开）；合并后再从有标签的那一侧借标签。

**dry-run 不算完成，阶段标记只进不退**：没写盘的那一跑在 manifest 里记成 `preview`（`▷`）；**已 `done` 的阶段后续重跑 `detectOnly` / dry-run 不会再被倒退覆盖回 `preview`**（只更新 `last_preview_at`），只有显式 `invalidate` / `text-rollback` 才会标 `↻ stale`。

> **关于旧交接误区的明确纠错**：① 插件配置生成脚本真实文件名是 `python/animasl/makecfg.py`（不是拼错的 `makcfg.py`），读写完全正常，不存在文件屏蔽；② `anima_stage(stage:"makecfg", subdirs:"diff1:4,diff2:3", ...)` 可正常同传且 `name:repeats` 优先级高于 `families.json`。

### 参数矩阵：哪些阶段不吃 apply（真实使用里靠试错才发现）

传了该阶段不支持的参数，**在执行前就会被拒**（不会静默忽略），错误里会列出该阶段支持的参数。记住四条例外：

| 阶段 | 例外 |
|---|---|
| `init` / `thumbs` | **不吃 `apply`** —— 写盘就是它们的默认行为 |
| `fetch` / `import` | 也是默认写盘，但用 **`dryRun:true`** 预演（不是 `apply`） |
| `verify` / `review-list` / `dict-check` | **只读**，没有 `apply`（`verify` 可以 `trigger` 覆盖，`dict-check` 可以只给 `tags` 不给 dataset） |
| `force` | 只在 `init`、`enrich`、`makecfg` 上存在 |
| `enrich` 的 `noPixiv` | 关掉「md5 不中就用文件名里的 pixiv id 再兜一次」这条支路（默认开着） |
| `workSet` | `dedup` / `screen` / `thumbs` / `text` / `rename` / `families` / `autotag` / `wash` / `verify` / `exclude` 都能限定只看某些图桶（`"clean,watermark"`）；不传就是全部桶 |
| `exclude` | 默认 dry-run，要 `apply:true`；没有 `dryRun`（反过来也一样） |

`fix-caption` 的 `add`/`remove`/`set` 三个参数至少要给一个；`set` 是整条替换，给了它 `add`/`remove` 会被忽略。

`wash` 的常用旋钮（都在参数矩阵里，传错会报错）：`minTags`/`maxTags`（标签数上下限，写进 rules）、`prefer:"A"|"C"`（同族冲突留哪边）、`dropMarks`（整类丢水印/签名/logo 族）、`refreshBooru` / `refreshSource`（防复活逐级放宽）、`nlMode`（保留散文尾巴并用 `|||` 分隔）、`trigger`（不传就从 manifest 取）。`makecfg` 的 `shuffleTags` / `nlMode` 会自动关闭 TE Cache；若开了 `nlMode` 但 caption 里没有 `|||`，preflight 会给出缺分隔符张数并提示会退化成纯标签洗牌。

`autotag` 的常用旋钮：`backend`（`pixai-v1` 默认 / `camie-v2` / `pixai-onnx`）、`generalThr`/`characterThr`/`ratingThr`、`dropCategories`（省略时按 `kind` 自动：style → `style,copyright,meta`；character → `character,copyright,meta`；评级默认保留，显式写 `rating` 才剥离）、`onlyMissing`（默认 true，跳过已有非空 caption 或 booru 权威标签的图）、`overwrite`（全部重打）、`limit`/`workSet`。

## §2.5 与已有 skill 的分工（不要重复造）

打标与调参这两块的**知识**已经沉淀在用户自己的 skill 里，本 bundle 只提供**机械执行**：

| 事情 | 归谁 |
|---|---|
| caption 形态规范化（单行/小写/`", "` 分隔/20~45 标签/七槽位排序/触发词置首/别名归一/否定式剔除） | 本 bundle 的 `wash` 阶段（规则引擎，可复现） |
| 「这张图该打什么标签」的语义判断、三源优先级、什么该写什么不该写 | `anima-style-lora-caption` skill |
| 批量自动打标（PixAI Tagger v1.0 主 / Camie v2 备，原生 `autotag` 阶段） | 本 bundle 的 `autotag` 阶段 |
| 四件套与 `resume_<name>.bat` / `preflight.txt` 的生成（字段、默认值、文件命名、rationale.md） | 本 bundle 的 `makecfg` 阶段 |
| rank / LR / epochs / repeats / 分辨率怎么定、第二轮怎么调 | `anima-lora-config` skill |

即：**「写什么」问 caption skill，「能不能开跑」问 config skill，「文件长什么样、放哪里、跑没跑过」问本 bundle 的工具。**

### wash 会按指南整类丢标签——这是设计，不是丢数据

`wash` 的判据是「有没有固定视觉对应物」（指南 §2.3/§2.4），所以**画师标签（词典 category=1）、IP 系列名（3）、meta 常量（5）会被整类剔除**：画师由触发词承载，IP 系列名「永不添加」。看到 `wash_report.csv` 的 `drop_why` 列里出现 `artist-tag(由触发词承载)` / `copyright-ip(永不添加)` / `meta-constant` 都是**预期行为**，不要去把它们加回来。

画风 LoRA（`kind=style`）还会按 `style_tags_drop` 额外剥离共性媒介/笔触词（`painterly`、`cel shading`、`anime coloring`、`flat color`、`soft shading`、`watercolor`、`vibrant` 等）——这是把画风归因留给触发词的关键；数据集可在 `_pipeline/wash_rules.json` 里覆盖这张表。

另外两条会看图像状态与数据集统计：

- **`watermark-removed-by-inpaint`**：这张图已被 `text` 阶段修补过 ⇒ 仅丢槽位 7 的**画师/站点标识类**（`watermark`/`signature`/`logo`/`artist name`/`* username`）；**`speech bubble` / `sound effects` 等真实画面文字元素已解耦，绝不会因为图被修补过就误删**。没修补过的图照写。
- **`low-freq-character(n<4)`**：**默认不会出现**——本预设已按用户拍板取消角色名频率门槛（`wash.character_min_images = 0`，出现几次都保留）。指南 §8.2 建议设 4，若某天把配置改回 4 又看到这条理由，先确认是不是 `parse_caption`/来源标签把角色名拆开了，而不是直接调阈值。
- **`character-name(由触发词承载)`**：只在数据集类型是 `character`（`init --kind character`）时出现——角色 LoRA 的身份由触发词承载，角色名 tag 整类不写（§5.2/§8.2）。`wash` 收尾会打印「目标类型 x；整类丢弃的词典 category」一行，看到它就别奇怪角色名为什么没了。
- 散文尾巴默认不写（§3.1 纯标签串是实测成品形态），`wash` 会在结尾报「N 张 caption 里有散文尾巴未写入」。

### 四个容易误判成 bug 的行为（都在真实数据上踩过）

1. **别名先于删除**：`topless`/`smiling`/`slender`/`group shot`/`on all fours`/`hair clip`/`hairy arms`/`looking away`/`front·back·side view`/`eyes closed`/`mouth open`/`left side ponytail` 是 §7.2/§6.3 要求**换成现行形**的词，不是要删的词。引擎内部先展开别名再查删除表；如果你看到 `eyes closed` 变成 `closed eyes`、`topless` 变成 `breasts out`，那是对的。
2. **词典闸门**：除结构性噪声（否定式、`score_*`/`rating:`、裸年份、模板占位符 `(series)`、单字母碎片）外，启发式正则**只对词典不认识的字符串生效**。所以 `very long hair`、`doggystyle`（曾分别被 `^(very|…)\s+` 和 `^[a-z]+_?style$` 误杀）这类真标签会被保住——这不是漏拦。
3. **`original` 在 `category_keep` 里**：它虽是 danbooru 的 copyright 类，但不是 IP 系列名，而是"原创非二创"的事实陈述。用户既有 caption 里大量出现，所以保留；要跟随 §2.3 的严格读法就从 `category_keep` 删掉它。
4. **评级词保留**（`safe`/`sensitive`/`questionable`/`explicit`/`nsfw`/`general`）：指南 §4.3 说官方段 `[quality/meta/year/safety]`「一般不写」，但**用户已拍板保留**，所以它们不会被丢，还会被排到**触发词之后、主体之前**（官方段位置），也不进 `unknown`。别把 `sensitive`/`nsfw` 当"漏洗"或自行删掉。

**洗完只剩触发词怎么办**：`wash` 结尾会点名报警（附丢弃理由计数）。这是"画师标签由触发词承载 + IP 永不添加"的必然后果——单画师图源（yande.re 一类）的 booru 标签本来就只有画师+角色几个。正确处置是**补内容**：`autotag` 阶段自动打标或看图补全，再重跑 `wash`（幂等），**不是**把画师/IP 标签加回来。

## §3 推进纪律

1. **每个阶段前**：`anima_status(dataset:"X")` 看数量与报告。若阶段已 done 且输入没变，不要重跑；输入变了再重跑。**若发现图片数量无故减少，第一件事是问用户是不是手删了**（确认后用 `exclude missing:true` 补账），不要先当数据丢失排查。
2. **写盘前必须 dry-run**：不带 `apply` 跑一次，把清单读给用户（尤其 `dedup`/`screen` 的剔除清单、`fetch` 的下载清单、`text detectOnly:true` 的拼图预览）。用户点头后再 `apply:true`。
2.1 **看图前必验 `thumbs` 新鲜度，视觉复核分级**：任何 `text --apply` 或修图之后、派视觉子代理看图前，必须先确认 `_pipeline/thumbs/` 时间戳新于原图（否则先重跑 `thumbs`）。快审默认一次给子代理 **4~6 张** 缩略图或 4×4 拼图（`text detectOnly:true` 会生成 `_pipeline/masks/contact_sheet_*.jpg`），逐图编号按统一槽位回答；只有 `A=none`、人数/关系冲突、高歧义图才单图精审。主代理仍然永不读图。
2.2 **标签与画面一一对应，不擅自改阈值**：发现画面与标签不符（如存在真实气泡/拟声词）默认应核对后补标，而不是无脑删标；`text` 面积阈值（8%/30%）、`dedup` SSIM 等阈值未经用户拍板绝不自行修改。
3. **长阶段用 detach**：`fetch`（250 张原图 30~50MB/张）、`text` 和 `autotag`（首次加载大模型 + 逐张推理）会跑很久，用 `anima_stage(..., detach:true)` 拿 runId，再 `anima_job(runId:"...")` 轮询；不要用 shell 后台跑（会被沙箱杀掉或丢日志）。
4. **阶段之间不要跨**：不要一边 fetch 一边 rename；`rename_map.csv` 是后续所有阶段的对照基准。
5. 任何异常先 `anima_doctor`，再决定是否重跑。
6. **要改 caption 就用 `fix-caption`（注意默认重洗 vs `raw:true`）**：默认模式会重跑 wash 规则链（若规则链额外改动了其他标签会醒目告警）；**若只想纯文本增删标签、不动人工已核对的其他标签，务必加 `raw:true`**。不要手工改完 txt 再无脑重跑 `wash`。
7. **第一次做打标前先 `synonyms --apply`**（一次就够，之后纯离线）：本地词典的 `other_names` 只有日文中文写法，英文历史写法（`chinese_dress`/`sofa`/`low_angle`/`hair_clip`/`onomatopoeia`）它一条都认不出。拉完这张 41k 条的别名表，`dict-check` 会把它们标成「别名可归一」而不是「词典里没有」。
8. **补标签前先 `dict-check`**：`anima_stage(stage:"dict-check", dataset:"X")` 会把你 caption 里**词典查不到**和 **post_count=0（danbooru 上不存在 ⇒ 幻觉标签，指南 §7.7 禁止写）**的标签逐条列出来。
9. **`anima_status` 健康度按内容标签（不含 `@trigger`）计数**，并分列含触发词最高值，与 `preflight` 口径完全统一；同时检查触发词是否含空格。
10. **淘汰图用 `exclude`，不要直接删文件**：`exclude names:"0007-0012" reason:"user" apply:true`（支持逗号/区间/通配/`@清单`）会把图+同名 txt 移进 `_excluded/`、记进 `user_deleted.json`。删错了 `undo:true` 搬回原桶；手删补账用 `missing:true`。
11. **每次写 caption 后看一眼 `wash_diff.csv`**：首次无基线会标注 `initial-no-baseline`（`before_tags=0` 不代表清空）；非首轮若出现"清空"或大面积"删除"先停下来问用户。
12. **`wash` 报 `A=none` 时先看图源类型**：若是 pawchive / Fanbox / 纯 Pixiv 源，天然没有 booru 标签（`enrich` 命中率仅 0~8%），直接走原生 `autotag`（如 `pixai-v1`）+ 视觉复核即可，不必反复重跑 `enrich`（可在 `wash_rules.json` 配 `ignore_a_none_warning:true` 消噪）；若来源是 booru 却报 `A=none`，再查 `enrich` / `raw_posts.jsonl`。
13. **项目级容忍白名单**：用户已拍板放行的项（如特定 `conflict-hair-length`、`too-many-tags`），写入 `_pipeline/wash_rules.json` 的 `"ignore_issues": [...]`，避免 `verify` 与 `makecfg preflight` 每轮重复刷屏。
14. **分桶搬迁或改分辨率后必清缓存**：图片从 `images/` 搬进 `diff*` 后，`images/latent_cache/`、`images/cache_text_encoder/`、`_pipeline/image_cache.sqlite`、`_pipeline/masks/` 不会自动跟桶走，必须手动清理再开训。
15. **数据集涨得快先看 `anima_status` 的 `占用:` 行，别急着删**；想少留副产物调 `hygiene`（设置页「空间与备份」）。

## §4 必须停下来问用户的点

- 触发词定什么（`@xxx`，默认建议画师名/风格名，小写、无空格）。
- 触发词去 `@` 后 ≤3 字符时先别定：Qwen3 的词元长度平滑效应会让超短触发词在上下文中漂移；先查 Anima Style Explorer / AnimaDex 确认底模是否已有原生 `@画师` 强绑定，再决定自造中等长度触发词还是复用原生名。
- 数据集要分成几个子文件夹（`before/latest/present` 这类），以及每个的语义——这决定 `makecfg` 的 repeats 与 caption 变化因素。
- `dedup`/`screen` 的剔除清单（尤其"古老图片""草图"这两类主观项）。
- 看图补标的结果里出现与 booru 标签冲突的条目。
- **人数/关系（§8.3）**：`verify` 报 `count-conflict(solo vs 2girls)`，或一整批 caption 都没有人数标签时——人数只能看图（实测 52% 是多角色图而 booru 标签一个都没写），**不要用启发式兜底**；先按 `anima-style-lora-curate` 的「人数与关系必须看图」协议补，再重跑 `wash`+`verify`。
- rank / LR / epochs 的最终取值（`makecfg` 会给推荐值 + rationale.md，等用户确认或改写）。

## §5 训练与训练后体检

本流水线到「生成训练配置四件套 + `resume_<name>.bat` + `preflight.txt`」与「训练后 `audit` 静态体检」为止。开跑训练、看 loss、采样验证是下一步的事：
`cd /d E:\LoRA_Train\train_configs\<name>` 然后跑 `train_<name>.bat`。跑完训练后用 `anima_stage(stage:"audit", dataset:"X", exportEvalMatrix:true)` 做零 GPU 静态体检（L1 硬门禁 / L2 QR-Core 范数 / L3 SVD 谱秩 / L4 多档轨迹拐点），产出 `_pipeline/audit_report.csv`、`audit_summary.md` 和 14 项验图矩阵；要动参数回 `anima-lora-config` skill。

## §6 常见故障

| 现象 | 处理 |
|---|---|
| `anima_status` 列出 0 个数据集 / 找不到 E 盘凭据 | 未设 `ANIMASL_HOME` 导致 `home` 回落到 `~/LoRA_Train`。先跑 `anima_doctor`（会红旗告警），在 `cordis.patch.yml` 修改 `dsh-anima-style-lora.config.home` 或设环境变量 `ANIMASL_HOME` |
| `text` 阶段卡死 20 分钟、GPU 0%、零产出 | Windows Python 3.13 的 `platform.machine()` 走 WMI/CIM 查询卡死，导致 `import torch` 挂起（不是显卡/驱动问题）。`textdet.py`/`inpaint.py` 已内置绕过且 `anima_doctor` 会 5 秒超时探测；全局修复可在该 venv 的 `sitecustomize.py` 覆写 `platform.machine` |
| Git Bash 下 `taskkill /F /T /PID` 报错 | MSYS 把 `/F` 改写成路径。加前缀 `MSYS_NO_PATHCONV=1` 或改用 PowerShell `Stop-Process -Force` |
| `anima_doctor` 的「ML 依赖」失败 | 文字检测/修补阶段要 torch+rfdetr，**bundle 里不带 venv**。放一个 `import torch, rfdetr` 都过的解释器到 `<home>/.animasl/venv`（doctor 会打印具体命令），或把设置项 `ml_python` 指过去。装在 bundle 目录里重装即丢 |
| fetch 报代理错误 / ConnectionReset | 该源需要代理，在**设置页「网络」分组**改 `proxy_candidates`（或 bundle 的 `animasl.config.json`）；`prefer_proxy_hosts` 里的主机会优先走代理 |
| danbooru 报 403 / `Just a moment...` / 只有单标签能查 | ① 多标签查询要凭据：设置页「凭据」分组填用户名 + API key；② 403 挑战页由 **curl 兜底**自动绕过（`requests` 直发 403 属正常）；③ 若日志显示 `proxy=直连` + `ConnectTimeout`，重跑一次 |
| exhentai 报「需要 cookies.txt 或 EXHENTAI_*」 | 设置页「凭据」分组填 `ipb_member_id`/`ipb_pass_hash`/`igneous`，或 `cookies:"<cookies.txt>"`；`igneous` 过期就重新登录一次再抄 |
| caption 数 ≠ 图片数 | 先看 `anima_status` 的**图桶行**确认数据在哪个目录（不是只有 `images/`）；再查 wash 判弃或看图待补，看 wash_report.csv |
| 工具"看不见"我的图/caption（`images=0` 却有几百个 txt） | 数据在 `clean/`、`watermark/` 这类子目录里 —— 现在自动识别为图桶；仍看不到就 `anima_status` 看 `图桶:` 行、`anima_stage(..., workSet:"clean")` 显式指定 |
| `wash` 打印 `A=none` 占多数 | 这批图没有 booru 权威标签（本地导入且 `enrich` 没命中是常态）。先 `enrich` 或 `fetch --source danbooru --tags <画师名>`，再 wash；别把画师/IP 标签手工加回去 |
| `verify` 报 `conflict-hair-color(...)` / `count-conflict(...)` | 同一族出现多个取值（发色/瞳色/下着/人数）。以 booru 标签为准就用 `wash prefer:"A"`，以看图结果为准用 `prefer:"C"`；若本来是两个角色，那是人数标签缺失，先按 §8.3 看图补人数 |
| caption 里出现 `|`、`@ @` 这种碎片 | 旧版把 `:|`（14,582 帖）当标点洗坏了 —— 现在纯符号/表情标签原样保留。仍出现就 `fix-caption` 修那一条 |
| `makecfg` 报"图片数比预期多一倍" | 旧版把子目录和 `images/` 里的同一张图算两遍；现在按内容指纹跨桶去重，硬链接/副本只算一次 |
| 图片很小/被拉伸 | 检查 screen 的 min_short_side 与 makecfg 的 bucket_no_upscale；resize 不创造信息 |
| 训练 OOM | 不在本流程内，但先确认 resolution：8GB 建议 768（`vramTier:"8g"`），12GB+ 用 1024 |

### 这些坑已经修好了（看到旧现象先更新装机副本）

上面这些行为里有几条是**真实使用掉进去后修的**。如果你的工具还表现出旧行为，多半是装机副本没更新（`plugin_manager install_bundle` 重装 `dsh-anima-style-lora`）：

| 旧现象 | 现在的行为 |
|---|---|
| `anima_job` 报 `Error: tool "anima_job" returned invalid output: "value.command" is not a declared property` | 已修：`anima_stage` 与 `anima_job` 共用同一份返回 schema，detach 的后台结果能取回来了 |
| `init`/`thumbs` 传 `apply` 报 `unrecognized arguments: --apply`；`verify` 传 `trigger` 报错 | 已修：参数矩阵**在执行前**校验，错误里直接列出该阶段支持的参数（`init`/`thumbs` 不吃 apply，`fetch`/`import` 用 `dryRun`） |
| `rename` 跑第二批后 `rename_map.csv` 只剩新的一批，旧元数据丢了 | 已修：对照表**只追加**，每批另留 `rename_map.<a>-<b>.csv`；预演写 `rename_map.preview.csv` 不污染权威表 |
| `thumbs` 在 `rename` 之后打印「0 张」（只读 `00_raw`） | 已修：有 `images/` 就用 `images/`，已是最新的跳过，`prune:true` 清陈旧缩略图 |
| `apply-review` 之后触发词没了 | 已修：触发词从 manifest 取（`wash.resolve_trigger`），补标不再把它洗掉 |
| 手工改完 caption 重跑 `wash`，删掉的标签全回来了 | 已修：`wash` 默认不复活人工删掉的图源标签（比对 `per_image.json` 的 `merged_tags`）；整体重洗用 `refreshSource:true` |
| `import` 传数据集根目录，把 `images/`+`thumbs/` 全卷进 `00_raw` | 已修：`src` 是数据集目录本身或它的上级会被**拒绝**；数据集内的保留目录（`images`/`thumbs`/`masks`/`_pipeline`/`00_raw`/`_excluded`）不递归；非图文件报数不静默 |
| `makecfg` 把我给的 `lr 5e-05` 静默收紧成 `8e-05` | 已修：LR 超出该 rank 的建议区间**直接报错**（列出区间），要么用区间内的值，要么 `allowOutOfBand:true` 明确放行（此时**不改值**，只警告） |
| `anima_status` 只报图片数和 caption 数 | 现在还有一行 caption 健康度（标签数 min/avg/max、缺/孤立 txt、<20、>45、触发词位置 + 示例）+ 每个数据集一行（`_`/`.` 前缀目录自动跳过） |
| `anima_doctor` 180s 超时 | 现在允许 300s；排障时用 `proxies:true` 让它跑一遍「代理 × 客户端」实测矩阵（`requests` vs `curl`，含 socks5 缺依赖的说明） |
| 142 条成品 caption 放在 `clean/`+`watermark/` 里，`anima_status` 却报 `raw=0 images=0 captions=0`（工具对整批成品视而不见） | 已修：**根下任何含图的子目录都算图桶**，所有阶段默认扫全部桶，caption 与图同目录；`anima_status` 多打一行 `图桶: clean 109图/109caption、watermark 33图/33caption` |
| 几百张图直接躺在**数据集根目录**（不在任何子目录），`anima_status` 报 `images=0`、`makecfg` 直接「没有找到任何图片」 | 已修（可见性）：`anima_status` / `anima_doctor` / `makecfg preflight` 都会报「根目录散图 N 张未识别」；`00_raw` 与图桶都空时 `rename` 自动把它们并入 `images/`。也可手动 `mv` 进 `images/` 或 `00_raw/` |
| `wash` 全程 `A=none` 却报 ok，洗出来只是"格式化 + 压父标签" | 已修：wash 每次打印 `标签来源：A+booru N、A=none M`，A=none 占一半以上时**醒目告警**并给两条修法（`enrich` / `fetch --source danbooru --tags <画师名>`） |
| 合并只有集合层：同族冲突（`pink hair` vs `purple hair`）靠顺序定胜负 | 已修：**冲突族检测**（发色/瞳色/发长/胸围/下着/人数）进 `validate` 与 `verify`；`prefer:"A"\|"C"` 指定留哪边，裁掉的记进报告 |
| 发现标签数超上限，只能手改 `wash_rules.json` | 已修：`minTags`/`maxTags` 直接是 `wash` 的参数 |
| `refreshSource` 全有/全无（要么不复活、要么全复活） | 已修：三级 —— 默认（差集+手删名单）/ `refreshBooru:true`（只忽略手删名单）/ `refreshSource:true`（全放开） |
| `:|` 被洗成 `|`、`@_@` 被洗成 `@ @` | 已修：纯符号/表情标签白名单（`:|` `>_<` `o_o` `0_0` `@_@` `...` `♪` …）原样保留，词典里都有 |
| 水印族标签要一张张 `fix-caption` 删 | 已修：`dropMarks:true` 一次丢掉 `mark_tags` 整类（给已经清过水印的桶用） |
| 洗完看不到"这次改了什么"（得自己 diff） | 已修：写 caption 前自动快照 `captions_prev/`（默认留 1 代）、写完后出 `wash_diff.csv` 并打印 `本次改动 N 张（新增/删除/清空）` |
| 用户手删了 4 张图，工具下一轮只说"少了 4 张"，不知道是谁、也没找回路径 | 已修：`exclude` 阶段（移进 `_excluded/` + 记 `user_deleted.json`，`undo` 能按账本搬回原桶，`missing:true` 给历史手删补账） |
| `makecfg` 把 142 张算成 284 张（`images/` 与子目录双计） | 已修：按内容指纹跨桶去重；整桶都是副本时跳过并说明"想同时训练两个版本就改文件名，别用硬链接" |
| 跑了几轮后不知道磁盘被什么占了、也不敢删任何东西 | 已修：`anima_status` 最后一行报 `占用: 共 X ｜ 数据/«_pipeline（thumbs·masks·orig_text·快照）/00_raw/_excluded»` 并**点名可回收的部分**；累积型文件都有上限（配置段 `hygiene`：caption 快照 1 代、批次快照 3 份、makecfg 备份 1 代、掩膜成功后清），`text`/`thumbs` 结束时自报体积 |
| 反复调参把训练配置目录堆满 `.bak`（6 次 apply = 30 个文件，只有 5 个在用） | 已修：`makecfg` 逐文件比对内容（全同直接不写盘），备份**按「代」清理**、默认只留 1 代；`keepBackups` 按次覆盖，`0` = 完全不留 |
