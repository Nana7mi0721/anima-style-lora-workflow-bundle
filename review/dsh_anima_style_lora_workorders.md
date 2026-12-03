# `dsh-anima-style-lora` 升级、DSH 最新版适配与性能优化工单

> **适用仓库**：`nana7mi0721/anima-style-lora-workflow-bundle`（当前版本 `0.1.2`）
> **目标基线**：DeepSeek Harness（`dsh`）[`v0.2.2-rc.5` / `v0.2.3-alpha.3`](https://github.com/deepseek-ai/deepseek-harness/releases)
> **执行方式**：供本地 DeepSeek Agent 按工单编号顺序推进；每个工单独立提交 commit，完成后必须跑通对应回归命令并勾选状态。

---

## 执行总览与推进纪律

### 全局约束（给本地执行 Agent）
1. **先读上游源码再动 DSH 适配层**：执行 `WO-01` ~ `WO-03` 前，先读取本地 `deepseek-harness` 仓库内的 `docs/upgrade-guide/v0.2.3-alpha.1/`、`docs/upgrade-guide/v0.2.3-alpha.2/` 及 `packages/core/tools`、`packages/client/ui-slots` 的实际类型签名，以本地源码为准，禁止凭猜测改接口。
2. **不破坏离线回归与参数契约**：每次改动后必须执行 `npm run test:all`；如新增 CLI 参数，必须同步更新 `lib/run.js` 的 `STAGE_PARAMS`、`buildArgs()` 与 `lib/tools.js` 的参数 schema，并补齐 `test/params.mjs` / `test/pipeline-offline.py` 断言。
3. **保持向后兼容与原子写盘**：所有落盘（配置、状态、缓存、图片替换）必须走临时文件 + 原子 `replace`/`rename`，不破坏既有数据集目录契约（`00_raw/`、图桶、`_pipeline/`、`_excluded/`）。
4. **单工单单提交**：每个工单完成后在下方总表打勾，记录关键改动与实测耗时对比。

### 工单总表

| 状态 | 编号 | 优先级 | 里程碑 | 标题 | 核心改动文件 | 依赖 |
|---|---|---|---|---|---|---|
| [x] | WO-01 | P0 | M1 · DSH 适配 | Node.js 引擎升级与 `@deepseek-ai/dsh-tools` Native/PTC 注册表适配 | `package.json`、`lib/tools.js`、`test/stub/dsh-tools.mjs` | 无 |
| [x] | WO-02 | P1 | M1 · DSH 适配 | Cordis `4.0.0-rc.12` 校验、`cordis.patch.yml` 预设升级与去硬编码路径 | `lib/index.js`、`cordis.patch.yml`、`test/check-patch.mjs` | WO-01 |
| [x] | WO-03 | P1 | M1 · DSH 适配 | `lib/client.js` 适配 React 19 / 样式隔离与 `lib/settings.js` 凭据脱敏 | `lib/client.js`、`lib/settings.js`、`test/client-smoke.mjs`、`test/settings-route.mjs` | WO-01 |
| [x] | WO-04 | P0 | M2 · 性能优化 | `text` 阶段重构为三阶段常驻模型批处理 + AMP/Batch Tile 推理（10x–20x） | `python/animasl/text.py`、`ml/textdet.py`、`ml/inpaint.py` | 无 |
| [x] | WO-05 | P1 | M2 · 性能优化 | `dedup`/`thumbs`/`families`/`screen` 多线程并发 + 内存试探 + 图像特征缓存（3x–8x） | `python/animasl/curate.py`、`families.py`、`config.py` | 无 |
| [x] | WO-06 | P1 | M2 · 性能优化 | `fetch`/`enrich`/`net` 并发化、yande 优先路由、批量 md5 查询与代理缓存（3x–5x） | `python/animasl/fetch.py`、`enrich.py`、`net.py` | 无 |
| [x] | WO-07 | P2 | M2 · 性能优化 | `dicts.py` SQLite 索引化 + `lib/run.js`/`lib/tools.js` 状态收口与异步 FS | `python/animasl/dicts.py`、`cli.py`、`lib/run.js`、`lib/tools.js` | WO-01 |
| [x] | WO-08 | P2 | M3 · 流程升级 | 长任务 JSONL 进度流、`_pipeline/jobs.json` 持久化与取消能力 | `lib/run.js`、`lib/tools.js`、`python/animasl/*.py` | WO-01、WO-04 |
| [x] | WO-09 | P2 | M3 · 流程升级 | `text` 误检后过滤（纯白条/肤色门控）与 `detectOnly` 拼图式 overlay 预览 | `python/animasl/text.py`、`ml/textdet.py` | WO-04 |
| [x] | WO-10 | P2 | M3 · 流程升级 | 视觉复核分级批量协议与 `anima_doctor` 外部 Skill 依赖自检 | `skills/*/SKILL.md`、`cordis.patch.yml`、`python/animasl/cli.py` | WO-02 |

---

## Milestone 1：最新 DSH 版本适配（`v0.2.2-rc.5` → `v0.2.3-alpha.3`）

### WO-01：Node.js 引擎升级与 `@deepseek-ai/dsh-tools` Native/PTC 注册表适配

- **优先级**：P0（破坏性变更阻塞升级）
- **背景与代码定位**：
  - 上游 DSH [`v0.2.3-alpha.2`](https://github.com/deepseek-ai/deepseek-harness/releases) 将 Node.js 最低要求调整为 **`24.22.3`（24.x）或 `26.13.1` 及以上**；当前 `package.json`（L8–L10）仍声明 `"node": ">=22.19"`。
  - 上游 DSH [`v0.2.3-alpha.3`](https://github.com/deepseek-ai/deepseek-harness/releases) 重构了工具扩展接口，将原工具执行器改为**可组合的 Native/PTC 注册表**；当前 `lib/tools.js`（L14、L333–L335）直接调用 `defineTool` 与 `sctx.tools.register(definition)`，`package.json`（L47）依赖 `"@deepseek-ai/dsh-tools": ">=0.2.0-rc.1"`。
- **实现步骤**：
  1. 读取本地 `deepseek-harness` 仓库的 `docs/upgrade-guide/v0.2.3-alpha.2/` 与 `packages/core/tools` 源码，确认新版工具注册签名、返回值校验规则以及 PTC（`run_code`）模式下的暴露方式。
  2. 更新 `package.json`：`engines.node` 改为 `">=24.22.3"`（或 `^24.22.3 || >=26.13.1`），并按本地 `dsh` 版本更新 `peerDependencies` 中的 `@deepseek-ai/dsh-tools` 与 `@deepseek-ai/cordis`。
  3. 适配 `lib/tools.js` 的工具注册调用（若需兼容 `0.2.2-rc.5` 与 `0.2.3-alpha.3`，可做轻量能力探测封装），并同步更新 `test/stub/dsh-tools.mjs` 替身签名。
  4. 在本地 `dsh` 桌面端/Web 端分别在 **Standard 模式** 与 **PTC 模式** 下实测调用 `anima_status` 和 `anima_doctor`。
- **验收标准**：
  - `npm run test:params && npm test` 全部通过。
  - 在目标 DSH 版本中 `anima_status` / `anima_stage` / `anima_job` / `anima_doctor` 均正常激活，无 `failed to import` 或 `UNKNOWN_TOOL` 报错。

---

### WO-02：Cordis `4.0.0-rc.12` 校验、`cordis.patch.yml` 预设升级与去硬编码路径

- **优先级**：P1
- **背景与代码定位**：
  - DSH [`v0.2.3-alpha.1`](https://github.com/deepseek-ai/deepseek-harness/releases) 同步上游 `@deepseek-ai/cordis` 至 `4.0.0-rc.12` 并调整了 Loader、YAML 解析与配置校验（参见 [docs/rescope.md](https://github.com/deepseek-ai/deepseek-harness/blob/master/docs/rescope.md)）。
  - DSH [`v0.2.3-alpha.3`](https://github.com/deepseek-ai/deepseek-harness/releases) 将文件编辑模式切换为 `apply_patch`；官方 [`packages/bundle/base/cordis.patch.yml`](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/bundle/base/cordis.patch.yml) 已采用 `disabled: !!js process.platform === 'win32'` 动态切换 bash/pwsh。
  - 当前 `cordis.patch.yml` 存在两处硬编码：`home: E:/LoRA_Train`（L21）与 `customSkillDirs: ["E:/Study/github program/for dsh/anima style lora workflow bundle/skills"]`（L108）。
- **实现步骤**：
  1. 核对本地 `deepseek-harness` 的 `packages/bundle/base/cordis.patch.yml` 与 `docs/upgrade-guide/v0.2.3-alpha.1/`，确认 `dsh-agent-preset`、`dsh-persona`、`dsh-skill-filesystem`、`dsh-compaction-*` 与新版 `apply_patch` 工具的包名与配置键。
  2. 更新 `cordis.patch.yml`：
     - 补充新版 `apply_patch` 工具行（对照本地 `base` 预设保持一致）。
     - 将硬编码的 `customSkillDirs` 改为可读环境变量/安装路径的方案（如支持 `${DSH_HOME}` 或在 README/安装脚本中提供一键路径同步命令），避免源码目录写死在发行包里。
     - 复核 `tool-bash` / `tool-pwsh` 条件开关，明确标注 Windows Git Bash 依赖或对齐官方 `!!js` 写法。
  3. 检查 `lib/index.js`（L53–L60）对 `ctx.webRuntime` 的探测，确保在 Cordis `4.0.0-rc.12` 代理下不会触发未注入服务的异常。
  4. 运行 `node test/check-patch.mjs --asar <本地 app.asar 路径>` 验证所有引用模块名在新版 DSH 中真实存在。
- **验收标准**：
  - `npm run check:patch` 对本地最新 `app.asar` 输出 `OK：所有引用模块都存在`。
  - 预设「Anima风格LoRA全流程」可在新版 DSH 新建会话时正常加载，不出现红色「加载失败」徽标。

---

### WO-03：`lib/client.js` 适配 React 19 / 样式隔离与 `lib/settings.js` 凭据脱敏

- **优先级**：P1
- **背景与代码定位**：
  - DSH [`v0.2.3-alpha.3`](https://github.com/deepseek-ai/deepseek-harness/releases) 将 Web/Desktop 客户端升级至 **React 19**，支持按包启用实验性 JS 与样式隔离，并将 `ui-slots` / `ui-primitives` / `ui-dockkit` 调整为支持包内分片加载的插件包（参见 [ui-settings-general README](https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/client/ui-settings-general/README.zh.md)）。
  - 当前 `lib/client.js`（L836–L845）通过 `document.head.appendChild(style)` 注入全局 `.asl-*` 样式，未考虑 Shadow DOM / 样式隔离容器。
  - 当前 `lib/settings.js`（L334–L357）的 `methodRead` 会将包含明文 `danbooru_api_key`、`exhentai_pass_hash`、`exhentai_igneous` 的 `layers` 原样返回给前端。
- **实现步骤**：
  1. 对照本地 `deepseek-harness` 的 `packages/client/modules` 与 `packages/client/ui-slots` 检查 `settings.section` 插槽在 React 19 下的 props、卸载清理及样式注入规范；若启用样式隔离，改为在组件根容器内联 `<style>`（或采用宿主提供的样式挂载 API / `dsh-client-ui-primitives`）。
  2. 在 `lib/settings.js` 定义敏感键白名单（`SECRET_KEYS = new Set(['danbooru_api_key', 'exhentai_pass_hash', 'exhentai_igneous'])`）：
     - `read` 返回时对非空密钥脱敏（如仅返回 `{"__masked": true, "hint": "****abcd"}` 或固定占位标记），前端仅在用户主动输入新值时才随 `write` 提交，未修改时不覆盖原值。
  3. 同步更新 `test/client-smoke.mjs` 与 `test/settings-route.mjs`，增加脱敏回显与不误覆写原密钥的测试用例。
- **验收标准**：
  - `npm run test:client && npm run test:route` 全部通过。
  - 在最新 DSH 桌面端/Web 端打开「设置 → Anima 风格 LoRA」，样式在明暗主题下正常渲染，Network 面板中 `/anima-lora/api/read` 响应不含明文密钥。

---

## Milestone 2：核心性能瓶颈攻坚

### WO-04：`text` 阶段重构为三阶段常驻模型批处理 + AMP/Batch Tile 推理

- **优先级**：P0（预计提速 **10x–20x**，当前最大性能瓶颈）
- **背景与代码定位**：
  - `python/animasl/text.py`（L187–L283）：逐张图片循环内，每张图都通过 `_run_safe(py, TEXTDET, ...)` 新起一次 Python + PyTorch + CUDA 子进程加载 `RFDETRSeg2XLarge`；命中修补时再起第二个子进程调用 `INPAINT` 加载 `LaMa`；修补后再起第三个子进程重载 `RFDETRSeg2XLarge` 复检。200 张图（40 张修补）= **280 次 PyTorch 冷启动与权重重载**。
  - `python/animasl/ml/textdet.py`（L366–L394、L555–L562）：FP32 逐 tile 串行推理，且默认未启用 `optimize_for_inference()`。
  - `python/animasl/ml/inpaint.py`（L206–L220）：FP32 推理，未开启 `torch.amp.autocast` 与 `cudnn.benchmark`。
- **实现步骤**：
  1. **给 `ml/textdet.py` 增加批处理入口（`--batch-manifest <json>` 或 `--images-file`）**：
     - 模型在进程内只加载 **1 次**，循环处理清单中的全部图片，每处理完一张向 stdout 输出一行 JSONL 结果（便于实时进度追踪与断点续跑）。
     - CUDA 设备下开启 `torch.amp.autocast("cuda", dtype=torch.bfloat16)`（不支持 bf16 时回退 `float16`）与 `torch.backends.cudnn.benchmark = True`。
     - 调研当前 `rfdetr` 版本是否支持 `model.predict(list_of_crops, ...)` 批量 tile 推理；若支持则按 `batch_size`（默认 4）合批推理，并评估默认开启 `--optimize`。
  2. **给 `ml/inpaint.py` 增加批处理入口（`--batch-manifest <json>`）**：
     - `LamaInpainter` 只加载 **1 次**，按清单逐项修补并流式输出 JSONL 结果；开启 `autocast`（注意 FFC 内 `torch.fft.rfft2` 需在 `float32` 下执行，仅在卷积层启用 autocast 或在 `FourierUnit.forward` 内部显式 `autocast(enabled=False)` 防止 cuFFT 半精度报错）。
     - 使用单后台线程做下一张图预读与上一张图 PNG/JPEG 异步保存，重叠 CPU 编解码与 GPU 推理。
  3. **重构 `python/animasl/text.py` `cmd_text()` 为三阶段流水线**：
     - 阶段 A（全量检测）：一次子进程批量 `textdet`，汇总 `drop` / `patch` / `keep` 清单。
     - 阶段 B（全量修补，仅 `apply and not detect_only`）：先批量备份原图至 `_pipeline/orig_text/`，再一次子进程批量 `inpaint`，完成后原子替换原图。
     - 阶段 C（批量复检）：一次子进程对本次修补成功的图片批量 `textdet` 写入 `verify_ratio`。
     - 保留单图 CLI 参数兼容（避免破坏独立脚本调用方式）。
- **验收标准**：
  - 200 张图测试集（含修补）的子进程启动次数从 $N + 2K$ 降至 **≤ 3 次**，显存峰值不高于改造前。
  - `FourierUnit` 在 `autocast` 下无 cuFFT 报错，修补结果与旧版像素误差在可接受范围（PSNR > 45 dB）。
  - `npm run test:live` 与 `npm run test:pipeline` 通过。

---

### WO-05：`dedup`/`thumbs`/`families`/`screen` 多线程并发 + 内存试探 + 图像特征缓存

- **优先级**：P1（预计提速 **3x–8x**）
- **背景与代码定位**：
  - 全套 `python/animasl/` 当前零并发。
  - `python/animasl/curate.py`：`cmd_dedup`（L425–L483）串行 `f.read_bytes()` 算 md5、串行 PIL 解码、纯 Python $O(N^2)$ 两两比对；`cmd_thumbs`（L766–L791）串行解码缩放，且在 `while True` 降质量循环里**每次都写盘再 `stat()`**。
  - `python/animasl/families.py`：`_signature`（L116–L118）对每张原图独立做 3 次全图 `resize`（256、64、32），且 `_sign_table`（L270–L276）串行执行。
- **实现步骤**：
  1. **新增轻量持久化图像特征缓存模块**（如 `python/animasl/imgcache.py`，存 `<dataset>/_pipeline/image_cache.sqlite`）：
     - 以 `(rel_path, size, mtime_ns)` 为键，缓存 `(md5, width, height, phash, small_64x64_bytes)`；WAL 模式支持并发读、批量事务写。
     - `curate.py`（`dedup`/`screen`）、`families.py`、`makecfg.py` 统一复用缓存，避免同一批图跨阶段重复解码 3~4 次。
  2. **引入 `ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 4))`**（Pillow/NumPy/hashlib 均释放 GIL，在 Windows 上零进程 spawn 开销）：
     - `cmd_dedup`：改用 1MB 分块流式计算 md5；并行计算指纹；将 L459–L469 的 pHash 汉明距离双层循环改为 **NumPy 向量化 XOR + lookup-table popcount**（百张~数千张图毫秒级筛选候选对）。
     - `cmd_thumbs`：并行生成缩略图；降质量循环改在 `io.BytesIO()` 内存中试探，满足 `len(buf) <= max_bytes` 后**只写盘一次**（原子写）。
     - `families.py` `_signature`：先缩放至 256×256，再从 256 级联降采样到 64×64 与 32×32，并用线程池并行生成签名表。
- **验收标准**：
  - `npm run test:families && npm run test:fixes && npm run test:pipeline` 全部通过。
  - 500 张高清图基准测试：`dedup`、`thumbs`、`families` 墙钟耗时分别下降 ≥ 60%，二次运行命中缓存耗时 < 2 秒。

---

### WO-06：`fetch`/`enrich`/`net` 并发化、yande 优先路由、批量 md5 查询与代理缓存

- **优先级**：P1（预计提速 **3x–5x**）
- **背景与代码定位**：
  - `python/animasl/fetch.py`（L369–L403、L735–L748）与 `enrich.py`（L318–L410）全为单线程串行请求 + 固定 `time.sleep(0.5~0.6)`。
  - `python/animasl/enrich.py`（L343–L352）：已知 `bucket == "yande"` 的 md5 命中率接近 0（实测 2/253），但仍对每张 yande 图先发一次必败的 `md5` 请求 + sleep，再走 `yande-url` 反查。
  - `python/animasl/net.py`（L55–L100）：每次新 CLI 子进程都要顺序探测代理候选（最坏每候选等 15s 超时），且 `requests.Session` 未调大连接池。
- **实现步骤**：
  1. **`net.py` 优化**：
     - 给 `session()` 挂载 `HTTPAdapter(pool_connections=16, pool_maxsize=16)`。
     - 将 `probe()` 的结果按 `host` 缓存到 `<runtimeDir>/proxy_cache.json`（带 TTL，默认 30 分钟；请求失败时自动失效重探），避免每个 CLI 子进程重复试探。
     - 补充轻量线程安全令牌桶限速器（按 host 控频，防止触发站方 429）。
  2. **`enrich.py` 路由与批查优化**：
     - `bucket == "yande"` 时**直接跳过前置 md5**，优先查 `yande-url` / `pixiv_id`（仅在无帖号且无 pixiv_id 时回退 md5）。
     - 对待查 md5 列表使用 Danbooru 批量查询接口（`posts.json?tags=md5:h1,h2,...&limit=200`，按站方标签数/URL 长度安全分批，如每批 20~50 个 md5），单次请求即可回填整批标签。
  3. **`fetch.py` 并发下载**：
     - `fetch_yandere`、`fetch_danbooru` 与 `pawchive`（含 ZIP Range 拉取）改用 `ThreadPoolExecutor(max_workers=4)` + 令牌桶限速（可通过配置项 `net.concurrency` 覆盖，默认 4，设 1 退回串行）。
- **验收标准**：
  - `npm run test:py && npm run test:fixes` 全部通过，并补充批量 md5 查询、yande 优先路由与代理缓存过期的离线单元测试。
  - 实测 100 张图 `fetch` 与 `enrich` 耗时下降 ≥ 60%，无 429 限流暴增。

---

### WO-07：`dicts.py` SQLite 索引化与宿主侧状态收口 / 异步 FS

- **优先级**：P2（显著降低高频只读命令冷启动延迟与 DSH 宿主卡顿）
- **背景与代码定位**：
  - `python/animasl/dicts.py`（L56–L155）：每次调用 `wash` / `verify` / `dict-check` / `conflicts` 都重新解析 38 万行 TSV + CSV + 4.1 万条 JSON 别名表到内存（约 2–4 秒，内存 >150 MB）。
  - `lib/run.js`（L282–L380）与 `lib/tools.js`（L148–L225）：`dirSize` / `datasetFacts` / `captionHealth` 在 Node 主线程同步执行 `readdirSync` / `statSync` / `readFileSync`，同时与 Python 侧存在图桶和统计逻辑双写。
- **实现步骤**：
  1. **`dicts.py` 升级为 SQLite 缓存**（`<tags.json>.animasl.sqlite`，按源文件 `mtime` 自动失效重建）：
     - 建表 `tags(name TEXT PRIMARY KEY, category INT, post_count INT, l1 TEXT, l2 TEXT, parent TEXT)` 与 `aliases(alt TEXT PRIMARY KEY, canonical TEXT)` 及 `parent` 索引。
     - 对 `dict-check` / `fix-caption` / `conflicts` 等只需查少量标签的场景提供按需 `query_many(names)`，毫秒级响应；对 `wash` 全量批量场景保留内存预热或批量 `IN (...)` 查询。
  2. **收口 `anima_status` 数据源**：
     - 在 `python/animasl/cli.py` 新增 `status --dataset <name> --json`（一次性输出图桶、raw/images/captions/thumbs、caption 健康度、冲突族计数、磁盘占用、根目录散图）。
     - `lib/tools.js` 的 `anima_status` 优先调用该只读子命令，将 `lib/run.js` 内的同步 FS 扫描降级为异步 `fs/promises` 兜底，消除 Node 事件循环阻塞与双写漂移。
- **验收标准**：
  - `animasl dict-check --tags "1girl,chinese_dress"` 冷启动耗时从秒级降至 **< 300ms**。
  - `npm run test:pipeline && npm test` 通过；`anima_status` 输出字段与既有格式完全一致。

---

## Milestone 3：工作流体验与工程鲁棒性升级

### WO-08：长任务 JSONL 进度流、`_pipeline/jobs.json` 持久化与取消能力

- **优先级**：P2
- **背景与代码定位**：
  - `lib/run.js`（L116）的 `RUNS` Map 仅存于内存，DSH 重启即丢失运行记录；长阶段缺少结构化进度与取消入口。
  - DSH [`v0.2.3-alpha.3`](https://github.com/deepseek-ai/deepseek-harness/releases) 插件开发指引明确要求耗时操作界面显示进度条。
- **实现步骤**：
  1. 约定 Python 长阶段（`fetch` / `enrich` / `dedup` / `families` / `thumbs` / `text`）向 stderr 输出结构化进度行（如 `@@PROGRESS {"done": 42, "total": 200, "msg": "detect"}`），保持 stdout 干净。
  2. `lib/run.js` 解析 `@@PROGRESS` 更新任务对象的 `progress`（`done` / `total` / `percent` / `etaSeconds`），并持久化任务元数据与 PID 到 `<home>/.animasl/jobs.json`（启动时检查遗留 PID 存活状态）。
  3. `anima_job` 增加 `cancel: true` 参数支持终止运行中的子进程，并在本地 DSH 支持进度回调接口时对接宿主进度条展示。
- **验收标准**：
  - `anima_job` 可返回精确进度百分比与剩余时间估算，并支持安全取消后台任务；`test/params.mjs` 与 `test/smoke.mjs` 补充对应断言。

---

### WO-09：`text` 误检后过滤与 `detectOnly` 拼图式 overlay 预览

- **优先级**：P2
- **背景与代码定位**：
  - `lib/tools.js`（L54）与 `README.md` 均指出 RF-DETR 易将**纯白 censor bar（平坦色块）**和**裸露皮肤/肢体**误判为文字，LaMa 修补不可逆。
- **实现步骤**：
  1. 在 `ml/textdet.py` 增加可配置误检过滤（默认开启，支持 `--no-fp-filter` 关闭）：
     - **平坦单色块过滤**：掩膜内部灰度标准差极低（如 `std < 6.0`）且边缘梯度集中在外框的纯白/纯黑矩形，降级为 `suspected-censor-bar`（只记入报告不进修补掩膜）。
     - **高亮/肤色无高频纹理过滤**：掩膜区缺少文字常见的高频笔画边缘密度（Canny/Sobel 边密度低于阈值）时标为 `low-edge-density`，交由人工复核。
  2. `detectOnly: true` 时自动在 `_pipeline/masks/contact_sheet_*.jpg` 生成带编号与检测框的拼图预览（每张 4×4 网格），方便用户一眼筛出误检图并传入排除清单。
- **验收标准**：
  - 构造纯白矩形和平坦渐变色块合成测试图，验证误检过滤可正确拦截且不误杀真实漫画文字/拟声词；补充到 `test/curate-fixes-offline.py`。

---

### WO-10：视觉复核分级批量协议与 `anima_doctor` 外部 Skill 依赖自检

- **优先级**：P2
- **背景与代码定位**：
  - `cordis.patch.yml` 铁律 2 强制「一图一子代理」，在大数据集上调度开销极高；同时 persona 路由了 6 个 skill，但仓库 `skills/` 仅含 3 个。
  - DSH [`v0.2.3-alpha.1` / `alpha.3`](https://github.com/deepseek-ai/deepseek-harness/releases) 已支持多图并发上传、自动缩图与子智能体直接附图片。
- **实现步骤**：
  1. 更新 `skills/anima-style-lora-curate/SKILL.md`、`skills/anima-style-lora-pipeline/SKILL.md` 与 `cordis.patch.yml` 的视觉复核协议：
     - 区分**快审（批量）**与**精审（单图）**：`screen` 草图/古老复核、`text` 误检复核优先走 4~6 张拼图或小批缩略图；仅对 `A=none`、人数冲突或高歧义图走单图结构化槽位填空。
  2. 在 `python/animasl/cli.py` 的 `_doctor()` 中增加 **外部 Skill 完整性检查**：扫描 DSH skill 目录，明确报告 `anima-style-lora-caption`、`anima-lora-auto-caption`、`anima-lora-config` 是否已安装，缺失时给出清晰提示。
- **验收标准**：
  - `anima_doctor` 输出包含外部 Skill 检查段；`npm run test:route` 与 `npm test` 全部通过。

---

## 建议推进顺序与验证清单

1. **第一批（先保通再提速）**：`WO-01` → `WO-02` → `WO-03`（完成 DSH `v0.2.3-alpha.3` 全量适配与安全脱敏）。
2. **第二批（体感提速最大）**：`WO-04` → `WO-05` → `WO-06`（依次打通 GPU 批处理、CPU 多线程+缓存、网络并发与批查）。
3. **第三批（体验与长期维护）**：`WO-07` → `WO-08` → `WO-09` → `WO-10`。

### 总验收命令

```bash
# 全量离线回归（补丁包名 + 参数矩阵 + 前端 + 路由 + Python 离线套件 + 端到端管道 + smoke）
npm run test:all

# 带真实 ML 环境（PyTorch + RF-DETR + LaMa）的干跑验收
npm run test:live

# 针对本机最新 DSH app.asar 校验预设引用模块
node test/check-patch.mjs --asar "<path-to-dsh-app.asar>"
```

---

## 执行记录（本机）

- 执行日期：2026-12-03；版本从 `0.1.2` 升到 `0.1.3`。
- 本地 DSH 实测为 **`0.2.3-alpha.2` + `cordis 4.2.0-alpha.1`**（不是工单里写的 alpha.3），
  适配接口按本地 `app.asar` 校准；`check-patch` 对该 asar 通过。
- 已验证：
  - `npm run test:all` 全绿（params / jobs / skills / client / route / net / families /
    fixes / textbatch / textfp / pipeline / smoke）。
  - `node test/check-patch.mjs --asar "D:\Program\deepseek harness desktop\resources\app.asar"` OK。
  - `python test/pipeline-offline.py` 161 项、`test/curate-fixes-offline.py` 58 项、
    `test/families-offline.py` 52 项、`test/text-batch-offline.py` 16 项、
    `test/text-fp-offline.py` 5 项、`test/jobs-offline.mjs` 全部通过。
- **未做真实验证**（本机条件不足）：
  - 本机 Node 为 `24.19.0`，低于新引擎下限 `24.22.3`；离线测试可跑，但正式 DSH 运行需升级 Node。
  - 本机 ML venv（`E:\LoRA_Train\.animasl\venv`）缺 `torch` / `PIL`，无法跑 `npm run test:live`
    与真实 RF-DETR / LaMa 推理；GPU 吞吐与 PSNR 需在有 ML 环境的机器上复测。
  - 未在 DSH 桌面端手动点开设置页 / 新建预设会话验证样式与 Standard/PTC 两种模式；
    需重启桌面端后人工确认「Anima风格LoRA全流程」无红色加载失败徽标。
- **验收后修复（2026-12-03）**：
  - `textdet._edge_density` 的 cv2/Canny 分支改为「掩膜像素 3×3 邻域内有边缘」，
    修复装了 `opencv-python` 时把真实笔画文字误判为 `low-edge-density` 的 P0；
    `test/text-fp-offline.py` 在有 cv2 / 无 cv2 两种解释器下均通过（7 项 / 6 项）。
  - `inpaint._forward_crop` 遇 `torch.cuda.OutOfMemoryError` 或 `"out of memory"`
    原样上抛，保证外层 `empty_cache()` + tiled 降级能生效；新增
    `test/inpaint-oom-offline.py`（无 torch 时自动 SKIP）。
  - `lib/run.js` 的解释器兜底补 `venv/bin/python` 与非 Windows 的 `python3`；
    `test/families-offline.py` 在临时 home 下先建 `datasets/`。
