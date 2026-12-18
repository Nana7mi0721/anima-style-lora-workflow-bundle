/**
 * 工具层：把 animasl 工具箱暴露成 4 个宿主工具。
 *
 * anima_status  看某个数据集/全部数据集的进度与产出（含 caption 健康度）
 * anima_stage   跑一个流水线阶段（默认 dry-run，写盘要 apply:true）
 * anima_job     续取后台阶段（detach:true / wait:false 启动的）结果
 * anima_doctor  环境自检（解释器 / 权重 / 词典 / 代理 / 凭据）
 *
 * 参数矩阵在 run.js 的 STAGE_PARAMS 里，**执行前**校验：阶段不支持的参数直接报错并列出
 * 该阶段支持的参数，而不是把参数丢掉再报 `unrecognized arguments`。
 * 返回结构里有 undefined 会被 tool runtime 拒绝，统一过 prune()。
 */

import { defineTool } from '@deepseek-ai/dsh-tools'
import { spawn } from 'node:child_process'
import { existsSync, readFileSync, readdirSync } from 'node:fs'
import path from 'node:path'
import { RUN_OUTPUT_PROPERTIES, STAGE_PARAMS, assertSafeDataset, buildArgs, collect, datasetFacts, datasetStatus, humanSize, hydrateJobs, lookup, listRuns, reportLines, resolvePython, resolveStagePython, runLines, stageParamError, start } from './run.js'
import { killTree } from './jobs.js'

/**
 * `defineTool` 契约校验（DSH 0.2.3 起强制 output { schema, render }）。
 *
 * 旧版 0.2.2-rc 允许缺少 output，宿主会在注册时才报错；这里在构造工具时
 * 就给出带工具名的错误，避免预设加载后只剩一个红色「加载失败」徽标。
 */
function defineAnimaTool(spec) {
  const definition = defineTool(spec)
  if (!definition || typeof definition.name !== 'string' || definition.name.length === 0) {
    throw new TypeError('defineTool returned a definition without a name')
  }
  const output = definition.output
  if (!output || typeof output !== 'object' || !output.schema || typeof output.render !== 'function') {
    throw new TypeError(
      `tool "${definition.name}" must declare output { schema, render } (DSH >= 0.2.3)`,
    )
  }
  return definition
}

const STAGES = [
  'init',
  'fetch',
  'import',
  'enrich',
  'families',
  'dedup',
  'screen',
  'thumbs',
  'text',
  'rename',
  'autotag',
  'text-rollback',
  'wash',
  'review-list',
  'apply-review',
  'fix-caption',
  'exclude',
  'verify',
  'dict-check',
  'synonyms',
  'makecfg',
  'audit',
]

const STAGE_DOC = {
  init: '建立数据集骨架目录与 manifest；数据集已存在时不会重建（force=true 就地改触发词/类型并保留阶段记录）。**不接受 apply** —— 写盘是它的默认行为',
  fetch: '从 yandere / danbooru / pawchive / exhentai 抓取候选图（source 必填；默认就下载，dryRun:true 只列清单）。pawchive 默认 archiveMode:auto（先直连 n1/n2 CDN，需代理+自报非浏览器 UA；整帖失败再回退帖子 ZIP）；Fanbox 帖 attachments 多为单张 PNG 无 .zip，勿强制 zip。yandere 要差分整族用 families:true + take/minId/since。下载后自动校验图片完整性防半截图入库',
  import: '把本地文件夹/压缩包导入 00_raw。**src 只能是素材目录/压缩包，给数据集根会被拒绝**（否则 images/ 和 thumbs/ 会被卷进来）',
  enrich: '按文件 md5 去 danbooru 反查原帖，把权威标签补进 raw_posts.jsonl（wash 的「来源 A」）。md5 查不到时会用文件名里的 pixiv_id 再兜一次（`<id>_p<页>` 命名的图；只认同名同页或作品仅一帖且本图是 p0，不猜）。**默认 dry-run 只查不写**，apply:true 才落盘。要在 text 修补之前跑 —— 改过像素 md5 就对不上了。注：纯 Pixiv/Fanbox/pawchive 源命中率极低（0~8%）属正常',
  families: '差分家族（跨源合并 + 同图去重 + 按族建桶）：yande 用 parent_id 链根；fanbox 帖自动按 corr>=0.40 做族内二次子聚类避免一帖多画过度合并（其余源可显式传 splitCorr:0.40）；256×256 灰度去均值相关系数 ≥ corr 的并查集合并；同族同分辨率且 SSIM ≥ ssim 判同一张（保留体积最大，apply 移入 _excluded/duplicates-family）；按族实际张数 k 建 diff<k> 桶，repeats 分段：k≤4 用 round(base/√k)、k>4 用 floor(2·base/k)（大数据集自动抬升基数防退化为全 1，亦可用 baseRepeats 指定 C）；k>4 会提示剪枝。**默认 dry-run 只出报告**（_pipeline/families_report.csv + families.json），apply 才移动文件',
  dedup: 'md5 → pHash → SSIM 三级去重（apply 移入 _excluded/duplicates）；includeImages:true 处理图桶，否则只处理 00_raw',
  screen: '规则筛除低质量/过老/草图（apply 移入 _excluded/<reason>）；includeImages:true 处理图桶',
  thumbs: '生成 ≤1536px 缩略图供视觉子代理看；用图桶（没有才用 00_raw），已是最新的会跳过。**不接受 apply**；修图（text --apply）后看图前必重跑或校验新鲜度',
  text: '文字/拟声词检测 + LaMa 修补（rfdetr + lama-manga）。**强烈建议先 detectOnly:true 看拼图确认再 apply**（注意默认只将 >8% 大段文字判 patch，小拟声词场景需 patchSmall:true + 较大 dilate，如 12~16）。可用 masksTag 隔离不同阈值轮次的掩膜目录；修补成功后默认清掉本次用过的掩膜（留掩膜传 keepMasks:true）',
  rename: '按时间重排编号为 0001.ext；rename_map.csv 只追加（另留本批快照），dryRun 写 preview 表',
  autotag: '原生自动打标（PixAI Tagger v1.0 主 / Camie v2 备）：默认 dry-run 只出 _pipeline/autotag_report.csv；apply:true 才写 <图桶>/<stem>.txt（小写、下划线转空格、", " 分隔），写前快照 caption，per_image.json 记 caption_source="autotag"。style 默认丢 style/copyright/meta，character 默认丢 character/copyright/meta；onlyMissing 默认跳过已有 caption 或 booru 权威标签的图',
  'text-rollback': '把 text 阶段修补过的图从 _pipeline/orig_text/ 恢复成修补前 —— **text --apply 是不可逆的**，RF-DETR 会把纯白/纯黑 censor bar 与裸露皮肤误当文字，LaMa 一补就回不去。先 detectOnly 看图确认、或事后发现补坏了，就用它撤销（names 支持 `0001,0002` / `0001-0012` / `0001*`）',

  wash: '按打标指南规则洗标（整类丢画师/IP/meta；角色名不做频率限制；仅对修补图丢水印/签名而不误删真实 speech bubble / sound effects），写 NNNN.txt + 报告。默认**不复活**人工删掉的图源标签；dropRating:true 可丢评级词；写盘前自动快照 caption（内容与上一版一模一样就不新建，默认只留 caption_snapshots 代）、写盘后出 wash_diff.csv（首次无基线会明示）。会自动体检标签来源：A=none 占一半以上就提示（本地/pawchive 源天然无 A 源）',
  'review-list': '列出需要看图补标的条目',
  'apply-review': '把视觉子代理的补标结果回填并重洗（触发词取 manifest.trigger，不再丢）',
  'fix-caption': '增量修 caption：add 补标签 / remove 删标签（记入人工删除名单，重跑 wash 不复活）/ set 整条替换。**默认会重跑 wash 规则链**（可能按蕴含/禁用规则变动其他标签）；若只想**纯文本增删不重洗**请传 `raw:true`。单张用 name，批量用 names（`0001,0002` / `0001-0012` / `0001*`）—— 批量一次 load 一次 save。不带 apply 只看新旧对照',
  exclude: '把图移出数据集（人工淘汰/手删归档）：names（支持 `0001,0002` / `0001-0012` / `0001*` / `@清单文件`）移入 _excluded/ 并记进 user_deleted.json，重跑 wash 不会复活。undo:true 按账本搬回来；missing:true 把「账本/rename_map 里有、现在不在图桶里」的记成人工删除（事后补账）；无参数则列清单',
  verify: '校验 caption 合规：§3 形态约束 + §9 内容闸门（BANNED 残留 / 否定式 / 质量词 / 人数一致性 / 冲突族）+ 触发词位置与无空格检查 + 图-txt 配对 + 标签数区间（不含触发词）+ 水印区与修补状态一致性；支持 wash_rules.json 的 ignore_issues 项目级白名单；online:true 再用 danbooru 复核标签是否真实存在',
  'dict-check': '查一批标签在 danbooru 词典里的真实存在性与 category/post_count；不存在的给形近候选或同族高频标签，能被别名表归一的也会说明。**补标签之前先查这里**，别凭印象编造',
  synonyms: '从 danbooru 拉一份活跃别名表（41k 条：chinese_dress→qipao、sofa→couch、low_angle→from_below、hair_clip→hairclip、onomatopoeia→sound_effects），存成配置里的 tag_aliases。本地 tags.json / general.csv 的 other_names 是日文中文写法、**不含英文别名**，所以这类写法只有这张表认得出。拉一次存下来，之后纯离线；默认 dry-run 只报能拉到多少条，apply:true 才写盘，已有表要 refresh:true 才重拉',
  makecfg: '生成训练配置（stage1 toml / dataset toml / train bat / resume bat / rationale.md）+ preflight.txt 体检单（含与上一版的差异）。v0.3：`vramTier`（8g/12g/24g）决定默认分辨率与动态洗牌（8g=768/缓存开；12g=1024/洗牌+dropout），`alphaMode`（half/full）、`optimizer`（adamw8bit/came）、`scheduler`（constant_with_warmup/cosine）、`rfPreset`（detail/lighting）；默认步数制只写 max_train_steps/save_every_n_steps，显式 epochs 才切回 epoch 制。支持 `subdirs:"diff1:4,..."`、`repeats`、`minBucketReso`/`maxBucketReso`/`bucketResoSteps`。自动发现图桶并按内容指纹跨桶去重；diff* 桶默认读 families.json，k≤4 用 round(base/√k)、k>4 用 floor(2·base/k)。保护桶按 22% 有效曝光自动配平（r>3 告警）。LR 超出该 rank 建议区间会报错，除非 allowOutOfBand:true。四件套逐文件比对，全同就不写盘、不备份',
  audit: '训练后零 GPU 静态体检：扫描 `output_dir/<name>_lora/*.safetensors`（或 weights 指定文件/目录），做 L1 硬门禁（NaN/Inf、_orig_mod.、llm_adapter、28 blocks/280 linears、DEAD_LAYER、final_layer/高秩 modulation）、L2 QR-Core 范数与早/深层均衡（可选 baseModel 算 ρ_l）、L3 SVD 谱有效秩/能量集中度、L4 多档轨迹余弦与范数增长（SATURATION_KNEE）；输出 `_pipeline/audit_report.csv` 与 `audit_summary.md`。exportEvalMatrix:true 额外生成 14 项 A/B/C/D 验图矩阵 `eval_matrix.json`（自动填触发词，禁止 score_9）。',
}

/** 每个阶段支持的参数名（供描述里的"参数矩阵"一节） */
function paramTable() {
  return Object.entries(STAGE_PARAMS)
    .map(([stage, keys]) => `  ${stage}: ${keys.length ? keys.join(', ') : '(无)'}`)
    .join('\n')
}

function prune(value) {
  if (Array.isArray(value)) return value.map(prune)
  if (value && typeof value === 'object') {
    const out = {}
    for (const [key, item] of Object.entries(value)) {
      if (item === undefined) continue
      const cleaned = prune(item)
      if (cleaned === undefined) continue
      out[key] = cleaned
    }
    return out
  }
  return value
}

function listing(home) {
  const root = path.join(home, 'datasets')
  const rows = []
  try {
    for (const entry of readdirSync(root, { withFileTypes: true })) {
      if (!entry.isDirectory()) continue
      if (entry.name.startsWith('_') || entry.name.startsWith('.')) continue
      const manifest = path.join(root, entry.name, '_pipeline', 'manifest.json')
      let progress = {}
      let updated = ''
      let trigger = ''
      if (existsSync(manifest)) {
        try {
          const data = JSON.parse(readFileSync(manifest, 'utf8'))
          progress = data.stages ?? {}
          updated = String(data.updated_at ?? '')
          trigger = String(data.trigger ?? '')
        } catch {}
      }
      const facts = datasetFacts({ config: () => ({ home }) }, entry.name)
      const health = captionHealth(facts, trigger)
      rows.push({
        name: entry.name,
        raw: facts.raw,
        images: facts.images,
        captions: facts.captions,
        done: Object.entries(progress)
          .filter(([, value]) => value === 'done' || value?.status === 'done')
          .map(([key]) => key),
        updated,
        health,
      })
    }
  } catch {}
  rows.sort((a, b) => (a.updated < b.updated ? 1 : -1))
  return rows
}

/**
 * caption 健康度（A5）：真实使用里 agent 只能看到 images=N captions=N，
 * 标签数越界、触发词位置、孤立 txt 这些都得自己写脚本统计。
 */
function captionHealth(facts, trigger = '', minTags = 20, maxTags = 45) {
  const buckets = (facts.buckets ?? []).length
    ? facts.buckets.map((b) => b.name)
    : ['images']
  const out = {
    images: 0, captions: 0, missingTxt: 0, orphanTxt: 0, empty: 0,
    minTags: 0, maxTags: 0, avgTags: 0, maxTotalTokens: 0, underMin: 0, overMax: 0,
    triggerMissing: 0, triggerNotFirst: 0, triggerHasSpace: 0, examples: [], buckets: {},
  }
  const imgExt = new Set(['.png', '.jpg', '.jpeg', '.webp', '.gif', '.bmp', '.avif'])
  const counts = []
  const totalCounts = []
  const seen = new Set()
  for (const bucket of buckets) {
    const dir = path.join(facts.root, bucket)
    let files = []
    try {
      files = readdirSync(dir, { withFileTypes: true }).filter((e) => e.isFile()).map((e) => e.name)
    } catch {
      continue
    }
    const stems = new Set()
    for (const name of files) {
      if (imgExt.has(path.extname(name).toLowerCase())) {
        stems.add(path.basename(name, path.extname(name)))
      }
    }
    const local = { images: stems.size, captions: 0, missingTxt: 0 }
    const txtStems = new Set()
    for (const stem of [...stems].sort()) {
      // 同一张图可能被硬链接进多个桶：按桶名+stem 计一次，避免总数虚高
      const key = `${bucket}/${stem}`
      if (seen.has(key)) continue
      seen.add(key)
      out.images += 1
      const txt = path.join(dir, `${stem}.txt`)
      if (!existsSync(txt)) {
        out.missingTxt += 1
        local.missingTxt += 1
        if (out.examples.length < 5) out.examples.push(`${bucket}/${stem}: 缺 txt`)
        continue
      }
      out.captions += 1
      local.captions += 1
      let text = ''
      try {
        text = readFileSync(txt, 'utf8')
      } catch {}
      const body = text.trim()
      if (!body) {
        out.empty += 1
        if (out.examples.length < 5) out.examples.push(`${bucket}/${stem}: 空 caption`)
        continue
      }
      const tags = body.split(',').map((t) => t.trim()).filter(Boolean)
      totalCounts.push(tags.length)
      // 内容标签数严格不含 `@trigger`（与 state.py / preflight 统一口径，修复 mikaze #7）
      const contentTags = tags.filter((t) => !t.startsWith('@'))
      counts.push(contentTags.length)
      if (contentTags.length < minTags) {
        out.underMin += 1
        if (out.examples.length < 5) out.examples.push(`${bucket}/${stem}: 只有 ${contentTags.length} 个标签`)
      }
      if (contentTags.length > maxTags) out.overMax += 1
      if (tags.length > 0 && tags[0].startsWith('@') && /\s/.test(tags[0])) {
        out.triggerHasSpace += 1
      }
      if (trigger) {
        if (!body.includes(trigger)) out.triggerMissing += 1
        else if (!body.startsWith(trigger)) out.triggerNotFirst += 1
      }
    }
    out.buckets[bucket] = local
    for (const name of files) {
      if (path.extname(name).toLowerCase() !== '.txt') continue
      const stem = path.basename(name, '.txt')
      txtStems.add(stem)
    }
    for (const stem of txtStems) {
      if (!stems.has(stem)) out.orphanTxt += 1
    }
  }
  if (counts.length) {
    counts.sort((a, b) => a - b)
    out.minTags = counts[0]
    out.maxTags = counts[counts.length - 1]
    out.avgTags = Math.round((counts.reduce((a, b) => a + b, 0) / counts.length) * 10) / 10
  }
  if (totalCounts.length) {
    out.maxTotalTokens = Math.max(...totalCounts)
  }
  return out
}

/**
 * 占用体检（`anima_status` 的一行）：把"数据 / 备份 / 快照 / 淘汰区"分开报，
 * 并指出哪些是可回收的——回答"这条流水线会不会堆一堆冗余文件"。
 */
function diskLine(facts) {
  const d = facts.disk ?? {}
  if (!d.total) return ''
  const perBucket = (facts.buckets ?? [])
    .filter((b) => b.bytes)
    .map((b) => `${b.name} ${humanSize(b.bytes)}`)
  const parts = [`数据 ${humanSize(d.data)}${perBucket.length ? `（${perBucket.join('、')}）` : ''}`]
  const pipeBits = []
  if (d.thumbs) pipeBits.push(`thumbs ${humanSize(d.thumbs)}`)
  if (d.masks) pipeBits.push(`masks ${humanSize(d.masks)}`)
  if (d.origText) pipeBits.push(`orig_text ${humanSize(d.origText)}`)
  if (d.snapshots) pipeBits.push(`caption 快照 ${humanSize(d.snapshots)}`)
  parts.push(`_pipeline ${humanSize(d.pipeline)}${pipeBits.length ? `（${pipeBits.join('、')}）` : ''}`)
  if (d.raw) parts.push(`00_raw ${humanSize(d.raw)}`)
  if (d.excluded) parts.push(`_excluded ${humanSize(d.excluded)}`)
  const hints = []
  if (d.thumbs) hints.push(`thumbs ${humanSize(d.thumbs)}（看图子代理用的缩略图，删掉下次按需重建）`)
  if (d.origText) hints.push(`orig_text ${humanSize(d.origText)}（text 修补前的原图备份，verify 通过后可以删）`)
  if (d.excluded) hints.push(`_excluded ${humanSize(d.excluded)}（淘汰区的原图，确认不要了可归档到数据集外）`)
  const line = `占用: 共 ${humanSize(d.total)} ｜ ${parts.join(' ｜ ')}`
  return hints.length ? `${line}\n　可回收/可归档: ${hints.join('；')}` : line
}

function healthLine(health, trigger = '') {
  const bits = []
  const buckets = Object.keys(health.buckets ?? {})
  if (buckets.length > 1 || (buckets.length === 1 && buckets[0] !== 'images')) {
    bits.push(`图桶 ${buckets.map((b) => `${b} ${health.buckets[b].images}/${health.buckets[b].captions}`).join('、')}`)
  }
  const totalNote = health.maxTotalTokens > health.maxTags
    ? `，不含触发词；含触发词最高 ${health.maxTotalTokens}`
    : '，不含触发词'
  bits.push(
    `tags ${health.minTags}/${health.avgTags}/${health.maxTags} (min/avg/max${totalNote})`,
    `缺 txt ${health.missingTxt}`,
    `孤立 txt ${health.orphanTxt}`,
    `空 caption ${health.empty}`,
    `<${health.minTagsThreshold ?? 20} 标签 ${health.underMin}`,
    `>${health.maxTagsThreshold ?? 45} 标签 ${health.overMax}`,
  )
  if (trigger) bits.push(`无触发词 ${health.triggerMissing}`, `触发词不在首位 ${health.triggerNotFirst}`)
  if (health.triggerHasSpace) bits.push(`触发词含空格 ${health.triggerHasSpace}`)
  if (health.examples.length) bits.push(`例: ${health.examples.join('; ')}`)
  return bits.join('  ')
}

/**
 * 冲突族计数（`anima_status` 的一行）：检测表（CONFLICT_GROUPS、多角色/多色发豁免）在
 * python 侧，这里只跑一条只读命令 —— 在 JS 里重写一套，两份逻辑必然漂移。
 * 任何失败都降级成一行文字：status 不能因为统计失败而失败。
 */
async function conflictLine(runtime, dataset) {
  let config
  let python
  try {
    config = runtime.config()
    python = resolvePython(runtime)
  } catch (e) {
    // 配置不完整（测试替身 / 首启未配置）时不能把 status 带崩
    return `统计失败：${String(e?.message ?? e)}`
  }
  const env = {
    ...process.env,
    PYTHONPATH: [config.pythonDir, process.env.PYTHONPATH].filter(Boolean).join(path.delimiter),
    PYTHONIOENCODING: 'utf-8',
    ANIMASL_HOME: config.home,
    ANIMASL_RUNTIME: config.runtimeDir,
  }
  return await new Promise((resolve) => {
    let out = ''
    let err = ''
    const child = spawn(python, ['-X', 'utf8', '-m', 'animasl.cli', '--home', config.home,
      'conflicts', '--dataset', dataset, '--json'],
      { cwd: config.pythonDir, env, windowsHide: true })
    const timer = setTimeout(() => {
      try { killTree(child.pid) } catch {}
    }, 20000)
    child.stdout.on('data', (chunk) => { out += chunk.toString('utf8') })
    child.stderr.on('data', (chunk) => { err += chunk.toString('utf8') })
    child.on('error', (e) => {
      clearTimeout(timer)
      resolve(`统计失败：${String(e?.message ?? e)}`)
    })
    child.on('close', () => {
      clearTimeout(timer)
      const line = out.split(/\r?\n/).reverse().find((l) => l.trim().startsWith('{'))
      if (!line) {
        const last = err.trim().split(/\r?\n/).filter(Boolean).slice(-1)[0]
        resolve(`统计失败：${last ?? 'conflicts 命令没有输出'}`)
        return
      }
      try {
        const data = JSON.parse(line)
        const counts = data.counts ?? {}
        const total = Number(data.total ?? 0)
        if (!total) {
          resolve('无')
          return
        }
        const detail = Object.entries(counts).map(([name, n]) => `${name} ${n}`).join('、')
        resolve(`${total} 条（${detail}）—— warn，不是硬约束；error/warn 分级见 wash_verify.csv`)
      } catch (e) {
        resolve(`统计失败：${String(e?.message ?? e)}`)
      }
    })
  })
}

function describe(args) {
  const stage = args.stage
  const bits = [`stage=${stage}`]
  for (const key of ['source', 'tags', 'creator', 'gallery', 'src', 'kind', 'trigger', 'name', 'add', 'remove']) {
    if (args[key]) bits.push(`${key}=${args[key]}`)
  }
  bits.push(args.apply ? 'apply' : 'dry-run')
  return bits.join(' ')
}

function formatEta(seconds) {
  const value = Number(seconds)
  if (!Number.isFinite(value) || value < 0) return ''
  if (value < 60) return `${Math.max(1, Math.round(value))}s`
  if (value < 3600) return `${Math.round(value / 60)}m`
  return `${(value / 3600).toFixed(1)}h`
}

/** 运行进度 → 一行（没有 total 的老任务/刚启动的任务不显示）。 */
function progressLine(progress) {
  if (!progress || typeof progress !== 'object' || !(progress.total > 0)) return ''
  const pct = Number.isFinite(progress.percent) ? ` ${progress.percent}%` : ''
  const eta = formatEta(progress.etaSeconds)
  return `progress: ${progress.phase ? `${progress.phase} ` : ''}${progress.done}/${progress.total}${pct}${eta ? ` eta≈${eta}` : ''}`
}

export function registerAnimaTools(sctx, options) {
  const disposers = []
  const register = (definition) => {
    const disposer = sctx.tools.register(definition)
    if (typeof disposer !== 'function') {
      throw new TypeError(`tools.register("${definition.name}") must return a disposer (DSH >= 0.2.3)`)
    }
    disposers.push(disposer)
  }
  const runtime = { config: options.resolve }

  register(
    defineAnimaTool({
      name: 'anima_status',
      description:
        '查看 anima 风格 LoRA 数据集流水线状态。不传 dataset 时列出 home/datasets 下所有数据集及其阶段进度与图片数；传 dataset 时给出该数据集的 00_raw/images/captions/thumbs 数量、caption 健康度（标签数 min/avg/max、<20 与 >45 的张数、缺 txt、孤立 txt、触发词位置）、已完成的阶段、_pipeline 下的报告文件（含行数），以及最近的阶段运行记录。任何阶段开始前先用它确认现状。',
      parameters: {
        dataset: { type: 'string', description: '数据集目录名（home/datasets 下的子目录），省略则列出全部' },
      },
      output: {
        schema: {
          type: 'object',
          additionalProperties: false,
          properties: {
            home: { type: 'string' },
            dataset: { type: 'string' },
            raw: { type: 'number' },
            images: { type: 'number' },
            captions: { type: 'number' },
            thumbs: { type: 'number' },
            strays: { type: 'number' },
            buckets: { type: 'string' },
            health: { type: 'string' },
            conflicts: { type: 'string' },
            disk: { type: 'string' },
            stages: { type: 'string' },
            reports: { type: 'string' },
            datasets: { type: 'string' },
            runs: { type: 'string' },
          },
        },
        render(args, value) {
          const lines = []
          if (value.datasets) {
            lines.push(`datasets under ${value.home}:`)
            lines.push(value.datasets)
          }
          if (value.dataset) {
            lines.push(
              `${value.dataset}: raw=${value.raw} images=${value.images} captions=${value.captions} thumbs=${value.thumbs}`,
            )
            if (value.strays) {
              lines.push(
                `根目录散图: ${value.strays} 张未识别（不在任何图桶里）——mv 进图桶，或跑 rename 自动并入 images/`,
              )
            }
            if (value.buckets) lines.push(`图桶: ${value.buckets}`)
            if (value.health) lines.push(`caption 健康度: ${value.health}`)
            if (value.conflicts) lines.push(`冲突族: ${value.conflicts}`)
            if (value.disk) lines.push(value.disk)
            if (value.stages) lines.push(`stages: ${value.stages}`)
            if (value.reports) {
              lines.push('reports:')
              lines.push(value.reports)
            }
          }
          if (value.runs) {
            lines.push('recent runs:')
            lines.push(value.runs)
          }
          return [{ type: 'text', text: lines.join('\n') }]
        },
      },
      async execute(args, exec) {
        const config = options.resolve()
        if (args.dataset) assertSafeDataset(config.home, args.dataset)
        hydrateJobs(runtime)
        const out = { home: config.home }
        if (!args.dataset) {
          const rows = listing(config.home)
          out.datasets = rows.length > 0
            ? rows
              .map((row) => `${row.name}  raw=${row.raw} images=${row.images} captions=${row.captions}  done=[${row.done.join(',')}]`)
              .join('\n')
            : `(无数据集 — home=${config.home}/datasets 下为 0；若数据在 E:/LoRA_Train，请在 cordis.patch.yml 设 config.home 或设环境变量 ANIMASL_HOME)`
        } else {
          const facts = (await datasetStatus(runtime, args.dataset)) ?? datasetFacts(runtime, args.dataset)
          out.dataset = args.dataset
          out.raw = facts.raw
          out.images = facts.images
          out.captions = facts.captions
          out.thumbs = facts.thumbs
          out.strays = facts.strays
          const manifest = path.join(facts.root, '_pipeline', 'manifest.json')
          let trigger = ''
          if (existsSync(manifest)) {
            try {
              const data = JSON.parse(readFileSync(manifest, 'utf8'))
              trigger = String(data.trigger ?? '')
              out.stages = Object.entries(data.stages ?? {})
                .map(([key, value]) => `${key}:${value?.status ?? value}`)
                .join(' ')
            } catch {}
          }
          out.health = healthLine(captionHealth(facts, trigger), trigger)
          out.conflicts = await conflictLine(runtime, args.dataset)
          out.disk = diskLine(facts)
          if (facts.buckets.length) {
            // images/ 以外的桶（clean/ watermark/ latest/…）也要报出来：上次真实使用里
            // 142 条成品 caption 全在 clean/ 与 watermark/ 里，status 却只有 images/ 的空目录。
            out.buckets = facts.buckets
              .map((b) => `${b.name} ${b.images}图/${b.captions}caption`)
              .join('、')
          }
          out.reports = reportLines(facts.reports).join('\n')
        }
        const runs = listRuns()
        if (runs.length > 0) {
          out.runs = runLines(runs).join('\n')
        }
        return prune(out)
      },
    }),
  )

  register(
    defineAnimaTool({
      name: 'anima_stage',
      description:
        `跑 anima 风格 LoRA 数据集流水线的一个阶段（${STAGES.join('/')}）。` +
        Object.entries(STAGE_DOC)
          .map(([key, value]) => `\n- ${key}: ${value}`)
          .join('') +
        '\n\n每个阶段支持的参数（传了列表外的参数会在执行前直接报错，不会被静默忽略）：\n' +
        paramTable() +
        '\n默认 dry-run，只有 apply:true 才写盘/移动/删除（删除一律是移动到 _excluded，不真删）。' +
        '注意 init / thumbs 写盘是默认行为（不接受 apply）；fetch / import 用 dryRun:true 预演。' +
        '\n图桶：根下任何含图的子目录都算数据（clean/ watermark/ latest/… 与默认的 images/），' +
        '默认自动发现；要用某个子集就传 workSet:"clean,watermark"。' +
        'fetch/text 这类长阶段可 detach:true 先拿 runId，再用 anima_job 续取。',
      parameters: {
        stage: { type: 'string', description: '阶段名', enum: STAGES },
        dataset: { type: 'string', description: '数据集目录名（home/datasets 下的子目录）' },
        source: { type: 'string', description: 'fetch 的来源', enum: ['yandere', 'danbooru', 'pawchive', 'exhentai'] },
        tags: { type: 'string', description: 'fetch 的标签/画师名（yandere/danbooru）；dict-check 时是要查的标签（**只按逗号切**，多词标签照 caption 的空格形整条写，如 `amiya (arknights)`）' },
        creator: { type: 'string', description: 'pawchive 的 creator id' },
        service: { type: 'string', description: 'pawchive 的 service（patreon/fanbox/discord…）' },
        gallery: { type: 'string', description: 'exhentai 的画廊 URL 或 gid/token' },
        cookies: { type: 'string', description: 'cookies.txt 路径（exhentai / pawchive 登录态）' },
        titleFilter: { type: 'string', description: 'pawchive 标题过滤子串' },
        includeCover: { type: 'boolean', description: 'pawchive 连封面 file（cover.jpeg，不是作品）一起抓；默认跳过封面只抓 attachments' },
        archiveMode: { type: 'string', description: 'pawchive 取图通道：auto=先直连 n1/n2 CDN（需代理+自报 UA）、整帖失败再回退帖子 ZIP（默认）；http=只直连 CDN（Fanbox 单图帖推荐 auto 或 http）；zip=强制 ZIP+HTTP Range（仅适用于附带 .zip 的帖子）', enum: ['auto', 'zip', 'http'] },
        families: { type: 'boolean', description: 'yandere：保留整族（parent + 若干 child）而不是只留最新一张；重复数由 take 控制。跨源家族合并另见 stage:families' },
        take: { type: 'string', description: 'yandere families 的每族取法：整数（如 3）或表达式 "max(2,n//2)"（默认每族至少 2 张、最多一半）' },
        minId: { type: 'number', description: 'yandere：只收 id >= minId 的帖子（增量抓取用）' },
        since: { type: 'string', description: 'yandere：只收 created_at >= since（YYYY-MM-DD）' },
        src: { type: 'string', description: 'import 的源目录/压缩包路径（不能是数据集根或其父目录）' },
        kind: { type: 'string', description: 'makecfg 的 LoRA 类型；init 时记进 manifest', enum: ['style', 'character', 'object', 'scene', 'clothing'] },
        trigger: { type: 'string', description: '触发词（init/wash/apply-review/fix-caption/verify/makecfg），原样写进 caption 首位，如 @aratax；省略则用 init 时记进 manifest 的触发词' },
        name: { type: 'string', description: 'makecfg 的配置名（默认取数据集名）；fix-caption 是要修的那张图（0001 / 0001.jpg / 旧文件名都行）' },
        subdirs: { type: 'string', description: 'makecfg 的子目录列表，逗号分隔，可附 :repeats（如 diff1:4,diff2:3 或 before,latest,present），优先级高于 families.json' },
        repeats: { type: 'string', description: 'makecfg 显式 per-桶 repeats（如 diff1:4,diff2:3,diff4:2），直接覆盖自动推算/families.json' },
        dim: { type: 'number', description: 'makecfg 的 network_dim（省略按图片数自动）' },
        lr: { type: 'number', description: 'makecfg 的学习率（省略按类型自动；超出该 rank 建议区间会报错）' },
        epochs: { type: 'number', description: 'makecfg 的 epoch 数（显式传则切回 epoch 制；省略默认步数制）' },
        resolution: { type: 'number', description: 'makecfg 的 resolution（省略按 vramTier：8g=768，12g/24g=1024）' },
        vramTier: { type: 'string', description: 'makecfg 显存档位：8g（默认，768px + TE Cache）/ 12g / 24g（1024px + 动态洗牌+dropout）', enum: ['8g', '12g', '24g'] },
        alpha: { type: 'number', description: 'makecfg 的 network_alpha（0=自动；style half=dim//2，full=dim）' },
        alphaMode: { type: 'string', description: 'alpha 自动模式：half=dim//2（默认 32/16）/ full=dim（32/32）', enum: ['half', 'full'] },
        optimizer: { type: 'string', description: 'makecfg 优化器：adamw8bit（默认，betas=(0.9,0.99)）/ came', enum: ['adamw8bit', 'came'] },
        scheduler: { type: 'string', description: 'makecfg 学习率调度器：constant_with_warmup（默认）/ cosine', enum: ['constant_with_warmup', 'cosine'] },
        rfPreset: { type: 'string', description: 'Rectified Flow 时间步预设：detail（默认 1.3/1.0）/ lighting（1.2/2.0）；都会写 weighting_scheme=none', enum: ['detail', 'lighting'] },
        maxSteps: { type: 'number', description: 'makecfg 显式总步数（0=自动；与 epochs 二选一）' },
        saveEveryNSteps: { type: 'number', description: 'makecfg 步数制存盘间隔（0=自动 clip(round50(S/8),200,500)）' },
        minBucketReso: { type: 'number', description: 'makecfg 的 dataset.toml min_bucket_reso（默认 640）' },
        maxBucketReso: { type: 'number', description: 'makecfg 的 dataset.toml max_bucket_reso（省略跟随 resolution）' },
        bucketResoSteps: { type: 'number', description: 'makecfg 的 dataset.toml bucket_reso_steps（0=自动：batch=1 -> 32，batch>=2 -> 64；必须是 16 的倍数）' },
        batch: { type: 'number', description: 'makecfg 的 batch size，默认 1' },
        gradAccum: { type: 'number', description: 'makecfg 的 gradient_accumulation_steps（0=自动：N_eff<=80 -> 2，>80 -> 4）' },
        datasetDir: { type: 'string', description: 'makecfg 的数据集目录（默认数据集根本身）' },
        limit: { type: 'number', description: 'fetch / enrich 最大张数；dict-check 最多列多少个"存在"的标签（只是显示条数，不影响检查范围）' },
        phashDistance: { type: 'number', description: 'dedup / families 的 pHash 汉明距离阈值（dedup 默认 4，families 默认 6）；makecfg 的 dedupMode:content 也用它' },
        corr: { type: 'number', description: 'families 跨源同族合并的 256×256 灰度去均值相关系数阈值，默认 0.85' },
        baseRepeats: { type: 'number', description: 'families 显式指定 √k 加权基数 C（0=自动，大数据集 ≥100 张有差分时自动抬升下限避免全退化为 1）' },
        splitCorr: { type: 'number', description: 'families 声明家族内二次子聚类阈值（如 0.40 拆分一帖多画；0=fanbox 自动 0.40 拆分，<0 关闭）' },
        rebuild: { type: 'boolean', description: 'families 忽略已有 families.json 重新分组（默认沿用上次结果）' },
        dedupMode: { type: 'string', description: 'makecfg 跨桶去重方式：fingerprint=(文件大小,前256KB md5)（默认，对差分图安全）；content=pHash+汉明距离（能抓同一张图的不同编码）；none=不去重', enum: ['fingerprint', 'content', 'none'] },
        ssim: { type: 'number', description: 'dedup 判定「同一张图」的 SSIM 阈值，默认 0.995（0.97~0.995 只列入报告不动文件）'},
        minShortSide: { type: 'number', description: 'screen 短边下限，默认 512' },
        minBytes: { type: 'number', description: 'screen 体积下限，默认 102400' },
        earliest: { type: 'string', description: 'screen 最早日期，默认 2015-01-01' },
        maxSide: { type: 'number', description: 'thumbs 长边上限，默认 1536' },
        prune: { type: 'boolean', description: 'thumbs 删掉没有对应原图的陈旧缩略图' },
        warnRatio: { type: 'number', description: 'text 送修补的文字面积占比阈值，默认 0.08' },
        dropRatio: { type: 'number', description: 'text 判弃的文字面积占比阈值，默认 0.30' },
        dilate: { type: 'number', description: 'text 掩膜膨胀像素，默认 6' },
        classes: { type: 'string', description: 'text 检测的类别子集，如 text,onomatopoeia' },
        device: { type: 'string', description: 'text 的 torch 设备，如 cuda / cpu' },
        patchSmall: { type: 'boolean', description: 'text 连水印等小面积文字一起修补（默认只修补 >8% 的大段文字）' },
        thresholds: { type: 'string', description: "text 检测阈值，如 'text=0.15,onomatopoeia=0.12'；调低可抓到淡水印但会误检" },
        detectOnly: { type: 'boolean', description: 'text 只检测不修补（先看报告再决定）' },
        inpaintOnly: { type: 'boolean', description: 'text 只按已有掩膜修补' },
        backend: { type: 'string', description: 'autotag 的打标后端', enum: ['pixai-v1', 'camie-v2', 'pixai-onnx'] },
        generalThr: { type: 'number', description: 'autotag 的 general 类别阈值（默认 0.35）' },
        characterThr: { type: 'number', description: 'autotag 的 character 类别阈值（默认 0.50）' },
        ratingThr: { type: 'number', description: 'autotag 的 rating 阈值（默认 0.41）' },
        dropCategories: { type: 'string', description: 'autotag 整类丢弃（逗号分隔）；省略按 kind 自动：style=style,copyright,meta；character=character,copyright,meta' },
        onlyMissing: { type: 'boolean', description: 'autotag 只补缺失：跳过已有非空 caption 或已有 booru 权威标签的图（默认 true）' },
        overwrite: { type: 'boolean', description: 'autotag 忽略已有 caption / booru 标签，全部重新打标' },
        rules: { type: 'string', description: 'wash 的额外规则 JSON 路径' },
        refreshSource: { type: 'boolean', description: 'wash 按图源标签整体重洗（连人工删除名单都不看，会复活删掉的标签 —— 只有「我就是要从零重洗」时才用）' },
        refreshBooru: { type: 'boolean', description: 'wash 重新并入图源标签，但仍不复活人工删掉的（介于默认与 refreshSource 之间）' },
        dropMarks: { type: 'boolean', description: "wash 把画师标识/水印整族丢掉（watermark / signature / artist name / twitter username / logo / 文字族…）。给已经 PS 去掉签名的桶用" },
        dropRating: { type: 'boolean', description: 'wash 丢弃评级词（safe/sensitive/questionable/explicit/nsfw/general）；默认按约定保留' },
        prefer: { type: 'string', description: 'wash 冲突时信哪一侧：A=booru 权威标签 / C=现有 caption；省略则都留着只报冲突', enum: ['A', 'C'] },
        minTags: { type: 'number', description: 'wash 的标签数下限（省略用规则里的 20；<20 只报不裁）' },
        maxTags: { type: 'number', description: 'wash 的标签数上限（省略用规则里的 45；>45 只报不裁，超了要自己决定删哪些）' },
        nlMode: { type: 'boolean', description: 'wash / makecfg 的 Tags + 自然语言混合模式：wash 保留散文尾巴并用 `|||` 与标签分隔；makecfg 写 keep_tokens_separator="|||"、开洗牌并关闭 TE Cache' },
        workSet: { type: 'string', description: '只处理这些图桶（逗号分隔，如 clean,watermark）；省略则自动发现根下所有含图的子目录（跳过 _ 前缀/00_raw/thumbs/masks）。text / rename / thumbs / families / wash / verify / dedup / screen / exclude 都认它' },
        names: { type: 'string', description: '目标图筛选（`0001,0002` / `0001-0012` / `0001*`，exclude 还支持 "@清单文件"）：exclude / text-rollback / fix-caption / thumbs 全部统一支持区间与通配' },
        reason: { type: 'string', description: 'exclude 的淘汰原因目录名，默认 user' },
        note: { type: 'string', description: 'exclude 的记录备注' },
        undo: { type: 'boolean', description: 'exclude 按账本把图搬回数据集' },
        missing: { type: 'boolean', description: 'exclude 把「账本/rename_map 里有、现在图桶里没有」的记成人工删除（事后补账）' },
        noImages: { type: 'boolean', description: 'wash 处理 00_raw 而不是图桶' },
        noPixiv: { type: 'boolean', description: 'enrich 的 md5 查不到时不再用文件名里的 pixiv_id 兜底（默认会兜）' },
        payload: { type: 'string', description: 'apply-review 的补标 JSON 文件路径' },
        add: { type: 'string', description: 'fix-caption 要补的标签，逗号分隔（默认过 wash 规则，加 raw:true 则纯文本插入不重洗）' },
        remove: { type: 'string', description: 'fix-caption 要删的标签，逗号分隔（记入人工删除名单，重跑 wash 不复活）' },
        set: { type: 'string', description: 'fix-caption 整条替换成这段 caption（与 add/remove 二选一）' },
        raw: { type: 'boolean', description: 'fix-caption 纯文本模式：只按字面增删/替换标签并保持触发词置首，不重跑 wash 规则链（避免意外清掉人工核对的标签）' },
        masksTag: { type: 'string', description: 'text 可选的掩膜轮次子目录名（如 t015），落盘到 _pipeline/masks/<tag>/，避免不同阈值轮次互相覆盖' },
        start: { type: 'number', description: 'rename 起始编号，默认 1' },
        digits: { type: 'number', description: 'rename 编号位数，默认 4' },
        online: { type: 'boolean', description: 'verify 是否走 danbooru 在线校验' },
        sample: { type: 'number', description: 'verify 抽查张数（默认全部）' },
        apply: { type: 'boolean', description: '真正写盘（默认 false = dry-run）' },
        refresh: { type: 'boolean', description: 'synonyms 已有别名表也重拉（默认有表就跳过，省 42 次请求）' },
        dryRun: { type: 'boolean', description: 'fetch / import 的反向开关：true = 只预演不下载/不导入' },
        move: { type: 'boolean', description: 'import 使用移动而非复制（rename 只就地改名）' },
        noUnpack: { type: 'boolean', description: 'import 不解压压缩包' },
        force: { type: 'boolean', description: 'init 就地更新触发词/类型并保留阶段记录；makecfg 不备份直接覆盖已有配置。其他阶段传它会在执行前报错' },
        reset: { type: 'boolean', description: 'init 从零重建 manifest（会丢阶段记录，需同时 yes:true）' },
        yes: { type: 'boolean', description: 'init --reset 的二次确认' },
        allowOutOfBand: { type: 'boolean', description: 'makecfg 明知 LR 超出该 rank 建议区间也照写（默认报错让你确认）' },
        shuffleTags: { type: 'boolean', description: 'makecfg 开启标签洗牌 + caption_tag_dropout_rate=0.1；自动关闭 TE Cache（训练器不允许与缓存同开）' },
        maskedLoss: { type: 'boolean', description: 'makecfg 启用 masked_loss：读取 <dataset>/masks_loss/，stage1 写 masked_loss=true、subset 写 conditioning_data_dir' },
        keepMasks: { type: 'boolean', description: 'text 修补后保留掩膜（默认清掉本次成功用过的；失败/未修补的掩膜始终保留）' },
        exportLossMasks: { type: 'boolean', description: 'text 只检测并导出 masks_loss/（255=正常 loss，0=屏蔽文字区域），不改原图；用于训练器的 masked_loss' },
        weights: { type: 'string', description: 'audit 的权重文件或目录（省略自动扫描 <output_dir>/<name>_lora/*.safetensors）' },
        baseModel: { type: 'string', description: 'audit 的底模 DiT safetensors（算相对扰动比 ρ_l；省略跳过）' },
        exportEvalMatrix: { type: 'boolean', description: 'audit 导出 14 项 A/B/C/D 验图矩阵 _pipeline/eval_matrix.json' },
        keepSnapshots: { type: 'number', description: 'wash 写盘前保留几代 caption 快照（默认取配置 hygiene.caption_snapshots；0 = 不留。省空间不想留备份就传 0）' },
        keepBackups: { type: 'number', description: 'makecfg 训练配置保留几代 .bak<时分> 备份（默认取配置 hygiene.makecfg_backups；0 = 不留。四件套算一代，不会按文件翻倍；preflight.txt 是报告，不进备份）' },
        includeImages: { type: 'boolean', description: 'dedup/screen/thumbs 也处理图桶里已重排的图（默认只处理 00_raw）' },
        detach: { type: 'boolean', description: '不等结果，立刻返回 runId（长阶段用）' },
        waitMs: { type: 'number', description: '等待上限毫秒，默认取插件 timeoutMs' },
      },
      output: {
        schema: {
          type: 'object',
          additionalProperties: false,
          properties: RUN_OUTPUT_PROPERTIES,
        },
        render(args, value) {
          const head = `${value.stage} on ${value.dataset ?? '(none)'}: ${value.ok ? 'ok' : value.running ? 'running' : 'failed'} (${value.seconds}s, exit=${value.exitCode})`
          const lines = [head]
          if (value.error) lines.push(`error: ${value.error}`)
          if (value.notes) lines.push(value.notes)
          const progress = progressLine(value.progress)
          if (progress) lines.push(progress)
          if (value.reports) lines.push(`reports: ${value.reports}`)
          lines.push('--- log tail ---')
          lines.push(String(value.log ?? '').split('\n').slice(-25).join('\n'))
          return [{ type: 'text', text: lines.join('\n') }]
        },
      },
      async execute(args, exec) {
        const config = options.resolve()
        if (!args.dataset && !['dict-check', 'synonyms'].includes(args.stage)) {
          throw new Error('dataset is required')
        }
        const paramError = stageParamError(args.stage, args)
        if (paramError) throw new Error(paramError)
        const argv = buildArgs(runtime, args)
        const long = args.stage === 'fetch' || args.stage === 'text'
          || args.stage === 'autotag' || args.stage === 'import' || args.stage === 'enrich'
        const timeoutMs = args.detach === true
          ? 0
          : args.waitMs ?? (long ? config.longTimeoutMs : config.timeoutMs)
        const entry = start(runtime, argv, {
          timeoutMs,
          python: resolveStagePython(runtime, args.stage),
        })
        if (args.detach === true) {
          return prune({
            runId: entry.runId,
            stage: entry.stage,
            dataset: entry.dataset,
            ok: false,
            running: true,
            exitCode: -1,
            seconds: 0,
            command: `[detached] ${entry.command}`,
            log: `started: ${describe(args)}`,
          })
        }
        // start() kills at timeoutMs.  Give the killed process tree a short
        // close window so collect() can report its final state instead of
        // returning while it is still winding down.
        const result = await collect(runtime, entry, { waitMs: timeoutMs + 5000, signal: exec?.signal })
        return prune({ ...result, log: result.log.join('\n') })
      },
    }),
  )

  register(
    defineAnimaTool({
      name: 'anima_job',
      description:
        '续取一个后台阶段运行（anima_stage 用 detach:true 启动后拿到的 runId）的结果。不传 runId 时列出最近的运行（含进度百分比与 ETA）。仍在跑就返回 running:true、当前进度和日志尾部，可稍后再调。cancel:true 会终止运行中的进程树（Windows 用 taskkill /T），用于长任务中途放弃。',
      parameters: {
        runId: { type: 'string', description: 'anima_stage detach 返回的 runId' },
        waitMs: { type: 'number', description: '等待上限毫秒，默认 60000' },
        tail: { type: 'number', description: '返回日志尾部行数，默认 60' },
        cancel: { type: 'boolean', description: '终止这个运行中的任务（含 ML 子进程）；已结束的任务不会重复终止' },
      },
      output: {
        schema: {
          type: 'object',
          additionalProperties: false,
          properties: RUN_OUTPUT_PROPERTIES,
        },
        render(args, value) {
          if (value.runs) return [{ type: 'text', text: value.runs }]
          const head = `${value.runId} ${value.stage} ${value.dataset ?? ''}: ${value.running ? 'running' : value.ok ? 'ok' : 'failed'} (${value.seconds}s)`
          const lines = [head]
          if (value.error) lines.push(`error: ${value.error}`)
          if (value.notes) lines.push(value.notes)
          const progress = progressLine(value.progress)
          if (progress) lines.push(progress)
          lines.push(String(value.log ?? '').split('\n').slice(-30).join('\n'))
          return [{ type: 'text', text: lines.join('\n') }]
        },
      },
      async execute(args, exec) {
        hydrateJobs(runtime)
        if (!args.runId) {
          const runs = listRuns()
          return {
            runs:
              runs.length === 0
                ? '(no runs in this session)'
                : runLines(runs).join('\n'),
          }
        }
        const entry = lookup(args.runId)
        if (!entry) throw new Error(`unknown runId: ${args.runId}`)
        if (args.cancel === true) {
          const tail = args.tail ?? 60
          if (!entry.running) {
            const result = await collect(runtime, entry, {
              waitMs: 0, tail, signal: exec?.signal, cancelOnAbort: false,
            })
            return prune({ ...result, log: result.log.join('\n'), notes: '任务已结束，没有发送取消信号' })
          }
          entry.cancelled = true
          entry.cancel?.()
          const result = await collect(runtime, entry, {
            waitMs: args.waitMs ?? 15000,
            tail,
            signal: exec?.signal,
          })
          return prune({
            ...result,
            log: result.log.join('\n'),
            notes: result.running
              ? '已发送取消信号（进程树），15s 内还没退出；稍后再用 anima_job 查看'
              : '已取消该任务',
          })
        }
        const result = await collect(runtime, entry, {
          waitMs: args.waitMs ?? 60000,
          tail: args.tail ?? 60,
          signal: exec?.signal,
          cancelOnAbort: false,
        })
        return prune({ ...result, log: result.log.join('\n') })
      },
    }),
  )

  register(
    defineAnimaTool({
      name: 'anima_doctor',
      description:
        'anima 流水线环境自检：工具链解释器与依赖、ML 解释器（torch+rfdetr）、训练器、模型根目录（DiT/Qwen3/VAE/PixAI tagger）、koharu 权重、四份词典、curl 兜底、各图源连通性与代理、各图源的凭据配没配（danbooru API key / exhentai / cookies.txt；只报有无，不打印密钥），以及 persona 路由的外部 skill（anima-style-lora-caption / anima-lora-config）是否装在 DSH 的 skill 根目录。proxies:true 时额外跑「HTTP 客户端 × 代理候选」实测矩阵（每个候选 ~10s，用于定位「requests 走不通但 curl 能通」这类问题）。任何阶段报错或换机器先跑它。',
      parameters: {
        proxies: { type: 'boolean', description: '额外跑代理实测矩阵（慢，排障时再用）' },
      },
      output: {
        schema: {
          type: 'object',
          additionalProperties: false,
          properties: {
            ok: { type: 'boolean' },
            report: { type: 'string' },
          },
        },
        render(args, value) {
          return [{ type: 'text', text: value.report ?? '' }]
        },
      },
      async execute(args, exec) {
        const config = options.resolve()
        const argv = ['-X', 'utf8', '-m', 'animasl.cli', '--home', config.home, 'doctor']
        if (args.proxies === true) argv.push('--proxies')
        const entry = start(runtime, argv, { timeoutMs: 300000 })
        const result = await collect(runtime, entry, { waitMs: 305000, tail: 200, signal: exec?.signal })
        return { ok: result.ok, report: result.log.join('\n') }
      },
    }),
  )

  return disposers
}
