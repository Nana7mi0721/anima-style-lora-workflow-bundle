/**
 * 子进程执行层：定位 python、拼命令行、跑 animasl.cli、回收报告。
 *
 * 为什么单独一层：工具定义只关心「跑哪个 stage、回什么结构」，
 * 解释器发现（runtime venv / 包内 venv / 可选遗留 anima_lora venv / PATH）、
 * 环境变量（PYTHONPATH、UTF-8、ANIMASL_*）、日志截断与运行登记都在这里。
 */

import { spawn } from 'node:child_process'
import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { isPidAlive, killTree, loadJobs, parseProgress, saveJobs, watchPid } from './jobs.js'

/** 包根目录（lib/ 的上一层）——python/ 与 skills/ 都在这里。 */
export const PACKAGE_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')

/**
 * 支持 --force 的阶段（与 python/animasl/cli.py 里的子命令一一对应）。
 * 其余阶段传 force 会在执行前报错（见 stageParamError），不会静默忽略。
 */
export const FORCE_STAGES = new Set(['init', 'enrich', 'makecfg'])

/**
 * 阶段 → 该阶段接受的参数（与 python/animasl/cli.py 的 build_parser 一一对应）。
 *
 * 为什么要这张表：早先参数直接下发给 argparse，组合错了要等子进程起来才报
 * "unrecognized arguments: --apply"，长阶段白等几十秒。现在在 spawn 之前校验，
 * 报错里直接列出这个阶段支持哪些参数。
 *
 * 三条容易记错的语义：
 *   - init / fetch / import / thumbs 是「默认写盘」，没有 --apply；要预览用 dryRun
 *     （init 连 dryRun 都没有——它只建目录和 manifest）。
 *   - verify 只读不写（没有 apply）；trigger 可覆盖，省略就从 manifest 读。
 *   - force 只在 init / enrich / makecfg 上存在。
 *
 * 注意：这里只管「参数名合不合法」。每个阶段真正往磁盘留什么，
 * 由配置段 hygiene 决定（见 python/animasl/config.py），别再往这张表塞策略。
 */
export const STAGE_PARAMS = {
  init: ['trigger', 'kind', 'force', 'reset', 'yes'],
  fetch: ['source', 'tags', 'creator', 'service', 'gallery', 'limit', 'cookies', 'titleFilter', 'includeCover', 'archiveMode', 'families', 'take', 'minId', 'since', 'dryRun'],
  import: ['src', 'move', 'noUnpack', 'dryRun'],
  enrich: ['limit', 'force', 'noPixiv', 'apply'],
  dedup: ['phashDistance', 'ssim', 'includeImages', 'workSet', 'apply'],
  screen: ['minShortSide', 'minBytes', 'earliest', 'includeImages', 'workSet', 'apply'],
  thumbs: ['maxSide', 'includeImages', 'prune', 'names', 'workSet'],
  text: ['warnRatio', 'dropRatio', 'dilate', 'device', 'classes', 'limit', 'detectOnly', 'inpaintOnly', 'thresholds', 'patchSmall', 'keepMasks', 'masksTag', 'exportLossMasks', 'workSet', 'apply'],
  'text-rollback': ['names', 'apply'],
  rename: ['start', 'digits', 'workSet', 'apply'],
  autotag: ['backend', 'generalThr', 'characterThr', 'ratingThr', 'dropCategories', 'onlyMissing', 'overwrite', 'limit', 'workSet', 'apply'],
  families: ['workSet', 'phashDistance', 'ssim', 'corr', 'baseRepeats', 'splitCorr', 'rebuild', 'apply'],
  wash: ['trigger', 'noImages', 'rules', 'apply', 'refreshSource', 'refreshBooru', 'dropMarks', 'dropRating', 'prefer', 'minTags', 'maxTags', 'nlMode', 'keepSnapshots', 'workSet'],
  'review-list': [],
  'apply-review': ['payload', 'trigger', 'apply'],
  'fix-caption': ['name', 'names', 'add', 'remove', 'set', 'trigger', 'raw', 'apply'],
  exclude: ['names', 'reason', 'note', 'undo', 'missing', 'workSet', 'apply'],
  verify: ['online', 'sample', 'trigger', 'workSet'],
  makecfg: ['name', 'kind', 'subdirs', 'repeats', 'dim', 'lr', 'epochs', 'resolution', 'vramTier', 'alpha', 'alphaMode', 'optimizer', 'scheduler', 'rfPreset', 'maxSteps', 'saveEveryNSteps', 'minBucketReso', 'maxBucketReso', 'bucketResoSteps', 'batch', 'gradAccum', 'datasetDir', 'trigger', 'dedupMode', 'phashDistance', 'force', 'allowOutOfBand', 'shuffleTags', 'nlMode', 'maskedLoss', 'keepBackups', 'apply'],
  audit: ['weights', 'baseModel', 'exportEvalMatrix'],
  'dict-check': ['tags', 'limit'],
  synonyms: ['apply', 'refresh', 'limit'],
}

/** 所有阶段都接受的控制参数（不进 argparse）。 */
export const COMMON_PARAMS = ['stage', 'dataset', 'detach', 'waitMs', 'tail']

/** 值等于这些就等于「没传」（apply:false 不该被当成非法参数）。 */
function isAbsent(value) {
  return value === undefined || value === null || value === '' || value === false
}

/**
 * 执行前校验参数组合。
 * @returns {string} 空串 = 通过；否则是给模型看的可执行错误文案。
 */
export function stageParamError(stage, args) {
  const allowed = STAGE_PARAMS[stage]
  if (!allowed) return ''
  const known = new Set([...allowed, ...COMMON_PARAMS])
  const bad = Object.keys(args).filter((key) => !known.has(key) && !isAbsent(args[key]))
  if (bad.length === 0) return ''
  const supported = allowed.length > 0 ? allowed.join(' / ') : '（无，只需要 dataset）'
  const lines = [`阶段 ${stage} 不支持参数：${bad.join(' / ')}`, `${stage} 支持：${supported}`]
  for (const key of bad) {
    if (key === 'apply' && ['init', 'fetch', 'import', 'thumbs'].includes(stage)) {
      lines.push(`提示：${stage} 默认就写盘，没有 apply；要只看不写用 dryRun:true`)
    } else if (key === 'dryRun') {
      lines.push(`提示：只有 fetch / import 支持 dryRun:true`)
    } else if (key === 'force') {
      lines.push(`提示：force 只在 ${[...FORCE_STAGES].join(' / ')} 上存在`)
    } else if (key === 'apply' && stage === 'verify') {
      lines.push('提示：verify 只读不写，没有 apply')
    }
  }
  return lines.join('\n')
}

/**
 * anima_stage / anima_job 共用的返回 schema。
 * 两个工具必须用同一份：早先 anima_job 少声明了 command/images/captions/raw/reports，
 * 而 collect() 会返回它们，宿主校验 additionalProperties:false 直接判
 * "returned invalid output" —— detach 的后台任务结果就永远取不回来。
 */
export const RUN_OUTPUT_PROPERTIES = {
  runId: { type: 'string' },
  stage: { type: 'string' },
  dataset: { type: 'string' },
  ok: { type: 'boolean' },
  running: { type: 'boolean' },
  timedOut: { type: 'boolean' },
  exitCode: { type: 'number' },
  seconds: { type: 'number' },
  command: { type: 'string' },
  log: { type: 'string' },
  error: { type: 'string' },
  images: { type: 'number' },
  captions: { type: 'number' },
  raw: { type: 'number' },
  reports: { type: 'string' },
  notes: { type: 'string' },
  runs: { type: 'string' },
  cancelled: { type: 'boolean' },
  progress: {
    type: 'object',
    additionalProperties: false,
    properties: {
      done: { type: 'number' },
      total: { type: 'number' },
      percent: { type: 'number' },
      etaSeconds: { type: 'number' },
      phase: { type: 'string' },
      updatedAt: { type: 'string' },
    },
  },
}

/** 运行登记表：runId -> 运行状态。wait:false 的调用靠它续取结果。 */
const RUNS = new Map()
let runSeq = 0
let jobsRuntimeDir = ''
let jobsLoadedFor = ''

function normalizeRuntimeDir(config) {
  if (config?.runtimeDir) return String(config.runtimeDir)
  if (config?.home) return path.join(String(config.home), '.animasl')
  return ''
}

/** 把 jobs.json 里的历史运行登记补进 RUNS；同一目录只加载一次。 */
export function hydrateJobs(runtime) {
  let config
  try {
    config = runtime.config()
  } catch {
    return
  }
  const runtimeDir = normalizeRuntimeDir(config)
  if (!runtimeDir) return
  jobsRuntimeDir = runtimeDir
  const file = path.join(runtimeDir, 'jobs.json')
  if (jobsLoadedFor === file) return
  jobsLoadedFor = file
  let changed = false
  for (const job of loadJobs(runtimeDir)) {
    if (RUNS.has(job.runId)) continue
    const numeric = Number(String(job.runId).replace(/^anima-/, ''))
    if (Number.isFinite(numeric) && numeric > runSeq) runSeq = numeric
    const entry = restoreEntry(job)
    RUNS.set(entry.runId, entry)
    if (entry.stale) changed = true
  }
  if (changed) persistRuns()
}

function restoreEntry(job) {
  const entry = {
    runId: job.runId,
    stage: job.stage ?? undefined,
    dataset: job.dataset ?? undefined,
    command: job.command ?? '',
    argv: Array.isArray(job.argv) ? job.argv : [],
    startedAt: job.startedAt ?? '',
    pid: job.pid,
    running: false,
    ok: job.ok === true ? true : job.ok === false ? false : undefined,
    exitCode: job.exitCode !== null && job.exitCode !== undefined
      && Number.isFinite(Number(job.exitCode)) ? Number(job.exitCode) : undefined,
    seconds: Number(job.seconds) || 0,
    cancelled: job.cancelled === true,
    error: job.error || '',
    progress: job.progress ?? undefined,
    log: [],
    restored: true,
    done: Promise.resolve(undefined),
  }
  entry.done = entry.done.then(() => entry)
  if (job.running && isPidAlive(job.pid)) {
    entry.running = true
    entry.ok = undefined
    entry.error = ''
    entry.cancel = () => killTree(job.pid)
    entry.done = new Promise((resolve) => {
      entry.stopWatch = watchPid(job.pid, 5000, () => {
        entry.running = false
        entry.settled = true
        const started = Date.parse(entry.startedAt)
        if (Number.isFinite(started)) {
          entry.seconds = Math.round((Date.now() - started) / 100) / 10
        }
        entry.error = '宿主重启后接管的运行：进程已结束，退出码不可知；请用 anima_status 查看产物'
        resolve(entry)
        persistRuns()
      })
    })
  } else if (job.running) {
    entry.ok = false
    entry.stale = true
    entry.error = '宿主重启后未找到该任务进程（可能已完成或已中止）；请用 anima_status 查看产物'
  }
  return entry
}

/** 把当前 RUNS 全量写回 jobs.json（最多保留最近 30 条）。 */
function persistRuns() {
  if (!jobsRuntimeDir) return
  const rows = [...RUNS.values()].sort((a, b) => String(a.startedAt).localeCompare(String(b.startedAt)))
  saveJobs(jobsRuntimeDir, rows)
}

function firstExisting(candidates) {
  for (const candidate of candidates) {
    if (typeof candidate === 'string' && candidate.length > 0 && existsSync(candidate)) return candidate
  }
  return ''
}

/** 读 <runtimeDir>/animasl.config.json 的 runtime 层；坏文件当空对象。 */
function readRuntimeConfig(runtime) {
  try {
    const config = runtime.config()
    const runtimeDir = config.runtimeDir
      || (config.home ? path.join(String(config.home), '.animasl') : '')
    if (!runtimeDir) return {}
    const file = path.join(String(runtimeDir), 'animasl.config.json')
    if (!existsSync(file)) return {}
    const data = JSON.parse(readFileSync(file, 'utf8'))
    return data && typeof data === 'object' && !Array.isArray(data) ? data : {}
  } catch {
    return {}
  }
}

function venvHasPackage(pyPath, pkg) {
  try {
    const venvRoot = path.resolve(path.dirname(pyPath), '..')
    const spDirs = []
    const winSp = path.join(venvRoot, 'Lib', 'site-packages')
    if (existsSync(winSp)) spDirs.push(winSp)
    const unixLib = path.join(venvRoot, 'lib')
    if (existsSync(unixLib)) {
      for (const entry of readdirSync(unixLib)) {
        if (!entry.startsWith('python')) continue
        const cand = path.join(unixLib, entry, 'site-packages')
        if (existsSync(cand)) spDirs.push(cand)
      }
    }
    if (spDirs.length === 0) return true
    for (const sp of spDirs) {
      if (existsSync(path.join(sp, pkg)) || existsSync(path.join(sp, `${pkg}.py`))) return true
      try {
        if (readdirSync(sp).some((name) => name.endsWith('.pth'))) return true
      } catch {}
    }
    return false
  } catch {
    return true
  }
}

function firstUsableVenv(candidates, pkg) {
  const existing = candidates.filter((c) => typeof c === 'string' && c.length > 0 && existsSync(c))
  for (const cand of existing) {
    if (venvHasPackage(cand, pkg)) return cand
  }
  return existing[0] || ''
}

/** 工具链解释器：只需要 requests + pillow + numpy（跳过空 .venv 陷阱）。 */
export function resolvePython(runtime) {
  const config = runtime.config()
  const runtimeLayer = readRuntimeConfig(runtime)
  const configuredPython = String(runtimeLayer.python || config.python || '')
  const animaLoraDir = String(runtimeLayer.anima_lora_dir || config.animaLoraDir || '')
  if (configuredPython && existsSync(configuredPython)) return configuredPython
  const candidates = [
    path.join(config.runtimeDir, 'venv', 'Scripts', 'python.exe'),
    path.join(config.runtimeDir, 'venv', 'bin', 'python'),
    path.join(config.pythonDir, '.venv', 'Scripts', 'python.exe'),
    path.join(config.pythonDir, '.venv', 'bin', 'python'),
  ]
  // 已退役的 anima_lora 只在显式配置时参与探测；空值不能拼成相对 `.venv`。
  if (animaLoraDir) {
    candidates.push(
      path.join(animaLoraDir, '.venv', 'Scripts', 'python.exe'),
      path.join(animaLoraDir, '.venv', 'bin', 'python'),
    )
  }
  return (
    firstUsableVenv(candidates, 'requests')
    || (process.platform === 'win32' ? 'python' : 'python3')
  )
}

/** ML 解释器：text/autotag/audit 用，需要 torch/rfdetr/safetensors（跳过空 .venv）。 */
export function resolveMlPython(runtime) {
  const config = runtime.config()
  const runtimeLayer = readRuntimeConfig(runtime)
  const configuredMl = String(runtimeLayer.ml_python || config.mlPython || '')
  const animaLoraDir = String(runtimeLayer.anima_lora_dir || config.animaLoraDir || '')
  if (configuredMl && existsSync(configuredMl)) return configuredMl
  const candidates = [
    path.join(config.runtimeDir, 'venv', 'Scripts', 'python.exe'),
    path.join(config.runtimeDir, 'venv', 'bin', 'python'),
    path.join(config.pythonDir, '.venv', 'Scripts', 'python.exe'),
    path.join(config.pythonDir, '.venv', 'bin', 'python'),
  ]
  if (animaLoraDir) {
    candidates.push(
      path.join(animaLoraDir, '.venv', 'Scripts', 'python.exe'),
      path.join(animaLoraDir, '.venv', 'bin', 'python'),
    )
  }
  return (
    firstUsableVenv(candidates, 'torch') || resolvePython(runtime)
  )
}

const ML_STAGES = new Set(['text', 'autotag', 'audit'])

/** 阶段解释器路由：GPU/ML 阶段走 ML venv，其余走工具链 venv。 */
export function resolveStagePython(runtime, stage) {
  return ML_STAGES.has(String(stage ?? '')) ? resolveMlPython(runtime) : resolvePython(runtime)
}

/**
 * 数据集名只能是 datasets/ 下的一级目录名。
 *
 * 不接受空串、`.`/`..`、任何路径分隔符或盘符冒号，也不接受 `.`/`_` 开头的名字
 * （`_pipeline` 是内部目录）。最后再用 resolve 后严格包含判断兜一层，防止编码
 * 或平台差异把名字解释成 datasets/ 之外。
 */
export function assertSafeDataset(home, dataset) {
  const raw = String(dataset ?? '')
  if (!raw) throw new Error('dataset 不能为空')
  if (raw === '.' || raw === '..' || raw.startsWith('.') || raw.startsWith('_')
      || /[\\/:]/.test(raw)) {
    throw new Error(`非法的数据集名：${raw}`)
  }
  const datasetsRoot = path.resolve(String(home ?? ''), 'datasets')
  const resolved = path.resolve(datasetsRoot, raw)
  if (!resolved.startsWith(datasetsRoot + path.sep)) {
    throw new Error(`数据集路径越界：${raw}`)
  }
  return raw
}

/** 把 stage 参数翻译成 animasl.cli 的 argv。 */
export function buildArgs(runtime, args) {
  const config = runtime.config()
  const stage = String(args.stage ?? '')
  const dataset = String(args.dataset ?? '')
  if (dataset) assertSafeDataset(config.home, dataset)
  const argv = ['-X', 'utf8', '-m', 'animasl.cli', '--home', config.home, stage, '--dataset', dataset]

  const flag = (name, value) => {
    if (value !== undefined && value !== null && value !== '') argv.push(name, String(value))
  }
  const toggle = (name, value) => {
    if (value === true) argv.push(name)
  }

  flag('--source', args.source)
  flag('--tags', args.tags)
  flag('--creator', args.creator)
  flag('--archive-mode', args.archiveMode)
  flag('--since', args.since)
  flag('--min-id', args.minId)
  flag('--take', args.take)
  flag('--service', args.service)
  flag('--gallery', args.gallery)
  flag('--cookies', args.cookies)
  flag('--title-filter', args.titleFilter)
  flag('--src', args.src)
  flag('--trigger', args.trigger)
  flag('--kind', args.kind)
  flag('--subdirs', args.subdirs)
  flag('--repeats', args.repeats)
  flag('--name', args.name)
  flag('--rules', args.rules)
  flag('--payload', args.payload)
  flag('--dataset-dir', args.datasetDir)
  flag('--earliest', args.earliest)
  flag('--classes', args.classes)
  flag('--device', args.device)
  flag('--phash-distance', args.phashDistance)
  flag('--ssim', args.ssim)
  flag('--corr', args.corr)
  flag('--base-repeats', args.baseRepeats)
  flag('--split-corr', args.splitCorr)
  flag('--dedup-mode', args.dedupMode)
  flag('--min-short-side', args.minShortSide)
  flag('--min-bytes', args.minBytes)
  flag('--max-side', args.maxSide)
  flag('--warn-ratio', args.warnRatio)
  flag('--drop-ratio', args.dropRatio)
  flag('--dilate', args.dilate)
  flag('--limit', args.limit)
  flag('--dim', args.dim)
  flag('--lr', args.lr)
  flag('--epochs', args.epochs)
  flag('--resolution', args.resolution)
  flag('--vram-tier', args.vramTier)
  flag('--alpha', args.alpha)
  flag('--alpha-mode', args.alphaMode)
  flag('--optimizer', args.optimizer)
  flag('--scheduler', args.scheduler)
  flag('--rf-preset', args.rfPreset)
  flag('--max-steps', args.maxSteps)
  flag('--save-every-n-steps', args.saveEveryNSteps)
  flag('--min-bucket-reso', args.minBucketReso)
  flag('--max-bucket-reso', args.maxBucketReso)
  flag('--bucket-reso-steps', args.bucketResoSteps)
  flag('--batch', args.batch)
  flag('--grad-accum', args.gradAccum)
  flag('--start', args.start)
  flag('--digits', args.digits)
  flag('--thresholds', args.thresholds)
  flag('--sample', args.sample)
  flag('--add', args.add)
  flag('--remove', args.remove)
  flag('--set', args.set)
  // 图桶（自动发现 -> clean/watermark/latest…；显式给就只处理这些）
  if (Array.isArray(args.workSet)) flag('--work-set', args.workSet.join(','))
  else flag('--work-set', args.workSet)
  flag('--prefer', args.prefer)
  flag('--min-tags', args.minTags)
  flag('--max-tags', args.maxTags)
  // 保留策略（hygiene）：不传就走配置里的默认，传 0 = 不留
  flag('--keep-snapshots', args.keepSnapshots)
  flag('--keep-backups', args.keepBackups)
  // fix-caption 批量（一次 load 一次 save，避免逐张把 per_image.json 写坏）
  if (Array.isArray(args.names)) flag('--names', args.names.join(','))
  else flag('--names', args.names)
  flag('--reason', args.reason)
  flag('--note', args.note)
  flag('--masks-tag', args.masksTag)
  flag('--backend', args.backend)
  flag('--general-thr', args.generalThr)
  flag('--character-thr', args.characterThr)
  flag('--rating-thr', args.ratingThr)
  flag('--drop-categories', args.dropCategories)
  flag('--weights', args.weights)
  flag('--base-model', args.baseModel)

  toggle('--apply', args.apply)
  toggle('--dry-run', args.dryRun)
  toggle('--move', args.move)
  // --force 只存在于部分子命令；无条件下发会让 argparse 报
  // "unrecognized arguments: --force"，所以按阶段白名单转发。
  if (args.force === true && FORCE_STAGES.has(args.stage)) argv.push('--force')
  toggle('--online', args.online)
  toggle('--include-images', args.includeImages)
  toggle('--no-unpack', args.noUnpack)
  toggle('--no-images', args.noImages)
  toggle('--no-pixiv', args.noPixiv)
  toggle('--include-cover', args.includeCover)
  toggle('--families', args.families)
  toggle('--rebuild', args.rebuild)
  toggle('--detect-only', args.detectOnly)
  toggle('--inpaint-only', args.inpaintOnly)
  toggle('--patch-small', args.patchSmall)
  toggle('--keep-masks', args.keepMasks)
  toggle('--export-loss-masks', args.exportLossMasks)
  toggle('--prune', args.prune)
  toggle('--refresh-source', args.refreshSource)
  toggle('--refresh-booru', args.refreshBooru)
  toggle('--refresh', args.refresh)
  toggle('--drop-marks', args.dropMarks)
  toggle('--drop-rating', args.dropRating)
  toggle('--shuffle-tags', args.shuffleTags)
  toggle('--nl-mode', args.nlMode)
  toggle('--masked-loss', args.maskedLoss)
  toggle('--export-eval-matrix', args.exportEvalMatrix)
  toggle('--raw', args.raw)
  toggle('--undo', args.undo)
  toggle('--missing', args.missing)
  toggle('--allow-out-of-band', args.allowOutOfBand)
  toggle('--overwrite', args.overwrite)
  // --only-missing 默认就是开；只有显式 false 才下发反向开关。
  if (args.onlyMissing === false && stage === 'autotag') argv.push('--no-only-missing')
  toggle('--reset', args.reset)
  toggle('--yes', args.yes)
  return argv
}

/** 目录占用（递归；出错当 0 —— status 用，别为个别读不到的文件炸掉整次调用）。 */
export function dirSize(dir) {
  let total = 0
  let entries
  try {
    entries = readdirSync(dir, { withFileTypes: true })
  } catch {
    return 0
  }
  for (const entry of entries) {
    const full = path.join(dir, entry.name)
    try {
      if (entry.isDirectory()) total += dirSize(full)
      else if (entry.isFile()) total += statSync(full).size
    } catch {}
  }
  return total
}

/** 人类可读的字节数（status 里用）。 */
export function humanSize(bytes) {
  if (!bytes) return '0B'
  const units = ['B', 'K', 'M', 'G', 'T']
  let n = bytes
  let i = 0
  while (n >= 1024 && i < units.length - 1) {
    n /= 1024
    i += 1
  }
  return i === 0 ? `${Math.round(n)}B` : `${n >= 10 ? Math.round(n) : n.toFixed(1)}${units[i]}`
}

/** 采集某个数据集的现状（不跑任何 stage）。 */
export function datasetFacts(runtime, dataset) {
  const config = runtime.config()
  assertSafeDataset(config.home, dataset)
  const root = path.join(config.home, 'datasets', dataset)
  const count = (dir, filter) => {
    try {
      return readdirSync(dir).filter(filter).length
    } catch {
      return 0
    }
  }
  const isImage = (name) => /\.(png|jpe?g|webp|gif|bmp|avif)$/i.test(name)
  const reports = []
  const pipe = path.join(root, '_pipeline')
  try {
    for (const entry of readdirSync(pipe)) {
      if (!entry.endsWith('.csv')) continue
      const full = path.join(pipe, entry)
      const stat = statSync(full)
      let rows = 0
      try {
        rows = stat.size === 0 ? 0 : Math.max(0, countLines(full) - 1)
      } catch {
        rows = 0
      }
      reports.push({ name: entry, rows, modified: stat.mtime.toISOString().slice(0, 16).replace('T', ' ') })
    }
  } catch {}
  reports.sort((a, b) => (a.modified < b.modified ? 1 : -1))
  // 图桶：根下含图的子目录（跳过 _/./00_raw/thumbs/masks/orig_text）——142 张成品 caption
  // 放在 clean/ 与 watermark/ 里、工具只数 images/ 时 status 会整片看不见（复盘痛点 4/5）。
  const SKIP = new Set(['00_raw', 'thumbs', 'masks', 'orig_text', 'masks_loss'])
  const buckets = []
  let bucketImages = 0
  let bucketCaptions = 0
  try {
    for (const entry of readdirSync(root, { withFileTypes: true })) {
      if (!entry.isDirectory() || entry.name.startsWith('_') || entry.name.startsWith('.')) continue
      if (SKIP.has(entry.name)) continue
      const dir = path.join(root, entry.name)
      const files = readdirSync(dir)
      const imgs = files.filter(isImage).length
      if (!imgs) continue
      const txts = files.filter((n) => n.endsWith('.txt')).length
      buckets.push({ name: entry.name, images: imgs, captions: txts })
      bucketImages += imgs
      bucketCaptions += txts
    }
  } catch {}
  buckets.sort((a, b) => (a.name === 'images' ? -1 : b.name === 'images' ? 1 : a.name.localeCompare(b.name)))
  // 占用体检（复盘里"工具会不会堆一堆冗余文件"的问题）：数据/备份/快照/淘汰区分开报。
  let dataBytes = 0
  for (const b of buckets) {
    b.bytes = dirSize(path.join(root, b.name))
    dataBytes += b.bytes
  }
  const disk = {
    total: dirSize(root),
    data: dataBytes,
    raw: dirSize(path.join(root, '00_raw')),
    pipeline: dirSize(pipe),
    thumbs: dirSize(path.join(pipe, 'thumbs')),
    masks: dirSize(path.join(pipe, 'masks')),
    origText: dirSize(path.join(pipe, 'orig_text')),
    snapshots: dirSize(path.join(pipe, 'captions_prev')),
    excluded: dirSize(path.join(root, '_excluded')),
  }
  // 根目录散图：直接躺在数据集根下、不在任何图桶里的裸图。mignon 复盘里 182 张成品
  // 这样躺着，discover_buckets 只扫子目录 -> status images=0、makecfg 直接「没有图片」。
  // 这里只加可见性计数（不改桶语义）；用户看到数不对，自己 mv 进图桶或跑 rename。
  const strays = count(root, isImage)
  return {
    root,
    raw: count(path.join(root, '00_raw'), isImage),
    images: count(path.join(root, 'images'), isImage),
    captions: count(path.join(root, 'images'), (n) => n.endsWith('.txt')),
    thumbs: count(path.join(pipe, 'thumbs'), (n) => n.endsWith('.jpg')),
    strays,
    reports: reports.slice(0, 10),
    buckets,
    bucketImages,
    bucketCaptions,
    disk,
  }
}

function countLines(file) {
  // 小文件才数行；报告最多几万行，用同步读一次就够（只有 status 会走这里）
  const text = readFileSync(file, 'utf8')
  let lines = 0
  for (let i = 0; i < text.length; i += 1) if (text[i] === '\n') lines += 1
  return lines
}

/**
 * Preferred status source: `animasl status --dataset <name> --json`.
 *
 * Returns undefined on any failure so callers can keep the synchronous
 * datasetFacts() scan as a fallback (older installs / test doubles / no python).
 */
export async function datasetStatus(runtime, dataset, options = {}) {
  const homeGuess = (() => {
    try { return runtime.config().home } catch { return '' }
  })()
  assertSafeDataset(homeGuess, dataset)
  let config
  let python
  try {
    config = runtime.config()
    python = options.python ?? resolvePython(runtime)
  } catch {
    return undefined
  }
  let env
  let argv
  try {
    env = {
      ...process.env,
      PYTHONPATH: [config.pythonDir, process.env.PYTHONPATH].filter(Boolean).join(path.delimiter),
      PYTHONIOENCODING: 'utf-8',
      PYTHONUNBUFFERED: '1',
      ANIMASL_HOME: config.home,
      ANIMASL_RUNTIME: config.runtimeDir,
    }
    argv = [
      '-X', 'utf8', '-m', 'animasl.cli', '--home', config.home,
      'status', '--dataset', String(dataset), '--json',
    ]
  } catch {
    return undefined
  }
  return await new Promise((resolve) => {
    let out = ''
    let child
    try {
      child = spawn(python, argv, { cwd: config.pythonDir, env, windowsHide: true })
    } catch {
      resolve(undefined)
      return
    }
    const timer = setTimeout(() => {
      try { killTree(child.pid) } catch {}
      resolve(undefined)
    }, Number(options.timeoutMs ?? 30_000))
    child.stdout.on('data', (chunk) => { out += chunk.toString('utf8') })
    child.on('error', () => {
      clearTimeout(timer)
      resolve(undefined)
    })
    child.on('close', (code) => {
      clearTimeout(timer)
      if (code !== 0) {
        resolve(undefined)
        return
      }
      const line = out.split(/\r?\n/).reverse().find((item) => item.trim().startsWith('{'))
      if (!line) {
        resolve(undefined)
        return
      }
      try {
        const value = JSON.parse(line)
        if (!value || typeof value !== 'object' || !Array.isArray(value.buckets) || !value.disk) {
          resolve(undefined)
          return
        }
        resolve(value)
      } catch {
        resolve(undefined)
      }
    })
  })
}

/**
 * 跑一条 animasl.cli 命令。
 * @param {any} runtime - { config }
 * @param {string[]} argv - 传给 python 的参数
 * @param {{timeoutMs?: number, label?: string}} options
 * @returns {Promise<any>} 运行登记条目
 */
export function start(runtime, argv, options = {}) {
  hydrateJobs(runtime)
  const config = runtime.config()
  const python = options.python ?? resolvePython(runtime)
  const runId = `anima-${++runSeq}`
  const started = Date.now()
  const entry = {
    runId,
    argv,
    command: [python, ...argv].join(' '),
    running: true,
    ok: undefined,
    exitCode: undefined,
    signal: undefined,
    seconds: 0,
    log: [],
    error: '',
    dataset: datasetOf(argv),
    stage: stageOf(argv),
    startedAt: new Date().toISOString(),
  }
  RUNS.set(runId, entry)

  const env = {
    ...process.env,
    PYTHONPATH: [config.pythonDir, process.env.PYTHONPATH].filter(Boolean).join(path.delimiter),
    PYTHONIOENCODING: 'utf-8',
    PYTHONUNBUFFERED: '1',
    ANIMASL_HOME: config.home,
    ANIMASL_RUNTIME: config.runtimeDir,
  }
  const child = spawn(python, argv, {
    cwd: config.pythonDir,
    env,
    windowsHide: true,
    detached: process.platform !== 'win32',
  })
  entry.pid = child.pid
  entry.cancel = () => {
    entry.cancelled = true
    try {
      killTree(child.pid)
    } catch {}
    persistRuns()
  }
  persistRuns()

  let persistTimer
  const schedulePersist = () => {
    if (persistTimer) return
    persistTimer = setTimeout(() => {
      persistTimer = undefined
      persistRuns()
    }, 300)
    persistTimer.unref?.()
  }

  const buffers = { stdout: '', stderr: '' }
  const handleLine = (line) => {
    if (!line.trim()) return
    const progress = parseProgress(line, (Date.now() - started) / 1000)
    if (progress) {
      entry.progress = progress
      schedulePersist()
      return
    }
    entry.log.push(line)
    if (entry.log.length > 2000) entry.log.splice(0, entry.log.length - 2000)
  }
  const push = (chunk, key) => {
    buffers[key] += chunk.toString('utf8')
    const lines = buffers[key].split(/\r?\n/)
    buffers[key] = lines.pop() ?? ''
    for (const line of lines) handleLine(line)
  }
  child.stdout.on('data', (chunk) => push(chunk, 'stdout'))
  child.stderr.on('data', (chunk) => push(chunk, 'stderr'))

  entry.done = new Promise((resolve) => {
    const finish = (code, signal) => {
      if (entry.settled) return
      handleLine(buffers.stdout)
      handleLine(buffers.stderr)
      buffers.stdout = ''
      buffers.stderr = ''
      if (persistTimer) {
        clearTimeout(persistTimer)
        persistTimer = undefined
      }
      entry.running = false
      entry.settled = true
      entry.exitCode = code
      entry.signal = signal
      entry.seconds = Math.round((Date.now() - started) / 100) / 10
      entry.ok = code === 0
      persistRuns()
      resolve(entry)
    }
    child.on('error', (err) => {
      entry.error = String(err?.message ?? err)
      finish(-1, undefined)
    })
    child.on('close', (code, signal) => finish(code, signal))
  })

  const timeoutMs = Number(options.timeoutMs ?? config.timeoutMs)
  if (timeoutMs > 0) {
    entry.timer = setTimeout(() => {
      if (!entry.running) return
      entry.timedOut = true
      try {
        killTree(child.pid)
      } catch {}
    }, timeoutMs)
    entry.done.then(() => clearTimeout(entry.timer))
    entry.timer.unref?.()
  }
  return entry
}

/** 等一条运行结束并按结构回收。 */
export async function collect(runtime, entry, options = {}) {
  hydrateJobs(runtime)
  const signal = options.signal
  let onAbort
  const cancelOnAbort = options.cancelOnAbort !== false
  if (entry.running) {
    // 这里的等待定时器必须显式清掉：Promise.race 不会取消败者，一个 300s 的
    // setTimeout 足以把 node 进程钉住（npm test 打印 ALL OK 后迟迟不退出就是这么来的）。
    await new Promise((resolve) => {
      let timer
      let settled = false
      const finish = () => {
        if (settled) return
        settled = true
        if (timer) clearTimeout(timer)
        if (onAbort) signal.removeEventListener('abort', onAbort)
        resolve()
      }
      const waitMs = Number(options.waitMs ?? runtime.config().timeoutMs)
      timer = setTimeout(finish, Number.isFinite(waitMs) ? Math.max(0, waitMs) : 0)
      if (signal) {
        onAbort = () => {
          if (cancelOnAbort) {
            entry.cancelled = true
            entry.cancel?.()
          }
          finish()
        }
        if (signal.aborted) onAbort()
        else signal.addEventListener('abort', onAbort, { once: true })
      }
      entry.done.then(finish)
    })
  }
  const tail = Number(options.tail ?? 60)
  const facts = entry.dataset ? datasetFacts(runtime, entry.dataset) : undefined
  return {
    runId: entry.runId,
    stage: entry.stage,
    dataset: entry.dataset,
    ok: entry.ok === true,
    running: entry.running === true,
    timedOut: entry.timedOut === true,
    exitCode: entry.exitCode,
    seconds: entry.seconds,
    command: entry.command,
    log: tail > 0 ? entry.log.slice(-tail) : [],
    error: entry.error,
    cancelled: entry.cancelled === true,
    ...(entry.progress === undefined ? {} : { progress: entry.progress }),
    ...(facts === undefined ? {} : { images: facts.images, captions: facts.captions, raw: facts.raw, reports: reportLines(facts.reports).join('\n') }),
  }
}

export function lookup(runId) {
  return RUNS.get(runId)
}

export function listRuns() {
  return [...RUNS.values()].slice(-10).map((entry) => ({
    runId: entry.runId,
    stage: entry.stage,
    dataset: entry.dataset,
    running: entry.running,
    ok: entry.ok,
    seconds: entry.seconds,
    startedAt: entry.startedAt,
    progress: entry.progress,
  }))
}

/** 运行记录 → 一行一条文本（工具返回值里不能出现 undefined 字样）。 */
export function runLines(rows) {
  return rows.map(
    (row) => {
      const progress = row.progress && row.progress.total > 0
        ? ` ${row.progress.phase ?? ''} ${row.progress.done}/${row.progress.total} ${row.progress.percent ?? 0}%`
        : ''
      return `${row.runId} ${row.stage ?? '(none)'} ${row.dataset ?? ''} running=${row.running === true} ok=${row.ok === true} ${row.seconds}s${progress}`
    },
  )
}

/** 报告文件 → 一行一条文本。 */
export function reportLines(rows) {
  return rows.map((row) => `${row.name}  rows=${row.rows}  ${row.modified}`)
}

/**
 * 从 argv 里认出子命令名。argv 形如
 *   ['-X','utf8','-m','animasl.cli','--home',HOME, STAGE, '--dataset', DS, ...]
 * doctor / status 这类没有 --dataset 的命令也要认出来（早先按 '--dataset'
 * 前一个 token 取，导致 doctor 的 stage 变成 undefined）。
 */
function stageOf(argv) {
  const start = argv.indexOf('animasl.cli')
  let i = start >= 0 ? start + 1 : 0
  while (i < argv.length) {
    const token = argv[i]
    if (token === '--home') {
      i += 2
      continue
    }
    if (token.startsWith('-')) {
      i += 1
      continue
    }
    return token
  }
  return undefined
}

function datasetOf(argv) {
  const index = argv.indexOf('--dataset')
  return index >= 0 ? argv[index + 1] : undefined
}
