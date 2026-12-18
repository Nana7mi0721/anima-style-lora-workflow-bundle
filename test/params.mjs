/**
 * 参数矩阵回归（纯离线、毫秒级）。
 *
 * 为什么要它：真实使用里模型三次靠试错才发现 init / thumbs 不吃 apply、verify 不吃 trigger ——
 * 报错是子进程 argparse 抛的 "unrecognized arguments: --apply"，长阶段还得先白等。
 * 现在改成执行前校验，这个测试钉住三件事：
 *   1. stageParamError 对「阶段不支持的参数」报错，并列出该阶段支持的参数；
 *   2. 合法组合（含每个阶段的全部声明参数）不被误报；
 *   3. 工具声明的 parameters 与 STAGE_PARAMS 一致 —— 否则模型看的描述和实际校验会对不上。
 *
 *   node --import ./test/stub/register.mjs test/params.mjs
 */
import { spawnSync } from 'node:child_process'
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { isDeepStrictEqual } from 'node:util'
import { RUN_OUTPUT_PROPERTIES, STAGE_PARAMS, assertSafeDataset, buildArgs, datasetFacts, resolvePython, resolveStagePython, stageParamError } from '../lib/run.js'
import { registerAnimaTools } from '../lib/tools.js'
import { applyPatch } from '../lib/settings.js'

const bundleRoot = fileURLToPath(new URL('..', import.meta.url))
const errors = []
function check(ok, message) {
  if (!ok) errors.push(message)
  console.log(`${ok ? 'ok  ' : 'fail'}  ${message}`)
}

// 版本号只写一处是不够的：package.json / animasl.__version__ 漂移会让 doctor
// 报出旧版本号（曾经 0.1.3 的包自报 0.1.2）。
const pkgVersion = JSON.parse(readFileSync(join(bundleRoot, 'package.json'), 'utf8')).version
const pyVersion = /^__version__ = "([^"]+)"/m.exec(
  readFileSync(join(bundleRoot, 'python', 'animasl', '__init__.py'), 'utf8'),
)?.[1]
check(pkgVersion === pyVersion, `package.json 与 animasl.__version__ 一致（${pkgVersion} vs ${pyVersion}）`)

// 非 Windows 机器上解释器常叫 python3，且 venv 在 bin/ 下；兜底不能写死 python。
const fallbackPy = resolvePython({
  config: () => ({
    python: '',
    runtimeDir: join(tmpdir(), 'animasl-no-runtime'),
    pythonDir: join(tmpdir(), 'animasl-no-python-dir'),
    animaLoraDir: join(tmpdir(), 'animasl-no-anima-lora'),
  }),
})
check(fallbackPy === (process.platform === 'win32' ? 'python' : 'python3'),
  `解释器兜底按平台选择（${fallbackPy}）`)

// audit 生成的是 BF16 权重，必须走带 torch/safetensors 的 ML venv（text/autotag 同理）。
const routeTmp = mkdtempSync(join(tmpdir(), 'animasl-route-'))
const fakePy = join(routeTmp, 'python.exe')
const fakeMlPy = join(routeTmp, 'ml-python.exe')
writeFileSync(fakePy, '')
writeFileSync(fakeMlPy, '')
const routeRuntime = {
  config: () => ({
    python: fakePy,
    mlPython: fakeMlPy,
    runtimeDir: join(routeTmp, 'no-runtime'),
    pythonDir: join(routeTmp, 'no-python-dir'),
    animaLoraDir: '',
  }),
}
check(resolveStagePython(routeRuntime, 'audit') === fakeMlPy,
  'audit 阶段路由到 ML Python（BF16 权重需要 torch/safetensors）')
check(resolveStagePython(routeRuntime, 'text') === fakeMlPy
  && resolveStagePython(routeRuntime, 'autotag') === fakeMlPy,
  'text/autotag 仍路由到 ML Python')
check(resolveStagePython(routeRuntime, 'makecfg') === fakePy,
  'makecfg 仍走普通工具链 Python')
rmSync(routeTmp, { recursive: true, force: true })

// ---- 1. 该报错的组合 --------------------------------------------------------

const bad = [
  ['init', { stage: 'init', dataset: 'd', apply: true }, 'apply', 'dryRun'],
  ['thumbs', { stage: 'thumbs', dataset: 'd', apply: true }, 'apply', 'dryRun'],
  ['verify', { stage: 'verify', dataset: 'd', apply: true }, 'apply', '只读不写'],
  ['wash', { stage: 'wash', dataset: 'd', force: true }, 'force', 'init / makecfg'],
  ['rename', { stage: 'rename', dataset: 'd', dryRun: true }, 'dryRun', 'fetch / import'],
  ['screen', { stage: 'screen', dataset: 'd', online: true }, 'online', 'screen 支持'],
]
for (const [label, args, needle, hint] of bad) {
  const err = stageParamError(args.stage, args)
  check(err.includes('不支持参数') && err.includes(needle), `${label}: 拒绝 ${needle}`)
  check(err.includes(hint) || err.includes(args.stage + ' 支持'), `${label}: 报错里带可执行提示`)
}

// ---- 2. 合法组合不被误报 ----------------------------------------------------

for (const [stage, keys] of Object.entries(STAGE_PARAMS)) {
  const args = { stage, dataset: 'd' }
  for (const key of keys) {
    args[key] = key === 'apply' || key === 'dryRun' || key === 'move' ? true
      : key === 'limit' || key === 'sample' ? 3
        : key === 'src' || key === 'payload' || key === 'name' ? 'x'
          : 'value'
  }
  if (keys.includes('apply')) args.apply = true
  args.waitMs = 1000
  args.detach = true
  const err = stageParamError(stage, args)
  check(err === '', `${stage}: 全量合法参数通过（${keys.join(',') || '无专属参数'}）`)
}

check(stageParamError('init', { stage: 'init', dataset: 'd', apply: false }) === '',
  'apply:false 视同没传（不误报）')
check(stageParamError('dict-check', { stage: 'dict-check', tags: '1girl' }) === '',
  'dict-check 可以不带 dataset')
check(stageParamError('synonyms', { stage: 'synonyms' }) === '',
  'synonyms 可以不带 dataset')
check(stageParamError('rename', { stage: 'rename', dataset: 'd', move: true }).includes('move'),
  'rename 不再接受死参数 move')

// ---- 2.5 保留策略（hygiene）参数真的下发 ------------------------------------
// 用户 m05904：反复跑 batch 不该往磁盘堆备份。三个旋钮必须能按次覆盖，
// 而且 0（= 这次不留）不能被当成"没传"。
const hygieneRuntime = { config: () => ({ home: 'E:/LoRA_Train' }) }
const argvOf = (args) => buildArgs(hygieneRuntime, args)
const valueOf = (argv, name) => argv[argv.indexOf(name) + 1]

let hygArgv = argvOf({ stage: 'wash', dataset: 'd', keepSnapshots: 0 })
check(hygArgv.includes('--keep-snapshots') && valueOf(hygArgv, '--keep-snapshots') === '0',
  `wash keepSnapshots:0 会下发（0 不能当成没传：${hygArgv.join(' ')}）`)
hygArgv = argvOf({ stage: 'makecfg', dataset: 'd', keepBackups: 2 })
check(valueOf(hygArgv, '--keep-backups') === '2', 'makecfg keepBackups 下发')
hygArgv = argvOf({ stage: 'text', dataset: 'd', keepMasks: true })
check(hygArgv.includes('--keep-masks'), 'text keepMasks 下发')
hygArgv = argvOf({ stage: 'wash', dataset: 'd' })
check(!hygArgv.includes('--keep-snapshots') && !hygArgv.includes('--keep-backups'),
  '不传这三个旋钮时不下发（交给配置 hygiene 的默认值）')

let shuffleArgv = argvOf({ stage: 'makecfg', dataset: 'd', shuffleTags: true, nlMode: true })
check(shuffleArgv.includes('--shuffle-tags') && shuffleArgv.includes('--nl-mode'),
  `makecfg shuffleTags/nlMode 下发（${shuffleArgv.join(' ')}）`)
shuffleArgv = argvOf({ stage: 'wash', dataset: 'd', nlMode: true })
check(shuffleArgv.includes('--nl-mode'), 'wash nlMode 下发')

// WO-16：新增阶段/开关的 argv 契约
let woArgv = argvOf({ stage: 'autotag', dataset: 'd', onlyMissing: false })
check(woArgv.includes('--no-only-missing'), `autotag onlyMissing:false 下发（${woArgv.join(' ')}）`)
woArgv = argvOf({ stage: 'autotag', dataset: 'd', onlyMissing: true })
check(!woArgv.includes('--no-only-missing'), 'autotag onlyMissing:true 不下发反向开关')
woArgv = argvOf({ stage: 'text', dataset: 'd', exportLossMasks: true })
check(woArgv.includes('--export-loss-masks'), 'text exportLossMasks 下发')
woArgv = argvOf({ stage: 'makecfg', dataset: 'd', maskedLoss: true })
check(woArgv.includes('--masked-loss'), 'makecfg maskedLoss 下发')

// WO-18/WO-19/WO-20：v0.3 配参参数与 audit 阶段 argv 契约
const wo18 = argvOf({
  stage: 'makecfg', dataset: 'd', vramTier: '12g', alpha: 24, alphaMode: 'full',
  optimizer: 'came', scheduler: 'cosine', rfPreset: 'lighting', maxSteps: 2400,
  saveEveryNSteps: 300,
})
for (const [flag, value] of [
  ['--vram-tier', '12g'], ['--alpha', '24'], ['--alpha-mode', 'full'],
  ['--optimizer', 'came'], ['--scheduler', 'cosine'], ['--rf-preset', 'lighting'],
  ['--max-steps', '2400'], ['--save-every-n-steps', '300'],
]) {
  check(wo18.includes(flag) && valueOf(wo18, flag) === value, `makecfg ${flag} 下发`)
}
const auditArgv = argvOf({
  stage: 'audit', dataset: 'd', weights: 'W', baseModel: 'B', exportEvalMatrix: true,
})
check(auditArgv.includes('audit') && valueOf(auditArgv, '--weights') === 'W'
  && valueOf(auditArgv, '--base-model') === 'B'
  && auditArgv.includes('--export-eval-matrix'), 'audit 阶段参数下发')

// ---- 3. 工具声明 vs STAGE_PARAMS -------------------------------------------

const defs = new Map()
const sctx = {
  tools: { register: (def) => { defs.set(def.name, def); return () => defs.delete(def.name) } },
  effect: (fn) => fn(),
}
registerAnimaTools(sctx, { resolve: () => ({ home: 'E:/LoRA_Train' }) })

const stageTool = defs.get('anima_stage')
check(Boolean(stageTool), 'anima_stage 注册成功')
const declared = new Set(Object.keys(stageTool.parameters))
for (const [stage, keys] of Object.entries(STAGE_PARAMS)) {
  const missing = keys.filter((key) => !declared.has(key))
  check(missing.length === 0, `anima_stage 声明了 ${stage} 用到的参数${missing.length ? '（缺 ' + missing.join(',') + '）' : ''}`)
}
const declaredStages = new Set(stageTool.parameters.stage.enum)
for (const stage of Object.keys(STAGE_PARAMS)) {
  check(declaredStages.has(stage), `stage enum 含 ${stage}`)
}

// anima_stage / anima_job 必须共用同一份输出 schema（早先 anima_job 少声明 5 个键，
// 宿主校验直接判 invalid output，后台任务结果永远取不回来）
const jobSchema = defs.get('anima_job').output.schema.properties
const stageSchema = stageTool.output.schema.properties
for (const key of Object.keys(RUN_OUTPUT_PROPERTIES)) {
  check(Object.keys(stageSchema).includes(key), `anima_stage 输出声明 ${key}`)
  check(Object.keys(jobSchema).includes(key), `anima_job 输出声明 ${key}`)
}
check(Object.keys(jobSchema).length === Object.keys(stageSchema).length,
  'anima_job 与 anima_stage 输出 schema 完全一致')
// WO-08：进度与取消必须出现在 schema 和 anima_job 参数里
check(jobSchema.progress?.type === 'object' && jobSchema.progress?.additionalProperties === false,
  '输出 schema 声明 progress 对象')
for (const key of ['done', 'total', 'percent', 'etaSeconds', 'phase']) {
  check(Object.keys(jobSchema.progress?.properties ?? {}).includes(key),
    `progress schema 含 ${key}`)
}
check(Object.keys(jobSchema).includes('cancelled'), '输出 schema 声明 cancelled')
const jobTool = defs.get('anima_job')
check(jobTool.parameters.cancel?.type === 'boolean', 'anima_job 接受 cancel:true')

// ---- 4. 图桶扫描 + status 渲染（复盘痛点 4/5）-------------------------------
// 上次真实使用把 142 条成品 caption 放在 clean/ 与 watermark/ 里，images/ 是空的，
// 于是 anima_status 只报 raw=0 images=0 captions=0，工具对整批成品视而不见。

const tmpHome = mkdtempSync(join(tmpdir(), 'anima-params-'))
const dsRoot = join(tmpHome, 'datasets', 't')
for (const dir of ['clean', 'watermark', 'images', '00_raw', '_pipeline']) {
  mkdirSync(join(dsRoot, dir), { recursive: true })
}
writeFileSync(join(dsRoot, 'clean', '0001.png'), 'png')
writeFileSync(join(dsRoot, 'clean', '0001.txt'), '@t, ' + Array.from({ length: 45 }, (_, i) => `tag${i}`).join(', '))
writeFileSync(join(dsRoot, 'watermark', '0002.jpg'), 'jpg')
writeFileSync(join(dsRoot, 'watermark', '0002.txt'), '@t, 1boy, watermark')
writeFileSync(join(dsRoot, '00_raw', '149878653_p0.png'), 'png')
writeFileSync(join(dsRoot, '_pipeline', 'wash_report.csv'), 'file,origin\n0001.png,A=booru\n0002.jpg,A=none\n')
// 占用体检要能分清"可回收"（缩略图/修补前备份）与"可归档"（淘汰区）
mkdirSync(join(dsRoot, '_pipeline', 'thumbs'), { recursive: true })
writeFileSync(join(dsRoot, '_pipeline', 'thumbs', '0001.jpg'), 'thumb')
mkdirSync(join(dsRoot, '_excluded', 'user'), { recursive: true })
writeFileSync(join(dsRoot, '_excluded', 'user', '0009.png'), 'excluded')

const facts = datasetFacts({ config: () => ({ home: tmpHome }) }, 't')
check(facts.buckets.map((b) => b.name).join(',') === 'clean,watermark',
  `datasetFacts 发现图桶（实际 ${facts.buckets.map((b) => b.name).join(',') || '无'}）`)
check(facts.bucketImages === 2 && facts.bucketCaptions === 2,
  `datasetFacts 数桶里的图与 caption（${facts.bucketImages} 图 / ${facts.bucketCaptions} caption）`)
check(facts.images === 0 && facts.raw === 1, '空 images/ 与 00_raw 仍各按各的算')
check(facts.reports.some((r) => r.name === 'wash_report.csv' && r.rows === 2), '报告行数照旧数得对')

// status --json 必须和 datasetFacts() 完全同字段、同值（Node 同步扫描是兜底，不是第二套口径）
const py = process.env.PYTHON || 'python'
const cliEnv = {
  ...process.env,
  PYTHONPATH: [join(bundleRoot, 'python'), process.env.PYTHONPATH].filter(Boolean).join(process.platform === 'win32' ? ';' : ':'),
  PYTHONIOENCODING: 'utf-8',
}
const cliStatus = spawnSync(
  py,
  ['-X', 'utf8', '-m', 'animasl.cli', '--home', tmpHome, 'status', '--dataset', 't', '--json'],
  { cwd: join(bundleRoot, 'python'), env: cliEnv, encoding: 'utf8', timeout: 30000 },
)
let cliFacts
try {
  cliFacts = JSON.parse(cliStatus.stdout ?? '')
} catch {}
check(cliStatus.status === 0 && isDeepStrictEqual(cliFacts, facts),
  `status --json 与 datasetFacts 同值（exit ${cliStatus.status}；${(cliStatus.stderr ?? '').trim().split('\n').slice(-1)[0] ?? ''}）`)

const ghostStatus = spawnSync(
  py,
  ['-X', 'utf8', '-m', 'animasl.cli', '--home', tmpHome, 'status', '--dataset', 'ghost', '--json'],
  { cwd: join(bundleRoot, 'python'), env: cliEnv, encoding: 'utf8', timeout: 30000 },
)
check(ghostStatus.status === 0 && !existsSync(join(tmpHome, 'datasets', 'ghost')),
  'status --json 只读：不存在的数据集不会被 mkdir')

const statusRuntime = {
  home: tmpHome,
  pythonDir: join(bundleRoot, 'python'),
  runtimeDir: join(tmpHome, '.animasl'),
  python: '',
  mlPython: '',
  animaLoraDir: '',
}

const defs2 = new Map()
registerAnimaTools({
  tools: { register: (def) => { defs2.set(def.name, def); return () => defs2.delete(def.name) } },
  effect: (fn) => fn(),
}, { resolve: () => statusRuntime })
const statusTool = defs2.get('anima_status')
const statusValue = await statusTool.execute({ dataset: 't' }, { signal: undefined })
const statusText = statusTool.output.render({ dataset: 't' }, statusValue)
  .map((part) => part.text).join('\n')
check(/图桶: clean 1图\/1caption/.test(statusText), `anima_status 渲染出图桶行（${JSON.stringify(statusText.split('\n')[1] ?? '')}）`)
check(/caption 健康度/.test(statusText), 'anima_status 仍带 caption 健康度')
check(/不含触发词/.test(statusText) && />45 标签 0/.test(statusText) && /含触发词最高 46/.test(statusText),
  `anima_status 内容标签数不含 @trigger（45 内容 + 1 触发词 = 46 不误报 >45：${statusText.split('\n').find((l) => l.includes('caption 健康度')) ?? ''}）`)
// 占用体检：数据 / _pipeline / _excluded 分开报（回答"会不会堆一堆冗余文件"）
check(facts.disk && facts.disk.data > 0 && facts.disk.total >= facts.disk.data,
  `datasetFacts 汇总目录占用（data=${facts.disk?.data} total=${facts.disk?.total}）`)
check(/占用: 共 .+｜ 数据 .+（clean .+、watermark .+）\s*｜\s*_pipeline/.test(statusText),
  `anima_status 渲染占用行（${JSON.stringify(statusText.split('\n').find((l) => l.startsWith('占用:')) ?? '')}）`)
check(/可回收\/可归档/.test(statusText), 'anima_status 指出可回收/可归档的部分')

// 状态子命令不可用（测试替身没有 pythonDir/runtimeDir）时，必须静默退回同步 datasetFacts
const defs3 = new Map()
registerAnimaTools({
  tools: { register: (def) => { defs3.set(def.name, def); return () => defs3.delete(def.name) } },
  effect: (fn) => fn(),
}, { resolve: () => ({ home: tmpHome }) })
const fallbackValue = await defs3.get('anima_status').execute({ dataset: 't' }, { signal: undefined })
check(fallbackValue.raw === 1 && fallbackValue.captions === 0 && fallbackValue.strays === 0,
  'anima_status 在 status --json 不可用时退回 datasetFacts')

// ---- WO-21：原型污染 / 只读键绕过 / 数据集路径穿越 -------------------------
const polluted = applyPatch({}, {
  set: { '__proto__.polluted': 'x', 'constructor.prototype.bad': 'y', 'wash.__proto__.evil': 'z' },
  unset: ['__proto__.polluted'],
})
check(polluted.refused.length === 4 && !('polluted' in {}) && !('bad' in {}),
  `设置写入拒绝原型污染段（refused=${polluted.refused.join(',')}）`)
check(JSON.stringify(polluted.next) === '{}', '原型污染键没有落进配置树')
for (const key of ['.home', 'home.sub', 'HOME.x']) {
  const guarded = applyPatch({}, { set: { [key]: 'x' } })
  check(guarded.refused.includes(key), `只读键 ${key} 被拒绝（不能靠大小写/前缀绕过）`)
}
for (const bad of ['', '.', '..', '../escape', 'a/b', 'a\\b', 'C:', '.hidden', '_pipeline']) {
  let rejected = false
  try { assertSafeDataset(tmpHome, bad) } catch { rejected = true }
  check(rejected, `非法数据集名被拒绝：${JSON.stringify(bad)}`)
}
check(assertSafeDataset(tmpHome, 'ok_name') === 'ok_name', '合法数据集名通过')
check(typeof statusValue.conflicts === 'string' && !statusValue.conflicts.includes('ReferenceError'),
  `anima_status conflictLine 不报 ReferenceError（${statusValue.conflicts}）`)

// ---- WO-22：runtime 层 animasl.config.json 的解释器覆盖要热生效 -------------
const hotTmp = mkdtempSync(join(tmpdir(), 'animasl-hot-'))
const hotPy = join(hotTmp, 'hot-python.exe')
writeFileSync(hotPy, '')
mkdirSync(join(hotTmp, '.animasl'), { recursive: true })
writeFileSync(join(hotTmp, '.animasl', 'animasl.config.json'),
  JSON.stringify({ python: hotPy, ml_python: hotPy }), 'utf8')
const hotRuntime = {
  config: () => ({
    python: '',
    mlPython: '',
    home: hotTmp,
    runtimeDir: join(hotTmp, '.animasl'),
    pythonDir: join(hotTmp, 'python'),
    animaLoraDir: '',
  }),
}
check(resolvePython(hotRuntime) === hotPy, 'runtime 层 python 热生效（优先于插件默认空值）')
rmSync(hotTmp, { recursive: true, force: true })
rmSync(tmpHome, { recursive: true, force: true })

console.log(errors.length === 0
  ? '\n[params] ALL OK'
  : `\n[params] ${errors.length} 项失败:\n- ${errors.join('\n- ')}`)
process.exit(errors.length === 0 ? 0 : 1)
