/**
 * 离线回归：长任务进度解析、jobs.json 持久化/重启恢复、anima_job cancel。
 *
 * 不依赖 Python / DSH：用当前 node 解释器跑两个小脚本 —— 一个正常结束并输出
 * @@PROGRESS，一个持续运行用来测试取消。jobs.json 的恢复用伪造记录 + 真实 PID
 * （本测试进程自己）验证「还活着」和「已消失」两条分支。
 *
 *   node --import ./test/stub/register.mjs test/jobs-offline.mjs
 */
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { isPidAlive, parseProgress } from '../lib/jobs.js'
import { collect, hydrateJobs, lookup, start } from '../lib/run.js'
import { registerAnimaTools } from '../lib/tools.js'

const bundleRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const errors = []
function check(ok, message) {
  if (!ok) errors.push(message)
  console.log(`${ok ? 'ok  ' : 'fail'}  ${message}`)
}

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

// ---- 纯函数：@@PROGRESS 解析 -------------------------------------------------
check(parseProgress('plain log line') === null, '普通日志不是进度行')
check(parseProgress('@@PROGRESS {not json') === null, '坏 JSON 不抛错')
check(parseProgress('@@PROGRESS {"done":-1,"total":4}') === null, '负数 done 被拒绝')
const parsed = parseProgress('@@PROGRESS {"done":1,"total":4,"msg":"detect"}')
check(parsed && parsed.done === 1 && parsed.total === 4 && parsed.percent === 25,
  `进度行解析 done/total/percent（${JSON.stringify(parsed)}）`)
check(parsed?.phase === 'detect', 'msg 映射成 phase')
const etaParsed = parseProgress('@@PROGRESS {"done":2,"total":10}', 10)
check(etaParsed?.etaSeconds === 40, `缺省 ETA 按已耗时估算（${etaParsed?.etaSeconds}s）`)

// ---- 假 worker ---------------------------------------------------------------
const home = mkdtempSync(path.join(tmpdir(), 'anima-jobs-'))
const runtimeDir = path.join(home, '.animasl')
const worker = path.join(home, 'worker.mjs')
const workerSource = [
  "const mode = process.argv[2] ?? 'quick'",
  "if (mode === 'quick') {",
  "  process.stderr.write('@@PROGRESS {\"done\":3,\"total\":10,\"msg\":\"detect\"}\\n')",
  "  process.stdout.write('hello stdout\\n')",
  '  process.exit(0)',
  '} else {',
  "  process.stderr.write('@@PROGRESS {\"done\":1,\"total\":100,\"msg\":\"fetch\"}\\n')",
  '  setInterval(() => {}, 1000)',
  '}',
].join('\n')
writeFileSync(worker, workerSource, 'utf8')

const runtime = {
  config: () => ({
    home,
    pythonDir: bundleRoot,
    runtimeDir,
    python: process.execPath,
    mlPython: '',
    animaLoraDir: '',
    timeoutMs: 15000,
    longTimeoutMs: 30000,
  }),
}

// ---- 正常结束：结果带 progress、日志不混入机器行、jobs.json 落盘 -------------
const quick = start(runtime, [worker, 'quick'], { python: process.execPath, timeoutMs: 15000 })
const quickResult = await collect(runtime, quick, { waitMs: 15000 })
check(quickResult.ok === true, `quick worker 成功（exit=${quickResult.exitCode}）`)
check(quickResult.progress?.done === 3 && quickResult.progress?.total === 10
  && quickResult.progress?.percent === 30, `collect 返回 progress（${JSON.stringify(quickResult.progress)}）`)
check(!quickResult.log.some((line) => line.includes('@@PROGRESS')), '日志里不混入 @@PROGRESS')
check(quickResult.log.includes('hello stdout'), 'stdout 普通行仍进日志')

const jobsPath = path.join(runtimeDir, 'jobs.json')
let savedJobs = []
try {
  savedJobs = JSON.parse(readFileSync(jobsPath, 'utf8')).jobs ?? []
} catch {}
const savedQuick = savedJobs.find((row) => row.runId === quick.runId)
check(Boolean(savedQuick), 'jobs.json 写入了本次 runId')
check(savedQuick?.pid === quick.pid && savedQuick?.running === false && savedQuick?.ok === true,
  `jobs.json 记录 PID/状态（${JSON.stringify(savedQuick ?? null)}）`)
check(savedQuick?.exitCode === 0, `jobs.json 记录真实 exitCode=0（${savedQuick?.exitCode}）`)
const zeroTail = await collect(runtime, quick, { waitMs: 0, tail: 0 })
check(Array.isArray(zeroTail.log) && zeroTail.log.length === 0, 'tail:0 返回空日志数组')

// ---- 取消：anima_job cancel:true 终止进程树 ----------------------------------
const long = start(runtime, [worker, 'long'], { python: process.execPath, timeoutMs: 60000 })
let sawProgress = false
for (let i = 0; i < 50; i += 1) {
  if (long.progress?.done === 1) {
    sawProgress = true
    break
  }
  await sleep(100)
}
check(sawProgress && long.running === true, `长任务在跑且有进度（${JSON.stringify(long.progress)}）`)

const defs = new Map()
registerAnimaTools({
  tools: { register: (definition) => { defs.set(definition.name, definition); return () => defs.delete(definition.name) } },
  effect: (fn) => fn(),
}, { resolve: () => runtime.config() })

const cancelResult = await defs.get('anima_job').execute(
  { runId: long.runId, cancel: true, waitMs: 15000, tail: 20 },
  { signal: undefined },
)
check(cancelResult.cancelled === true && cancelResult.running === false,
  `cancel:true 终止任务（running=${cancelResult.running} cancelled=${cancelResult.cancelled}）`)
check(/已取消/.test(cancelResult.notes ?? ''), `取消结果带说明（${cancelResult.notes ?? '无'}）`)
await sleep(200)
check(!isPidAlive(long.pid), '取消后 PID 已消失')

// ---- 重启恢复：死 PID 标成失联，活 PID 继续 running --------------------------
function writeJobs(dir, rows) {
  mkdirSync(dir, { recursive: true })
  writeFileSync(path.join(dir, 'jobs.json'), JSON.stringify({ version: 1, jobs: rows }, null, 2), 'utf8')
}

const deadDir = path.join(home, '.animasl-dead')
writeJobs(deadDir, [{
  runId: 'anima-99999', stage: 'fetch', dataset: null, command: 'x', argv: [],
  startedAt: new Date().toISOString(), pid: 999999, running: true, ok: null,
  exitCode: null, seconds: 0, cancelled: false, error: '',
  progress: { done: 1, total: 5, percent: 20, phase: 'fetch' },
}])
hydrateJobs({ config: () => ({ ...runtime.config(), runtimeDir: deadDir }) })
const dead = lookup('anima-99999')
check(dead && dead.running === false && dead.ok === false, '重启恢复：死 PID 标记为未运行')
check(dead?.exitCode === undefined, `exitCode:null 不会被 Number(null) 误读成 0（${dead?.exitCode}）`)
check(/宿主重启|进程/.test(dead?.error ?? ''), `死 PID 给出失联说明（${dead?.error ?? '无'}）`)
let deadSaved = []
try {
  deadSaved = JSON.parse(readFileSync(path.join(deadDir, 'jobs.json'), 'utf8')).jobs ?? []
} catch {}
check(deadSaved.find((row) => row.runId === 'anima-99999')?.running === false,
  '死 PID 的 running:false 已回写 jobs.json')

const aliveDir = path.join(home, '.animasl-alive')
writeJobs(aliveDir, [{
  runId: 'anima-100000', stage: 'text', dataset: null, command: 'x', argv: [],
  startedAt: new Date().toISOString(), pid: process.pid, running: true, ok: null,
  exitCode: null, seconds: 0, cancelled: false, error: '', progress: null,
}])
hydrateJobs({ config: () => ({ ...runtime.config(), runtimeDir: aliveDir }) })
const alive = lookup('anima-100000')
check(alive && alive.running === true && typeof alive.cancel === 'function',
  '重启恢复：活 PID 继续 running 且可取消')

// cancelOnAbort:false：轮询被中止只停止等待，不杀后台进程
const detachedLike = start(runtime, [worker, 'long'], { python: process.execPath, timeoutMs: 60000 })
await sleep(300)
const snapshotStarted = Date.now()
const snapshot = await collect(runtime, detachedLike, { waitMs: 0, tail: 5 })
check(snapshot.running === true && Date.now() - snapshotStarted < 1000,
  'waitMs:0 立即返回运行中快照，不再额外阻塞 5 秒')
const controller = new AbortController()
const poll = collect(runtime, detachedLike, {
  waitMs: 5000, tail: 5, signal: controller.signal, cancelOnAbort: false,
})
const abortStarted = Date.now()
setTimeout(() => controller.abort(), 100)
const pollResult = await poll
check(pollResult.running === true && isPidAlive(detachedLike.pid)
  && Date.now() - abortStarted < 1000,
  'cancelOnAbort:false 中止立即结束等待且不杀后台进程')
detachedLike.cancel?.()
await detachedLike.done

rmSync(home, { recursive: true, force: true })
console.log(errors.length === 0
  ? '\n[jobs-offline] ALL OK'
  : `\n[jobs-offline] ${errors.length} 项失败:\n- ${errors.join('\n- ')}`)
process.exit(errors.length === 0 ? 0 : 1)
