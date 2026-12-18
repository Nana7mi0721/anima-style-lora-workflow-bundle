/**
 * 长任务进度与运行记录持久化。
 *
 * 为什么要单独一层：`lib/run.js` 的 RUNS Map 只在进程内存里，DSH 重启后
 * detach 的后台任务就"失联"了。这里把子进程的 PID、阶段、进度写进
 * `<runtimeDir>/jobs.json`，下次宿主起来还能按 PID 判断任务是否还活着。
 *
 * 进度协议：Python 长阶段往 **stderr** 写一行
 *   @@PROGRESS {"done": 42, "total": 200, "msg": "detect"}
 * stdout 始终留给机器可读的命令结果。解析失败一律当普通日志，不抛错。
 */

import { existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from 'node:fs'
import { spawn } from 'node:child_process'
import path from 'node:path'

export const PROGRESS_PREFIX = '@@PROGRESS '
const JOBS_VERSION = 1
const MAX_JOBS = 30

/** 把一行 stderr 解析成进度对象；不是进度行 / 格式不对返回 null。 */
export function parseProgress(line, elapsedSeconds) {
  if (typeof line !== 'string' || !line.startsWith(PROGRESS_PREFIX)) return null
  let data
  try {
    data = JSON.parse(line.slice(PROGRESS_PREFIX.length))
  } catch {
    return null
  }
  if (!data || typeof data !== 'object') return null
  const done = Number(data.done)
  const total = Number(data.total)
  if (!Number.isFinite(done) || !Number.isFinite(total) || done < 0 || total < 0) return null
  let percent = Number(data.percent)
  if (!Number.isFinite(percent)) percent = total > 0 ? (done / total) * 100 : 100
  percent = Math.max(0, Math.min(100, Math.round(percent * 10) / 10))
  let etaSeconds = Number(data.etaSeconds)
  if (!Number.isFinite(etaSeconds) && elapsedSeconds > 0 && done > 0 && total > done) {
    etaSeconds = ((elapsedSeconds / done) * (total - done))
  }
  const phase = data.msg ?? data.phase
  const progress = {
    done: Math.round(done),
    total: Math.round(total),
    percent,
    updatedAt: new Date().toISOString(),
  }
  if (Number.isFinite(etaSeconds) && etaSeconds >= 0) {
    progress.etaSeconds = Math.round(etaSeconds * 10) / 10
  }
  if (phase !== undefined && phase !== null && String(phase).length > 0) {
    progress.phase = String(phase).slice(0, 80)
  }
  return progress
}

export function jobsFile(runtimeDir) {
  return path.join(String(runtimeDir), 'jobs.json')
}

/** 读 jobs.json。任何损坏都当"没有记录"，不能因为一个坏文件让插件起不来。 */
export function loadJobs(runtimeDir) {
  const file = jobsFile(runtimeDir)
  if (!existsSync(file)) return []
  try {
    const data = JSON.parse(readFileSync(file, 'utf8'))
    const rows = Array.isArray(data) ? data : Array.isArray(data?.jobs) ? data.jobs : []
    return rows.filter((row) => row && typeof row.runId === 'string')
  } catch {
    return []
  }
}

/** 原子写 jobs.json（临时文件 + rename，避免半截 JSON）。 */
export function saveJobs(runtimeDir, entries) {
  const file = jobsFile(runtimeDir)
  const rows = entries
    .filter((entry) => entry && typeof entry.runId === 'string' && entry.pid)
    .slice(-MAX_JOBS)
    .map((entry) => ({
      runId: entry.runId,
      stage: entry.stage ?? null,
      dataset: entry.dataset ?? null,
      command: entry.command ?? '',
      argv: Array.isArray(entry.argv) ? entry.argv : [],
      startedAt: entry.startedAt ?? null,
      pid: entry.pid,
      running: entry.running === true,
      ok: entry.ok === true ? true : entry.ok === false ? false : null,
      exitCode: entry.exitCode !== null && entry.exitCode !== undefined
        && Number.isFinite(Number(entry.exitCode)) ? Number(entry.exitCode) : null,
      seconds: Number.isFinite(Number(entry.seconds)) ? Number(entry.seconds) : 0,
      cancelled: entry.cancelled === true,
      error: entry.error ? String(entry.error).slice(0, 400) : '',
      progress: entry.progress ?? null,
    }))
  try {
    mkdirSync(path.dirname(file), { recursive: true })
    const tmp = `${file}.${process.pid}.tmp`
    writeFileSync(tmp, JSON.stringify({ version: JOBS_VERSION, updatedAt: new Date().toISOString(), jobs: rows }, null, 2), 'utf8')
    renameSync(tmp, file)
  } catch {
    // 运行记录写不进去不影响阶段本身（只读盘、权限不足、tmp 被占…）
  }
}

/** PID 是否还活着。Windows 上无权限的进程返回 EPERM —— 那也是活着。 */
export function isPidAlive(pid) {
  const value = Number(pid)
  if (!Number.isInteger(value) || value <= 0) return false
  try {
    process.kill(value, 0)
    return true
  } catch (error) {
    return error?.code === 'EPERM'
  }
}

/**
 * 杀掉整棵进程树。Windows 上 child.kill() 只结束直接子进程，
 * text 阶段还会再拉 ML 子进程，必须用 taskkill /T。
 */
export function killTree(pid) {
  const value = Number(pid)
  if (!Number.isInteger(value) || value <= 0) return false
  if (process.platform === 'win32') {
    try {
      const child = spawn('taskkill', ['/pid', String(value), '/T', '/F'], {
        windowsHide: true,
        stdio: 'ignore',
      })
      child.on('error', () => {})
      child.unref()
      return true
    } catch {
      return false
    }
  }
  let sent = false
  try {
    process.kill(-value, 'SIGTERM')
    sent = true
  } catch {
    try {
      process.kill(value, 'SIGTERM')
      sent = true
    } catch {
      return false
    }
  }
  // 给子进程 3 秒处理 SIGTERM；仍在就 SIGKILL 整组。
  const timer = setTimeout(() => {
    try { process.kill(-value, 'SIGKILL') } catch {
      try { process.kill(value, 'SIGKILL') } catch {}
    }
  }, 3000)
  timer.unref?.()
  return sent
}

/** 轮询 PID，进程消失时回调一次；返回停止函数。定时器 unref，不会钉住宿主退出。 */
export function watchPid(pid, intervalMs, onDead) {
  let stopped = false
  const timer = setInterval(() => {
    if (stopped) return
    if (isPidAlive(pid)) return
    stopped = true
    clearInterval(timer)
    try {
      onDead()
    } catch {}
  }, Math.max(1000, Number(intervalMs) || 5000))
  timer.unref?.()
  return () => {
    stopped = true
    clearInterval(timer)
  }
}
