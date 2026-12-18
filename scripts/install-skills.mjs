#!/usr/bin/env node
/**
 * 把随包的 skills/ 挂到 DSH 的技能目录，供 cordis.patch.yml 的
 * customSkillDirs 读取。优先建目录链接（Windows 用 junction），失败则复制。
 *
 *   node scripts/install-skills.mjs            # 安装/更新
 *   node scripts/install-skills.mjs --remove   # 只删本脚本装的那一份
 *
 * 目标目录：$ANIMASL_SKILLS_DIR，缺省为
 *   $DSH_HOME/skills-anima-lora（未设 DSH_HOME 时 ~/.dsh/skills-anima-lora）。
 */
import { cp, lstat, mkdir, readFile, readlink, rm, symlink, unlink, writeFile } from 'node:fs/promises'
import { homedir } from 'node:os'
import { dirname, join, parse, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const SOURCE = join(ROOT, 'skills')
const REMOVE = process.argv.includes('--remove')
const dshHome = process.env.DSH_HOME || join(homedir(), '.dsh')
const target = resolve(process.env.ANIMASL_SKILLS_DIR || join(dshHome, 'skills-anima-lora'))
const sidecar = `${target}.installed.json`

function fail(message) {
  console.error(`[install-skills] ${message}`)
  process.exitCode = 1
}

async function readInstalled() {
  try {
    return JSON.parse(await readFile(sidecar, 'utf8'))
  } catch {
    return undefined
  }
}

async function exists(path) {
  try {
    await lstat(path)
    return true
  } catch {
    return false
  }
}

async function isLink(path) {
  try {
    return (await lstat(path)).isSymbolicLink()
  } catch {
    return false
  }
}

/** 只允许清理明显在 DSH home / 显式目标下的路径，拒绝删到盘根或用户 home。 */
function assertSafeTarget() {
  const normalized = target.replace(/[\\/]+$/, '')
  // path.parse(target).root 在 Windows 大小写不敏感；不能用 resolve(target, '..')
  // （那是父目录，盘符根反而拦不住）。
  const root = parse(target).root.replace(/[\\/]+$/, '')
  if (!normalized || normalized.toLowerCase() === root.toLowerCase()
      || normalized.toLowerCase() === resolve(homedir()).toLowerCase()) {
    fail(`拒绝操作不安全的目录：${target}`)
    return false
  }
  return true
}

/** Windows junction 的 readlink 会带 \\?\ 前缀，比较前统一剥掉。 */
function cleanLinkTarget(value) {
  return String(value || '').replace(/^\\\\\?\\/, '')
}

const installed = await readInstalled()

if (REMOVE) {
  if (!installed) {
    console.log(`[install-skills] 没有安装记录，跳过：${target}`)
    process.exit(0)
  }
  if (!assertSafeTarget()) process.exit(1)
  try {
    if (installed.mode === 'symlink' || (await isLink(target))) {
      await unlink(target)
    } else if (installed.mode === 'copy') {
      await rm(target, { recursive: true, force: true })
    } else {
      fail(`未知安装方式：${installed.mode}`)
      process.exit(1)
    }
    await rm(sidecar, { force: true })
    console.log(`[install-skills] 已移除：${target}`)
  } catch (error) {
    fail(String(error?.message ?? error))
  }
  process.exit(process.exitCode ?? 0)
}

if (!(await exists(SOURCE))) fail(`找不到随包 skills：${SOURCE}`)
else {
  if (!assertSafeTarget()) process.exit(1)
  if (await exists(target)) {
    if (!installed) {
      fail(`目标已存在且不是本脚本安装的：${target}\n  先手动移走它，或设置 ANIMASL_SKILLS_DIR 指向别处。`)
      process.exit(1)
    }
    if (installed.mode === 'symlink' || (await isLink(target))) {
      const current = await readlink(target).catch(() => '')
      if (resolve(cleanLinkTarget(current)) === resolve(SOURCE)) {
        console.log(`[install-skills] 已是最新链接：${target} -> ${SOURCE}`)
        process.exit(0)
      }
      await unlink(target)
    } else {
      await rm(target, { recursive: true, force: true })
    }
  }

  await mkdir(dirname(target), { recursive: true })
  let mode = 'symlink'
  try {
    await symlink(SOURCE, target, process.platform === 'win32' ? 'junction' : 'dir')
  } catch (error) {
    mode = 'copy'
    console.warn(`[install-skills] 链接失败，改为复制：${String(error?.message ?? error)}`)
    await cp(SOURCE, target, { recursive: true })
  }
  await writeFile(
    sidecar,
    `${JSON.stringify({ mode, source: SOURCE, target, installedAt: new Date().toISOString() }, null, 2)}\n`,
    'utf8',
  )
  console.log(`[install-skills] ${mode === 'symlink' ? '已链接' : '已复制'}：${target} <- ${SOURCE}`)
  console.log('[install-skills] 重启 DSH 会话后生效（skill 目录由 skill-filesystem 监听自动刷新）。')
}
