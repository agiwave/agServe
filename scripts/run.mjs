#!/usr/bin/env node
// agServe 服务统一启动入口（交互 / 非交互）
//
// 默认（无参数）进入交互菜单：查看状态 → 选择配置 → 停旧服务 → 启动新服务 → 等就绪。
// 也可非交互直接指定配置：
//   node scripts/run.mjs qwen4          # Qwen4 hip:0（dflash2 + mmproj）
//   node scripts/run.mjs qwen4-mtp      # Qwen4 hip:0（MTP + mmproj）
//   node scripts/run.mjs qwen2          # Qwen2.5-0.5B CPU（基础文本）
//   node scripts/run.mjs --config my.json
//   node scripts/run.mjs --status       # 查看当前服务状态
//   node scripts/run.mjs --stop         # 停止服务
//   node scripts/run.mjs --restart [key]
//   node scripts/run.mjs --logs [N]     # 查看日志末尾 N 行（默认 80）
//   node scripts/run.mjs --list         # 列出内置配置
//   node scripts/run.mjs --foreground qwen4   # 前台运行（Ctrl+C 停止）
//
// 常用选项：
//   --port N        覆盖监听端口（也可用环境变量 AGSERVE_PORT）
//   --host ADDR     覆盖监听地址
//   --timeout S     等待就绪超时秒数（默认 300）
//   --no-systemd    不使用 systemd-run，直接后台进程 + PID 文件
//   -- <args...>    追加透传给 agserve-server 的参数
//
// 配置文件位于 scripts/configs/*.json（字段见仓库内预设），
// 服务最终经 systemd-run --user 派发为独立瞬态单元 agserve.service（崩溃自动重启），
// 不可用时回退为 detached 后台进程，日志写入 logs/agserve.log。

import fs from 'node:fs'
import path from 'node:path'
import net from 'node:net'
import http from 'node:http'
import readline from 'node:readline/promises'
import { spawn, spawnSync } from 'node:child_process'
import { fileURLToPath } from 'node:url'

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')
const BIN = process.env.AGSERVE_SERVER_BIN || path.join(ROOT, 'build', 'bin', 'agserve-server')
const CONFIG_DIR = path.join(ROOT, 'scripts', 'configs')
const LOG_DIR = path.join(ROOT, 'logs')
const LOG_FILE = path.join(LOG_DIR, 'agserve.log')
const PID_FILE = path.join(LOG_DIR, 'agserve.pid')
const STATE_FILE = path.join(LOG_DIR, 'agserve.state.json')
const UNIT = 'agserve'

const sleep = (ms) => new Promise((r) => setTimeout(r, ms))

function ensureLogDir() {
  fs.mkdirSync(LOG_DIR, { recursive: true })
}

function logLine(text) {
  ensureLogDir()
  fs.appendFileSync(LOG_FILE, `\n[run.mjs ${new Date().toISOString()}] ${text}\n`)
}

function resolvePath(value) {
  if (!value || typeof value !== 'string') return value
  if (path.isAbsolute(value)) return value
  return path.resolve(ROOT, value)
}

function readState() {
  try {
    return JSON.parse(fs.readFileSync(STATE_FILE, 'utf8'))
  } catch {
    return null
  }
}

function writeState(state) {
  ensureLogDir()
  fs.writeFileSync(STATE_FILE, JSON.stringify(state, null, 2) + '\n')
}

function readPid() {
  try {
    const pid = Number(fs.readFileSync(PID_FILE, 'utf8').trim())
    return Number.isFinite(pid) && pid > 0 ? pid : 0
  } catch {
    return 0
  }
}

function pidAlive(pid) {
  if (!pid) return false
  try {
    process.kill(pid, 0)
    return true
  } catch {
    return false
  }
}

function portInUse(port) {
  return new Promise((resolve) => {
    const sock = net.connect({ host: '127.0.0.1', port: Number(port) })
    let done = false
    const finish = (v) => {
      if (done) return
      done = true
      sock.destroy()
      resolve(v)
    }
    sock.setTimeout(800, () => finish(false))
    sock.once('connect', () => finish(true))
    sock.once('error', () => finish(false))
  })
}

function httpGetJson(host, port, reqPath, timeoutMs = 2000) {
  const connectHost = !host || host === '0.0.0.0' || host === '::' ? '127.0.0.1' : host
  return new Promise((resolve) => {
    let done = false
    const finish = (v) => {
      if (done) return
      done = true
      resolve(v)
    }
    const req = http.get(
      { host: connectHost, port: Number(port), path: reqPath, timeout: timeoutMs },
      (res) => {
        let body = ''
        res.setEncoding('utf8')
        res.on('data', (c) => {
          body += c
        })
        res.on('end', () => {
          let json = null
          try {
            json = JSON.parse(body)
          } catch {
            /* ignore */
          }
          finish({ ok: res.statusCode >= 200 && res.statusCode < 300, status: res.statusCode, json, body })
        })
      }
    )
    req.on('timeout', () => {
      req.destroy()
      finish({ ok: false, status: 0, json: null, body: '' })
    })
    req.on('error', () => finish({ ok: false, status: 0, json: null, body: '' }))
  })
}

function loadPresets() {
  const list = []
  if (!fs.existsSync(CONFIG_DIR)) return list
  for (const file of fs.readdirSync(CONFIG_DIR)) {
    if (!file.endsWith('.json')) continue
    const full = path.join(CONFIG_DIR, file)
    try {
      const cfg = JSON.parse(fs.readFileSync(full, 'utf8'))
      cfg._key = file.replace(/\.json$/, '')
      cfg._file = full
      if (!cfg.label) cfg.label = cfg._key
      list.push(cfg)
    } catch (e) {
      console.error(`警告：配置解析失败 ${file}: ${e.message}`)
    }
  }
  list.sort((a, b) => {
    const oa = a.order ?? 999
    const ob = b.order ?? 999
    if (oa !== ob) return oa - ob
    return a._key.localeCompare(b._key)
  })
  return list
}

function loadConfigFile(file) {
  const full = path.resolve(process.cwd(), file)
  const cfg = JSON.parse(fs.readFileSync(full, 'utf8'))
  cfg._key = cfg.key || path.basename(full).replace(/\.json$/, '')
  cfg._file = full
  if (!cfg.label) cfg.label = cfg._key
  return cfg
}

function buildCommand(cfg, opts) {
  if (!cfg.model) throw new Error('配置缺少 model 字段')
  const host = String(opts.host || cfg.host || '127.0.0.1')
  const port = String(opts.port || process.env.AGSERVE_PORT || cfg.port || 8080)
  const args = ['--host', host, '--port', port]
  const push = (flag, value) => {
    if (value === undefined || value === null || value === '') return
    args.push(flag, String(value))
  }
  push('--model', resolvePath(cfg.model))
  push('--model-id', cfg.model_id)
  const modelDirs = cfg.models_dir
  if (Array.isArray(modelDirs)) {
    for (const d of modelDirs) push('--models-dir', resolvePath(d))
  } else {
    push('--models-dir', resolvePath(cfg.models_dir))
  }
  push('--device', cfg.device ?? cfg.devices)
  push('--placement', cfg.placement)
  push('--ple-device', cfg.ple_device)
  push('--cold-device', cfg.cold_device)
  push('--context', cfg.context ?? cfg.context_length)
  push('--kv-blocks', cfg.kv_blocks)
  push('--kv-block-size', cfg.kv_block_size)
  push('--max-sequences', cfg.max_sequences)
  push('--max-batch-tokens', cfg.max_batch_tokens)
  push('--spec', cfg.spec ?? cfg.spec_tokens)
  push('--draft', cfg.draft)
  push('--dflash2-pack', resolvePath(cfg.dflash2_pack))
  push('--draft-conf', cfg.draft_conf)
  push('--vision-mmproj', resolvePath(cfg.vision_mmproj))
  push('--rope-mode', cfg.rope_mode)
  push('--vram-budget', cfg.vram_budget)
  push('--hot-experts', cfg.hot_experts)
  push('--expert-profile', resolvePath(cfg.expert_profile))
  push('--layer-begin', cfg.layer_begin)
  push('--layer-count', cfg.layer_count)
  push('--chat-template', cfg.chat_template)
  push('--web-root', resolvePath(cfg.web_root))
  push('--max-body-bytes', cfg.max_body_bytes)
  push('--api-key', cfg.api_key ?? process.env.AGSERVE_API_KEY)
  if (cfg.verbose) args.push('--verbose')
  if (cfg.no_metrics_sampler) args.push('--no-metrics-sampler')
  if (Array.isArray(cfg.extra_args)) args.push(...cfg.extra_args.map(String))
  if (Array.isArray(opts.extra)) args.push(...opts.extra)
  const env = { ...(cfg.env && typeof cfg.env === 'object' ? cfg.env : {}) }
  return { args, host, port, env }
}

function serviceActive() {
  const r = spawnSync('systemctl', ['--user', 'is-active', `${UNIT}.service`], {
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'ignore'],
  })
  return (r.stdout || '').trim() === 'active'
}

function canUseSystemd() {
  if (process.env.AGSERVE_NO_SYSTEMD === '1') return false
  const env = spawnSync('systemctl', ['--user', 'show-environment'], { stdio: 'ignore' })
  if (env.status !== 0) return false
  const ver = spawnSync('systemd-run', ['--version'], { stdio: 'ignore' })
  return ver.status === 0
}

function stopPid(pid, signal) {
  try {
    process.kill(pid, signal)
    return true
  } catch {
    return false
  }
}

async function waitUntil(pred, timeoutMs, stepMs = 500) {
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline) {
    if (await pred()) return true
    await sleep(stepMs)
  }
  return await pred()
}

async function stopService(portHint) {
  let didSomething = false
  if (canUseSystemd()) {
    const state = systemdUnitProps().ActiveState || ''
    if (state && state !== 'inactive' && state !== 'failed') {
      console.log(`停止 ${UNIT}.service ...`)
      spawnSync('systemctl', ['--user', 'stop', `${UNIT}.service`], { stdio: 'inherit' })
      didSomething = true
      const gone = await waitUntil(() => {
        const s = systemdUnitProps().ActiveState || ''
        return s === '' || s === 'inactive' || s === 'failed'
      }, 15000, 500)
      if (!gone) {
        console.log('  SIGTERM 超时，SIGKILL')
        spawnSync('systemctl', ['--user', 'kill', '-s', 'KILL', `${UNIT}.service`], {
          stdio: 'ignore',
        })
        await sleep(1500)
      }
    }
    spawnSync('systemctl', ['--user', 'reset-failed', `${UNIT}.service`], { stdio: 'ignore' })
  }
  const pid = readPid()
  if (pid && pidAlive(pid)) {
    stopPid(pid, 'SIGTERM')
    didSomething = true
    const gone = await waitUntil(() => !pidAlive(pid), 10000, 300)
    if (!gone) {
      stopPid(pid, 'SIGKILL')
      await sleep(800)
    }
  }
  const state = readState()
  const port = Number(portHint || state?.port || 8080)
  if (await portInUse(port)) {
    // 兜底：清理同端口上不走本脚本拉起的残留 agserve-server 进程
    spawnSync('pkill', ['-f', `agserve-server.*--port ${port}`], { stdio: 'ignore' })
    didSomething = true
    await waitUntil(async () => !(await portInUse(port)), 8000, 300)
  }
  try {
    fs.rmSync(STATE_FILE, { force: true })
    fs.rmSync(PID_FILE, { force: true })
  } catch {
    /* ignore */
  }
  if (didSomething) console.log('旧服务已停止。')
  if (await portInUse(port)) {
    console.error(`警告：端口 ${port} 仍被占用`)
    return false
  }
  return true
}

function launchService(cfg, cmd, opts) {
  ensureLogDir()
  logLine(`launch: ${BIN} ${cmd.args.join(' ')}`)
  let logOffset = 0
  try {
    logOffset = fs.statSync(LOG_FILE).size
  } catch {
    /* ignore */
  }
  if (opts.foreground) {
    const child = spawn(BIN, cmd.args, {
      cwd: ROOT,
      stdio: 'inherit',
      env: { ...process.env, ...cmd.env },
    })
    return { foreground: true, child, useSystemd: false, pid: 0, logOffset }
  }
  if (!opts.noSystemd && canUseSystemd()) {
    const envArgs = []
    const passEnv = [
      'PATH',
      'HOME',
      'LD_LIBRARY_PATH',
      'ROCM_PATH',
      'HIP_VISIBLE_DEVICES',
      'CUDA_VISIBLE_DEVICES',
    ]
    for (const k of passEnv) {
      if (process.env[k]) envArgs.push(`--setenv=${k}=${process.env[k]}`)
    }
    const xdg = process.env.XDG_RUNTIME_DIR || `/run/user/${process.getuid()}`
    envArgs.push(`--setenv=XDG_RUNTIME_DIR=${xdg}`)
    for (const [k, v] of Object.entries(cmd.env)) envArgs.push(`--setenv=${k}=${v}`)
    for (const [k, v] of Object.entries(process.env)) {
      if (k.startsWith('AGSERVE_')) envArgs.push(`--setenv=${k}=${v}`)
    }
    const sargs = [
      '--user',
      `--unit=${UNIT}`,
      '--collect',
      '--property=Restart=on-failure',
      '--property=RestartSec=5',
      `--property=StandardOutput=append:${LOG_FILE}`,
      `--property=StandardError=append:${LOG_FILE}`,
      ...envArgs,
      BIN,
      ...cmd.args,
    ]
    const r = spawnSync('systemd-run', sargs, { encoding: 'utf8' })
    if (r.status === 0) {
      return { useSystemd: true, pid: 0, logOffset }
    }
    const msg = (r.stderr || r.error?.message || '').trim()
    console.log(`systemd-run 派发失败（${msg || 'unknown'}），回退后台进程模式`)
  }
  const fd = fs.openSync(LOG_FILE, 'a')
  const child = spawn(BIN, cmd.args, {
    cwd: ROOT,
    detached: true,
    stdio: ['ignore', fd, fd],
    env: { ...process.env, ...cmd.env },
  })
  child.unref()
  fs.closeSync(fd)
  fs.writeFileSync(PID_FILE, String(child.pid))
  return { useSystemd: false, pid: child.pid, logOffset }
}

function systemdUnitProps() {
  const r = spawnSync(
    'systemctl',
    [
      '--user',
      'show',
      `${UNIT}.service`,
      '--property=LoadState,ActiveState,SubState,NRestarts,MainPID,ExecMainStatus',
    ],
    { encoding: 'utf8', stdio: ['ignore', 'pipe', 'ignore'] }
  )
  const props = {}
  for (const line of (r.stdout || '').split(/\r?\n/)) {
    const i = line.indexOf('=')
    if (i > 0) props[line.slice(0, i)] = line.slice(i + 1).trim()
  }
  return props
}

// 启动等待期间判断被拉起的服务是否已经失败（避免进程已崩溃却盲等 --timeout）
function checkLaunchAlive(launched) {
  if (!launched) return { dead: false }
  if (launched.foreground) {
    if (launched.child && launched.child.exitCode !== null) {
      return { dead: true, reason: `服务进程已退出（exit=${launched.child.exitCode}）` }
    }
    return { dead: false }
  }
  if (launched.useSystemd) {
    const p = systemdUnitProps()
    const state = p.ActiveState || ''
    const sub = p.SubState || ''
    const restarts = Number(p.NRestarts || 0)
    if (p.LoadState === 'not-found') {
      return { dead: true, reason: `${UNIT}.service 单元不存在` }
    }
    if (state === 'failed') {
      const code = p.ExecMainStatus ? `, exit=${p.ExecMainStatus}` : ''
      return { dead: true, reason: `systemd 单元失败（${sub}${code}, restarts=${restarts}）` }
    }
    if (restarts >= 1) {
      return {
        dead: true,
        reason: `服务进程已崩溃（已重启 ${restarts} 次，当前 ${state}/${sub}）`,
      }
    }
    return { dead: false }
  }
  if (launched.pid) {
    if (!pidAlive(launched.pid)) {
      return { dead: true, reason: `后台进程已退出（pid=${launched.pid}）` }
    }
    return { dead: false }
  }
  return { dead: false }
}

async function waitReady(host, port, timeoutSec, launched) {
  console.log(`等待服务就绪（最长 ${timeoutSec}s，首次加载权重可能 1-3 分钟；进程异常退出会立即报错）...`)
  const deadline = Date.now() + timeoutSec * 1000
  let last = 0
  while (Date.now() < deadline) {
    const alive = checkLaunchAlive(launched)
    if (alive.dead) {
      cleanupFailedLaunch(launched)
      console.error(`服务启动失败：${alive.reason}`)
      console.error(`请检查日志：${LOG_FILE}`)
      showLogsSince(launched?.logOffset || 0, 40)
      return false
    }
    const r = await httpGetJson(host, port, '/health', 2000)
    if (r.ok && r.json && r.json.status === 'ok') {
      const models = (r.json.models || []).join(', ') || '（无模型）'
      console.log(`服务就绪：http://${host === '0.0.0.0' ? '127.0.0.1' : host}:${port}/  模型: ${models}`)
      return true
    }
    if (Date.now() - last >= 10000) {
      last = Date.now()
      console.log('  仍在加载/等待中...')
    }
    await sleep(1000)
  }
  console.error(`等待超时（${timeoutSec}s），请检查日志：${LOG_FILE}`)
  showLogs(40)
  return false
}

async function showStatus() {
  const state = readState()
  const active = canUseSystemd() && serviceActive()
  const pid = state?.pid || readPid()
  const alive = pid ? pidAlive(pid) : false
  const host = state?.host || '127.0.0.1'
  const port = Number(state?.port || process.env.AGSERVE_PORT || 8080)
  const unitState = active ? 'active' : canUseSystemd() ? 'inactive' : 'unavailable'
  console.log(`服务单元: ${UNIT}.service → ${unitState}${alive && !active ? `（后台进程 pid=${pid}）` : ''}`)
  const health = await httpGetJson(host, port, '/health', 2500)
  if (health.ok && health.json) {
    if (state) {
      console.log(`当前配置: [${state.key}] ${state.label}`)
      console.log(`配置文件: ${state.configFile || '（自定义）'}`)
    } else {
      console.log('当前配置: （非本脚本启动或状态文件缺失）')
    }
    const models = (health.json.models || []).join(', ') || '（无模型）'
    console.log(`API: http://${host === '0.0.0.0' ? '127.0.0.1' : host}:${port}/  （就绪，模型: ${models}）`)
    console.log(`日志: ${LOG_FILE}`)
    return true
  }
  if (active || alive) {
    console.log(`服务进程运行中但 API 未就绪（端口 ${port}），可能在加载权重；日志：${LOG_FILE}`)
    return false
  }
  console.log('服务未运行。')
  return false
}

function showLogs(lines = 80) {
  if (!fs.existsSync(LOG_FILE)) {
    console.log(`日志文件不存在：${LOG_FILE}`)
    return
  }
  const text = fs.readFileSync(LOG_FILE, 'utf8')
  const arr = text.split(/\r?\n/)
  console.log(arr.slice(-Math.max(1, lines)).join('\n'))
}

function showLogsSince(offset, lines = 40) {
  if (!fs.existsSync(LOG_FILE)) return
  let text = ''
  try {
    const fd = fs.openSync(LOG_FILE, 'r')
    const size = fs.fstatSync(fd).size
    const start = offset > 0 && offset < size ? offset : 0
    const buf = Buffer.alloc(size - start)
    fs.readSync(fd, buf, 0, buf.length, start)
    fs.closeSync(fd)
    text = buf.toString('utf8')
  } catch {
    return
  }
  const arr = text.split(/\r?\n/)
  console.log(arr.slice(-Math.max(1, lines)).join('\n'))
}

function cleanupFailedLaunch(launched) {
  if (!launched) return
  if (launched.useSystemd) {
    spawnSync('systemctl', ['--user', 'stop', `${UNIT}.service`], { stdio: 'ignore' })
    spawnSync('systemctl', ['--user', 'reset-failed', `${UNIT}.service`], { stdio: 'ignore' })
  } else if (launched.pid && pidAlive(launched.pid)) {
    stopPid(launched.pid, 'SIGTERM')
  }
  try {
    fs.rmSync(STATE_FILE, { force: true })
    fs.rmSync(PID_FILE, { force: true })
  } catch {
    /* ignore */
  }
}

function printPresets(presets) {
  console.log('可选配置：')
  presets.forEach((cfg, i) => {
    console.log(`  ${i + 1}. [${cfg._key}] ${cfg.label}`)
  })
}

async function pickAndRestart(cfg, opts) {
  console.log(`\n=== 选择: [${cfg._key}] ${cfg.label} ===`)
  const oldState = readState()
  await stopService(oldState?.port || cfg.port || opts.port || 8080)
  let cmd
  try {
    cmd = buildCommand(cfg, opts)
  } catch (e) {
    console.error(`配置错误：${e.message}`)
    return false
  }
  if (await portInUse(cmd.port)) {
    console.error(`端口 ${cmd.port} 仍被其他进程占用，无法启动`)
    return false
  }
  const launched = launchService(cfg, cmd, opts)
  if (opts.foreground) {
    const code = await new Promise((resolve) => {
      launched.child.once('exit', (c) => resolve(c ?? 0))
    })
    return code === 0
  }
  writeState({
    key: cfg._key,
    label: cfg.label,
    configFile: cfg._file,
    host: cmd.host,
    port: Number(cmd.port),
    args: cmd.args,
    pid: launched.pid || 0,
    useSystemd: launched.useSystemd,
    startedAt: new Date().toISOString(),
  })
  return await waitReady(cmd.host, cmd.port, opts.timeout, launched)
}

function parseSelection(input, presets) {
  const t = String(input || '').trim()
  if (!t) return null
  for (let i = 0; i < presets.length; i++) {
    if (t === presets[i]._key || t === String(i + 1)) return i
  }
  return null
}

async function interactiveMenu(presets, opts) {
  const rl = readline.createInterface({ input: process.stdin, output: process.stdout })
  try {
    while (true) {
      console.log('==========================================')
      console.log('  agServe 模型服务管理')
      console.log('==========================================')
      await showStatus()
      console.log('')
      printPresets(presets)
      console.log('  s. 查看状态')
      console.log('  x. 停止服务')
      console.log('  l. 查看日志')
      console.log('  q. 退出')
      console.log('')
      let answer
      try {
        answer = await rl.question(`选择 [1-${presets.length}/s/x/l/q]: `)
      } catch {
        return 0
      }
      const t = answer.trim().toLowerCase()
      if (t === 'q') return 0
      if (t === 's') continue
      if (t === 'x') {
        await stopService()
        continue
      }
      if (t === 'l') {
        showLogs(80)
        continue
      }
      const idx = parseSelection(t, presets)
      if (idx == null) {
        console.log('无效选择')
        continue
      }
      const ok = await pickAndRestart(presets[idx], opts)
      return ok ? 0 : 1
    }
  } finally {
    rl.close()
  }
}

function printHelp() {
  console.log(`agServe 服务启动脚本

用法：
  node scripts/run.mjs                     交互菜单
  node scripts/run.mjs <key|编号>           停止旧服务并启动指定配置
  node scripts/run.mjs --config <file>     用自定义 JSON 配置启动
  node scripts/run.mjs --restart [key]     重启（默认沿用上次配置）
  node scripts/run.mjs --status            查看服务状态
  node scripts/run.mjs --stop              停止服务
  node scripts/run.mjs --logs [N]          查看日志末尾 N 行（默认 80）
  node scripts/run.mjs --list              列出内置配置

选项：
  --port N       覆盖监听端口（默认取配置或 AGSERVE_PORT）
  --host ADDR    覆盖监听地址
  --timeout S    等待就绪超时秒数（默认 300；进程崩溃会立即失败退出）
  --foreground   前台运行（Ctrl+C 停止）
  --no-systemd   不使用 systemd-run，直接后台进程 + PID 文件
  -- <args...>   追加透传给 agserve-server 的参数

配置目录：scripts/configs/*.json
日志与状态：logs/agserve.log、logs/agserve.state.json`)
}

async function main() {
  const argv = process.argv.slice(2)
  const opts = { host: '', port: '', timeout: 300, foreground: false, noSystemd: false, extra: [] }
  let action = ''
  let target = ''
  let configFile = ''
  let logsLines = 80

  for (let i = 0; i < argv.length; i++) {
    const a = argv[i]
    if (a === '--') {
      opts.extra = argv.slice(i + 1)
      break
    }
    if (a === '-h' || a === '--help') {
      printHelp()
      return 0
    } else if (a === '--status') {
      action = 'status'
    } else if (a === '--stop') {
      action = 'stop'
    } else if (a === '--list') {
      action = 'list'
    } else if (a === '--restart') {
      action = 'restart'
      if (argv[i + 1] && !argv[i + 1].startsWith('-')) target = argv[++i]
    } else if (a === '--config') {
      if (!argv[i + 1]) {
        console.error('--config 需要文件路径')
        return 2
      }
      configFile = argv[++i]
    } else if (a === '--port') {
      opts.port = argv[++i] || ''
    } else if (a === '--host') {
      opts.host = argv[++i] || ''
    } else if (a === '--timeout') {
      opts.timeout = Number(argv[++i]) || 300
    } else if (a === '--foreground') {
      opts.foreground = true
    } else if (a === '--no-systemd') {
      opts.noSystemd = true
    } else if (a === '--logs') {
      action = 'logs'
      if (argv[i + 1] && !argv[i + 1].startsWith('-')) logsLines = Number(argv[++i]) || 80
    } else if (a.startsWith('-')) {
      console.error(`未知选项: ${a}（使用 --help 查看用法）`)
      return 2
    } else if (!target) {
      target = a
    } else {
      console.error(`多余参数: ${a}`)
      return 2
    }
  }

  if (action === 'list') {
    printPresets(loadPresets())
    return 0
  }
  if (action === 'status') {
    await showStatus()
    return 0
  }
  if (action === 'stop') {
    const ok = await stopService()
    return ok ? 0 : 1
  }
  if (action === 'logs') {
    showLogs(logsLines)
    return 0
  }

  const presets = loadPresets()
  if (action === 'restart' && !target && !configFile) {
    const state = readState()
    if (state?.key && parseSelection(state.key, presets) != null) target = state.key
    else if (state?.configFile && fs.existsSync(state.configFile)) configFile = state.configFile
  }

  let cfg = null
  if (configFile) {
    try {
      cfg = loadConfigFile(configFile)
    } catch (e) {
      console.error(`读取配置失败：${e.message}`)
      return 1
    }
  } else if (target) {
    const idx = parseSelection(target, presets)
    if (idx == null) {
      console.error(`未知配置: ${target}（可选: ${presets.map((p) => p._key).join(', ')} 或 1-${presets.length}）`)
      return 2
    }
    cfg = presets[idx]
  } else if (action === 'restart') {
    console.error('没有可重启的历史配置，请指定 key 或 --config')
    return 2
  }

  if (cfg) {
    if (!fs.existsSync(BIN)) {
      console.error(`服务端二进制不存在：${BIN}（请先构建 agserve-server）`)
      return 1
    }
    const ok = await pickAndRestart(cfg, opts)
    return ok ? 0 : 1
  }
  return await interactiveMenu(presets, opts)
}

main()
  .then((code) => {
    process.exitCode = code ?? 0
  })
  .catch((e) => {
    console.error(e?.stack || String(e))
    process.exitCode = 1
  })
