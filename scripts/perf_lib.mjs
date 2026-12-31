#!/usr/bin/env node
// Shared helpers for agServe GPU performance tools (scripts/perf_*.mjs).
// Can also be executed directly for a self-check: node scripts/perf_lib.mjs
import fs from 'node:fs';
import path from 'node:path';
import process from 'node:process';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

export const SCRIPTS_DIR = path.dirname(fileURLToPath(import.meta.url));
export const REPO_ROOT = path.resolve(SCRIPTS_DIR, '..');

export function parseArgs(argv = process.argv.slice(2)) {
  const positionals = [];
  const map = new Map();
  const getAll = (k) => map.get(k) || [];
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (!a.startsWith('--')) { positionals.push(a); continue; }
    const eq = a.indexOf('=');
    let key, val;
    if (eq >= 0) {
      key = a.slice(2, eq);
      val = a.slice(eq + 1);
    } else {
      key = a.slice(2);
      if (key.startsWith('no-')) { key = key.slice(3); val = false; }
      else if (i + 1 < argv.length && !argv[i + 1].startsWith('--')) { val = argv[++i]; }
      else val = true;
    }
    if (!map.has(key)) map.set(key, []);
    map.get(key).push(val);
  }
  return {
    raw: argv,
    positionals,
    has: (k) => map.has(k),
    opt: (k, def = undefined) => (map.has(k) ? map.get(k)[map.get(k).length - 1] : def),
    list: (k) => getAll(k).flatMap((v) => String(v).split(',').map((s) => s.trim()).filter(Boolean)),
    num: (k, def) => (map.has(k) ? Number(map.get(k)[map.get(k).length - 1]) : def),
  };
}

// If --ssh <host> is given, forward this invocation to node on the remote host
// where the repo is checked out. All perf tools are expected to run on the GPU
// machine itself unless --ssh is specified.
export function maybeSshReexec(relScriptPath, argv = process.argv.slice(2)) {
  const args = parseArgs(argv);
  const host = args.opt('ssh');
  if (!host) return false;
  const remoteRoot = String(args.opt('remote-root', '/home/bing/agServe'));
  const filtered = [];
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--ssh' || a === '--remote-root') { i++; continue; }
    if (a.startsWith('--ssh=') || a.startsWith('--remote-root=')) continue;
    filtered.push(a);
  }
  const q = (s) => "'" + String(s).replace(/'/g, "'\\''") + "'";
  const remoteCmd = `cd ${q(remoteRoot)} && node ${q(relScriptPath)} ${filtered.map(q).join(' ')}`;
  const r = spawnSync('ssh', ['-o', 'BatchMode=yes', String(host), remoteCmd], {
    stdio: 'inherit', maxBuffer: 64 * 1024 * 1024,
  });
  process.exit(r.status === null ? 1 : r.status);
}

export function whichTool(names) {
  for (const n of names) {
    if (path.isAbsolute(n) && fs.existsSync(n)) return n;
  }
  for (const n of names) {
    const r = spawnSync('bash', ['-lc', `command -v ${n}`], { encoding: 'utf8' });
    if (r.status === 0 && r.stdout.trim()) return r.stdout.trim().split('\n')[0];
  }
  return null;
}

export const TOOLS = {
  hipcc: () => whichTool(['/opt/rocm/bin/hipcc', 'hipcc']),
  rocprofv3: () => whichTool(['/opt/rocm/bin/rocprofv3', 'rocprofv3']),
  llvmObjdump: () => whichTool(['/opt/rocm/lib/llvm/bin/llvm-objdump', 'llvm-objdump']),
  llvmReadobj: () => whichTool(['/opt/rocm/lib/llvm/bin/llvm-readobj', 'llvm-readobj']),
};

export function run(cmd, args, opts = {}) {
  const r = spawnSync(cmd, args, {
    cwd: opts.cwd || undefined,
    env: opts.env ? { ...process.env, ...opts.env } : process.env,
    encoding: 'utf8',
    input: opts.input,
    timeout: opts.timeout || 30 * 60 * 1000,
    maxBuffer: opts.maxBuffer || 512 * 1024 * 1024,
  });
  const out = { status: r.status === null ? 1 : r.status, stdout: r.stdout || '', stderr: r.stderr || '', error: r.error };
  if (out.status !== 0 && !opts.allowFail) {
    const e = new Error(`Command failed (${out.status}): ${cmd} ${args.join(' ')}\n${out.stderr.slice(-4000)}\n${out.stdout.slice(-4000)}`);
    e.result = out;
    throw e;
  }
  return out;
}

export function runSh(script, opts = {}) {
  const prefix = opts.pipefail === false ? '' : 'set -eo pipefail\n';
  return run(opts.shell || '/bin/bash', ['-c', prefix + script], opts);
}

export function mean(arr) {
  if (!arr.length) return 0;
  return arr.reduce((a, b) => a + b, 0) / arr.length;
}
export function median(arr) {
  if (!arr.length) return 0;
  const s = [...arr].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}
export function minMax(arr) {
  if (!arr.length) return { min: 0, max: 0 };
  return { min: Math.min(...arr), max: Math.max(...arr) };
}

export function parseCsv(text) {
  const rows = [];
  let field = '', row = [], inQ = false;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (inQ) {
      if (c === '"') {
        if (text[i + 1] === '"') { field += '"'; i++; }
        else inQ = false;
      } else field += c;
    } else if (c === '"') inQ = true;
    else if (c === ',') { row.push(field); field = ''; }
    else if (c === '\n' || c === '\r') {
      if (c === '\r' && text[i + 1] === '\n') i++;
      row.push(field); field = '';
      if (row.length > 1 || row[0] !== '') rows.push(row);
      row = [];
    } else field += c;
  }
  if (field !== '' || row.length) { row.push(field); rows.push(row); }
  if (!rows.length) return [];
  const header = rows[0];
  return rows.slice(1).map((r) => {
    const o = {};
    for (let i = 0; i < header.length; i++) o[header[i]] = r[i] ?? '';
    return o;
  });
}

export function fmtTable(rows, cols) {
  // cols: [{ key, label, align: 'l'|'r', width }]
  const widths = cols.map((c) => c.width || Math.max(String(c.label).length, ...rows.map((r) => String(r[c.key] ?? '').length)));
  const line = (vals) => vals.map((v, i) => {
    const s = String(v ?? '');
    return cols[i].align === 'r' ? s.padStart(widths[i]) : s.padEnd(widths[i]);
  }).join('  ');
  const out = [line(cols.map((c) => c.label)), line(widths.map((w) => '-'.repeat(w)))];
  for (const r of rows) out.push(line(cols.map((c) => r[c.key])));
  return out.join('\n');
}

// Strip comments and string/char literals, preserving newlines and length.
export function maskCommentsAndStrings(code) {
  const out = code.split('');
  const n = code.length;
  let state = 'code';
  for (let i = 0; i < n; i++) {
    const c = code[i], c2 = code[i + 1];
    if (state === 'code') {
      if (c === '/' && c2 === '/') { out[i] = out[i + 1] = ' '; i++; state = 'line'; }
      else if (c === '/' && c2 === '*') { out[i] = out[i + 1] = ' '; i++; state = 'block'; }
      else if (c === '"') { out[i] = ' '; state = 'str'; }
      else if (c === "'") { out[i] = ' '; state = 'chr'; }
    } else if (state === 'line') {
      if (c === '\n') state = 'code'; else out[i] = ' ';
    } else if (state === 'block') {
      if (c === '*' && c2 === '/') { out[i] = out[i + 1] = ' '; i++; state = 'code'; }
      else if (c !== '\n') out[i] = ' ';
    } else {
      if (c === '\\') { out[i] = out[i + 1] = c === '\n' ? '\n' : ' '; if (c === '\n') out[i] = '\n'; i++; continue; }
      if ((state === 'str' && c === '"') || (state === 'chr' && c === "'")) state = 'code';
      if (c !== '\n') out[i] = ' ';
    }
  }
  return out.join('');
}

function lineOf(masked, idx) {
  let ln = 1;
  for (let i = 0; i < idx; i++) if (masked[i] === '\n') ln++;
  return ln;
}

// Extract ACE_KERNEL(name, code) block. Returns { name, code, startLine }.
export function extractAceKernel(srcText, kernelName) {
  const needle = `ACE_KERNEL(${kernelName},`;
  const idx = srcText.indexOf(needle);
  if (idx < 0) throw new Error(`ACE_KERNEL(${kernelName}, ...) not found`);
  const openParen = idx + 'ACE_KERNEL('.length - 1; // index of outer '('
  let depth = 0, endParen = -1, commaIdx = -1;
  let state = 'code';
  for (let i = openParen; i < srcText.length; i++) {
    const c = srcText[i], c2 = srcText[i + 1];
    if (state === 'code') {
      if (c === '/' && c2 === '/') { state = 'line'; i++; }
      else if (c === '/' && c2 === '*') { state = 'block'; i++; }
      else if (c === '"') state = 'str';
      else if (c === "'") state = 'chr';
      else if (c === '(') depth++;
      else if (c === ')') { depth--; if (depth === 0) { endParen = i; break; } }
      else if (c === ',' && depth === 1 && commaIdx < 0) commaIdx = i;
    } else if (state === 'line') { if (c === '\n') state = 'code'; }
    else if (state === 'block') { if (c === '*' && c2 === '/') { i++; state = 'code'; } }
    else if (state === 'str') { if (c === '\\') i++; else if (c === '"') state = 'code'; }
    else if (state === 'chr') { if (c === '\\') i++; else if (c === "'") state = 'code'; }
  }
  if (endParen < 0 || commaIdx < 0) throw new Error(`Unbalanced/malformed ACE_KERNEL(${kernelName})`);
  // code starts after the comma at depth 1 that separates name and code
  const code = srcText.slice(commaIdx + 1, endParen);
  return { name: kernelName, code, startLine: lineOf(srcText, idx) };
}

// Lint project kernel constraints. Returns array of findings.
export function lintAce(code, kernelName = '<kernel>') {
  const m = maskCommentsAndStrings(code);
  const findings = [];
  const add = (level, rule, idx, message) => findings.push({ level, rule, line: lineOf(m, idx), kernel: kernelName, message });

  // 1. Ternary operator
  for (let i = 0; i < m.length; i++) {
    if (m[i] === '?' && m[i + 1] !== '?' && m[i - 1] !== '?') {
      add('error', 'ternary', i, 'Vulkan/GLSL 转译禁用三元运算符 ?:，改用 if/else 语句');
    }
  }

  // 2. Local pointer variables (exclude function parameter lists by requiring start/;/ { /newline-ish statement boundary)
  const ptrRe = /(?:^|[;{]\s*|\n\s*)\s*((?:const\s+)?(?:unsigned\s+|signed\s+)?(?:char|short|int|long|float|double|size_t|u?int\d+_t|ACE_T2?|bool)\s*(?:const\s+)?\*+)\s*([A-Za-z_]\w*)\s*(?:=|;|\[)/gm;
  let pm;
  while ((pm = ptrRe.exec(m))) {
    const pos = pm.index + pm[0].indexOf(pm[1]);
    add('error', 'local-pointer', pos, `疑似局部指针变量声明（${pm[1].trim()} *${pm[2]}），Vulkan 转译不支持；请改为每次直接用基指针加偏移访问`);
  }

  // 3. Comma declarations inside function bodies (braceDepth >= 1, parenDepth == 0)
  // plus for-init comma declarations inside for (...). Excludes function parameter lists.
  let depth = 0, parenDepth = 0, braceDepth = 0, segStart = 0;
  const declRe = /\b(unsigned\s+int|unsigned\s+char|unsigned\s+short|unsigned\s+long|long|size_t|int|float|double|ACE_T)\s+[A-Za-z_]\w*(?:\s*=\s*[^,;{}]*)?\s*,\s*[A-Za-z_]\w*/g;
  const checkStmt = (txt, baseIdx) => {
    // Blank out contents inside parentheses (function calls, conditions) so
    // commas in argument lists are never mistaken for comma declarations.
    const chars = txt.split('');
    let pd = 0;
    for (let i = 0; i < chars.length; i++) {
      if (txt[i] === '(') { pd++; chars[i] = ' '; continue; }
      if (txt[i] === ')') { pd = Math.max(0, pd - 1); chars[i] = ' '; continue; }
      if (pd > 0 && chars[i] !== '\n') chars[i] = ' ';
    }
    const masked = chars.join('');
    let dm;
    declRe.lastIndex = 0;
    while ((dm = declRe.exec(masked))) add('error', 'comma-decl', baseIdx + dm.index, `顶层逗号变量声明「${txt.slice(dm.index, dm.index + 32).trim()}」，请拆成逐行单独声明`);
  };
  for (let i = 0; i < m.length; i++) {
    const c = m[i];
    if (c === '(') {
      if (parenDepth === 0 && /\bfor\s*$/.test(m.slice(Math.max(0, i - 5), i))) {
        // Find matching ')' of for-header to check comma declarations in init clause
        let pd = 0, j = i;
        for (; j < m.length; j++) {
          if (m[j] === '(') pd++;
          else if (m[j] === ')') { pd--; if (pd === 0) break; }
        }
        const hdr = m.slice(i + 1, j);
        const semi = hdr.indexOf(';');
        const initPart = semi >= 0 ? hdr.slice(0, semi) : hdr;
        if (/\b(int|unsigned\s+int|float|size_t)\b/.test(initPart) && initPart.includes(',')) {
          checkStmt(initPart, i + 1);
        }
      }
      parenDepth++;
    } else if (c === ')') parenDepth = Math.max(0, parenDepth - 1);
    else if (c === '{') { braceDepth++; segStart = i + 1; }
    else if (c === '}') { braceDepth = Math.max(0, braceDepth - 1); segStart = i + 1; }
    else if (c === ';' && parenDepth === 0 && braceDepth >= 1) {
      if (segStart < i) checkStmt(m.slice(segStart, i), segStart);
      segStart = i + 1;
    }
  }

  // 4. Comma at paren depth 0 inside ACE_KERNEL code body (macro argument splitter!)
  parenDepth = 0;
  for (let i = 0; i < m.length; i++) {
    if (m[i] === '(') parenDepth++;
    else if (m[i] === ')') parenDepth = Math.max(0, parenDepth - 1);
    else if (m[i] === ',' && parenDepth === 0) {
      add('error', 'kernel-macro-comma', i, 'ACE_KERNEL 宏参数体内存在圆括号外的逗号（花括号不保护宏参数），会导致宏参数解析错误');
    }
  }

  // 5. Shuffle-based reductions (project guideline: do not rely on shuffle for cross-thread reduction)
  const shRe = /\b(k_shuffle\w*|__shfl\w*|K_SHUFFLE\w*)\s*\(/g;
  let sm;
  while ((sm = shRe.exec(m))) add('warn', 'shuffle', sm.index, `使用 shuffle 原语 ${sm[1]}；跨线程归约优先用 LDS + BARRIER 以保持 wave32/wave64 可移植`);

  // 6. BARRIER inside conditional containing LID/lid (heuristic)
  const ifRe = /\bif\s*\(([^)]*\b(?:lid|LID|GID)\b[^)]*)\)\s*\{?/g;
  let im;
  while ((im = ifRe.exec(m))) {
    const after = m.slice(im.index + im[0].length, im.index + im[0].length + 400);
    const bIdx = after.indexOf('BARRIER(');
    if (bIdx >= 0 && bIdx < 200) {
      // crude brace check: if brace opened and BARRIER is before matching close
      const openBrace = im[0].endsWith('{');
      if (openBrace) {
        const closeIdx = after.indexOf('}');
        if (closeIdx > bIdx || closeIdx < 0) {
          add('warn', 'barrier-divergent?', im.index + im[0].length + bIdx, `BARRIER() 位于按线程条件 if (${im[1].trim()}) 之后约 ${bIdx} 字符内，请人工确认 barrier 对 workgroup 统一可达`);
        }
      }
    }
  }

  // 7. Local fixed arrays with non-loop-variable indices (spill risk)
  const localArrRe = /\b(?:float|int|unsigned\s+int|uint4|float4|unsigned\s+short)\s+([A-Za-z_]\w*)\s*\[(\d+)\]/g;
  const loopVars = new Set();
  const lvRe = /\bfor\s*\(\s*(?:int|unsigned\s+int)\s+([A-Za-z_]\w*)/g;
  let lvm;
  while ((lvm = lvRe.exec(m))) loopVars.add(lvm[1]);
  let am;
  while ((am = localArrRe.exec(m))) {
    const arr = am[1];
    if (['pkv', 'poq', 'pqk', 'kq'].includes(arr)) continue; // ACE_SHARED name array size pattern excluded below anyway
    const useRe = new RegExp(`(?<![\\w.])${arr}\\s*\\[([^\\]]+)\\]`, 'g');
    let um, firstDeclSeen = false;
    while ((um = useRe.exec(m))) {
      if (!firstDeclSeen) { firstDeclSeen = true; continue; } // declaration itself
      const expr = um[1].trim();
      if (/^\d+$/.test(expr)) continue; // constant index (compiler unrolls or promotes)
      const ids = expr.match(/[A-Za-z_]\w*/g) || [];
      const nonLoop = ids.filter((x) => !loopVars.has(x) && !['int', 'float'].includes(x));
      if (nonLoop.length > 0) {
        add('warn', 'dynamic-local-index?', am.index + um.index, `局部数组 ${arr}[${expr}] 使用非 for 计数器索引，可能造成 scratch 溢出（请结合 ISA/Scratch_Size 确认）`);
        break;
      }
    }
  }

  const vu = (m.match(/\bk_v(?:load|store)4u(?:_a)?\s*\(/g) || []).length;
  if (vu > 0) add('info', 'vector-index-unit', 0, `内核含 ${vu} 处 k_vload4u/k_vstore4u（含 _a）：索引单位是 uint4（16 字节，即 4 个 uint32），不是 uint32 或字节`);

  return findings;
}

// Occupancy model for GCN gfx906 (MI50) defaults: 64KB LDS/CU, 64K VGPR pool/CU,
// max 16 wave64 / 1024 threads per CU, max 4 CTAs (bounded by 16 waves / 4).
export function estimateOccupancy(cfg = {}) {
  const vgpr = cfg.vgpr || 0;
  const lds = cfg.lds || 0;
  const threads = cfg.threads || 256;
  const waveSize = cfg.waveSize || 64;
  const ldsPerCu = cfg.ldsPerCu || 65536;
  const vgprPool = cfg.vgprPool || 65536;
  const maxWavesPerCu = cfg.maxWavesPerCu || 16;
  const maxThreadsPerCu = cfg.maxThreadsPerCu || 1024;

  const wavesPerCta = Math.max(1, Math.ceil(threads / waveSize));
  const vgprAlloc = Math.ceil(vgpr / 4) * 4; // VGPR allocation granularity 4/thread on GCN5
  const vgprPerCtaWaves = vgprAlloc * waveSize * wavesPerCta;
  const wavesByVgpr = vgprAlloc > 0 ? Math.floor(vgprPool / (vgprAlloc * waveSize)) : maxWavesPerCu;
  const byThreads = Math.floor(maxThreadsPerCu / threads);
  const byWaves = Math.floor(maxWavesPerCu / wavesPerCta);
  const byLds = lds > 0 ? Math.floor(ldsPerCu / lds) : 99;
  const byVgpr = vgprAlloc > 0 ? Math.floor(wavesByVgpr / wavesPerCta) : 99;

  const ctasPerCu = Math.max(0, Math.min(byThreads, byWaves, byLds, byVgpr));
  const reasons = [];
  if (byLds === ctasPerCu) reasons.push('LDS');
  if (byVgpr === ctasPerCu) reasons.push('VGPR');
  if (byThreads === ctasPerCu) reasons.push('THREADS');
  if (byWaves === ctasPerCu) reasons.push('WAVES');
  return {
    ctasPerCu,
    wavesPerCu: ctasPerCu * wavesPerCta,
    occPct: Math.round((ctasPerCu * wavesPerCta / maxWavesPerCu) * 100),
    limiter: reasons.join('+') || 'NONE',
    byVgpr, byLds, byThreads, byWaves, wavesPerCta,
    vgprAlloc,
  };
}

// Parse llvm-readobj --notes AMDGPU metadata for a specific kernel symbol name.
export function parseAmdgpuNotes(notesText) {
  const out = {};
  // Split into kernel blocks under '- .args:' entries: find lines '    .name:           <sym>'
  const blocks = notesText.split(/\n\s+-\s+\.args:\n/);
  for (const b of blocks) {
    const nm = /\.name:\s+(\S+)/.exec(b);
    if (!nm) continue;
    const get = (key) => {
      const m = new RegExp(`\\.${key}:\\s+(-?\\d+)`).exec(b);
      return m ? Number(m[1]) : 0;
    };
    const sym = nm[1];
    out[sym] = {
      name: sym,
      vgpr: get('vgpr_count'),
      vgprSpill: get('vgpr_spill_count'),
      sgpr: get('sgpr_count'),
      sgprSpill: get('sgpr_spill_count'),
      lds: get('group_segment_fixed_size'),
      scratch: get('private_segment_fixed_size'),
      maxFlatWorkgroup: get('max_flat_workgroup_size'),
      waveSize: get('wavefront_size') || 64,
    };
  }
  return out;
}

// Summarize disassembled ISA lines (from llvm-objdump -d --no-show-raw-insn).
export function analyzeIsaText(isaText, symFilter = null) {
  const lines = isaText.split('\n');
  const kernels = [];
  let cur = null;
  for (const ln of lines) {
    const h = /^[0-9a-fA-F]+ <([^>]+)>:/.exec(ln);
    if (h) {
      if (cur && (!symFilter || cur.name.includes(symFilter))) kernels.push(cur);
      cur = { name: h[1], lines: [] };
      continue;
    }
    if (!cur) continue;
    const cIdx = ln.indexOf('//');
    let body = cIdx >= 0 ? ln.slice(0, cIdx) : ln;
    const am = /^\s*[0-9a-f]+:\s+(.*)$/.exec(body);
    if (am) body = am[1];
    body = body.trim();
    if (!body || !/^[a-z]/.test(body)) continue;
    const sp = body.search(/\s/);
    const mnem = sp < 0 ? body : body.slice(0, sp);
    const ops = sp < 0 ? '' : body.slice(sp).trim();
    cur.lines.push({ mnem, ops });
  }
  if (cur && (!symFilter || cur.name.includes(symFilter))) kernels.push(cur);

  return kernels.map((k) => {
    const c = {
      total: k.lines.length,
      dot4: 0, fmaF32: 0, ldsRead: 0, ldsRead128: 0, ldsWrite: 0, ldsWrite128: 0,
      globalLoad: 0, globalStore: 0, scratchLoad: 0, scratchStore: 0,
      waitcnt: 0, waitLgkmcnt: 0, waitVmcnt: 0, barrier: 0,
      cvt: 0, mov: 0, branch: 0,
    };
    for (const { mnem, ops } of k.lines) {
      if (/dot4/.test(mnem)) c.dot4++;
      else if (/v_(fma|fmac)_f32/.test(mnem)) c.fmaF32++;
      if (/^ds_read/.test(mnem)) { c.ldsRead++; if (/b128|x4/.test(mnem)) c.ldsRead128++; }
      if (/^ds_write/.test(mnem)) { c.ldsWrite++; if (/b128|x4/.test(mnem)) c.ldsWrite128++; }
      if (/^global_load/.test(mnem)) c.globalLoad++;
      if (/^global_store/.test(mnem)) c.globalStore++;
      if (/^scratch_load/.test(mnem)) c.scratchLoad++;
      if (/^scratch_store/.test(mnem)) c.scratchStore++;
      if (mnem === 's_waitcnt') {
        c.waitcnt++;
        if (/lgkmcnt\(/.test(ops)) c.waitLgkmcnt++;
        if (/vmcnt\(/.test(ops)) c.waitVmcnt++;
      }
      if (mnem === 's_barrier') c.barrier++;
      if (/^v_cvt_/.test(mnem)) c.cvt++;
      if (/^(v|s)_mov/.test(mnem)) c.mov++;
      if (/^s_(branch|cbranch)/.test(mnem)) c.branch++;
    }
    return { name: k.name, ...c };
  });
}

if (import.meta.url === `file://${process.argv[1]}`) {
  // Minimal self-check of parser, extractor, linter, occupancy model.
  const csv = parseCsv('a,b,c\n1,"x,y",3\n');
  if (csv.length !== 1 || csv[0].b !== 'x,y') throw new Error('parseCsv failed');
  const sample = 'ACE_KERNEL(foo,\nvoid foo(int* a, int b, int* c) {\n int a0, b0;\n float r = b ? 1.0f : 2.0f;\n int* lp = a;\n k_vstore4u_a(c, 0, 1u, 2u, 3u, 4u);\n}\n)';
  const ex = extractAceKernel(sample, 'foo');
  const f = lintAce(ex.code, 'foo');
  const rules = new Set(f.map((x) => x.rule));
  for (const req of ['ternary', 'local-pointer', 'comma-decl']) {
    if (!rules.has(req)) throw new Error('lint missing ' + req);
  }
  const occ = estimateOccupancy({ vgpr: 57, lds: 13824, threads: 256 });
  if (occ.ctasPerCu !== 4) throw new Error('occupancy expected 4 got ' + occ.ctasPerCu);
  const occ2 = estimateOccupancy({ vgpr: 128, lds: 28396, threads: 256 });
  if (occ2.ctasPerCu !== 2) throw new Error('occupancy expected 2 got ' + occ2.ctasPerCu);
  console.log('perf_lib self-check OK');
}
