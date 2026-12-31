#!/usr/bin/env node
// Kernel ISA & resource inspector for agCompute HIP kernels.
//
// It uses ACE_DUMP_HIP_SRC=<dir> output (exact hipRTC source with __launch_bounds__
// already injected) and compiles offline with hipcc using hipRTC-equivalent flags
// (plus -include hip/hip_runtime.h and --save-temps to get the gfx906 device ELF
// *.gfx906*.lto.o and assembly .lto.s). Then reads AMD metadata via llvm-readobj
// and disassembly via llvm-objdump.
//
// Examples:
//   # 1. Dump HIP sources once during benchmark/verify:
//   #    ACE_DUMP_HIP_SRC=/tmp/hip_dump ./q4_bench ...
//   # 2. Inspect all or selected kernels:
//   node scripts/perf_isa.mjs --dump-dir /tmp/hip_dump --kernel ags_moe_gu_q4k_pk,ags_linear_q8_0_tiled4
//   node scripts/perf_isa.mjs --dump-dir /tmp/hip_dump --top 20
//   # 3. Show hottest loop bodies of a kernel with instruction-mix breakdown:
//   node scripts/perf_isa.mjs --dump-dir /tmp/hip_dump --kernel ags_moe_gu_q4k_pk --loops 3
//   # 4. Cross-check against runtime rocprofv3 trace metadata:
//   node scripts/perf_isa.mjs --dump-dir /tmp/hip_dump --trace trace/12754_kernel_trace.csv
import fs from 'node:fs';
import path from 'node:path';
import { parseArgs, maybeSshReexec, fmtTable, run, parseCsv, TOOLS, parseAmdgpuNotes, estimateOccupancy, analyzeIsaText } from './perf_lib.mjs';

maybeSshReexec('scripts/perf_isa.mjs');
const args = parseArgs();
const hipcc = TOOLS.hipcc();
const llvmObjdump = TOOLS.llvmObjdump();
const llvmReadobj = TOOLS.llvmReadobj();
if (!hipcc || !llvmObjdump || !llvmReadobj) throw new Error('Missing hipcc/llvm-objdump/llvm-readobj in /opt/rocm');

function findDeviceObj(buildDir) {
  const files = fs.readdirSync(buildDir);
  // Prefer *.gfx906.img.lto.o (true ELF64 amdgcn object produced by --save-temps)
  const cands = files.filter((f) => /gfx906.*\.lto\.o$/.test(f) || (/gfx906/.test(f) && f.endsWith('.o') && !f.includes('hipfb'))).sort();
  for (const f of cands) {
    const p = path.join(buildDir, f);
    const chk = run(llvmReadobj, ['--notes', p], { allowFail: true });
    if (chk.status === 0 && chk.stdout.includes('amdhsa.kernels')) {
      return { obj: p, asm: fs.existsSync(p.replace(/\.o$/, '.s')) ? p.replace(/\.o$/, '.s') : null };
    }
  }
  // Fallback: compile device-only asm directly via -S with offload-arch
  return null;
}

function offlineCompile(srcHip, outDir, extraFlags = []) {
  fs.mkdirSync(outDir, { recursive: true });
  const base = path.basename(srcHip, '.hip');
  const work = path.join(outDir, base);
  fs.mkdirSync(work, { recursive: true });
  const localCopy = path.join(work, `${base}.hip`);
  let txt = fs.readFileSync(srcHip, 'utf8');
  if (!txt.includes('<hip/hip_runtime.h>')) txt = '#include <hip/hip_runtime.h>\n' + txt;
  fs.writeFileSync(localCopy, txt);
  const flags = [
    '-O3', '--std=c++17', '--offload-arch=gfx906', '-I/opt/rocm/include',
    '-D__HIP_PLATFORM_AMD__=1', '-DACE_DEVICE_MAX_SHARED_MEMORY=65536',
    '-DACE_DEVICE_MAX_SHARED_MEMORY_PER_CU=65536', '-DACE_DEVICE_MAX_THREADS=1024',
    '-DACE_DEVICE_COMPUTE_UNITS=60', '-DACE_DEVICE_WARP_SIZE=64',
    '-w', ...extraFlags, '--save-temps', '-c', localCopy, '-o', path.join(work, `${base}.o`),
  ];
  const r = run(hipcc, flags, { cwd: work, allowFail: true, timeout: 600000 });
  if (r.status !== 0) {
    const logPath = path.join(work, 'compile.log');
    fs.writeFileSync(logPath, r.stderr + '\n' + r.stdout);
    return { ok: false, error: r.stderr.slice(-1500) || r.stdout.slice(-1500), log: logPath };
  }
  const found = findDeviceObj(work);
  if (!found) return { ok: false, error: 'Device ELF not found after compile (see --save-temps files)', log: work };
  return { ok: true, ...found, work, base };
}

function analyzeObj(objPath, symFilter = null) {
  const notes = run(llvmReadobj, ['--notes', objPath]).stdout;
  const meta = parseAmdgpuNotes(notes);
  const isa = run(llvmObjdump, ['-d', '--no-show-raw-insn', objPath]).stdout;
  const stats = analyzeIsaText(isa, symFilter);
  const rows = [];
  for (const [sym, m] of Object.entries(meta)) {
    if (symFilter && !sym.includes(symFilter) && symFilter.length > 0) {
      // keep kernel even if mangled name differs only when exact match requested; skip unrelated
      if (!sym.includes(symFilter)) continue;
    }
    const st = stats.find((s) => s.name === sym || sym.endsWith(s.name)) || stats[0] || {};
    const occ = estimateOccupancy({ vgpr: m.vgpr, lds: m.lds, threads: m.maxFlatWorkgroup || 256, waveSize: m.waveSize });
    rows.push({ ...m, isa: st, occ });
  }
  return { rows, isa };
}

function parseIsaLine(ln) {
  // Support two llvm-objdump formats:
  //  A) "  20:  s_waitcnt lgkmcnt(0)          // 000000000020: BF8CC07F"
  //  B) "\ts_waitcnt lgkmcnt(0)                 // 000000000020: BF8CC07F"
  const cIdx = ln.indexOf('//');
  let addr = -1, body = ln;
  if (cIdx >= 0) {
    const cm = /\/\/\s*([0-9a-fA-F]+):/i.exec(ln.slice(cIdx));
    if (cm) { addr = parseInt(cm[1], 16); body = ln.slice(0, cIdx); }
  }
  const am = /^\s*([0-9a-fA-F]+):\s+(.*)$/.exec(body);
  if (am) { addr = parseInt(am[1], 16); body = am[2]; }
  body = body.trim();
  if (addr < 0 || !body) return null;
  const sp = body.search(/\s/);
  const mnem = sp < 0 ? body : body.slice(0, sp);
  const ops = sp < 0 ? '' : body.slice(sp).trim();
  if (!/^[a-z]/.test(mnem)) return null;
  let target = -1, imm = null;
  if (/^s_(branch|cbranch)/.test(mnem)) {
    if (cIdx >= 0) {
      const tgm = /<[^>]*\+0x([0-9a-fA-F]+)>/i.exec(ln.slice(cIdx));
      if (tgm) target = parseInt(tgm[1], 16);
    }
    const im = /(-?\d+)/.exec(ops);
    if (im) imm = parseInt(im[1], 10);
  }
  return { addr, mnem, ops, target, imm };
}

function loopHotspots(isaText, symName, topLoops = 3) {
  const lines = isaText.split('\n');
  let inFn = false;
  const insts = [];
  for (const ln of lines) {
    const h = /^[0-9a-fA-F]+ <([^>]+)>:/.exec(ln);
    if (h) { inFn = h[1] === symName; continue; }
    if (!inFn) continue;
    const ins = parseIsaLine(ln);
    if (ins) insts.push(ins);
  }
  for (let i = 0; i < insts.length; i++) {
    if (insts[i].target < 0 && insts[i].imm !== null) {
      const nextA = (i + 1 < insts.length) ? insts[i + 1].addr : insts[i].addr + 4;
      insts[i].target = nextA + insts[i].imm * 4;
    }
  }
  const loops = new Map();
  for (let i = 0; i < insts.length; i++) {
    if (!/^s_(branch|cbranch)/.test(insts[i].mnem)) continue;
    const target = insts[i].target;
    if (target < 0 || target >= insts[i].addr) continue; // forward branch, not loop back-edge
    const startIdx = insts.findIndex((x) => x.addr >= target);
    if (startIdx < 0 || startIdx >= i) continue;
    const key = `${startIdx}:${i}`;
    if (loops.has(key)) continue;
    const slice = insts.slice(startIdx, i + 1);
    const c = { n: slice.length, dot4: 0, lds: 0, wait: 0, bar: 0, global: 0, scratch: 0, fma: 0 };
    for (const x of slice) {
      if (/dot4/.test(x.mnem)) c.dot4++;
      if (/^(ds_read|ds_write)/.test(x.mnem)) c.lds++;
      if (x.mnem === 's_waitcnt') c.wait++;
      if (x.mnem === 's_barrier') c.bar++;
      if (/^global_(load|store)/.test(x.mnem)) c.global++;
      if (/^scratch_/.test(x.mnem)) c.scratch++;
      if (/v_(fma|fmac)/.test(x.mnem)) c.fma++;
    }
    loops.set(key, { startIdx, endIdx: i, startAddr: insts[startIdx].addr, endAddr: insts[i].addr, ...c });
  }
  return [...loops.values()].sort((a, b) => b.n - a.n).slice(0, topLoops);
}

let traceMap = null;
if (args.has('trace')) {
  const csv = parseCsv(fs.readFileSync(args.opt('trace'), 'utf8'));
  traceMap = new Map();
  for (const r of csv) {
    const n = r.Kernel_Name || '';
    if (!traceMap.has(n)) traceMap.set(n, new Set());
    traceMap.get(n).add(`VGPR=${r.VGPR_Count} LDS=${r.LDS_Block_Size} Scr=${r.Scratch_Size} Blk=${r.Workgroup_Size_X}`);
  }
}

let entries = [];
if (args.has('obj')) {
  const spec = args.opt('obj');
  const objs = [];
  if (fs.existsSync(spec) && fs.statSync(spec).isDirectory()) {
    for (const f of fs.readdirSync(spec)) if (/gfx906.*\.lto\.o$/.test(f)) objs.push(path.join(spec, f));
  } else if (spec.includes('*')) {
    const dir = path.dirname(spec);
    const re = new RegExp('^' + path.basename(spec).replace(/[.+?^${}()|[\]\\]/g, '\\$&').replace(/\*/g, '.*') + '$');
    for (const f of fs.readdirSync(dir)) if (re.test(f)) objs.push(path.join(dir, f));
  } else objs.push(spec);
  if (!objs.length) throw new Error('No matching device .o found for ' + spec);
  const obj = objs[0];
  const isaSave = path.join(path.dirname(obj), 'analysis.isa.txt');
  const res = analyzeObj(obj, args.opt('kernel', null));
  fs.writeFileSync(isaSave, res.isa);
  console.log('ISA written to', isaSave);
  console.log(fmtTable(res.rows.map(({ name, vgpr, vgprSpill, sgpr, lds, scratch, maxFlatWorkgroup, isa, occ }) => ({
    name: name.length > 26 ? name.slice(0, 26) : name, vgpr, spvg: vgprSpill || '', sgpr, ldsKB: (lds / 1024).toFixed(1),
    scr: scratch || '', lb: maxFlatWorkgroup, ctaCU: `${occ.ctasPerCu}(${occ.limiter})`,
    dot4: isa.dot4 || 0, dsR: isa.ldsRead || 0, dsW: isa.ldsWrite || 0, gld: isa.globalLoad || 0, wait: isa.waitcnt || 0, bar: isa.barrier || 0,
  })), [
    { key: 'name', label: 'Kernel' }, { key: 'vgpr', label: 'VGPR', align: 'r' }, { key: 'spvg', label: 'SpVG', align: 'r' },
    { key: 'sgpr', label: 'SGPR', align: 'r' }, { key: 'ldsKB', label: 'LDS(KB)', align: 'r' }, { key: 'scr', label: 'Scr(B)', align: 'r' },
    { key: 'lb', label: 'LB', align: 'r' }, { key: 'ctaCU', label: 'CTA/CU(lim)' },
    { key: 'dot4', label: 'dot4', align: 'r' }, { key: 'dsR', label: 'dsR', align: 'r' }, { key: 'dsW', label: 'dsW', align: 'r' },
    { key: 'gld', label: 'gld', align: 'r' }, { key: 'wait', label: 'wait', align: 'r' }, { key: 'bar', label: 'bar', align: 'r' },
  ]));
  if (args.has('loops')) for (const r of res.rows) printLoops(res.isa, r.name, args.num('loops', 3));
  process.exit(0);
}

const dumpDir = args.opt('dump-dir');
if (!dumpDir) {
  console.error('Usage: node scripts/perf_isa.mjs --dump-dir <ACE_DUMP_HIP_SRC dir> [--kernel a,b] [--loops N] [--trace csv]');
  process.exit(2);
}
const files = fs.readdirSync(dumpDir).filter((f) => f.endsWith('.hip')).sort();
const wanted = args.list('kernel');
const selected = wanted.length ? files.filter((f) => wanted.some((w) => path.basename(f, '.hip') === w || path.basename(f, '.hip').includes(w))) : files;
const outDir = args.opt('out-dir', '/tmp/ag_perf_isa');
const extraFlags = args.has('extra-flags') ? args.opt('extra-flags').split(/\s+/).filter(Boolean) : [];

const summary = [];
for (const f of selected) {
  const full = path.join(dumpDir, f);
  const base = path.basename(f, '.hip');
  const comp = offlineCompile(full, outDir, extraFlags);
  if (!comp.ok) {
    console.error(`[FAIL] ${base}: ${comp.error}\n  log: ${comp.log}`);
    continue;
  }
  const res = analyzeObj(comp.obj);
  // Write full ISA text alongside for easy inspection
  const isaFile = path.join(comp.work, `${base}.isa.txt`);
  fs.writeFileSync(isaFile, res.isa);
  for (const r of res.rows) {
    summary.push({ base, r, work: comp.work, isaFile });
  }
}

const occWarnOnly = args.has('spills');
const sorted = summary.sort((a, b) => (b.r.lds + b.r.vgpr * 100) - (a.r.lds + a.r.vgpr * 100));
console.log(fmtTable(sorted.filter((s) => !occWarnOnly || s.r.scratch > 0 || s.r.vgprSpill > 0).map(({ base, r }) => ({
  name: base.slice(0, 32),
  vgpr: r.vgpr,
  spillVG: r.vgprSpill || '',
  sgpr: r.sgpr,
  ldsKB: (r.lds / 1024).toFixed(1),
  scrB: r.scratch || '',
  lb: r.maxFlatWorkgroup,
  ctaCU: `${r.occ.ctasPerCu}(${r.occ.limiter})`,
  dot4: r.isa.dot4 || 0,
  ldsR: r.isa.ldsRead || 0,
  ldsW: r.isa.ldsWrite || 0,
  gld: r.isa.globalLoad || 0,
  wait: r.isa.waitcnt || 0,
  bar: r.isa.barrier || 0,
})), [
  { key: 'name', label: 'Kernel' }, { key: 'vgpr', label: 'VGPR', align: 'r' }, { key: 'spillVG', label: 'SpVG', align: 'r' },
  { key: 'sgpr', label: 'SGPR', align: 'r' }, { key: 'ldsKB', label: 'LDS(KB)', align: 'r' }, { key: 'scrB', label: 'Scr(B)', align: 'r' },
  { key: 'lb', label: 'LB', align: 'r' }, { key: 'ctaCU', label: 'CTA/CU(lim)' },
  { key: 'dot4', label: 'dot4', align: 'r' }, { key: 'ldsR', label: 'dsR', align: 'r' }, { key: 'ldsW', label: 'dsW', align: 'r' },
  { key: 'gld', label: 'gld', align: 'r' }, { key: 'wait', label: 'wait', align: 'r' }, { key: 'bar', label: 'bar', align: 'r' },
]));
console.log(`\nISA files & build artifacts saved under ${outDir}/<kernel>/`);

if (traceMap && sorted.length) {
  console.log('\nCross-check vs trace (trace rows show distinct runtime signatures; mismatch usually means launch block size differs from last dumped __launch_bounds__):');
  for (const { base, r } of sorted.slice(0, 30)) {
    const key = [...traceMap.keys()].find((k) => k === base || k.endsWith('::' + base));
    if (key) console.log(`  ${base}: offline VGPR=${r.vgpr} LDS=${r.lds} Scr=${r.scratch} LB=${r.maxFlatWorkgroup} | trace: ${[...traceMap.get(key)].slice(0, 3).join(' ; ')}`);
  }
}

if (args.has('loops')) {
  for (const { r, isaFile } of sorted) {
    printLoops(fs.readFileSync(isaFile, 'utf8'), r.name, args.num('loops', 3));
  }
}

function printLoops(isaText, symName, nLoops) {
  const loops = loopHotspots(isaText, symName, nLoops);
  if (!loops.length) return;
  console.log(`\nLoop bodies in ${symName} (top ${loops.length} by static instruction count):`);
  console.log(fmtTable(loops.map((l) => ({
    range: `0x${l.startAddr.toString(16)}..0x${l.endAddr.toString(16)}`,
    insts: l.n, dot4: l.dot4, fma: l.fma, lds: l.lds, gld_st: l.global, wait: l.wait, bar: l.bar, scr: l.scratch,
  })), [
    { key: 'range', label: 'PC range' }, { key: 'insts', label: 'Insts', align: 'r' }, { key: 'dot4', label: 'dot4', align: 'r' },
    { key: 'fma', label: 'FMA', align: 'r' }, { key: 'lds', label: 'LDS', align: 'r' }, { key: 'gld_st', label: 'Global', align: 'r' },
    { key: 'wait', label: 'waitcnt', align: 'r' }, { key: 'bar', label: 'barrier', align: 'r' }, { key: 'scr', label: 'scratch', align: 'r' },
  ]));
}

function printKernelResult(r, obj, args2, tm) {
  console.log(`${r.name}: VGPR=${r.vgpr} (spillVGPR=${r.vgprSpill}) SGPR=${r.sgpr} (spillSGPR=${r.sgprSpill}) LDS=${r.lds}B Scratch=${r.scratch}B LB=${r.maxFlatWorkgroup} wave=${r.waveSize}`);
  console.log(`  occupancy: ${r.occ.ctasPerCu} CTA/CU (${r.occ.wavesPerCu}/16 waves, ${r.occ.occPct}%), limiter=${r.occ.limiter} [byVGPR=${r.occ.byVgpr}, byLDS=${r.occ.byLds}, byThreads=${r.occ.byThreads}]`);
}
