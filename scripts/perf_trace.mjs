#!/usr/bin/env node
// Analyze rocprofv3 kernel-trace CSV: hotspot kernels (by name or full signature
// incl. gx/VGPR/LDS/Scratch/occupancy), chunk segmentation by anchor kernel with
// profiler idle-hole artifact detection, and GPU idle-gap report.
//
// Examples:
//   node scripts/perf_trace.mjs --trace trace/12754_kernel_trace.csv --top 30
//   node scripts/perf_trace.mjs --trace trace.csv --by-sig --top 40
//   node scripts/perf_trace.mjs --trace trace.csv --chunk-windows --anchor ags_gdn_state_step_wv --per-chunk 30
//   node scripts/perf_trace.mjs --trace trace.csv --gaps-ms 10 --top-gaps 15
import path from 'node:path';
import fs from 'node:fs';
import { parseArgs, maybeSshReexec, parseCsv, fmtTable, mean, median, run, TOOLS, estimateOccupancy } from './perf_lib.mjs';

maybeSshReexec('scripts/perf_trace.mjs');
const args = parseArgs();

function findCsvInDir(dir) {
  const files = [];
  const walk = (d) => {
    for (const e of fs.readdirSync(d, { withFileTypes: true })) {
      const f = path.join(d, e.name);
      if (e.isDirectory()) walk(f);
      else if (e.name.endsWith('_kernel_trace.csv')) files.push(f);
    }
  };
  walk(dir);
  files.sort((a, b) => fs.statSync(b).mtimeMs - fs.statSync(a).mtimeMs);
  if (!files.length) throw new Error(`No *_kernel_trace.csv under ${dir}`);
  return files[0];
}

let csvPath = args.opt('trace');
if (!csvPath && args.has('run')) {
  const cmd = args.opt('cmd', '');
  if (!cmd) throw new Error('--run requires --cmd "<command to profile>"');
  const outDir = args.opt('out-dir', `/tmp/ag_perf_trace_${Date.now()}`);
  fs.mkdirSync(outDir, { recursive: true });
  const roc = TOOLS.rocprofv3();
  console.log(`[perf_trace] rocprofv3 -> ${outDir}`);
  run(roc, ['--kernel-trace', '-f', 'csv', '-d', outDir, '--', '/bin/bash', '-c', cmd], { timeout: 2 * 3600 * 1000 });
  csvPath = findCsvInDir(outDir);
} else if (csvPath && fs.statSync(csvPath).isDirectory()) {
  csvPath = findCsvInDir(csvPath);
}
if (!csvPath) {
  console.error('Usage: node scripts/perf_trace.mjs --trace <file_or_dir> [--by-sig] [--chunk-windows] [--gaps-ms N]');
  process.exit(2);
}

const raw = parseCsv(fs.readFileSync(csvPath, 'utf8'));
const kernels = raw.filter((r) => r.Kernel_Name && r.Start_Timestamp && r.End_Timestamp).map((r) => ({
  name: r.Kernel_Name.replace(/^.*::/, '').slice(0, 120),
  fullName: r.Kernel_Name,
  start: Number(r.Start_Timestamp), // ns (or us depending on version; ratio-based logic below handles either)
  end: Number(r.End_Timestamp),
  dur: Number(r.End_Timestamp) - Number(r.Start_Timestamp),
  vgpr: Number(r.VGPR_Count || 0),
  sgpr: Number(r.SGPR_Count || 0),
  lds: Number(r.LDS_Block_Size || 0),
  scratch: Number(r.Scratch_Size || 0),
  bsz: Number(r.Workgroup_Size_X || 0) * Number(r.Workgroup_Size_Y || 1) * Number(r.Workgroup_Size_Z || 1),
  gx: Number(r.Grid_Size_X || 0) * Number(r.Grid_Size_Y || 1) * Number(r.Grid_Size_Z || 1) || Number(r.Grid_Size_X || 0),
}));
kernels.sort((a, b) => a.start - b.start);

// Detect time unit: timestamps around 1e14-1e15 with typical kernel durations ~1e5-1e6 are ns.
// rocprofv3 kernel-trace CSV timestamps are nanoseconds on this ROCm version.
// Allow override via --ts-unit us (scale=1e3) or ns (default, scale=1e6).
const scaleNs = args.opt('ts-unit', 'ns') === 'us' ? 1e3 : 1e6;
const tsMs = (t) => t / scaleNs;

const totalBusyMs = kernels.reduce((s, k) => s + k.dur, 0) / scaleNs;
const spanMs = kernels.length ? tsMs(kernels[kernels.length - 1].end - kernels[0].start) : 0;
console.log(`Trace: ${csvPath}`);
console.log(`Dispatches: ${kernels.length}, kernel-sum busy: ${totalBusyMs.toFixed(1)} ms, first-last span: ${spanMs.toFixed(1)} ms\n`);

const topN = args.num('top', 25);
const bySig = args.has('by-sig');
const groups = new Map();
for (const k of kernels) {
  const key = bySig ? `${k.name}|${k.gx}|${k.bsz}|${k.vgpr}|${k.lds}|${k.scratch}` : k.name;
  if (!groups.has(key)) groups.set(key, []);
  groups.get(key).push(k);
}
const rows = [];
for (const [key, list] of groups) {
  const sumMs = list.reduce((s, k) => s + k.dur, 0) / scaleNs;
  const first = list[0];
  const gxs = new Map();
  for (const k of list) gxs.set(k.gx, (gxs.get(k.gx) || 0) + 1);
  const gxStr = [...gxs.entries()].sort((a, b) => b[1] - a[1]).slice(0, 4).map(([g, c]) => c > 1 ? `${g}(${c})` : `${g}`).join(',');
  const maxVgpr = Math.max(...list.map((k) => k.vgpr));
  const maxLds = Math.max(...list.map((k) => k.lds));
  const maxScr = Math.max(...list.map((k) => k.scratch));
  const occ = estimateOccupancy({ vgpr: maxVgpr, lds: maxLds, threads: first.bsz, waveSize: 64 });
  rows.push({
    name: bySig ? first.name.slice(0, 36) : (first.name.length > 38 ? first.name.slice(0, 38) : first.name),
    gx: gxStr.slice(0, 22),
    cnt: list.length,
    total_ms: sumMs.toFixed(2),
    pct: ((sumMs / totalBusyMs) * 100).toFixed(1),
    avg_ms: (sumMs / list.length).toFixed(4),
    min_ms: (Math.min(...list.map((k) => k.dur)) / scaleNs).toFixed(3),
    max_ms: (Math.max(...list.map((k) => k.dur)) / scaleNs).toFixed(3),
    blk: first.bsz,
    vgpr: maxVgpr,
    ldsKB: (maxLds / 1024).toFixed(1),
    scrB: maxScr || '',
    ctaCU: `${occ.ctasPerCu}(${occ.limiter})`,
    sumMs,
  });
}
rows.sort((a, b) => b.sumMs - a.sumMs);
console.log(fmtTable(rows.slice(0, topN).map(({ sumMs, ...r }) => r), [
  { key: 'name', label: 'Kernel' },
  { key: 'gx', label: bySig ? 'GridSize' : 'GridSize(cnt)' },
  { key: 'cnt', label: 'Cnt', align: 'r' },
  { key: 'total_ms', label: 'Tot(ms)', align: 'r' },
  { key: 'pct', label: '%', align: 'r' },
  { key: 'avg_ms', label: 'Avg(ms)', align: 'r' },
  { key: 'min_ms', label: 'Min', align: 'r' },
  { key: 'max_ms', label: 'Max', align: 'r' },
  { key: 'blk', label: 'Blk', align: 'r' },
  { key: 'vgpr', label: 'VGPR', align: 'r' },
  { key: 'ldsKB', label: 'LDS(KB)', align: 'r' },
  { key: 'scrB', label: 'Scr(B)', align: 'r' },
  { key: 'ctaCU', label: 'CTA/CU(lim)' },
]));

// GPU idle gaps between consecutive kernel intervals (merge overlapping intervals first)
const mergeList = [];
for (const k of kernels) {
  if (!mergeList.length || k.start > mergeList[mergeList.length - 1].end) mergeList.push({ start: k.start, end: k.end, before: k.name, after: '' });
  else if (k.end > mergeList[mergeList.length - 1].end) mergeList[mergeList.length - 1].end = k.end;
}
const gaps = [];
for (let i = 1; i < mergeList.length; i++) {
  const g = tsMs(mergeList[i].start - mergeList[i - 1].end);
  if (g > 0) gaps.push({ gap_ms: g, prevEndMs: tsMs(mergeList[i - 1].end), afterKernel: kernels.find((k) => k.start >= mergeList[i].start && k.start < mergeList[i].start + scaleNs)?.name || '' });
}
const gapsMsThresh = args.num('gaps-ms', 20);
const bigGaps = gaps.filter((g) => g.gap_ms >= gapsMsThresh).sort((a, b) => b.gap_ms - a.gap_ms);
if (bigGaps.length) {
  const topGaps = args.num('top-gaps', 10);
  console.log(`\nGPU idle gaps >= ${gapsMsThresh} ms: count=${bigGaps.length}, sum=${bigGaps.reduce((s, g) => s + g.gap_ms, 0).toFixed(1)} ms (top ${topGaps}):`);
  console.log(fmtTable(bigGaps.slice(0, topGaps).map((g) => ({ gap: g.gap_ms.toFixed(2), at: g.prevEndMs.toFixed(1), next: g.afterKernel.slice(0, 40) })), [
    { key: 'gap', label: 'Gap(ms)', align: 'r' }, { key: 'at', label: 'At(ms)', align: 'r' }, { key: 'next', label: 'Next kernel' },
  ]));
}

// Chunk segmentation by anchor kernel runs (handles profiler holes between chunks)
if (args.has('chunk-windows') || args.has('anchor')) {
  const anchorName = args.opt('anchor', 'ags_gdn_state_step_wv');
  const anchors = kernels.filter((k) => k.fullName.includes(anchorName)).sort((a, b) => a.start - b.start);
  if (anchors.length < 2) {
    console.log(`\n[chunk-windows] Not enough anchor dispatches matching '${anchorName}' (${anchors.length})`);
  } else {
    // Natural runs: split where anchor-to-anchor gap > max(50ms, 5 * median gap)
    const aGaps = [];
    for (let i = 1; i < anchors.length; i++) aGaps.push(anchors[i].start - anchors[i - 1].start);
    const medAGap = median(aGaps);
    const splitNs = Math.max(medAGap * 5, 50 * scaleNs);
    const runs = [];
    let cur = [anchors[0]];
    for (let i = 1; i < anchors.length; i++) {
      if (anchors[i].start - anchors[i - 1].start > splitNs) { runs.push(cur); cur = []; }
      cur.push(anchors[i]);
    }
    runs.push(cur);
    let perChunk = args.num('per-chunk', 0);
    if (!perChunk) {
      const fullSizes = runs.map((r) => r.length).sort((a, b) => a - b);
      perChunk = fullSizes[Math.floor(fullSizes.length / 2)];
    }
    const maxChunks = args.num('chunks', Math.floor(anchors.length / perChunk));
    const chunks = [];
    for (let i = 0; i + perChunk <= anchors.length && chunks.length < maxChunks; i += perChunk) {
      const firstA = anchors[i];
      const lastA = anchors[i + perChunk - 1];
      const nextA = (i + perChunk < anchors.length) ? anchors[i + perChunk] : null;
      chunks.push({ firstStart: firstA.start, lastEnd: lastA.end, nextStart: nextA ? nextA.start : lastA.end });
    }
    const cRows = [];
    for (let i = 0; i < chunks.length; i++) {
      const c = chunks[i];
      const winEnd = i + 1 < chunks.length ? chunks[i + 1].firstStart : c.lastEnd;
      const inside = kernels.filter((k) => k.start < winEnd && k.end > c.firstStart);
      const busy = inside.reduce((s, k) => s + (Math.min(k.end, winEnd) - Math.max(k.start, c.firstStart)), 0) / scaleNs;
      const span = tsMs(winEnd - c.firstStart);
      const holeAfter = i + 1 < chunks.length ? tsMs(chunks[i + 1].firstStart - c.lastEnd) : 0;
      cRows.push({
        i,
        kernels: inside.length,
        busy_ms: busy.toFixed(1),
        win_ms: span.toFixed(1),
        idle_pct: span > 0 ? (((span - busy) / span) * 100).toFixed(1) : '0',
        hole_ms: holeAfter.toFixed(1),
      });
    }
    console.log(`\nChunk windows by anchor '${anchorName}' (per-chunk=${perChunk}, runs detected=${runs.length}, median anchor interval=${tsMs(medAGap).toFixed(2)} ms):`);
    console.log(fmtTable(cRows, [
      { key: 'i', label: 'Chunk', align: 'r' }, { key: 'kernels', label: 'Kernels', align: 'r' },
      { key: 'busy_ms', label: 'Busy(ms)', align: 'r' }, { key: 'win_ms', label: 'Win(ms)', align: 'r' },
      { key: 'idle_pct', label: 'Idle%', align: 'r' }, { key: 'hole_ms', label: 'LastK->Next1st(ms)', align: 'r' },
    ]));
    const skipC = args.num('skip-chunks', 0);
    const minBusy = args.num('min-busy-ms', 0);
    const fullChunks = cRows.filter((r, idx) => idx >= skipC && Number(r.busy_ms) >= minBusy).slice(0, 8);
    const meanBusy = mean(fullChunks.map((r) => Number(r.busy_ms)));
    const meanWin = mean(fullChunks.map((r) => Number(r.win_ms)));
    const meanHole = mean(cRows.slice(0, -1).map((r) => Number(r.hole_ms)).filter((x) => Number.isFinite(x)));
    console.log(`Mean busy/chunk = ${meanBusy.toFixed(1)} ms -> x8 (8k) busy estimate = ${(meanBusy * 8).toFixed(0)} ms; mean window = ${meanWin.toFixed(1)} ms -> x8 = ${(meanWin * 8).toFixed(0)} ms`);
    if (meanHole > meanWin * 0.2) {
      console.log(`WARNING: adjacent anchor-run tail->next-head holes average ${meanHole.toFixed(0)} ms. If holes sit BEFORE embedding/lookup and vanish without rocprofv3, they are profiler serialization artifacts; compare with plain q4_bench wall_s/prefill_s and use Busy(ms), not window span.`);
    }
  }
}
