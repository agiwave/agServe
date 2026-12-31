#!/usr/bin/env node
// MoE expert routing distribution & scheduling balance analyzer.
//
// Reads dumped group_buf expert offset files (int32 offsets [0..ne], e.g. dumped
// from group_buf[0..ne]) and computes:
//  - active/zero experts, max expert token count, top-8 concentration
//  - padding inflation for token tiles TT = 8/16/32/64
//  - compact tile counts (sum ceil(c/TT)) vs serial expert tail (max ceil(c/TT))
//  - simple CTA-slot makespan model comparing current "serial per expert" mapping
//    against "dense compact tile list" mapping.
//
// Dumping offsets in production: read group_buf[0..ne] after ags_moe_group_scat
// (e.g. temporary Q4_MOE_HIST block with ace_buffer_read) and write raw int32.
//
// Examples:
//   node scripts/perf_moe_dist.mjs --pattern '/tmp/moe_gb_*.bin'
//   node scripts/perf_moe_dist.mjs --files /tmp/moe_gb_0.bin,/tmp/moe_gb_1.bin --ngrp 8 --ctas-per-cu 2
import fs from 'node:fs';
import path from 'node:path';
import { parseArgs, fmtTable, mean, median } from './perf_lib.mjs';

const args = parseArgs();
let files = args.list('files');
if (!files.length && args.has('pattern')) {
  const pat = args.opt('pattern');
  if (pat.includes('*')) {
    const dir = path.dirname(pat);
    const re = new RegExp('^' + path.basename(pat).replace(/[.+?^${}()|[\]\\]/g, '\\$&').replace(/\*/g, '.*') + '$');
    files = fs.readdirSync(dir).filter((f) => re.test(f)).sort((a, b) => {
      const na = Number(/\d+/.exec(a)?.[0] || 0), nb = Number(/\d+/.exec(b)?.[0] || 0);
      return na - nb;
    }).map((f) => path.join(dir, f));
  } else files = [pat];
}
if (!files.length) {
  console.error('Usage: node scripts/perf_moe_dist.mjs --pattern "/tmp/moe_gb_*.bin"');
  process.exit(2);
}

const ngrp = args.num('ngrp', 8); // CTAs per expert per token tile in current mapping (e.g. N>>6 = 8 for N=512)
const ctasPerCu = args.num('ctas-per-cu', 2);
const cu = args.num('cu', 60);
const slots = cu * ctasPerCu;

// FIFO CTA-slot discrete-event model: GPU dispatches CTAs in increasing blockIdx
// order onto available resident slots; a CTA holds its slot for its whole serial
// token-tile loop. Costs are normalized to one 32-token CTA-tile of K work.
const ov = args.num('tile-overhead', 0); // extra fixed per-tile overhead (relative to 32-token tile K work)
function simulateFifo(durations, slotsN) {
  const free = new Array(slotsN).fill(0);
  for (const d of durations) {
    let minI = 0;
    for (let i = 1; i < slotsN; i++) if (free[i] < free[minI]) minI = i;
    free[minI] += d;
  }
  const mk = Math.max(...free);
  const sum = durations.reduce((a, b) => a + b, 0);
  return { mk, util: mk > 0 ? sum / (slotsN * mk) : 0 };
}
function serialBlocks(counts, TT, ngrpPerE) {
  const out = [];
  for (const c of counts) {
    const nt = c > 0 ? Math.ceil(c / TT) : 0;
    const w = nt * (TT / 32) + nt * ov;
    for (let k = 0; k < ngrpPerE; k++) out.push(w); // block order: g ascending, ng inner
  }
  return out;
}
function compactBlocks(counts, TT, ngrpPerE) {
  const out = [];
  for (const c of counts) {
    const nt = c > 0 ? Math.ceil(c / TT) : 0;
    const w = TT / 32 + ov;
    for (let t = 0; t < nt; t++) for (let k = 0; k < ngrpPerE; k++) out.push(w);
  }
  return out;
}

const agg = [];
console.log(`Analyzing ${files.length} expert-offset dumps (ngrp=${ngrp} CTAs/expert/row-tile, assumed resident slots = ${cu} CU * ${ctasPerCu} CTA/CU = ${slots})\n`);

const perTT = { 8: [], 16: [], 32: [], 64: [] };
const rows = [];
for (let idx = 0; idx < files.length; idx++) {
  const buf = fs.readFileSync(files[idx]);
  const ne = (buf.length / 4 | 0) - 1 >= 256 ? 256 : ((buf.length / 4 | 0) - 1);
  const counts = [];
  for (let g = 0; g < ne; g++) counts.push(buf.readInt32LE(4 * (g + 1)) - buf.readInt32LE(4 * g));
  const active = counts.filter((c) => c > 0);
  const tot = counts.reduce((s, c) => s + c, 0);
  const mx = Math.max(...counts);
  const top8 = [...counts].sort((a, b) => b - a).slice(0, 8).reduce((s, c) => s + c, 0);
  const sortedC = [...counts].sort((a, b) => a - b);
  const p50 = sortedC[sortedC.length >> 1] || 0;
  const padRatios = {};
  for (const TT of [8, 16, 32, 64]) {
    const padded = counts.reduce((s, c) => s + (c > 0 ? Math.ceil(c / TT) * TT : 0), 0);
    padRatios[TT] = padded / tot;
  }
  const s32 = simulateFifo(serialBlocks(counts, 32, ngrp), slots);
  const s16 = simulateFifo(serialBlocks(counts, 16, ngrp), slots);
  const c32 = simulateFifo(compactBlocks(counts, 32, ngrp), slots);
  const c16 = simulateFifo(compactBlocks(counts, 16, ngrp), slots);
  const ms32Serial = s32.mk, ms16Serial = s16.mk, ms32Compact = c32.mk, ms16Compact = c16.mk;
  const util32s = s32.util, util16c = c16.util;
  rows.push({
    file: path.basename(files[idx]),
    act: active.length,
    zero: ne - active.length,
    p50: p50.toFixed(0),
    mx,
    top8pct: ((top8 / tot) * 100).toFixed(1),
    pad16: padRatios[16].toFixed(3),
    pad32: padRatios[32].toFixed(3),
    pad64: padRatios[64].toFixed(3),
    mk32s: ms32Serial.toFixed(1),
    mk16s: ms16Serial.toFixed(1),
    mk32c: ms32Compact.toFixed(1),
    mk16c: ms16Compact.toFixed(1),
    u32s: (util32s * 100).toFixed(0),
    u16c: (util16c * 100).toFixed(0),
  });
  perTT[8].push(padRatios[8]); perTT[16].push(padRatios[16]); perTT[32].push(padRatios[32]); perTT[64].push(padRatios[64]);
  agg.push({ mx, zero: ne - active.length, ms32Serial, ms16Serial, ms32Compact, ms16Compact });
}
console.log(fmtTable(rows, [
  { key: 'file', label: 'File' }, { key: 'act', label: 'ActE', align: 'r' }, { key: 'zero', label: 'ZeroE', align: 'r' },
  { key: 'p50', label: 'P50', align: 'r' }, { key: 'mx', label: 'MaxC', align: 'r' }, { key: 'top8pct', label: 'Top8%', align: 'r' },
  { key: 'pad16', label: 'Pad16/act', align: 'r' }, { key: 'pad32', label: 'Pad32/act', align: 'r' }, { key: 'pad64', label: 'Pad64/act', align: 'r' },
  { key: 'mk32s', label: 'Mk_s32', align: 'r' }, { key: 'u32s', label: 'U_s32%', align: 'r' },
  { key: 'mk16s', label: 'Mk_s16', align: 'r' }, { key: 'mk32c', label: 'Mk_c32', align: 'r' },
  { key: 'mk16c', label: 'Mk_c16', align: 'r' }, { key: 'u16c', label: 'U_c16%', align: 'r' },
]));
console.log(`\nMean padding overhead vs active pairs: TT8=${mean(perTT[8]).toFixed(3)}x  TT16=${mean(perTT[16]).toFixed(3)}x  TT32=${mean(perTT[32]).toFixed(3)}x  TT64=${mean(perTT[64]).toFixed(3)}x`);
console.log(`Mean FIFO CTA-slot makespan (in 32-token-tile K-work units, --tile-overhead=${ov}): serial TT32=${mean(agg.map((a) => a.ms32Serial)).toFixed(1)}, serial TT16=${mean(agg.map((a) => a.ms16Serial)).toFixed(1)}, compact TT32=${mean(agg.map((a) => a.ms32Compact)).toFixed(1)}, compact TT16=${mean(agg.map((a) => a.ms16Compact)).toFixed(1)}`);
console.log(`Mean max expert count = ${mean(agg.map((a) => a.mx)).toFixed(0)}, mean zero experts = ${mean(agg.map((a) => a.zero)).toFixed(1)}`);
console.log('Note: costs normalized to 32-token K-work (TT/32 + --tile-overhead); FIFO block order holds each serial CTA slot for its full loop. Ignores L2 cache hits and tail wave quantization.');
