#!/usr/bin/env node
// Hardware performance counter (PMC) collection via rocprofv3 for gfx906 kernels.
//
// Features:
//  - Collect counters in small hardware-safe batches (default 3 per pass).
//  - If a batch fails or misses counters, automatically retry each counter alone.
//  - Filter collection to specific kernel regex (--kernel-regex) to avoid paying
//    counter replay overhead for the whole model.
//  - Aggregate per (Kernel_Name, Counter_Name) averaged over Dispatch_Id.
//  - Check counter support (--check) or list supported counters (--list).
//
// Examples:
//   # Standalone microbenchmark binary:
//   node scripts/perf_pmc.mjs --pmc SQ_WAVES,SQ_INSTS_VALU,SQ_INSTS_LDS --kernel-regex 'moe_gu' -- /tmp/my_bench
//   # Full model target kernel only (restricts profiling to matching kernels):
//   node scripts/perf_pmc.mjs --pmc SQ_WAVES,SQ_INSTS_VALU,SQ_WAIT_INST_ANY --kernel-regex 'moe_gu_q4k_pk' -- ./build/bin/q4_bench
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { parseArgs, fmtTable, parseCsv, mean, median, TOOLS, run } from './perf_lib.mjs';

const rawArgv = process.argv.slice(2);
const sshIdx = rawArgv.indexOf('--ssh');
if (sshIdx >= 0) {
  const host = rawArgv[sshIdx + 1];
  const rest = rawArgv.filter((_, i) => i !== sshIdx && i !== sshIdx + 1);
  const q = (s) => "'" + String(s).replace(/'/g, "'\\''") + "'";
  const sep = rest.indexOf('--');
  const left = sep >= 0 ? rest.slice(0, sep) : rest;
  const right = sep >= 0 ? rest.slice(sep + 1) : [];
  const remote = `cd ${q('/home/bing/agServe')} && node scripts/perf_pmc.mjs ${left.map(q).join(' ')}${right.length ? ' -- ' + right.map(q).join(' ') : ''}`;
  const r = spawnSync('ssh', ['-o', 'BatchMode=yes', host, remote], { stdio: 'inherit' });
  process.exit(r.status === null ? 1 : r.status);
}

const sepIdx = rawArgv.indexOf('--');
const targetCmd = sepIdx >= 0 ? rawArgv.slice(sepIdx + 1) : [];
const args = parseArgs(sepIdx >= 0 ? rawArgv.slice(0, sepIdx) : rawArgv);

const availBin = fs.existsSync('/opt/rocm/bin/rocprofv3-avail') ? '/opt/rocm/bin/rocprofv3-avail' : 'rocprofv3-avail';
if (args.has('list')) {
  const r = run(availBin, ['list'], { allowFail: true });
  process.stdout.write(r.stdout);
  if (args.has('grep')) {
    const re = new RegExp(args.opt('grep'), 'i');
    console.log('\nMatching lines:');
    for (const ln of r.stdout.split('\n')) if (re.test(ln)) console.log('  ' + ln);
  }
  process.exit(0);
}

if (!targetCmd.length) {
  console.error('Usage: node scripts/perf_pmc.mjs --pmc C1,C2,... [--kernel-regex re] [--batch 3] -- <cmd> [args...]');
  process.exit(2);
}

let counters = args.list('pmc');
if (!counters.length && args.has('preset')) {
  const presets = {
    basic: ['SQ_WAVES', 'SQ_INSTS_VALU', 'SQ_INSTS_VMEM'],
    lds: ['SQ_INSTS_LDS', 'SQ_WAIT_INST_LDS', 'SQ_WAVES'],
    valu: ['SQ_INSTS_VALU', 'SQ_INSTS_VFMA', 'SQ_WAVES'],
  };
  counters = presets[args.opt('preset')] || [];
}
if (!counters.length) { console.error('No counters specified via --pmc or --preset'); process.exit(2); }

if (args.has('check')) {
  const r = run(availBin, ['pmc-check'], { allowFail: true });
  console.log(r.stdout.slice(-2000));
}

const roc = TOOLS.rocprofv3();
const outRoot = args.opt('out-dir', `/tmp/ag_pmc_${Date.now()}`);
fs.mkdirSync(outRoot, { recursive: true });
const kernelRegex = args.opt('kernel-regex', null);
const batchSize = args.num('batch', 3);

function collectGroup(group, tag) {
  const dir = path.join(outRoot, tag);
  fs.mkdirSync(dir, { recursive: true });
  const rargs = ['--pmc', ...group, '-f', 'csv', '-d', dir];
  if (kernelRegex) rargs.push('--kernel-include-regex', kernelRegex);
  rargs.push('--', ...targetCmd);
  const r = spawnSync(roc, rargs, { encoding: 'utf8', timeout: args.num('timeout-ms', 30 * 60 * 1000), maxBuffer: 128 * 1024 * 1024 });
  const files = [];
  const walk = (d) => {
    for (const e of fs.readdirSync(d, { withFileTypes: true })) {
      const f = path.join(d, e.name);
      if (e.isDirectory()) walk(f);
      else if (e.name.endsWith('_counter_collection.csv')) files.push(f);
    }
  };
  walk(dir);
  const rows = [];
  for (const f of files) rows.push(...parseCsv(fs.readFileSync(f, 'utf8')));
  return { status: r.status, rows, stderr: r.stderr || '', stdout: r.stdout || '', dir };
}

// Map of Counter_Name -> list of { value, dispatchId, kernelName } collected across passes
const samples = new Map();
const failedCounters = [];

function ingest(group, res) {
  const foundNames = new Set();
  for (const r of res.rows) {
    const cname = r.Counter_Name || r.Counter || '';
    if (!group.includes(cname)) continue;
    foundNames.add(cname);
    const val = Number(r.Counter_Value || r.Value || 0);
    if (!samples.has(cname)) samples.set(cname, []);
    samples.get(cname).push({ val, disp: r.Dispatch_Id || '', kern: r.Kernel_Name || '' });
  }
  return group.filter((c) => !foundNames.has(c));
}

const groups = [];
for (let i = 0; i < counters.length; i += batchSize) groups.push(counters.slice(i, i + batchSize));

for (let gi = 0; gi < groups.length; gi++) {
  const g = groups[gi];
  process.stderr.write(`[pmc] pass ${gi + 1}/${groups.length}: ${g.join(', ')}\n`);
  let res = collectGroup(g, `g${gi}`);
  let missing = ingest(g, res);
  if (res.status !== 0 || missing.length) {
    for (const c of g) {
      const one = collectGroup([c], `g${gi}_${c}`);
      if (one.status === 0) {
        const m1 = ingest([c], one);
        if (m1.length) failedCounters.push(c);
      } else {
        failedCounters.push(c);
      }
    }
  }
}

// Aggregate per kernel and counter (mean over Dispatch_Id means)
const aggMap = new Map();
for (const [cname, list] of samples) {
  const byKey = new Map();
  for (const s of list) {
    const key = `${s.kern}#${s.disp}`;
    if (!byKey.has(key)) byKey.set(key, []);
    byKey.get(key).push(s.val);
  }
  const kernMeans = new Map();
  for (const [key, vals] of byKey) {
    const kern = key.split('#')[0];
    if (!kernMeans.has(kern)) kernMeans.set(kern, []);
    kernMeans.get(kern).push(mean(vals));
  }
  for (const [kern, vals] of kernMeans) {
    const k = `${kern}|${cname}`;
    aggMap.set(k, { kern, cname, mean: mean(vals), min: Math.min(...vals), max: Math.max(...vals), n: vals.length });
  }
}

const outRows = [...aggMap.values()]
  .filter((r) => !args.has('kernel') || r.kern.includes(args.opt('kernel')))
  .sort((a, b) => a.kern.localeCompare(b.kern) || a.cname.localeCompare(b.cname));

for (const r of outRows) {
  console.log(`${r.cname.padEnd(24)} mean=${r.mean.toFixed(1).padStart(15)} (M: ${(r.mean / 1e6).toFixed(4)})  min=${(r.min / 1e6).toFixed(4)}M max=${(r.max / 1e6).toFixed(4)}M n=${r.n}  [${r.kern.slice(0, 32)}]`);
}
if (failedCounters.length) console.log('Counters that could not be collected (unsupported or conflict):', [...new Set(failedCounters)].join(', '));
fs.writeFileSync(path.join(outRoot, 'pmc_summary.json'), JSON.stringify(outRows, null, 2));
console.log('Raw & summary saved under', outRoot);
