#!/usr/bin/env node
// Guardrail-wrapped build, q4_verify (CPU/HIP) and q4_bench multi-run driver.
//
// Examples:
//   # Verify CPU + HIP correctness:
//   node scripts/perf_bench.mjs --verify
//   # Safe incremental build (-j 2 default to avoid GCC-15 ICE/OOM) then 3 clean 8k runs:
//   node scripts/perf_bench.mjs --build -j 2 --runs 3
//   # Benchmark decode too and dump production HIP sources for perf_isa.mjs:
//   node scripts/perf_bench.mjs --runs 1 --decode-steps 64 --env ACE_DUMP_HIP_SRC=/tmp/hip_dump
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { parseArgs, maybeSshReexec, fmtTable, runSh, mean, median, minMax, REPO_ROOT } from './perf_lib.mjs';

maybeSshReexec('scripts/perf_bench.mjs');
const args = parseArgs();
const repo = args.opt('repo', REPO_ROOT);
const buildDir = args.opt('build-dir', path.join(repo, 'build'));
const binDir = args.opt('bin-dir', path.join(buildDir, 'bin'));
const model = args.opt('model', '/home/bing/文档/Strata/Models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf');

if (args.has('build')) {
  const jobs = args.num('j', 2);
  const targets = args.opt('targets', 'q4_verify q4_bench').split(/\s+/).filter(Boolean);
  console.log(`[perf_bench] Building targets ${targets.join(', ')} with -j ${jobs}`);
  const script = `cmake --build ${buildDir} --target ${targets.join(' ')} -j ${jobs} 2>&1 | tee ${buildDir}/perf_build.log`;
  const r = runSh(script, { pipefail: true, allowFail: true, timeout: 3600 * 1000 });
  const log = fs.existsSync(`${buildDir}/perf_build.log`) ? fs.readFileSync(`${buildDir}/perf_build.log`, 'utf8') : (r.stdout + r.stderr);
  let allBuilt = r.status === 0;
  for (const t of targets) {
    const ok = log.includes(`Built target ${t}`);
    console.log(`  Built target ${t}: ${ok ? 'YES' : 'MISSING'}`);
    if (!ok) allBuilt = false;
  }
  if (!allBuilt) {
    const errLines = log.split('\n').filter((l) => /error|Error|internal compiler|致命错误/.test(l)).slice(0, 20);
    console.error('Build FAILED. Key errors:\n' + errLines.join('\n'));
    process.exit(1);
  }
}

const baseEnv = {
  Q4_BENCH_BUDGET_MIB: String(args.num('budget-mib', 28000)),
  AGSERVE_ASYNC_LAUNCH: '0',
  Q4_BENCH_MAX_BATCH: String(args.num('max-batch', 1024)),
  Q4_BENCH_KV_BLOCKS: String(args.num('kv-blocks', 2048)),
  Q4_BENCH_CONCURRENCY: String(args.opt('concurrency', '1')),
  Q4_BENCH_PREFILL: String(args.opt('prefill', '8192')),
  Q4_BENCH_DECODE_STEPS: String(args.num('decode-steps', 1)),
};
for (const kv of args.list('env')) {
  const eq = kv.indexOf('=');
  if (eq > 0) baseEnv[kv.slice(0, eq)] = kv.slice(eq + 1);
}

function runProc(cmd, cargs, env, timeoutMs = 1800 * 1000) {
  const r = spawnSync(cmd, cargs, { cwd: binDir, env: { ...process.env, ...env }, encoding: 'utf8', timeout: timeoutMs, maxBuffer: 128 * 1024 * 1024 });
  return { status: r.status === null ? 1 : r.status, stdout: r.stdout || '', stderr: r.stderr || '' };
}

if (args.has('verify')) {
  const devs = args.list('devices');
  const devList = devs.length ? devs : ['cpu', 'hip:0'];
  const vRows = [];
  for (const dev of devList) {
    const r = runProc(path.join(binDir, 'q4_verify'), [model, dev], {}, 1800 * 1000);
    const am = /argmax\s*=\s*(\d+),\s*logit\s*=\s*([-\d.eE]+)/.exec(r.stdout);
    const exp = /expected argmax\s*=\s*(\d+)/.exec(r.stdout);
    const amVal = am ? Number(am[1]) : -1;
    const expVal = exp ? Number(exp[1]) : 5;
    const pass = r.status === 0 && am && (exp ? amVal === expVal : amVal === 5);
    vRows.push({ device: dev, status: r.status, argmax: amVal, expected: expVal, logit: am ? am[2] : 'N/A', pass: pass ? 'PASS' : 'FAIL' });
  }
  console.log(fmtTable(vRows, [
    { key: 'device', label: 'Device' }, { key: 'status', label: 'Exit', align: 'r' }, { key: 'argmax', label: 'Argmax', align: 'r' },
    { key: 'expected', label: 'Expect', align: 'r' }, { key: 'logit', label: 'Logit', align: 'r' }, { key: 'pass', label: 'Result' },
  ]));
  if (vRows.some((r) => r.pass !== 'PASS')) process.exit(1);
}

const runs = args.num('runs', args.has('verify') ? 0 : 3);
const warmups = args.num('warmup', runs >= 2 ? 1 : 0);
if (runs > 0 || warmups > 0) {
  const prefN = Number(String(baseEnv.Q4_BENCH_PREFILL).split(',')[0]);
  const rows = [];
  for (let i = -warmups; i < runs; i++) {
    const r = runProc(path.join(binDir, 'q4_bench'), [model, args.opt('device', 'hip:0')], baseEnv);
    if (r.status !== 0) {
      console.error(`q4_bench run ${i} failed (exit ${r.status}):\n` + (r.stderr + r.stdout).slice(-2000));
      process.exit(1);
    }
    // Find data row: starts with prefill size and has numeric columns
    const lines = r.stdout.split('\n');
    let preLine = null;
    for (const ln of lines) {
      const m = /^\s*(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$/.exec(ln.trim());
      if (m && Number(m[1]) === prefN) { preLine = m; break; }
    }
    // Decode lines: format "conc gen decode_s agg tok/s per-seq wall_s" -> find rows with gen > 0
    let decLine = null;
    for (const ln of lines) {
      const m = /^\s*(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$/.exec(ln.trim());
      if (m && Number(m[2]) > 0) { decLine = m; break; }
    }
    const row = {
      run: i + 1,
      prefill_s: preLine ? Number(preLine[3]) : NaN,
      tok_s: preLine ? Number(preLine[4]) : NaN,
      wall_s: preLine ? Number(preLine[5]) : NaN,
      dec_s: decLine ? Number(decLine[3]) : NaN,
      dec_agg: decLine ? Number(decLine[4]) : NaN,
      dec_per: decLine ? Number(decLine[5]) : NaN,
    };
    if (i < 0) console.log(`warmup ${-i}: prefill_s=${row.prefill_s} tok/s=${row.tok_s} wall_s=${row.wall_s}`);
    else {
      rows.push(row);
      console.log(`run ${i + 1}: prefill_s=${row.prefill_s} tok/s=${row.tok_s} wall_s=${row.wall_s}` + (Number(baseEnv.Q4_BENCH_DECODE_STEPS) > 1 ? ` | decode_s=${row.dec_s} agg=${row.dec_agg} per_seq=${row.dec_per}` : ''));
    }
  }
  const pf = rows.map((r) => r.prefill_s).filter((x) => Number.isFinite(x));
  const mm = minMax(pf);
  console.log(`Summary prefill_s over ${pf.length} runs: min=${mm.min.toFixed(3)}s (${(prefN / mm.min).toFixed(1)} tok/s), median=${median(pf).toFixed(3)}s (${(prefN / median(pf)).toFixed(1)} tok/s), mean=${mean(pf).toFixed(3)}s, max=${mm.max.toFixed(3)}s`);
  console.log(`Target 1500 tok/s (8k <= ${(8192 / 1500).toFixed(3)}s): gap vs best = ${(mm.min - 8192 / 1500).toFixed(3)}s`);
}
