#!/usr/bin/env node
// ACE kernel static linter + native HIP microbenchmark assembler/runner.
//
// Lint project kernel constraints on ACE_KERNEL bodies:
//   node scripts/perf_native.mjs --lint --file modules/mixture_of_experts/mixture_of_experts_module.cpp --kernel ags_moe_gu_q4k_pk
//   node scripts/perf_native.mjs --lint --file modules/gemm/gemm_module.cpp   # all kernels in file
//
// Build & run a native microbenchmark from a production kernel dumped via
// ACE_DUMP_HIP_SRC (keeps exact prelude/macros and __launch_bounds__), plus your
// candidate kernel file (--variants) and benchmark main (--main):
//   node scripts/perf_native.mjs --from-dump /tmp/hip_dump --kernel ags_moe_gu_q4k_pk \
//     --variants my_cands.hip --main bench_main.cpp --out-dir /tmp/moe_bench --run
//
// Write a starter benchmark main.cpp template:
//   node scripts/perf_native.mjs --write-starter-main /tmp/bench_main.cpp
import fs from 'node:fs';
import path from 'node:path';
import { spawnSync } from 'node:child_process';
import { parseArgs, maybeSshReexec, fmtTable, extractAceKernel, lintAce, TOOLS } from './perf_lib.mjs';

maybeSshReexec('scripts/perf_native.mjs');
const args = parseArgs();

const ACE_NATIVE_PRELUDE = `
#define ACE_T float
#define ACE_T2 float
#define GID ((int)(blockIdx.x * blockDim.x + threadIdx.x))
#define LID ((int)threadIdx.x)
#define BSIZE ((int)blockDim.x)
#define BARRIER() __syncthreads()
#define ACE_SHARED(t, n, c) __shared__ __align__(16) t n[c]
#define ACE_PRAG_(x) _Pragma(#x)
#define ACE_LOOP_UNROLL ACE_PRAG_(unroll)
#define ACE_LOOP_UNROLL_N(n) ACE_PRAG_(unroll n)
#define k_to_float(x) ((float)(x))
#define k_from_float(x) ((float)(x))
#define k_fma(a,b,c) fmaf((a),(b),(c))
#define k_dot4_i8(a,b,c) __builtin_amdgcn_sdot4((int)(a),(int)(b),(int)(c),false)
#define k_vdot4_i8(a0,a1,a2,a3,b0,b1,b2,b3) k_dot4_i8(a0,b0,k_dot4_i8(a1,b1,k_dot4_i8(a2,b2,k_dot4_i8(a3,b3,0))))
#define kexp(x) expf(x)
#define ksqrt(x) sqrtf(x)
#define krsqrt(x) rsqrtf(x)
static __device__ __forceinline__ float k_f16_to_f32(unsigned short h) { return __half2float(__ushort_as_half(h)); }
#define k_f16x2_to_f32(h2, a, b) do { unsigned int _h = (h2); (a) = k_f16_to_f32((unsigned short)(_h & 0xffffu)); (b) = k_f16_to_f32((unsigned short)(_h >> 16)); } while(0)
#define k_vload4u_a(p, i, a, b, c, d) do { uint4 _v = *reinterpret_cast<const uint4*>((const unsigned int*)(p) + (size_t)(i)*4); a=_v.x; b=_v.y; c=_v.z; d=_v.w; } while(0)
#define k_vstore4u_a(p, i, a, b, c, d) do { uint4 _v = {a,b,c,d}; *reinterpret_cast<uint4*>((unsigned int*)(p) + (size_t)(i)*4) = _v; } while(0)
#define k_vload4u(p, i, a, b, c, d) k_vload4u_a(p, i, a, b, c, d)
#define k_vstore4u(p, i, a, b, c, d) k_vstore4u_a(p, i, a, b, c, d)
#define k_vload4f(p, i, a, b, c, d) do { float4 _v = *reinterpret_cast<const float4*>((const float*)(p) + (size_t)(i)*4); a=_v.x; b=_v.y; c=_v.z; d=_v.w; } while(0)
#define k_vstore4f(p, i, a, b, c, d) do { float4 _v = {a,b,c,d}; *reinterpret_cast<float4*>((float*)(p) + (size_t)(i)*4) = _v; } while(0)
#define k_vload4f_a k_vload4f
#define k_vstore4f_a k_vstore4f
`;

const STARTER_MAIN = String.raw`
// Starter native HIP microbenchmark main (assembled into the same translation unit).
// Define launch wrapper(s) for kernels in the assembled kernels section above.
static void checkHip(hipError_t e, const char* what) {
    if (e != hipSuccess) { std::fprintf(stderr, "HIP error at %s: %s\n", what, hipGetErrorString(e)); std::exit(1); }
}

int main(int argc, char** argv) {
    const int M = 1024, K = 2048, N = 512;
    int *dXq = nullptr, *dGb = nullptr;
    float *dXs = nullptr, *dOut = nullptr;
    unsigned char *dW0 = nullptr, *dW1 = nullptr;
    checkHip(hipMalloc(&dXq, (size_t)M * K), "malloc Xq");
    checkHip(hipMalloc(&dW0, (size_t)256 * N * (K / 256) * 144), "malloc W0");
    checkHip(hipMalloc(&dW1, (size_t)256 * N * (K / 256) * 144), "malloc W1");
    checkHip(hipMalloc(&dXs, (size_t)M * (K / 32) * sizeof(float)), "malloc Xs");
    checkHip(hipMalloc(&dOut, (size_t)M * 8 * N * 2 * sizeof(float)), "malloc Out");
    checkHip(hipMalloc(&dGb, 262144 * sizeof(int)), "malloc group_buf");

    // Optional: load dumped group_buf offsets from argv[1] (ne+1 int32)
    if (argc > 1) {
        std::vector<int> gb(262144, 0);
        FILE* f = std::fopen(argv[1], "rb");
        if (f) { std::fread(gb.data(), 4, 257, f); std::fclose(f); }
        checkHip(hipMemcpy(dGb, gb.data(), gb.size() * 4, hipMemcpyHostToDevice), "copy gb");
    }

    auto runKernel = [&]() {
        // TODO: launch reference/variant kernel here, e.g.:
        // my_kernel<<<grid, 256>>>(...);
    };

    runKernel();
    checkHip(hipDeviceSynchronize(), "warmup sync");

    hipEvent_t t0, t1;
    hipEventCreate(&t0); hipEventCreate(&t1);
    const int iters = 20;
    hipEventRecord(t0);
    for (int i = 0; i < iters; ++i) runKernel();
    hipEventRecord(t1);
    checkHip(hipEventSynchronize(t1), "event sync");
    float ms = 0;
    hipEventElapsedTime(&ms, t0, t1);
    std::printf("avg ms = %.4f\n", ms / iters);
    return 0;
}
`;


if (args.has('write-starter-main')) {
  const out = args.opt('write-starter-main');
  fs.writeFileSync(out, STARTER_MAIN);
  console.log('Wrote starter main template to', out);
  process.exit(0);
}

if (args.has('lint')) {
  const file = args.opt('file');
  if (!file) { console.error('--lint requires --file'); process.exit(2); }
  const src = fs.readFileSync(file, 'utf8');
  let names = args.list('kernel');
  if (!names.length) {
    const re = /ACE_KERNEL\(\s*([A-Za-z_]\w*)\s*,/g;
    let m;
    while ((m = re.exec(src))) names.push(m[1]);
  }
  const all = [];
  for (const n of names) {
    try {
      const ex = extractAceKernel(src, n);
      all.push(...lintAce(ex.code, n));
    } catch (e) {
      all.push({ level: 'error', rule: 'extract', line: 0, kernel: n, message: e.message });
    }
  }
  const detail = all.filter((x) => x.level !== 'info');
  console.log(fmtTable(detail.slice(0, args.num('limit', 80)).map((f) => ({
    level: f.level, kernel: f.kernel.slice(0, 26), line: f.line, rule: f.rule, msg: f.message.slice(0, 90),
  })), [
    { key: 'level', label: 'Level' }, { key: 'kernel', label: 'Kernel' }, { key: 'line', label: 'Line', align: 'r' },
    { key: 'rule', label: 'Rule' }, { key: 'msg', label: 'Message' },
  ]));
  const infos = all.filter((x) => x.level === 'info');
  const errs = detail.filter((x) => x.level === 'error').length;
  const warns = detail.filter((x) => x.level === 'warn').length;
  console.log(`\nChecked ${names.length} kernel(s): ${errs} error(s), ${warns} warning(s)`);
  for (const i of infos.slice(0, 5)) console.log(`  [info] ${i.kernel}: ${i.message}`);
  if (errs > 0 && args.has('strict')) process.exit(1);
  process.exit(0);
}

if (!args.has('from-dump') && !args.has('from-ace')) {
  console.error('Usage: see header of scripts/perf_native.mjs (--lint | --from-dump ... | --write-starter-main ...)');
  process.exit(2);
}

const outDir = args.opt('out-dir', `/tmp/ag_perf_native/${Date.now()}`);
fs.mkdirSync(outDir, { recursive: true });
let pre = '#include <hip/hip_runtime.h>\n#include <cstdio>\n#include <cstdlib>\n#include <cstring>\n#include <vector>\n#include <string>\n#include <algorithm>\n#include <cmath>\n\n';
let parts = [];

if (args.has('from-dump')) {
  const dumpDir = args.opt('from-dump');
  const kernels = args.list('kernel');
  for (const k of kernels) {
    const fp = path.join(dumpDir, `${k}.hip`);
    if (!fs.existsSync(fp)) throw new Error(`Dumped kernel file missing: ${fp}`);
    let txt = fs.readFileSync(fp, 'utf8');
    if (txt.includes('<hip/hip_runtime.h>')) txt = txt.replace('#include <hip/hip_runtime.h>', '');
    // Avoid duplicate definitions of prelude static functions if multiple dumps concatenated:
    // Keep the first dump's prelude; for subsequent dumps only append their __global__ entry (and warn about helpers).
    if (parts.length === 0) parts.push(txt);
    else {
      const gIdx = txt.indexOf('extern "C" __global__');
      if (gIdx < 0) throw new Error(`No extern "C" __global__ in ${fp}`);
      parts.push(txt.slice(gIdx));
    }
  }
} else {
  pre += ACE_NATIVE_PRELUDE + '\n';
  const src = fs.readFileSync(args.opt('from-ace'), 'utf8');
  for (const k of args.list('kernel')) {
    const ex = extractAceKernel(src, k);
    parts.push(ex.code.replace(/void\s+([A-Za-z_]\w*)\s*\(/, `extern "C" __global__ void $1(`));
  }
}

for (const vf of args.list('variants')) parts.push(fs.readFileSync(vf, 'utf8'));
if (args.has('header')) parts.push(fs.readFileSync(args.opt('header'), 'utf8'));
if (args.has('main')) parts.push(fs.readFileSync(args.opt('main'), 'utf8'));
else {
  const p = path.join(outDir, 'starter_main.cpp');
  fs.writeFileSync(p, STARTER_MAIN);
  console.log(`No --main given; starter main written to ${p} (edit and pass --main). Skipping build.`);
  const hipFile = path.join(outDir, 'kernels_only.hip');
  fs.writeFileSync(hipFile, pre + parts.join('\n\n'));
  process.exit(0);
}

const hipFile = path.join(outDir, args.opt('name', 'bench') + '.hip');
fs.writeFileSync(hipFile, pre + parts.join('\n\n'));

const hipcc = TOOLS.hipcc();
const extra = args.opt('extra-flags', '').split(/\s+/).filter(Boolean);
const arch = args.opt('arch', 'gfx906');
const binPath = path.join(outDir, args.opt('name', 'bench'));
const cargs = ['-O3', `--offload-arch=${arch}`, '-w', ...extra, hipFile, '-o', binPath];
console.log(`[perf_native] compiling: ${hipcc} ${cargs.join(' ')}`);
const cr = spawnSync(hipcc, cargs, { encoding: 'utf8', timeout: 600000, maxBuffer: 64 * 1024 * 1024 });
if (cr.status !== 0) {
  fs.writeFileSync(path.join(outDir, 'compile.log'), (cr.stdout || '') + '\n' + (cr.stderr || ''));
  console.error(`Compile FAILED (exit ${cr.status}):\n` + (cr.stderr || '').slice(-3000));
  process.exit(cr.status || 1);
}
console.log(`[perf_native] Built ${binPath}`);

if (args.has('run')) {
  const env = { ...process.env };
  for (const kv of args.list('env')) {
    const eq = kv.indexOf('=');
    if (eq > 0) env[kv.slice(0, eq)] = kv.slice(eq + 1);
  }
  const rargs = args.opt('args', '') ? String(args.opt('args')).split(/\s+/).filter(Boolean) : [];
  const rr = spawnSync(binPath, rargs, { cwd: args.opt('work-dir', outDir), env, encoding: 'utf8', timeout: args.num('timeout-ms', 300000), maxBuffer: 64 * 1024 * 1024 });
  process.stdout.write(rr.stdout || '');
  if (rr.stderr) process.stderr.write(rr.stderr);
  process.exit(rr.status === null ? 1 : rr.status);
}
