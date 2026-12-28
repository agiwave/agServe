#!/usr/bin/env node
// agServe gate: static checks (docs registry/links, module consistency, core
// purity) followed by an optional build and test run.
//
// Usage:
//   node scripts/gate.mjs            # full gate (static + build + ctest)
//   node scripts/gate.mjs --quick    # static checks only
//   node scripts/gate.mjs --skip-tests
//   node scripts/gate.mjs --skip-build
import fs from 'node:fs';
import path from 'node:path';
import process from 'node:process';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const args = new Set(process.argv.slice(2));
const quick = args.has('--quick');
const skipBuild = quick || args.has('--skip-build');
const skipTests = quick || args.has('--skip-tests');

const failures = [];
const notes = [];
function fail(check, msg) {
  failures.push({ check, msg });
}
function ok(check, msg) {
  notes.push({ check, msg });
}

function walk(dir, pred, out = []) {
  if (!fs.existsSync(dir)) return out;
  for (const ent of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, ent.name);
    if (ent.isDirectory()) walk(full, pred, out);
    else if (pred(full)) out.push(full);
  }
  return out;
}

function rel(p) {
  return path.relative(root, p).split(path.sep).join('/');
}

// ---------- 1. Documentation registry ----------
const KIND_DIRS = {
  '001-goal': 'goal',
  '003-design': 'design',
  '004-ref': 'ref',
  '005-spec': 'spec',
  '006-guide': 'guide',
  '007-task': 'task',
};
const KINDS = new Set(Object.values(KIND_DIRS));
const STATUSES = new Set(['draft', 'active', 'retired']);
const IMPLS = new Set(['done', 'partial', 'planned', 'none']);
const ID_PREFIX = {
  goal: 'GOAL-', design: 'DE-', ref: 'RE-', spec: 'SP-', guide: 'GU-', task: 'TA-',
};

function parseFrontMatter(text) {
  if (!text.startsWith('---')) return null;
  const end = text.indexOf('\n---', 3);
  if (end < 0) return null;
  const block = text.slice(4, end).trim();
  const meta = {};
  for (const line of block.split('\n')) {
    const m = /^([A-Za-z_][\w-]*):\s*(.*)$/.exec(line.trim());
    if (!m) continue;
    meta[m[1]] = m[2].replace(/^["']|["']$/g, '');
  }
  return meta;
}

const docFiles = walk(path.join(root, 'docs'), (f) => f.endsWith('.md')).sort();
const seenIds = new Map();
for (const file of docFiles) {
  const r = rel(file);
  const text = fs.readFileSync(file, 'utf8');
  const meta = parseFrontMatter(text);
  if (!meta) {
    fail('docs', `${r}: missing YAML front-matter`);
    continue;
  }
  for (const key of ['kind', 'id', 'title', 'status', 'created']) {
    if (!meta[key]) fail('docs', `${r}: missing front-matter field '${key}'`);
  }
  if (meta.kind && !KINDS.has(meta.kind)) fail('docs', `${r}: invalid kind '${meta.kind}'`);
  if (meta.status && !STATUSES.has(meta.status)) fail('docs', `${r}: invalid status '${meta.status}'`);
  if (meta.kind === 'design' && !IMPLS.has(meta.impl || '')) {
    fail('docs', `${r}: design requires impl in {done,partial,planned,none}`);
  }
  if (meta.created && !/^\d{4}-\d{2}-\d{2}$/.test(meta.created)) {
    fail('docs', `${r}: created must be YYYY-MM-DD`);
  }
  const relDir = path.relative(path.join(root, 'docs'), path.dirname(file));
  const top = relDir.split(path.sep)[0];
  if (relDir === '') {
    if (meta.kind && meta.kind !== 'guide') fail('docs', `${r}: docs/README.md must be kind=guide`);
  } else if (KIND_DIRS[top] && meta.kind && meta.kind !== KIND_DIRS[top]) {
    fail('docs', `${r}: kind '${meta.kind}' does not match directory '${top}' (${KIND_DIRS[top]})`);
  } else if (!KIND_DIRS[top]) {
    fail('docs', `${r}: unknown docs directory '${top}'`);
  }
  if (meta.id) {
    if (seenIds.has(meta.id)) fail('docs', `${r}: duplicate id '${meta.id}' (also ${seenIds.get(meta.id)})`);
    else seenIds.set(meta.id, r);
    if (meta.kind && ID_PREFIX[meta.kind] && !meta.id.startsWith(ID_PREFIX[meta.kind]) && meta.id !== 'docs/README') {
      fail('docs', `${r}: id '${meta.id}' should start with '${ID_PREFIX[meta.kind]}'`);
    }
  }
  // Relative markdown links
  const linkRe = /\[[^\]]*\]\(([^)\s]+)(?:\s+"[^"]*")?\)/g;
  let m;
  while ((m = linkRe.exec(text))) {
    const target = m[1];
    if (/^(https?:|mailto:|#)/.test(target)) continue;
    const clean = decodeURIComponent(target.split('#')[0]);
    if (!clean) continue;
    const resolved = path.resolve(path.dirname(file), clean);
    if (!fs.existsSync(resolved)) {
      fail('links', `${r}: broken link '${target}'`);
    }
  }
}
ok('docs', `checked ${docFiles.length} markdown documents (${seenIds.size} ids)`);

// ---------- 2. Module registration consistency ----------
const modulesDir = path.join(root, 'modules');
const moduleDirs = fs.existsSync(modulesDir)
  ? fs.readdirSync(modulesDir, { withFileTypes: true }).filter((e) => e.isDirectory()).map((e) => e.name).sort()
  : [];
const moduleSourcesOnDisk = walk(modulesDir, (f) => f.endsWith('.cpp')).map(rel).sort();
const cmake = fs.readFileSync(path.join(root, 'CMakeLists.txt'), 'utf8');
const srcBlock = /set\(AGSERVE_MODULE_SOURCES([\s\S]*?)\)/.exec(cmake);
let moduleSourcesInCmake = [];
if (!srcBlock) {
  fail('modules', 'CMakeLists.txt missing set(AGSERVE_MODULE_SOURCES ...)');
} else {
  moduleSourcesInCmake = srcBlock[1].split(/\s+/).map((s) => s.trim()).filter(Boolean).sort();
  const missingInCmake = moduleSourcesOnDisk.filter((s) => !moduleSourcesInCmake.includes(s));
  const missingOnDisk = moduleSourcesInCmake.filter((s) => !moduleSourcesOnDisk.includes(s));
  for (const s of missingInCmake) fail('modules', `module source not listed in CMakeLists: ${s}`);
  for (const s of missingOnDisk) fail('modules', `CMakeLists references missing module source: ${s}`);
}

const nonModuleDirs = moduleDirs.filter((d) => {
  const files = fs.readdirSync(path.join(modulesDir, d), { withFileTypes: true });
  return files.some((f) => f.isFile() && !f.name.endsWith('_module.cpp'));
});
// A module directory must only contain its own <name>_module.cpp source(s).
for (const d of moduleDirs) {
  const files = fs.readdirSync(path.join(modulesDir, d), { withFileTypes: true })
    .filter((f) => !f.name.startsWith('.'))
    .map((f) => f.name)
    .sort();
  if (files.length === 0) fail('modules', `empty module directory: modules/${d}`);
  if (files.length !== 1 || !files[0].endsWith('.cpp')) {
    fail('modules', `modules/${d} must contain exactly one .cpp module file (found: ${files.join(', ')})`);
  }
  const srcFile = path.join(modulesDir, d, files[0] || '');
  if (!fs.existsSync(srcFile)) continue;
  const src = fs.readFileSync(srcFile, 'utf8');
  if (!/AGSERVE_REGISTER_MODULE\s*\(/.test(src)) {
    fail('modules', `modules/${d}: missing AGSERVE_REGISTER_MODULE`);
  }
  const infoMatch = /ModuleInfo\s*\{\s*"([^"]+)"\s*,\s*"([^"]+)"/.exec(src);
  if (!infoMatch) {
    fail('modules', `modules/${d}: missing ModuleInfo{"name", "kind", ...} descriptor`);
  } else if (infoMatch[1] !== d) {
    fail('modules', `modules/${d}: ModuleInfo name '${infoMatch[1]}' must equal directory name '${d}'`);
  }
  if (/#include\s+["<](agserve\/runtime\/|\.\.\/runtime)/.test(src)) {
    fail('modules', `modules/${d}: must not include runtime headers`);
  }
}
ok('modules', `checked ${moduleDirs.length} module directories and CMake source list`);

// ---------- 3. Core purity & layer boundaries ----------
const coreHeaders = walk(path.join(root, 'core', 'include'), (f) => f.endsWith('.h')).sort();
for (const file of coreHeaders) {
  if (rel(file) === 'core/include/agserve/core/backend/ace_bridge.h') continue;
  const text = fs.readFileSync(file, 'utf8');
  if (/#include\s+[<"](ace\.h|ace_runtime\.h|\.\.\/.*ace_bridge)/.test(text) ||
      /#include\s+["<]agserve\/core\/backend\/ace_bridge\.h[">]/.test(text)) {
    fail('core', `${rel(file)}: core interface headers must stay backend-agnostic (ace_bridge is for modules only)`);
  }
}
const runtimeSources = walk(path.join(root, 'runtime'), (f) => f.endsWith('.cpp') || f.endsWith('.h')).sort();
for (const file of runtimeSources) {
  const text = fs.readFileSync(file, 'utf8');
  if (/#include\s+["<](\.\.\/)+modules\/|#include\s+["<]modules\//.test(text)) {
    fail('core', `${rel(file)}: runtime must query modules via registry, not include module sources`);
  }
}
ok('core', `checked ${coreHeaders.length} core headers and ${runtimeSources.length} runtime files`);

// ---------- 3b. Host service & console structure ----------
const serverFiles = [
  'apps/server/CMakeLists.txt',
  'apps/server/main.cpp',
  'apps/server/http.cpp',
  'apps/server/http.h',
  'apps/server/json.cpp',
  'apps/server/util.cpp',
  'apps/server/metrics.cpp',
  'apps/server/model_manager.cpp',
  'apps/server/chat_template.cpp',
  'apps/server/api_common.cpp',
  'apps/server/api_openai.cpp',
  'apps/server/api_anthropic.cpp',
  'apps/server/api_ollama.cpp',
  'apps/server/api_admin.cpp',
  'apps/server/static_site.cpp',
];
for (const f of serverFiles) {
  if (!fs.existsSync(path.join(root, f))) fail('server', `missing server file: ${f}`);
}
if (!/add_subdirectory\(\s*apps\/server\s*\)/.test(cmake)) {
  fail('server', 'root CMakeLists.txt must add_subdirectory(apps/server)');
}
const serverSources = walk(path.join(root, 'apps', 'server'), (f) => /\.(cpp|h)$/.test(f)).sort();
for (const file of serverSources) {
  const text = fs.readFileSync(file, 'utf8');
  if (/#include\s+["<][^">]*(runtime\/src|\.\.\/src|modules\/|agserve\/modules)/.test(text)) {
    fail('server', `${rel(file)}: server must only use public runtime/core headers`);
  }
  if (/#include\s+["<](ace\.h|ace_runtime\.h)[">]/.test(text)) {
    fail('server', `${rel(file)}: server must not talk to agCompute directly`);
  }
}
const serverRoutes = ['/v1/chat/completions', '/v1/messages', '/api/generate', '/api/admin/overview', '/metrics'];
const serverText = serverSources.map((f) => fs.readFileSync(f, 'utf8')).join('\n');
for (const route of serverRoutes) {
  if (!serverText.includes(route)) fail('server', `server sources never reference required route '${route}'`);
}
ok('server', `checked ${serverSources.length} server sources and required compatibility/admin routes`);

const consoleFiles = [
  'apps/console/package.json',
  'apps/console/vite.config.js',
  'apps/console/index.html',
  'apps/console/src/main.js',
  'apps/console/src/App.vue',
  'apps/console/src/api.js',
  'apps/console/src/style.css',
  'apps/console/src/views/OverviewView.vue',
  'apps/console/src/views/ModelsView.vue',
  'apps/console/src/views/RequestsView.vue',
  'apps/console/src/views/PlaygroundView.vue',
  'apps/console/src/views/ApiView.vue',
  'apps/console/src/views/SystemView.vue',
];
for (const f of consoleFiles) {
  if (!fs.existsSync(path.join(root, f))) fail('console', `missing console file: ${f}`);
}
if (fs.existsSync(path.join(root, 'apps/console/package.json'))) {
  const pkg = JSON.parse(fs.readFileSync(path.join(root, 'apps/console/package.json'), 'utf8'));
  if (!pkg.scripts || !pkg.scripts.build) fail('console', 'apps/console/package.json missing build script');
  if (!pkg.dependencies || !pkg.dependencies.vue) fail('console', 'apps/console must depend on vue');
}
const apiJs = fs.existsSync(path.join(root, 'apps/console/src/api.js'))
  ? fs.readFileSync(path.join(root, 'apps/console/src/api.js'), 'utf8')
  : '';
for (const endpoint of ['/api/admin/overview', '/v1/chat/completions', '/api/admin/models']) {
  if (!apiJs.includes(endpoint)) fail('console', `console api.js does not use required endpoint '${endpoint}'`);
}
const gitignore = fs.readFileSync(path.join(root, '.gitignore'), 'utf8');
for (const ignore of ['apps/console/node_modules/', 'apps/console/dist/']) {
  if (!gitignore.includes(ignore)) fail('console', `.gitignore must ignore ${ignore}`);
}
const readmeText = fs.readFileSync(path.join(root, 'README.md'), 'utf8');
for (const needle of ['agserve-server', 'apps/console', '/v1/chat/completions', '/api/admin/overview']) {
  if (!readmeText.includes(needle)) fail('docs', `README.md does not document '${needle}'`);
}
ok('console', 'checked console source structure, API wiring and docs coverage');

// ---------- 4. Build & tests ----------
function run(check, label, cmd, cmdArgs, cwd = root) {
  try {
    const out = execFileSync(cmd, cmdArgs, {
      cwd,
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'pipe'],
      env: process.env,
    });
    ok(check, label);
    return out;
  } catch (e) {
    const tail = [e.stdout, e.stderr].filter(Boolean).join('\n').trim().split('\n').slice(-25).join('\n');
    fail(check, `${label} failed\n${tail}`);
    return '';
  }
}

if (!skipBuild) {
  const consoleDir = path.join(root, 'apps', 'console');
  const hasNodeModules = fs.existsSync(path.join(consoleDir, 'node_modules'));
  if (hasNodeModules) {
    run('build', 'console build (vite)', 'npm', ['run', 'build'], consoleDir);
  } else if (fs.existsSync(path.join(consoleDir, 'dist', 'index.html'))) {
    ok('build', 'console build skipped (using prebuilt dist; run npm install in apps/console to rebuild)');
  } else {
    ok('build', 'console build skipped (apps/console/node_modules missing; server will serve placeholder page)');
  }
  run('build', 'cmake configure', 'cmake', ['-S', '.', '-B', 'build', '-DCMAKE_BUILD_TYPE=Release']);
  run('build', 'cmake build', 'cmake', ['--build', 'build', '-j', String(Math.max(1, (await import('node:os')).cpus().length))]);
} else {
  ok('build', 'skipped (--quick/--skip-build)');
}

if (!skipTests) {
  run('test', 'ctest', 'ctest', ['--test-dir', 'build', '--output-on-failure']);
} else {
  ok('test', 'skipped (--quick/--skip-tests)');
}

// ---------- Summary ----------
console.log('\nagServe gate summary');
for (const n of notes) console.log(`  PASS [${n.check}] ${n.msg}`);
for (const f of failures) console.log(`  FAIL [${f.check}] ${f.msg}`);
if (failures.length) {
  console.error(`\n${failures.length} check(s) failed`);
  process.exit(1);
}
console.log('\nAll checks passed');
