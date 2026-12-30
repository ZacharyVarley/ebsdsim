#!/usr/bin/env node
// Static web build: dist/web/ is the deployable site (any static host; WebGPU needs HTTPS or
// localhost). No bundler and no npm dependencies: the app is plain ES modules.
//   zig build wasm && node scripts/build_web.mjs
//
// Layout (the same paths the app uses in the repo through scripts/serve.mjs aliases):
//   index.html css/ js/             web/app
//   crystals.npz, COD-NOTICE.txt    data (the crystal library, its source and license)
//   ebsdsim/ebsdsim.wasm, .js       zig-out/web, web/ebsdsim.js (the engine; its WGSL is compiled in)
import { cpSync, existsSync, mkdirSync, rmSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = resolve(fileURLToPath(new URL("..", import.meta.url)));
const OUT = join(ROOT, "dist", "web");
const wasm = join(ROOT, "zig-out", "web", "ebsdsim.wasm");
if (!existsSync(wasm)) {
  console.error("zig-out/web/ebsdsim.wasm missing: run `zig build wasm` first");
  process.exit(1);
}
rmSync(OUT, { recursive: true, force: true });
mkdirSync(join(OUT, "ebsdsim"), { recursive: true });
for (const d of ["index.html", "css", "js"]) cpSync(join(ROOT, "web", "app", d), join(OUT, d), { recursive: true });
for (const f of ["crystals.npz", "COD-NOTICE.txt", "CC0-1.0.txt"]) cpSync(join(ROOT, "data", f), join(OUT, f));
cpSync(wasm, join(OUT, "ebsdsim", "ebsdsim.wasm"));
cpSync(join(ROOT, "web", "ebsdsim.js"), join(OUT, "ebsdsim", "ebsdsim.js"));
console.log(`built ${OUT}`);
