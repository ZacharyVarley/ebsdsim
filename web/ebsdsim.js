/**
 * ebsdsim in the browser: loads ebsdsim.wasm (Zig) and gives it WebGPU.
 *
 * The module schedules every GPU operation itself; this adapter only carries out its requests
 * (buffers, pipelines, dispatches, copies, submits through the browser's WebGPU API) and
 * resolves them asynchronously. No simulation logic lives here.
 *
 *   import { Ebsdsim } from "./ebsdsim.js";
 *   const es = await Ebsdsim.create({ wasm: "ebsdsim.wasm" });
 *   es.readCif(await file.text(), "Ni.cif");      // or an entry of the crystal library (Library, below)
 *   es.configure({ halfw: 200 });
 *   const back = await es.electrons();            // the electrons that come back out
 *   const summary = await es.simulateMaster({ onBin: (s) => console.log(s.nBinsRun, "of", s.nBins) });
 *   const npz = es.simulationNpz();               // ebsdsim's .npz, as the Python package writes it
 *
 * The module's blocking code suspends on GPU readbacks through WebAssembly JavaScript Promise
 * Integration (Chrome / Edge 137+). Calls are serialized; only cancel() may run while one is
 * suspended. A simulation is one call per energy bin: the sheets and files of the bins done so
 * far can be asked for in between.
 */

const LIMIT_KEYS = ["maxStorageBufferBindingSize", "maxBufferSize", "maxComputeWorkgroupStorageSize", "maxStorageBuffersPerShaderStage",
  "maxComputeInvocationsPerWorkgroup", "maxComputeWorkgroupSizeX"];
const utf8 = new TextDecoder();
const newStats = () => ({ dispatches: 0, submits: 0, reads: 0, waits: 0, waitMs: 0, compileWaitMs: 0, pipelines: 0, pipelineMs: 0 });
const utf8enc = new TextEncoder();
// ── pipeline warm-up across page loads ──
// Browsers compile a WGSL pipeline the first time a page asks for it, which costs 20–1000 ms
// each. The adapter remembers (in localStorage) which pipelines this origin created, and at
// the next load compiles the ones used last in the background, a few at a time and only while no
// work waits for a pipeline of its own. The list belongs to one build of ebsdsim.wasm (its
// fingerprint), so a new build starts a new list. `warm: false` in Ebsdsim.create switches this off.
// A first visit starts from a list shipped with the site (`pipelines.json` beside the wasm,
// recorded by tests/test_web.mjs --save-pipelines) when it belongs to the same build.
const WARM_KEY = "ebsdsim.pipelines.v1";
const WARM_MAX = 40; // (a simulation takes 5 to 25, most of them the same for every crystal)
const WARM_CHARS = 3e6; // localStorage holds about five million characters for the whole site
const WARM_AT_ONCE = 4;

function hashCode(str) {
  let h = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) h = Math.imul(h ^ str.charCodeAt(i), 0x01000193);
  return (h >>> 0).toString(36) + "." + str.length.toString(36);
}

function hashBytes(bytes) {
  const u = new Uint8Array(bytes);
  let h = 0x811c9dc5;
  for (let i = 0; i < u.length; i++) h = Math.imul(h ^ u[i], 0x01000193);
  return (h >>> 0).toString(36) + "." + u.length.toString(36);
}

function loadWarm() {
  try { return JSON.parse(localStorage.getItem(WARM_KEY)); } catch { return null; }
}

async function fetchWarm(url) {
  try {
    const r = await fetch(url);
    return r.ok ? await r.json() : null;
  } catch { return null; }
}

function warmRecord(w) {
  const list = [], codes = {};
  let size = 0;
  for (const [h, entry] of w.list.slice(-WARM_MAX).reverse()) { // most recent first
    const code = w.codes.get(h);
    if (!(h in codes)) size += code.length;
    if (size > WARM_CHARS) break;
    codes[h] = code;
    list.unshift([h, entry]);
  }
  return { fp: w.fp, codes, list };
}

function saveWarm(state) {
  const w = state.warm;
  if (!w || w.timer) return;
  w.timer = setTimeout(() => {
    w.timer = null;
    try { localStorage.setItem(WARM_KEY, JSON.stringify(warmRecord(w))); } catch { /* quota: skip */ }
  }, 1500);
}

function gpuImports(state) {
  const { device } = state;
  const bufs = [null];
  const freeIds = [];
  // pipelines: { pipeline, layout } once compiled (pipeline null while compiling or failed)
  const pipes = [null];
  const modules = new Map();
  // (code hash, entry) → compile promise, shared by the warm-up and createPipeline
  const compiled = new Map();
  let enc = null;
  let pass = null;
  let recorded = [];
  // Pipelines compile asynchronously and in parallel (createComputePipelineAsync). While a
  // pipeline that recorded work uses is still compiling, queue operations are held back in
  // order (`backlog`) and replayed once it is ready, so the module keeps recording ahead and
  // only a wait (a readback) blocks on the compiler.
  let backlog = null;
  let blocking = new Set();
  // Compiling takes seconds of a processor core each, and many at once slow each other down. While work waits for its
  // pipelines, those asked for later are held here, and start when nothing waits any more, or when work needs them.
  let held = [];
  let drained = null;
  const mem = () => state.memory.buffer;
  // (the module's pointers arrive as signed numbers: above 2 GiB they are negative until >>> 0)
  const bytes = (ptr, len) => new Uint8Array(mem(), ptr >>> 0, len);
  const endPass = () => { if (pass) { pass.end(); pass = null; } };
  const encoder = () => (enc ||= device.createCommandEncoder());
  // counters for ze.stats(): what an operation cost in GPU round trips
  const st = state.stats;
  device.addEventListener?.("uncapturederror", (e) => state.errors.push(String(e.error?.message || e.error)));

  const defer = (op) => {
    if (!backlog) {
      backlog = [];
      let resolve;
      drained = { promise: new Promise((r) => (resolve = r)), resolve };
    }
    backlog.push(op);
  };
  const replay = () => {
    const ops = backlog;
    backlog = null;
    for (const op of ops) op();
    drained.resolve();
    drained = null;
    const rest = held;
    held = [];
    for (const p of rest) p.start();
    warmUp();
  };

  // ── operations, issued directly (or replayed from the backlog) ──
  const doDispatch = (p, x, y, z, entries) => {
    if (state.deviceLoss || !p.pipeline) return; // compile failures are reported through takeError
    if (!pass) pass = encoder().beginComputePass();
    pass.setPipeline(p.pipeline);
    pass.setBindGroup(0, device.createBindGroup({ layout: p.layout, entries }));
    pass.dispatchWorkgroups(Math.max(1, x), Math.max(1, y), Math.max(1, z));
  };
  const bindEntries = (bindsPtr, n) => {
    const v = new DataView(mem(), bindsPtr >>> 0, n * 24);
    const entries = [];
    for (let i = 0; i < n; i++) {
      const o = i * 24;
      const size = Number(v.getBigUint64(o + 16, true));
      const resource = { buffer: bufs[v.getUint32(o + 4, true)], offset: Number(v.getBigUint64(o + 8, true)) };
      if (size) resource.size = size;
      entries.push({ binding: v.getUint32(o, true), resource });
    }
    return entries;
  };
  const doSubmit = () => {
    if (!state.deviceLoss) {
      endPass();
      if (enc) { st.submits++; device.queue.submit([enc.finish()]); }
    }
    pass = enc = null;
    for (const b of recorded) b.destroy();
    recorded = [];
    if (state.deviceLoss) return;
    for (const r of state.reads) {
      if (r.promise || !r.issued) continue;
      r.promise = (async () => {
        let mapped = false;
        try {
          await r.staging.mapAsync(GPUMapMode.READ);
          mapped = true;
          // wasm memory may have grown since the read was requested: take a fresh view.
          new Uint8Array(mem(), r.dst, r.size).set(new Uint8Array(r.staging.getMappedRange(), 0, r.size));
        } finally {
          try { if (mapped) r.staging.unmap(); } finally { r.staging.destroy(); }
        }
      })();
      // A rejection can arrive while wasm is suspended on the next batch's file read.
      r.promise.catch(() => {});
    }
  };
  const doDestroy = (b) => { if (enc) recorded.push(b); else b.destroy(); }; // never under an open batch

  const moduleOf = (code) => {
    let module = modules.get(code);
    if (!module) { module = device.createShaderModule({ code }); modules.set(code, module); }
    return module;
  };
  // Compile progress for onCompile listeners: counts restart once everything started has finished.
  const cp = state.compiling;
  const told = () => { for (const fn of cp.listeners) try { fn({ done: cp.done, total: cp.total }); } catch (e) { console.error(e); } };
  const compile = (code, h, entryPoint) => {
    const key = h + "/" + entryPoint;
    let c = compiled.get(key);
    if (!c) {
      // (the test of subgroups may fail: then the kernels do without, and nothing is wrong)
      const test = entryPoint === "probe";
      if (test) device.pushErrorScope("validation");
      if (cp.done === cp.total) cp.done = cp.total = 0;
      cp.total++;
      told();
      c = device.createComputePipelineAsync({ label: entryPoint, layout: "auto", compute: { module: moduleOf(code), entryPoint } });
      if (test) device.popErrorScope().catch(() => {});
      c.finally(() => { cp.done++; told(); }).catch(() => {});
      compiled.set(key, c);
    }
    return c;
  };
  // Compile what this origin used before, the most recent first. Entries that no longer compile leave
  // the list: their errors stay inside an error scope (not reported against a later call).
  const w = state.warm;
  const waiting = [];
  let warming = 0;
  const warmUp = () => {
    while (waiting.length && warming < WARM_AT_ONCE && !blocking.size && !state.deviceLoss) {
      const [h, entry] = waiting.pop();
      if (compiled.has(h + "/" + entry)) continue;
      warming++;
      device.pushErrorScope("validation");
      compile(w.codes.get(h), h, entry).catch(() => {
        const i = w.list.findIndex(([a, b]) => a === h && b === entry);
        if (i >= 0) w.list.splice(i, 1);
        saveWarm(state);
      }).finally(() => { warming--; warmUp(); });
      device.popErrorScope().catch(() => {});
    }
  };
  if (w?.saved) {
    w.list = w.saved.list.filter(([h]) => w.saved.codes[h]);
    for (const [h] of w.list) w.codes.set(h, w.saved.codes[h]);
    waiting.push(...w.list);
    w.saved = null;
    warmUp();
  }

  return {
    limits(out) {
      const v = new DataView(mem(), out >>> 0, 64);
      const L = device.limits;
      v.setBigUint64(0, BigInt(L.maxStorageBufferBindingSize), true);
      v.setBigUint64(8, BigInt(L.maxBufferSize), true);
      v.setUint32(16, L.maxComputeWorkgroupStorageSize, true);
      v.setUint32(20, L.maxStorageBuffersPerShaderStage, true);
      v.setUint32(24, L.minUniformBufferOffsetAlignment, true);
      v.setUint32(28, L.minStorageBufferOffsetAlignment, true);
      v.setUint32(32, device.features.has("shader-f16") ? 1 : 0, true);
      v.setUint32(36, navigator.gpu?.wgslLanguageFeatures?.has?.("packed_4x8_integer_dot_product") ? 1 : 0, true);
      // (Apple GPUs cannot run every kernel with as many threads as they name: src/gpu/api.zig METAL_THREADS)
      v.setUint32(40, Math.min(L.maxComputeInvocationsPerWorkgroup, /apple|metal/i.test(`${state.adapterInfo.vendor} ${state.adapterInfo.architecture}`) ? 256 : Infinity), true);
      v.setUint32(44, device.features.has("subgroups") ? 1 : 0, true);
      v.setUint32(48, state.subgroup[0], true);
      v.setUint32(52, state.subgroup[1], true);
      v.setUint32(56, device.features.has("subgroup-size-control") ? 1 : 0, true);
      v.setUint32(60, /nvidia|amd/i.test(state.adapterInfo.vendor) ? 0 : 1, true);
    },
    info(ptr, cap) {
      const b = utf8enc.encode(state.info).subarray(0, cap);
      bytes(ptr, b.length).set(b);
      return b.length;
    },
    createBuffer(size, usage) {
      const u = usage === 1
        ? GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
        : GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
      const b = device.createBuffer({ size, usage: u });
      const id = freeIds.length ? freeIds.pop() : bufs.length;
      bufs[id] = b;
      return id;
    },
    destroyBuffer(id) {
      const b = bufs[id];
      if (!b) return;
      bufs[id] = null;
      freeIds.push(id);
      if (backlog) defer(() => doDestroy(b)); else doDestroy(b);
    },
    writeBuffer(id, offset, ptr, len) {
      if (state.deviceLoss) return;
      const b = bufs[id];
      if (backlog) {
        const data = bytes(ptr, len).slice();
        defer(() => { if (!state.deviceLoss) device.queue.writeBuffer(b, offset, data); });
      }
      else device.queue.writeBuffer(b, offset, mem(), ptr >>> 0, len);
    },
    // Starts compiling and returns at once; the first dispatch that needs it holds the queue
    // until it is ready.
    createPipeline(codePtr, codeLen, entryPtr, entryLen) {
      const t0 = performance.now();
      st.pipelines++;
      const code = utf8.decode(bytes(codePtr, codeLen));
      const entryPoint = utf8.decode(bytes(entryPtr, entryLen));
      const h = hashCode(code);
      if (w) {
        w.codes.set(h, code);
        const i = w.list.findIndex(([a, b]) => a === h && b === entryPoint);
        if (i >= 0) w.list.splice(i, 1);
        w.list.push([h, entryPoint]); // most recent last
        saveWarm(state);
      }
      const p = { pipeline: null, layout: null, ready: false, start: null };
      p.start = () => {
        p.start = () => {};
        compile(code, h, entryPoint)
        .then((pl) => { p.pipeline = pl; p.layout = pl.getBindGroupLayout(0); })
        .catch((e) => { if (entryPoint !== "probe") state.errors.push(`pipeline ${entryPoint}: ${e.message || e}`); })
        .finally(() => {
          p.ready = true;
          if (blocking.delete(p) && backlog && blocking.size === 0) replay();
        });
      };
      if (blocking.size && !compiled.has(h + "/" + entryPoint)) held.push(p); else p.start();
      pipes.push(p);
      st.pipelineMs += performance.now() - t0;
      return pipes.length - 1;
    },
    pipelineReady(id) { return pipes[id]?.ready ? 1 : 0; },
    dispatch(pipe, x, y, z, bindsPtr, n) {
      st.dispatches++;
      const p = pipes[pipe];
      const entries = bindEntries(bindsPtr, n);
      if (!p.ready) { blocking.add(p); p.start(); }
      if (backlog || !p.ready) defer(() => doDispatch(p, x, y, z, entries));
      else doDispatch(p, x, y, z, entries);
    },
    clearBuffer(id, offset, size) {
      const b = bufs[id];
      const op = () => { if (!state.deviceLoss) { endPass(); encoder().clearBuffer(b, offset, size); } };
      if (backlog) defer(op); else op();
    },
    copyBuffer(src, soff, dst, doff, size) {
      const a = bufs[src];
      const b = bufs[dst];
      const op = () => { if (!state.deviceLoss) { endPass(); encoder().copyBufferToBuffer(a, soff, b, doff, size); } };
      if (backlog) defer(op); else op();
    },
    readBuffer(src, offset, size, dst, seq) {
      if (state.deviceLoss) return;
      st.reads++;
      const a = bufs[src];
      const padded = Math.ceil(size / 4) * 4;
      const staging = device.createBuffer({ size: padded, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const r = { staging, size, dst: dst >>> 0, seq, promise: null, issued: false };
      state.reads.push(r);
      const op = () => {
        if (state.deviceLoss) return;
        endPass();
        encoder().copyBufferToBuffer(a, offset, staging, 0, padded);
        r.issued = true;
      };
      if (backlog) defer(op); else op();
    },
    submit() {
      if (backlog) defer(doSubmit); else doSubmit();
    },
    takeError(ptr, cap) {
      // Late adapter errors belong to the failed GPU operation. CPU exports can still succeed.
      if (state.deviceLoss) { state.errors.length = 0; return 0; }
      if (!state.errors.length) return 0;
      const b = utf8enc.encode(state.errors.shift()).subarray(0, cap);
      bytes(ptr, b.length).set(b);
      return b.length;
    },
    // Suspending import (JS Promise Integration): the module's stack waits here while pipelines
    // still compiling and the submitted reads numbered up to `upto` (all of them: −1) resolve,
    // then resumes as if the call had blocked. Later reads stay pending (the next batch, in
    // flight while this one is taken).
    wait: new WebAssembly.Suspending(async (upto) => {
      const t0 = performance.now();
      st.waits++;
      try {
        if (drained) { await drained.promise; st.compileWaitMs += performance.now() - t0; }
        const k = upto < 0 ? state.reads.length : state.reads.findLastIndex((r) => r.seq <= upto) + 1;
        const reads = state.reads.slice(0, k);
        state.reads = state.reads.slice(k);
        // Keep wasm's destinations alive until every mapping settles, even if one fails.
        const settled = await Promise.allSettled(reads.map((r) => {
          if (!r.promise) r.staging.destroy();
          return r.promise;
        }));
        const failed = settled.find((r) => r.status === "rejected");
        if (failed) throw failed.reason;
        return state.deviceLoss ? 1 : 0;
      } catch (e) { state.errors.push(String(e)); return 1; } finally { st.waitMs += performance.now() - t0; }
    }),
  };
}

// Exports that never wait (plain calls); every other function export may suspend (on the GPU)
// and is called through WebAssembly.promising.
const SYNC_EXPORTS = new Set(["es_alloc", "es_free", "es_version", "es_create", "es_destroy", "es_adapter", "es_error",
  "es_configure", "es_settings", "es_events", "es_cancel", "es_read_cif", "es_set_crystal", "es_edit_crystal", "es_crystal",
  "es_cell_info", "es_load_npz", "es_meta", "es_npz", "es_sector", "es_shader", "es_gpu_counts", "es_profile",
  "es_profile_report", "es_compile_wgsl"]);

// The simulation's summary (src/simulate.zig Summary): [name, type, byte offset].
const SIM_SUMMARY = [["nK", "u32", 0], ["nSites", "u32", 4], ["nBins", "u32", 8], ["nBinsRun", "u32", 12], ["failed", "u32", 16], ["stopped", "bool", 20],
  ["halfw", "u32", 24], ["more", "bool", 28], ["lastChange", "f64", 32],
  ["off", "f64", 40], ["offAsked", "f64", 48], ["doubt", "f64", 56], ["rung", "u32", 64], ["bound", "bool", 68]];
const SIM_SUMMARY_SIZE = 72;
/** How a pattern is computed (rung): a level, or one of the two finer ways the self-check may take. */
export const WAYS = ["fast", "standard", "accurate", "finer", "finest", "careful", "other", "highest", "beyond"];

// The browser's next frame (at once in a page nobody sees: it draws none)
const nextFrame = () => (typeof document === "undefined" || document.hidden ? Promise.resolve() : new Promise((r) => { requestAnimationFrame(() => r()); setTimeout(r, 100); }));

export class Ebsdsim {
  /** Load the module and open a high-performance device with the limits the engine needs. */
  static async create({ wasm = new URL("../zig-out/web/ebsdsim.wasm", import.meta.url), device = null, warm = true, onCompile = null } = {}) {
    let info = "";
    let adapterInfo = {};
    let subgroup = [0, 0];
    if (!device) {
      const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
      if (!adapter) throw new Error("WebGPU is not available");
      const requiredLimits = {};
      for (const k of LIMIT_KEYS) requiredLimits[k] = adapter.limits[k];
      const requiredFeatures = ["shader-f16", "subgroups", "subgroup-size-control"].filter((f) => adapter.features.has(f));
      device = await adapter.requestDevice({ requiredLimits, requiredFeatures });
      const ai = adapter.info || {};
      adapterInfo = Object.fromEntries(["vendor", "architecture", "device", "description"].map((k) => [k, String(ai[k] || "")]));
      subgroup = [ai.subgroupMinSize || 0, ai.subgroupMaxSize || 0];
      info = `${ai.vendor || "gpu"} ${ai.architecture || ai.device || ""}`.trim();
    }
    const compiling = { done: 0, total: 0, listeners: onCompile ? [onCompile] : [] };
    const state = { device, memory: null, reads: [], errors: [], info, subgroup, adapterInfo: Object.freeze(adapterInfo), deviceLoss: null,
      listeners: [], stats: newStats(), compiling };
    // An operation may be suspended. Let it unwind through wait and leave wasm alone here.
    device.lost?.then(({ reason, message }) => {
      state.deviceLoss = Object.freeze({ reason, message });
      const ev = { kind: "deviceLost", ...state.deviceLoss };
      for (const fn of state.listeners) try { fn(ev); } catch (e) { console.error(e); }
    });
    const warmOn = warm && typeof localStorage !== "undefined";
    // This origin's own list when it belongs to this build; else the shipped one, downloaded
    // alongside the wasm on a first visit (or after the wasm changed).
    const own = warmOn ? loadWarm() : null;
    const shippedUrl = new URL("pipelines.json", new URL(wasm, location.href));
    const shipped = warmOn && !own ? fetchWarm(shippedUrl) : null;
    const bytes = await (await fetch(wasm)).arrayBuffer();
    if (warmOn) {
      const fp = hashBytes(bytes);
      let saved = own?.fp === fp ? own : null;
      if (!saved) {
        const ship = await (shipped || fetchWarm(shippedUrl));
        saved = ship?.fp === fp ? ship : null;
      }
      state.warm = { fp, saved, codes: new Map(), list: [], timer: null };
    }
    const env = {
      es_log(ptr, len) { console.warn("ebsdsim:", utf8.decode(new Uint8Array(state.memory.buffer, ptr >>> 0, len))); },
      // progress events from long operations (a simulation): one JSON object each
      es_event(ptr, len) {
        const ev = JSON.parse(utf8.decode(new Uint8Array(state.memory.buffer, ptr >>> 0, len)));
        for (const fn of state.listeners) try { fn(ev); } catch (e) { console.error(e); }
      },
    };
    if (typeof WebAssembly.Suspending !== "function") throw new Error("this browser lacks WebAssembly JS Promise Integration (Chrome / Edge 137+)");
    const { instance } = await WebAssembly.instantiate(bytes, { esgpu: gpuImports(state), env });
    state.memory = instance.exports.memory;
    const x = {};
    for (const [k, v] of Object.entries(instance.exports)) {
      x[k] = typeof v === "function" && !SYNC_EXPORTS.has(k) ? WebAssembly.promising(v) : v;
    }
    return new Ebsdsim(x, state);
  }

  constructor(x, state) {
    this.x = x;
    this.state = state;
    this._queue = Promise.resolve();
    this._run = null; // the simulation under way: { stop }
    this.e = x.es_create();
    if (!this.e) throw new Error("ebsdsim: engine creation failed");
  }

  get device() { return this.state.device; }
  get deviceLost() { return this.state.deviceLoss; }
  get adapterInfo() { return this.state.adapterInfo; }
  get mem() { return this.state.memory.buffer; }

  get version() {
    const p = this.x.es_version();
    const u = new Uint8Array(this.mem, p, 32);
    return utf8.decode(u.subarray(0, u.indexOf(0)));
  }

  /** Call fn({ done, total }) as pipelines compile (total counts the current burst). */
  onCompile(fn) {
    this.state.compiling.listeners.push(fn);
    fn({ done: this.state.compiling.done, total: this.state.compiling.total });
  }

  /** The pipelines this page created, as the warm-up list (pipelines.json) records them. */
  warmList() { return this.state.warm ? warmRecord(this.state.warm) : null; }

  /** GPU traffic since the last call, then reset. */
  stats() {
    const s = { ...this.state.stats };
    Object.assign(this.state.stats, newStats());
    return s;
  }

  /** Listen to progress and deviceLost events; returns an unsubscribe. */
  onEvent(fn) {
    this.state.listeners.push(fn);
    return () => { this.state.listeners = this.state.listeners.filter((f) => f !== fn); };
  }

  // ── plumbing ──

  /** Temporary wasm allocations for one call, freed afterwards (each at least 8 bytes, so 8-aligned). */
  _frame(fn) {
    const held = [];
    const f = {
      alloc: (n) => { const p = this.x.es_alloc(Math.max(n, 8)) >>> 0; if (!p) throw new Error("ebsdsim: out of memory"); held.push([p, Math.max(n, 8)]); return p; },
      f32: (arr) => { const p = f.alloc(arr.length * 4); new Float32Array(this.mem, p, arr.length).set(arr); return p; },
      u64: (arr) => { const p = f.alloc(arr.length * 8); const v = new BigUint64Array(this.mem, p, arr.length); for (let i = 0; i < arr.length; i++) v[i] = BigInt(arr[i]); return p; },
      str: (s) => { const b = utf8enc.encode(s); const p = f.alloc(b.length); new Uint8Array(this.mem, p, b.length).set(b); return [p, b.length]; },
    };
    const done = () => { for (const [p, n] of held) this.x.es_free(p, n); };
    let out;
    try { out = fn(f); } catch (e) { done(); throw e; }
    if (out instanceof Promise) return out.finally(done);
    done();
    return out;
  }

  _read(layout, p) {
    const v = new DataView(this.mem);
    const o = {};
    for (const [k, t, off] of layout) {
      const a = p + off;
      const many = /^(u32|i32|f64)x(\d+)$/.exec(t);
      if (many) {
        const size = many[1] === "f64" ? 8 : 4;
        o[k] = Array.from({ length: +many[2] }, (_, i) => (many[1] === "f64" ? v.getFloat64(a + size * i, true) : many[1] === "i32" ? v.getInt32(a + size * i, true) : v.getUint32(a + size * i, true)));
        continue;
      }
      o[k] = t === "u32" ? v.getUint32(a, true) : t === "bool" ? !!v.getUint32(a, true) : t === "u64" ? Number(v.getBigUint64(a, true)) : v.getFloat64(a, true);
    }
    return o;
  }

  _error() {
    return this._frame((f) => {
      const p = f.alloc(1024);
      const n = this.x.es_error(this.e, p, 1024);
      return utf8.decode(new Uint8Array(this.mem, p, n));
    });
  }

  _check(rc, what) {
    const err = this._error();
    if (Number(rc) < 0) {
      // A native failure can arrive before device.lost and take precedence in es_error.
      const detail = [err || rc, ...this.state.errors.splice(0)].join("; ");
      throw new Error(`${what}: ${detail}`);
    }
    if (err) throw new Error(`${what}: ${err}`);
    return Number(rc);
  }

  _deviceLossError(detail = "") {
    const { reason, message } = this.deviceLost;
    const error = new Error(`GPU device lost (${reason})${message ? `: ${message}` : ""}.${detail ? ` ${detail}.` : ""} Reload the page to continue.`);
    error.name = "GPUDeviceLost";
    return error;
  }

  /** Calls are serialized: one operation on the module at a time (only cancel() may interleave). */
  _serial(fn) {
    const run = this._queue.then(() => {
      if (this.deviceLost) throw this._deviceLossError();
      return fn();
    });
    this._queue = run.catch(() => {});
    return run;
  }

  _text(call, cap = 256) {
    return this._frame((f) => {
      const p = f.alloc(cap);
      return utf8.decode(new Uint8Array(this.mem, p, call(p, cap)));
    });
  }

  get adapter() { return this._text((p, cap) => this.x.es_adapter(this.e, p, cap)); }

  /** Ask the running simulation to stop: the energy bins it finished stay. */
  cancel() {
    if (this._run) this._run.stop = true;
    this.x.es_cancel(this.e);
  }

  // ── settings ──

  /** Apply settings (see src/settings.zig for the keys: ebsdsim's keyword arguments; an unknown key is an error). */
  configure(obj) {
    return this._frame((f) => {
      const [p, n] = f.str(JSON.stringify(obj));
      this._check(this.x.es_configure(this.e, p, n), "configure");
    });
  }

  get settings() {
    return this._frame((f) => {
      let cap = 8192, p = f.alloc(cap), n = this.x.es_settings(this.e, p, cap);
      if (n > cap) { cap = n; p = f.alloc(cap); n = this.x.es_settings(this.e, p, cap); }
      return JSON.parse(utf8.decode(new Uint8Array(this.mem, p, n)));
    });
  }

  // ── the crystal (src/sim/) ──

  /** Set the crystal from a CIF's text, which the engine reads into its International Tables standard setting
   *  (throwing, with the reason, on a file that disagrees with itself); `source` names it in the file's
   *  metadata. Returns crystal(). */
  readCif(text, source = "cif") {
    return this._frame((f) => {
      const [p, n] = f.str(text);
      const [sp, sn] = f.str(source);
      this._check(this.x.es_read_cif(this.e, p, n, sp, sn), "read_cif");
      return this.crystal();
    });
  }
  /** Set the crystal to simulate, already in its standard setting: { space_group, cell: [a, b, c, α, β, γ] (Å,
   *  degrees), sites: [{ z or symbol, xyz, occupancy, b_iso (Å²) }] }. Returns crystal(). */
  setCrystal(crystal) {
    return this._frame((f) => {
      const [p, n] = f.str(JSON.stringify(crystal));
      this._check(this.x.es_set_crystal(this.e, p, n), "set_crystal");
      return this.crystal();
    });
  }

  /** Change the crystal set: `cell` [a, b, c, α, β, γ] (Å, degrees; what its family ties follows the free
   *  parameters), `sites` one { occupancy, b_iso (Å²) } a site in order (either left out to keep it). How it was
   *  read is kept. Returns crystal(). */
  editCrystal({ cell, sites } = {}) {
    return this._frame((f) => {
      const [p, n] = f.str(JSON.stringify({ ...(cell ? { cell } : {}), ...(sites ? { sites } : {}) }));
      this._check(this.x.es_edit_crystal(this.e, p, n), "edit_crystal");
      return this.crystal();
    });
  }

  /** The crystal set: { space_group, name (short H-M), point_group (as the master is folded by), centring,
   *  centrosymmetric, cell (Å, degrees), free (which of its six parameters are free), volume_nm3, density (g/cm³), average_z, average_a, sites: [{ symbol, z, xyz,
   *  occupancy, b_iso (Å²), multiplicity }], reading (from a CIF: symmetry_provenance, setting, setting_note,
   *  declared, cell_as_read, sites_as_read, sites_given_default_b, …; else null) }. */
  crystal() {
    return this._frame((f) => {
      const n = Number(this.x.es_crystal(this.e, 0, 0));
      this._check(n < 0 ? -1 : 0, "crystal");
      const p = f.alloc(n);
      this.x.es_crystal(this.e, p, n);
      return JSON.parse(utf8.decode(new Uint8Array(this.mem, p, n)));
    });
  }

  /** A JSON export's text, parsed: `fn(e, out, cap)` returns the length (and copies when cap suffices) or −1. */
  _json(fn, name) {
    return this._frame((f) => {
      const n = Number(fn(this.e, 0, 0));
      this._check(n < 0 ? -1 : 0, name);
      const p = f.alloc(n);
      fn(this.e, p, n);
      return JSON.parse(utf8.decode(new Uint8Array(this.mem, p, n)));
    });
  }

  /** The crystal's cell for a picture: { basis (the lattice vectors a, b, c as rows, Å, Cartesian, a along x),
   *  sites: [{ symbol, z, colour, ball (radius, Å) }], atoms (every atom of the cell, four numbers each: its
   *  place in the cell, from 0 to below 1, and its site) }. */
  cellInfo() { return this._json((e, p, n) => this.x.es_cell_info(e, p, n), "cell_info"); }

  /** The electrons that come back out of the crystal, from the transport equation (no random numbers), under the
   *  settings voltage_kv, sigma_deg, band_gap_ev and energy_binwidth_keV. All numbers are per incoming electron.
   *  Resolves to { beam_kv, tilt_deg, gap_ev, electrons_back, share_last2 (the electrons within 2 % of the beam's
   *  energy), mean_free_path_nm: { elastic, loss }, mean_depth_nm: { elastic, thermal, turning } (below the
   *  surface), loss_ev, loss_width_ev (the energy lost at each node, and the width it stands for), cos, cos_weight
   *  (exit angle to the surface normal), azimuth_deg (0 to 180; 0: away from the beam's source), exit (per loss
   *  node: electrons per steradian, cos slowest), depth: { elastic, thermal, turning } (where the last elastic
   *  collision, the last one that shook an atom, and the deepest point lie: z_nm, dz_nm, and density, the electrons
   *  per loss node and depth step), bins: [{ kv, kv_low, weight, escape_nm: { elastic, thermal_no_loss, thermal }, share_no_loss }] (the energy
   *  bins, least loss first; escape_nm is no depth but the mean way from that collision to the surface along the
   *  direction the electron leaves in), time_ms }. The engine computes it once for the same input. */
  electrons() {
    return this._serial(() => this._frame(async (f) => {
      const t0 = performance.now();
      const n = Number(await this.x.es_electrons(this.e, 0, 0));
      this._check(n < 0 ? -1 : 0, "electrons");
      const time_ms = performance.now() - t0;
      const p = f.alloc(n);
      await this.x.es_electrons(this.e, p, n);
      return { ...JSON.parse(utf8.decode(new Uint8Array(this.mem, p, n))), time_ms };
    }));
  }

  // ── the master pattern ──

  /** Simulate the crystal's master pattern under the settings, one energy bin at a time (progress events stage
   *  "simulate"). After each bin `onBin(summary)` is awaited, then the browser gets a frame: in it, and until the
   *  next bin starts, simulatedSheets, meta and simulationNpz work on the bins done so far. The crystal
   *  and the settings must stay as they are until it is done. Resolves to the summary { nK (directions), nSites,
   *  nBins and nBinsRun (energy bins given and solved), failed (directions without an answer), stopped (the last
   *  bin changed too little to go on), halfw, more, lastChange (the last bin's relative change of the pattern), ms
   *  (of the calculation itself, without onBin), cancelled }. After cancel() it resolves with the bins done, or rejects ("Cancelled") when there are none. */
  async simulateMaster({ onBin = null } = {}) {
    const run = this._run = { stop: false };
    let summary = null, ms = 0;
    const call = (name) => this._serial(() => this._frame(async (f) => {
      if (this._run !== run) throw new Error("simulate: another simulation took its place");
      if (run.stop) this.x.es_cancel(this.e);
      const o = f.alloc(SIM_SUMMARY_SIZE), t0 = performance.now();
      const code = await this.x[name](this.e, o);
      ms += performance.now() - t0;
      this._check(code, "simulate");
      return this._read(SIM_SUMMARY, o);
    }));
    try {
      let more = (await call("es_simulate_begin")).more;
      while (more) {
        summary = { ...await call("es_simulate_step"), ms, cancelled: false };
        more = summary.more;
        if (onBin) { await onBin(summary); await nextFrame(); }
      }
    } catch (e) {
      if (!summary || !/Cancelled/.test(e.message)) throw e;
      summary = { ...summary, more: false, cancelled: true };
    } finally { if (this._run === run) this._run = null; }
    return summary;
  }

  /** A master pattern's .npz file (ebsdsim's layout; Uint8Array or ArrayBuffer) in place of the last
   *  simulation. Returns its summary (as simulateMaster's, without ms and cancelled). */
  loadNpz(bytes) {
    const b = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
    return this._frame((f) => {
      const p = f.alloc(b.length);
      new Uint8Array(this.mem, p, b.length).set(b);
      const o = f.alloc(SIM_SUMMARY_SIZE);
      this._check(this.x.es_load_npz(this.e, p, b.length, o), "load_npz");
      return this._read(SIM_SUMMARY, o);
    });
  }

  /** The last simulation's metadata (the .npz file's meta_json), parsed: the crystal, the settings, and per energy
   *  bin how it was solved (bin_solvers) and for which way out of the crystal (bin_escape_nm). (Files written by Python may hold
   *  NaN and Infinity, which JSON has not: they are read as null.) */
  meta() {
    return this._frame((f) => {
      const n = Number(this.x.es_meta(this.e, 0, 0));
      this._check(n < 0 ? -1 : 0, "meta");
      const p = f.alloc(n);
      this.x.es_meta(this.e, p, n);
      const text = utf8.decode(new Uint8Array(this.mem, p, n));
      try { return JSON.parse(text); } catch { return JSON.parse(text.replace(/([:,[]\s*)-?(?:Infinity|NaN)(?=\s*[,\]}])/g, "$1null")); }
    });
  }

  /** The last simulation's master: { side, sheets: Float32Array(2 · side²) } (north, then south), normalized to
   *  zero mean and unit variance; of one energy bin and one site alone when given. */
  simulatedSheets({ bin = null, site = null } = {}) {
    return this._frame(async (f) => {
      const side = await this.x.es_sheets(this.e, bin ?? -1, site ?? -1, 0, 0, 0);
      this._check(side < 0 ? -1 : 0, "sheets");
      const n = 2 * side * side;
      const p = f.alloc(n * 4);
      this._check(await this.x.es_sheets(this.e, bin ?? -1, site ?? -1, 0, p, n) < 0 ? -1 : 0, "sheets");
      return { side, sheets: new Float32Array(this.mem, p, n).slice() };
    });
  }

  /** The bounding normals of the last simulation's fundamental sector, [[x, y, z], …]: a direction is
   *  inside when it is on the positive side of all (none: the whole sphere). */
  sector() {
    return this._frame((f) => {
      const p = f.alloc(8 * 24), n = this.x.es_sector(this.e, p, 24);
      this._check(n < 0 ? -1 : 0, "sector");
      const v = new Float64Array(this.mem, p, 3 * n);
      return Array.from({ length: n }, (_, i) => [...v.subarray(3 * i, 3 * i + 3)]);
    });
  }

  /** simulatedSheets once no other call is under way. */
  sheets(part) { return this._serial(() => this.simulatedSheets(part)); }

  /** The last simulation as an .npz file in ebsdsim's layout (Uint8Array). */
  simulationNpz() {
    return this._frame((f) => {
      const at = f.alloc(8), n = Number(this.x.es_npz(this.e, at));
      this._check(n < 0 ? -1 : 0, "npz");
      try {
        return new Uint8Array(this.mem, new DataView(this.mem).getUint32(at, true), n).slice();
      } finally {
        this.x.es_npz(this.e, 0);
      }
    });
  }
}

/** The crystal library (crystals.npz: the inorganic crystals of the Crystallography Open Database), searched by
 *  the engine's own module, in an instance without a graphics card: it runs in a worker as well.
 *
 *   const lib = await Library.open({ wasm: "ebsdsim.wasm", file: "crystals.npz" });
 *   lib.search({ elements: [26, 16], only: true });      // how many (the query: src/library.zig Query)
 *   lib.rows(0, 20);                                     // the first of them
 *   es.readCif(lib.cif(4320486), "Ni (COD 4320486)"); */
export class Library {
  static async open({ wasm, file }) {
    // (none of the engine's imports are called: there is no engine)
    const none = new Proxy({}, { get: () => () => 0 });
    const [{ instance }, bytes] = await Promise.all([
      WebAssembly.instantiateStreaming(fetch(wasm), { esgpu: none, env: none }),
      fetch(file).then((r) => { if (!r.ok) throw new Error(`crystal library: ${r.status} ${r.statusText}`); return r.arrayBuffer(); }),
    ]);
    const x = instance.exports, n = bytes.byteLength, p = x.es_alloc(n) >>> 0;
    if (!p) throw new Error("crystal library: out of memory");
    new Uint8Array(x.memory.buffer, p, n).set(new Uint8Array(bytes));
    const l = x.es_library_open(p, n);
    x.es_free(p, n);
    if (!l) throw new Error("crystal library: not readable");
    return new Library(x, l);
  }

  constructor(x, l) { this.x = x; this.l = l; }

  _text(call) {
    const n = Number(call(0, 0));
    if (n < 0) return null;
    const p = this.x.es_alloc(Math.max(n, 8)) >>> 0;
    call(p, n);
    const s = utf8.decode(new Uint8Array(this.x.memory.buffer, p, n));
    this.x.es_free(p, Math.max(n, 8));
    return s;
  }

  /** Search: how many entries were found. */
  search(query = {}) {
    const b = utf8enc.encode(JSON.stringify(query)), p = this.x.es_alloc(Math.max(b.length, 8)) >>> 0;
    new Uint8Array(this.x.memory.buffer, p, b.length).set(b);
    const n = Number(this.x.es_library_search(this.l, p, b.length));
    this.x.es_free(p, Math.max(b.length, 8));
    if (n < 0) throw new Error("crystal library: query not understood");
    return n;
  }

  /** `count` of the entries found, from the `from`th on. */
  rows(from, count) { return JSON.parse(this._text((p, n) => this.x.es_library_rows(this.l, from, count, p, n)) ?? "[]"); }

  /** An entry as a CIF file's text, by its COD number (null: there is none). */
  cif(cod) { return this._text((p, n) => this.x.es_library_cif(this.l, cod, p, n)); }
}
