#!/usr/bin/env node
// The web app end to end in headless Chrome (WebGPU), driven over the DevTools protocol with no
// npm packages (Node 22+: the built-in WebSocket).
//
//   node tests/test_web.mjs                        the repo's app (zig build wasm first)
//   node tests/test_web.mjs --dir dist/web         a built site, under /ebsdsim/ as on GitHub Pages
//   CHROME=/path/to/chrome node tests/test_web.mjs
//   node tests/test_web.mjs --dir dist/web --save-pipelines dist/web/ebsdsim/pipelines.json
//                                                  … and record the pipelines it compiled: the
//                                                  site's first-visit warm-up (web/ebsdsim.js)
//
// The library searched; the cell drawn; GaN (no center of symmetry, two sites): its backscattered
// electrons, then its pattern, drawn while it is computed; one energy bin and one site alone; the
// projections; the .npz saved and opened again; a crystal edited; nickel; a simulation stopped on
// the way; one pattern from both solvers. Fails on any error the page logs.
import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { inflateSync } from "node:zlib";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const args = process.argv.slice(2);
const dir = args.includes("--dir") ? args[args.indexOf("--dir") + 1] : null;
const savePipelines = args.includes("--save-pipelines") ? args[args.indexOf("--save-pipelines") + 1] : null;
const port = 4300 + Math.floor(Math.random() * 500);
const base = dir ? "/ebsdsim/" : "/";
const appUrl = `http://127.0.0.1:${port}${base}${dir ? "" : "web/app/"}`;

function chromePath() {
  if (process.env.CHROME) return process.env.CHROME;
  const c = {
    darwin: ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "/Applications/Chromium.app/Contents/MacOS/Chromium"],
    win32: ["C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe", "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe"],
    linux: ["/usr/bin/google-chrome", "/usr/bin/google-chrome-stable", "/usr/bin/chromium", "/usr/bin/chromium-browser"],
  }[process.platform] || [];
  const found = c.find((p) => existsSync(p));
  if (!found) throw new Error("no Chrome found; set CHROME");
  return found;
}

const failures = [];
const check = (name, ok, info = "") => {
  console.log(`${ok ? "ok  " : "FAIL"} ${name}${info ? "  " + info : ""}`);
  if (!ok) failures.push(name);
};

// ── the static server and the browser ──
const server = spawn(process.execPath, [join(ROOT, "scripts", "serve.mjs"), "--port", String(port), ...(dir ? ["--dir", dir, "--base", "ebsdsim"] : [])], { stdio: "ignore" });
const profile = mkdtempSync(join(tmpdir(), "ebsdsim-chrome-"));
const flags = [
  "--headless=new", "--remote-debugging-port=0", `--user-data-dir=${profile}`, "--no-first-run", "--no-default-browser-check",
  "--enable-unsafe-webgpu", "--ignore-gpu-blocklist", "--enable-features=Vulkan", "--window-size=1920,1080",
  ...(process.env.CHROME_FLAGS || "").split(" ").filter(Boolean), // (e.g. --use-webgpu-adapter=swiftshader)
];
const chrome = spawn(chromePath(), [...flags, "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
const cleanup = () => {
  try { chrome.kill(); } catch { /* gone */ }
  try { server.kill(); } catch { /* gone */ }
  try { rmSync(profile, { recursive: true, force: true }); } catch { /* locked */ }
};
process.on("exit", cleanup);

const wsUrl = await new Promise((res, rej) => {
  let err = "";
  const t = setTimeout(() => rej(new Error("Chrome did not start: " + err.slice(-500))), 30000);
  chrome.stderr.on("data", (d) => {
    err += d;
    const m = /DevTools listening on (ws:\/\/\S+)/.exec(err);
    if (m) { clearTimeout(t); res(m[1]); }
  });
});

// ── a minimal DevTools protocol client ──
const ws = new WebSocket(wsUrl);
await new Promise((r, j) => { ws.onopen = r; ws.onerror = j; });
let seq = 0;
const pending = new Map();
// the page's console errors and uncaught exceptions, with their stacks: what an error in the
// app's log came from (printed by "no errors in the log")
const pageErrors = [];
const stackOf = (st) => (st?.callFrames || []).slice(0, 6).map((f) => `${f.functionName || "(anonymous)"} ${f.url.split("/").pop()}:${f.lineNumber + 1}:${f.columnNumber + 1}`).join(" < ");
ws.onmessage = (ev) => {
  const m = JSON.parse(ev.data);
  if (m.method === "Runtime.consoleAPICalled" && m.params.type === "error") {
    pageErrors.push(`${m.params.args.map((a) => a.description || a.value || "").join(" ")} [${stackOf(m.params.stackTrace)}]`);
  } else if (m.method === "Runtime.exceptionThrown") {
    const d = m.params.exceptionDetails;
    pageErrors.push(`${d.exception?.description || d.text} [${stackOf(d.stackTrace)}]`);
  }
  if (m.id && pending.has(m.id)) {
    const { res, rej } = pending.get(m.id);
    pending.delete(m.id);
    if (m.error) rej(new Error(m.error.message)); else res(m.result);
  }
};
const send = (method, params = {}, sessionId) => new Promise((res, rej) => {
  const id = ++seq;
  pending.set(id, { res, rej });
  ws.send(JSON.stringify({ id, method, params, ...(sessionId ? { sessionId } : {}) }));
});
const { targetId } = await send("Target.createTarget", { url: "about:blank" });
const { sessionId } = await send("Target.attachToTarget", { targetId, flatten: true });
const evaluate = async (expr, timeout = 300000) => {
  const r = await send("Runtime.evaluate", { expression: `(async () => { ${expr} })()`, awaitPromise: true, returnByValue: true, timeout }, sessionId);
  if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
  return r.result.value;
};
await send("Runtime.enable", {}, sessionId);
await send("Emulation.setDeviceMetricsOverride", { width: 1920, height: 1080, deviceScaleFactor: 1, mobile: false }, sessionId);
await send("Page.navigate", { url: appUrl }, sessionId);

// Set a control of the left column, found by its setting's key, as a user would set it.
const setField = (key, value) => `{
  const el = document.querySelector('.field[data-key=${JSON.stringify(key)}]');
  const input = el.querySelector("input, select");
  if (input.type === "checkbox") input.checked = ${JSON.stringify(value === true)}; else input.value = ${JSON.stringify(String(value))};
  input.dispatchEvent(new Event("change"));
  await new Promise((r) => setTimeout(r, 60));
}`;
const click = (selector) => evaluate(`document.querySelector(${JSON.stringify(selector)}).click();`);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
// Wait until an expression of the page holds (false if it never does).
const until = (expr, seconds = 60) => evaluate(`for (let i = 0; i < ${seconds * 20}; i++) { if (${expr}) return true; await new Promise((r) => setTimeout(r, 50)); } return false;`);

// What the screen shows of an element (a PNG): the graphics card draws straight to the canvases, and
// only the screen has the result. It is there some time after a click, on a slow card long after:
// steady waits until it stays the same, changed until it differs from an earlier one.
const shot = async (selector) => {
  const clip = await evaluate(`const r = document.querySelector(${JSON.stringify(selector)}).getBoundingClientRect(); return { x: r.x, y: r.y, width: r.width, height: r.height, scale: 1 };`);
  return clip.width && clip.height ? (await send("Page.captureScreenshot", { format: "png", clip }, sessionId)).data : "";
};
// A PNG's bytes, its rows' filters undone (8 bits a channel, as Chrome writes them).
function pixels(png) {
  const b = Buffer.from(png, "base64"), parts = [];
  for (let at = 8; at < b.length; at += 12 + b.readUInt32BE(at)) if (b.toString("latin1", at + 4, at + 8) === "IDAT") parts.push(b.subarray(at + 8, at + 8 + b.readUInt32BE(at)));
  const x = inflateSync(Buffer.concat(parts)), height = b.readUInt32BE(20), n = { 2: 3, 6: 4 }[b[25]], row = n * b.readUInt32BE(16), out = Buffer.alloc(row * height);
  for (let y = 0; y < height; y++) {
    const filter = x[y * (row + 1)];
    for (let i = 0; i < row; i++) {
      const l = i < n ? 0 : out[y * row + i - n], u = y ? out[(y - 1) * row + i] : 0, c = i < n || !y ? 0 : out[(y - 1) * row + i - n];
      const [pl, pu, pc] = [Math.abs(u - c), Math.abs(l - c), Math.abs(l + u - 2 * c)];
      out[y * row + i] = x[y * (row + 1) + 1 + i] + [0, l, u, (l + u) >> 1, pl <= pu && pl <= pc ? l : pu <= pc ? u : c][filter];
    }
  }
  return out;
}
// (two pictures of the same page differ by a step of 1 here and there, and at a pixel or two by more: Chrome's smoothing of edges)
const same = (a, b) => { if (a === b) return true; if (!a || !b) return false; const [p, q] = [pixels(a), pixels(b)]; if (p.length !== q.length) return false; let n = 0; for (let i = 0; i < p.length; i++) if (Math.abs(p[i] - q[i]) > 3) n++; return n <= 30; };
const steady = async (selector) => { let a = await shot(selector); for (let i = 0; i < 60; i++) { await sleep(150); const b = await shot(selector); if (same(a, b)) return a; a = b; } return a; };
const changed = async (selector, from) => { for (let i = 0; i < 60; i++) { if (!same(await shot(selector), from)) return true; await sleep(100); } return false; };

// Search the library and take the first crystal found.
const pick = (text) => evaluate(`
  const box = document.getElementById("lib-text");
  box.focus();
  box.value = ${JSON.stringify(text)};
  box.dispatchEvent(new Event("input", { bubbles: true }));
  await new Promise((r) => setTimeout(r, 400));
  const found = document.getElementById("lib-count").textContent;
  box.dispatchEvent(new KeyboardEvent("keydown", { key: "Enter", bubbles: true }));
  for (let i = 0; i < 100 && !document.getElementById("library").hidden; i++) await new Promise((r) => setTimeout(r, 50));
  for (let i = 0; i < 100 && !document.getElementById("crystal").textContent.includes(${JSON.stringify(text)}); i++) await new Promise((r) => setTimeout(r, 50));
  return { found, name: document.getElementById("crystal-name").textContent, group: document.getElementById("crystal-group").textContent, all: document.getElementById("crystal").textContent };`);
const NOT_BUSY = `document.getElementById("app").dataset.busy !== "1"`;

try {
  for (let i = 0; i < 200 && !(await evaluate(`return document.readyState === "complete" && !!document.getElementById("app");`).catch(() => false)); i++) await sleep(100);
  const ready = await evaluate(`
    const status = document.getElementById("status");
    for (let i = 0; i < 1200 && !(document.getElementById("app").dataset.crystal === "1" && /crystals/.test(document.getElementById("lib-text").placeholder)) && !status.classList.contains("err"); i++) await new Promise((r) => setTimeout(r, 50));
    return { status: status.textContent, adapter: document.getElementById("adapter").textContent, ok: !!window.es, crystal: document.getElementById("crystal-name").textContent, search: document.getElementById("lib-text").placeholder };`);
  check("the app starts on WebGPU with a crystal of its library", ready.ok && ready.crystal === "Ni" && /54,462/.test(ready.search), JSON.stringify(ready));
  if (!ready.ok) throw new Error("no WebGPU: " + ready.status);

  // the crystal's cell, drawn with one and with many cells
  const cell = await steady("#cell-well");
  await evaluate(`const n = document.querySelector("#cells input"); n.value = "10"; n.dispatchEvent(new Event("change", { bubbles: true }));`);
  const cells = { drawn: cell.length > 20000, changed: await changed("#cell-well", cell), three: await evaluate(`return [...document.querySelectorAll("#cells input")].map((e) => e.value).join();`) };
  await evaluate(`const n = document.querySelector("#cells input"); n.value = "1"; n.dispatchEvent(new Event("change", { bubbles: true }));`);
  check("the cell is drawn, up to 10 along each edge", cells.drawn && cells.changed && cells.three === "10,10,10", JSON.stringify(cells));

  // the library: by elements and density, and a temperature that shows
  const search = await evaluate(`
    const set = async (id, v) => { const e = document.getElementById(id); e.value = v; e.dispatchEvent(new Event("input", { bubbles: true })); e.dispatchEvent(new Event("change", { bubbles: true })); await new Promise((r) => setTimeout(r, 300)); };
    const rows = () => [...document.querySelectorAll("#lib-rows .lib-row")].map((r) => r.textContent);
    document.getElementById("lib-text").focus();
    await set("lib-text", "");
    for (const z of [26, 16]) document.querySelector('#lib-elements [data-z="' + z + '"]').click();
    if (!document.getElementById("lib-only").checked) document.getElementById("lib-only").click();
    await set("lib-density-lo", "4.8");
    await set("lib-density-hi", "5.2");
    const iron = { count: document.getElementById("lib-count").textContent, rows: rows() };
    document.getElementById("lib-reset").click();
    await set("lib-temp-lo", "80");
    await set("lib-temp-hi", "120");
    const cold = rows();
    document.getElementById("lib-reset").click();
    return { iron, cold };`);
  const iron = search.iron.rows.map((r) => /^(?:Fe[\d.]*S[\d.]*|S[\d.]*Fe[\d.]*)/.test(r));
  check("the library is searched by elements, density and temperature", iron.length > 3 && iron.every(Boolean) && search.cold.length > 5 && search.cold.every((r) => /B at \d+(\.\d+)? K|assumed/.test(r)), `${search.iron.count}, ${search.cold.length} rows near 100 K`);
  // nickel, measured a hundred times: one row, and its entries on demand
  const once = await evaluate(`
    const box = document.getElementById("lib-text"), wait = () => new Promise((r) => setTimeout(r, 400));
    const rows = () => [...document.querySelectorAll("#lib-rows .lib-row")].map((r) => r.children[0].textContent + " " + r.children[2].textContent);
    box.focus(); box.value = "Ni"; box.dispatchEvent(new Event("input", { bubbles: true })); await wait();
    const crystals = rows().slice(0, 3);
    document.querySelector("#lib-rows .more").click(); await wait();
    const entries = document.getElementById("lib-count").textContent, all = rows();
    document.getElementById("lib-back").click(); await wait();
    const back = rows().slice(0, 3);
    return { crystals, entries, all, back };`);
  check("a crystal is one row, and its entries are listed on demand", once.crystals[0] === "Ni F m -3 m (225)" && once.crystals[1].startsWith("Ni P 63/m m c") && !once.crystals[2].startsWith("Ni ")
    && /10\d entries/.test(once.entries) && once.all.length > 10 && once.all.every((r) => r.endsWith("(225)")) && once.back.join() === once.crystals.join(), JSON.stringify({ ...once, all: once.all.length }));
  // the columns: an edge dragged with the mouse (which orders nothing), kept for the next visit, and put back by a double click
  const columns = () => evaluate(`return [...document.getElementById("lib-cols").children].map((c) => Math.round(c.getBoundingClientRect().width));`);
  const mouse = (type, x, y, clickCount = 1) => send("Input.dispatchMouseEvent", { type, x, y, button: "left", clickCount }, sessionId);
  const edge = () => evaluate(`const r = document.querySelector("#lib-cols i").getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2];`);
  await evaluate(`document.getElementById("lib-text").focus();`);
  await sleep(200);
  const wide0 = await columns(), [ex, ey] = await edge();
  await mouse("mousePressed", ex, ey);
  for (const d of [15, 45]) await mouse("mouseMoved", ex + d, ey);
  await mouse("mouseReleased", ex + 45, ey);
  const dragged = await columns(), kept = await evaluate(`return [localStorage.getItem("ebsdsim.lib-widths"), document.querySelectorAll("#lib-cols [data-dir]").length];`);
  const again = await edge();
  for (const n of [1, 2]) { await mouse("mousePressed", ...again, n); await mouse("mouseReleased", ...again, n); }
  const put = await columns();
  check("the columns of the list can be made wider", wide0[0] === 144 && wide0[1] === 250 && dragged[0] === 189 && dragged[1] === 250 && kept[0] === '{"formula":189}' && kept[1] === 0 && put[0] === 144, JSON.stringify({ wide0, dragged, kept, put }));

  const cold = await pick("2005478");
  const marks = await evaluate(`return [...document.querySelectorAll(".chip")].filter((c) => !c.closest("#library")).map((c) => c.textContent);`);
  check("thermal factors from 113 K are marked, by the crystal and by the button", marks.filter((t) => /113 K/.test(t)).length === 2, `${cold.name}: ${marks.join(", ")}`);

  // GaN: the electrons that come back out of it
  const gan = await pick("7234259");
  await click('[data-tab="electrons"]');
  await evaluate(setField("energy_binwidth_keV", 4));
  await until(`document.querySelectorAll("#el-bins tbody tr").length === 5`);
  const elastic = await steady("#el-joint");
  await click('#el-depth [data-kind="thermal"]');
  const other = await changed("#el-joint", elastic);
  const el = await evaluate(`
    const d = await window.es.electrons();
    const mean = (k) => { const { z_nm, density } = d.depth[k]; let n = 0, z = 0; for (const row of density) row.forEach((v, j) => { n += v; z += v * z_nm[j]; }); return z / n; };
    return { facts: document.getElementById("el-facts").textContent, rows: document.querySelectorAll("#el-bins tbody tr").length, back: d.electrons_back, share: d.share_last2 / d.electrons_back,
      weights: d.bins.reduce((a, b) => a + b.weight, 0), bins: d.bins.length, depth: d.mean_depth_nm, mean: [mean("elastic"), mean("thermal")], way: d.bins[0].escape_nm, ms: d.time_ms };`);
  check("the backscattered electrons are computed and drawn", /P 63 m c \(186\)/.test(gan.group) && /Backscatter yield/.test(el.facts) && elastic.length > 20000 && other && el.bins === 5 && el.rows === 5
    && el.back > 0.2 && el.back < 0.9 && el.share > 0.02 && el.share < 0.6 && Math.abs(el.weights - 1) < 1e-3 && el.way.thermal > el.way.elastic && el.depth.thermal > el.depth.elastic
    && Math.abs(el.mean[0] / el.depth.elastic - 1) < 0.05 && Math.abs(el.mean[1] / el.depth.thermal - 1) < 0.05, JSON.stringify(el));

  // … and its pattern, small, with a short way out so that it is quick; drawn from the first energy bin on
  const sim = await evaluate(`
    ${setField("halfw", 60)}
    ${setField("escape_nm", 3)}
    ${setField("relative_image_stop", 0)}
    ${setField("per_site", true)}
    const app = document.getElementById("app"), bars = () => document.querySelectorAll("#energy-e .bin.on").length;
    const seen = new Set();
    document.getElementById("btn-simulate").click();
    for (let i = 0; i < 30000 && (app.dataset.busy === "1" || i < 3); i++) { if (app.dataset.busy === "1" && !document.getElementById("master-blank").firstChild) seen.add(bars()); await new Promise((r) => setTimeout(r, 4)); }
    return { status: document.getElementById("status").textContent, live: [...seen], meta: document.getElementById("dock-meta").textContent, how: window.es.meta().bin_solvers[0],
      sites: document.querySelectorAll("#master-site option").length, saveOn: !document.getElementById("btn-sim-save").disabled, bars: bars(), tab: app.dataset.tab };`);
  const all = await steady("#master-well");
  check("its pattern is simulated, and drawn from the first energy bin on", /5 energy bins in/.test(sim.status) && /^folded waves/.test(sim.how) && all.length > 100000 && /121 × 121/.test(sim.meta)
    && sim.sites === 3 && sim.saveOn && sim.bars === 5 && sim.tab === "pattern" && sim.live.some((n) => n > 0 && n < 5), JSON.stringify(sim));
  // the beams and dmin of a bin: under the picture, in the hover (which holds its text) and in the empty dmin box
  const beams = await evaluate(`const b = document.querySelector("#energy-e .bin"), r = b.getBoundingClientRect();
    b.dispatchEvent(new PointerEvent("pointermove", { clientX: r.x + 5, clientY: r.y + 5, bubbles: true }));
    const t = document.getElementById("tip"), box = t.getBoundingClientRect(), out = [...t.querySelectorAll("strong")].filter((x) => x.getBoundingClientRect().right > box.right).length, tip = t.innerText.replace(/\\s+/g, " ");
    b.dispatchEvent(new PointerEvent("pointerleave"));
    const level = JSON.parse(document.querySelector("#level-pick button").dataset.rows);
    return { under: document.getElementById("energy-how").textContent, tip, out, box: document.querySelector('.field[data-key="dmin"] input').placeholder, level: level[0][1] };`);
  check("a bin says how many beams it took and dmin", /^[\d,]+ (of [\d,]+ beams|waves)\s+·\s+dmin 0\.0\d+ nm$/.test(beams.under) && /dmin 0\.0\d+ nm/.test(beams.tip) && !beams.out && /^auto, 0\.0\d+$/.test(beams.box) && /0\.99/.test(beams.level), JSON.stringify(beams));
  // the left column does not scroll in a small window, all of it open
  await send("Emulation.setDeviceMetricsOverride", { width: 1366, height: 768, deviceScaleFactor: 1, mobile: false }, sessionId);
  const fits = await evaluate(`const d = document.getElementById("advanced"), was = d.open, p = document.querySelector(".panels"); d.open = true; await new Promise((r) => setTimeout(r, 200)); const x = [p.scrollHeight - p.clientHeight, p.scrollWidth - p.clientWidth]; d.open = was; return x;`);
  await send("Emulation.setDeviceMetricsOverride", { width: 1920, height: 1080, deviceScaleFactor: 1, mobile: false }, sessionId);
  check("the settings fit a window of 1366 x 768", fits[0] <= 0 && fits[1] <= 0, JSON.stringify(fits));

  // one bin and one site alone, the projections and the hemispheres' difference
  const parts = { views: {} };
  await click("#energy-e .bin.pickable");
  parts.bin = [await changed("#master-well", all), await evaluate(`return document.getElementById("dock-meta").textContent;`)];
  await click("#energy-all");
  const before = await steady("#master-well");
  parts.back = same(before, all);
  await evaluate(`const s = document.getElementById("master-site"); s.value = "1"; s.dispatchEvent(new Event("change"));`);
  parts.site = [await changed("#master-well", before), ...await evaluate(`return [document.getElementById("dock-meta").textContent, document.querySelector('#crystal-sites .site[data-site="1"]').dataset.picked];`)];
  await evaluate(`const s = document.getElementById("master-site"); s.value = ""; s.dispatchEvent(new Event("change"));`);
  // (on a narrow screen, where the bar has two lines: no button may move from one to the next)
  const places = () => evaluate(`return [...document.querySelectorAll(".bar button, .bar select, #master-well .float.tr button")].map((b) => { const r = b.getBoundingClientRect(); return [r.x, r.y, r.width].join(); }).join(" ");`);
  const wide = (width) => send("Emulation.setDeviceMetricsOverride", { width, height: 1080, deviceScaleFactor: 1, mobile: false }, sessionId);
  await wide(1366);
  const stands = await places();
  parts.still = true;
  for (const v of ["lambert", "stereographic", "joint", "globe", "lambert"]) {
    const from = await steady("#master-well");
    await click(`#view-mode [data-view="${v}"]`);
    parts.views[v] = await changed("#master-well", from);
    parts.still &&= await places() === stands;
  }
  await wide(1920);
  const flat = await steady("#master-well");
  await click('#view-half [data-half="diff"]');
  parts.diff = await changed("#master-well", flat);
  await click('#view-half [data-half="both"]');
  const gray = await steady("#master-well");
  await evaluate(`const s = document.getElementById("master-map"); s.value = "viridis"; s.dispatchEvent(new Event("change"));`);
  parts.map = await changed("#master-well", gray);
  await evaluate(`const s = document.getElementById("master-map"); s.value = "gray"; s.dispatchEvent(new Event("change"));`);
  check("one bin and one site alone, every projection, the difference, a color map", parts.bin[0] && /keV bin/.test(parts.bin[1]) && parts.back && parts.site[0] && /N, site 2/.test(parts.site[1]) && parts.site[2] === "1"
    && Object.values(parts.views).every(Boolean) && parts.still && parts.diff && parts.map, JSON.stringify(parts));

  // the citation: a link to Zenodo, and texts to copy
  await click("#btn-cite");
  const cite = await evaluate(`const c = document.getElementById("cite"), copied = []; navigator.clipboard.writeText = async (t) => { copied.push(t); };
    const open = c.matches(":popover-open"), link = c.querySelector("a").href; document.getElementById("cite-copy").click(); document.getElementById("cite-bibtex").click();
    await new Promise((r) => setTimeout(r, 50)); c.hidePopover(); return { open, link, copied, log: document.getElementById("console").dataset.open };`);
  check("the citation", cite.open && cite.link === "https://doi.org/10.5281/zenodo.21908721" && /^Varley, Z., & Ånes, H. W. \(2026\)/.test(cite.copied[0]) && /^@software\{[^]*\{\\AA\}nes, H\{\\aa\}kon[^]*zenodo\.21908721/.test(cite.copied[1]) && cite.log === "0", JSON.stringify(cite));

  // the mouse and the fingers: zoom, pan, twist; the crystal beside the globe, locked to it
  {
    const input = (type, o) => send(`Input.dispatch${type}Event`, o, sessionId);
    const mouse = (type, x, y, o = {}) => input("Mouse", { type, x, y, ...o });
    const drag = async (x, y, dx, dy, o = {}) => { const b = { button: "left", clickCount: 1, ...o }; await mouse("mousePressed", x, y, b); for (let i = 1; i <= 4; i++) await mouse("mouseMoved", x + (dx * i) / 4, y + (dy * i) / 4, b); await mouse("mouseReleased", x + dx, y + dy, b); };
    // (a view as numbers, and the crystal's direction under a point of it)
    const seen = (x, y) => evaluate(`const v = window.views.pattern, s = v.state[v.projection], d = v.dirAt({ clientX: ${x}, clientY: ${y} }), c = window.views.cells[1]; await new Promise((r) => requestAnimationFrame(() => setTimeout(r, 0)));
      return { zoom: s.zoom, pan: s.pan, rot: s.rot, under: d && [0, 1, 2].map((i) => s.rot[3 * i] * d[0] + s.rot[3 * i + 1] * d[1] + s.rot[3 * i + 2] * d[2]), cell: { rot: c.rot, zoom: c.zoom, pan: c.pan } };`);
    const near = (a, b, e = 1e-3) => a.every((v, i) => Math.abs(v - b[i]) < e);
    const hand = {};
    for (const view of ["globe", "lambert", "stereographic", "joint"]) {
      await click(`#view-mode [data-view="${view}"]`);
      await click("#view-reset");
      const [x, y] = await evaluate(`const v = window.views.pattern, r = v.canvas.getBoundingClientRect(); return [Math.round(r.x + 0.4 * r.width), Math.round(r.y + 0.45 * r.height)];`);
      const at = [await seen(x, y)], look = async () => { at.push(await seen(x, y)); return at.at(-1); };
      await mouse("mouseWheel", x, y, { deltaX: 0, deltaY: -240 }); const wheel = await look();
      await mouse("mouseWheel", x, y, { deltaX: 0, deltaY: -20, modifiers: 2 }); const pinch = await look();
      await input("Key", { type: "rawKeyDown", key: "Control", code: "ControlLeft", windowsVirtualKeyCode: 17, modifiers: 2 });
      await mouse("mouseWheel", x, y, { deltaX: 0, deltaY: -240, modifiers: 2 }); const twist = await look();
      await input("Key", { type: "keyUp", key: "Control", code: "ControlLeft", windowsVirtualKeyCode: 17 });
      await drag(x, y, 60, 30, { modifiers: 8 }); const shift = await look();
      await drag(x, y, -60, -30, { button: "right" }); const right = await look();
      await input("Touch", { type: "touchStart", touchPoints: [{ x: x - 50, y, id: 1 }, { x: x + 50, y, id: 2 }] });
      for (const d of [60, 80, 100]) await input("Touch", { type: "touchMove", touchPoints: [{ x: x - d, y, id: 1 }, { x: x + d, y, id: 2 }] });
      await input("Touch", { type: "touchEnd", touchPoints: [] }); const fingers = await look();
      await click("#view-reset"); const back = await look();
      const moved = (a, b) => Math.hypot(b.pan[0] - a.pan[0], b.pan[1] - a.pan[1]) > 0.02;
      hand[view] = [
        wheel.zoom > 1.3 * at[0].zoom && near(wheel.rot, at[0].rot) && near(wheel.under, at[0].under, 4e-3),
        Math.abs(pinch.zoom / wheel.zoom - Math.exp(0.2)) < 1e-3 && near(pinch.rot, wheel.rot) && near(pinch.under, wheel.under, 4e-3),
        twist.zoom === pinch.zoom && !near(twist.rot, pinch.rot, 0.05),
        moved(twist, shift) && near(shift.rot, twist.rot) && near(right.pan, twist.pan) && near(right.rot, twist.rot),
        Math.abs(fingers.zoom / right.zoom - 2) < 0.05 && near(fingers.rot, right.rot) && near(fingers.under, right.under, 8e-3),
        near([back.zoom, ...back.pan], [at[0].zoom, 0, 0]) && near(back.rot, at[0].rot),
      ];
    }
    check("zoom by wheel and pinch, twist with Ctrl, pan, two fingers, reset, in every projection", Object.values(hand).flat().every(Boolean), JSON.stringify(hand));
    await click('#view-mode [data-view="globe"]');
    const beside = () => evaluate(`return document.getElementById("cell-well-2").getBoundingClientRect().width;`);
    const middle = (sel) => evaluate(`const r = document.querySelector(${JSON.stringify(sel)}).getBoundingClientRect(); return [r.x + r.width / 2, r.y + r.height / 2];`);
    const lock = [await beside()];
    await click("#view-crystal");
    lock.push(await beside());
    const turns = [await seen(0, 0)];
    await drag(...await middle("#master-well canvas"), 90, 40); turns.push(await seen(0, 0));
    await drag(...await middle("#cell-well-2 canvas"), -50, 70); turns.push(await seen(0, 0));
    await click('#cell-well-2 [data-look="2"]'); turns.push(await seen(0, 0));
    await mouse("mouseWheel", ...await middle("#cell-well-2 canvas"), { deltaX: 0, deltaY: -240 }); turns.push(await seen(0, 0));
    await click('[data-reset="1"]'); turns.push(await seen(0, 0));
    await click('#view-mode [data-view="lambert"]'); lock.push(await beside());
    await click('#view-mode [data-view="globe"]'); lock.push(await beside());
    await click("#view-crystal"); await click("#view-reset"); lock.push(await beside());
    const locked = turns.every((v) => near(v.rot, v.cell.rot, 1e-9)) && turns.slice(1, 4).every((v, i) => !near(v.rot, turns[i].rot, 0.05)) && turns[4].cell.zoom > turns[3].cell.zoom && turns[4].zoom === turns[3].zoom && near(turns[5].rot, turns[4].rot);
    check("the crystal beside the globe, off at first, in the same rotation", locked && lock.map((w) => (w > 0 ? 1 : 0)).join("") === "01010", JSON.stringify(lock));
  }

  // the projections: both hemispheres side by side; the fundamental sector alone, and all of it again
  await click('#view-mode [data-view="lambert"]');
  const hall = await steady("#master-well");
  const sides = await evaluate(`return [...document.querySelectorAll("#master-well .panel-label")].map((t) => [t.textContent, +t.getAttribute("x"), +t.getAttribute("y")]);`);
  await click("#btn-sector");
  const sector = await changed("#master-well", hall);
  await click("#btn-sector");
  const whole = same(await steady("#master-well"), hall), normals = await evaluate(`return window.es.sector();`);
  check("both hemispheres are side by side, and the fundamental sector can be shown alone", sides.length === 2 && /^North/.test(sides[0][0]) && /^South/.test(sides[1][0]) && sides[1][1] > sides[0][1] + 200 && sides[0][2] === sides[1][2]
    && sector && whole && normals.length === 2 && normals.every((n) => Math.abs(Math.hypot(...n) - 1) < 1e-6), JSON.stringify({ sides, sector, whole, normals }));

  // the .npz: saved (as the Python package writes it) and opened again, crystal and settings with it
  const npz = await evaluate(`
    const es = window.es;
    const bytes = es.simulationNpz();
    const meta = es.meta();
    es.configure({ halfw: 200, escape_nm: 0 });
    const dt = new DataTransfer();
    dt.items.add(new File([bytes], "GaN-small.npz"));
    window.dispatchEvent(new DragEvent("drop", { dataTransfer: dt, cancelable: true }));
    for (let i = 0; i < 300 && !/GaN-small/.test(document.getElementById("dock-meta").textContent); i++) await new Promise((r) => setTimeout(r, 100));
    for (let i = 0; i < 300 && document.getElementById("app").dataset.busy === "1"; i++) await new Promise((r) => setTimeout(r, 100));
    return { size: bytes.length, zip: bytes[0] === 0x50 && bytes[1] === 0x4b, format: meta.format_version, cellA: meta.cell.a_angstrom, sites: meta.cell.sites.map((s) => s.symbol).join(),
      solvers: meta.bin_solvers, way: meta.bin_escape_nm, escape: es.settings.escape_nm, meta: document.getElementById("dock-meta").textContent, halfw: es.settings.halfw, again: JSON.stringify(es.meta()) === JSON.stringify(meta) };`);
  check("the .npz is saved and opened again, its settings with it", npz.zip && npz.size > 10000 && npz.format === 3 && Math.abs(npz.cellA - 3.189) < 0.01 && npz.sites === "Ga,N" && npz.solvers.length === 5 && npz.way.every((v) => v === 3) && npz.escape === 3 && /GaN-small/.test(npz.meta) && npz.halfw === 60 && npz.again,
    JSON.stringify(npz));

  // the crystal edited: a free parameter typed in, the tied ones following
  const edit = await evaluate(`
    const a = document.querySelector("#cellpars .par input");
    a.value = "3.2";
    a.dispatchEvent(new Event("change"));
    await new Promise((r) => setTimeout(r, 200));
    const c = window.es.crystal();
    return { a: c.cell[0], b: c.cell[1], status: document.getElementById("status").textContent };`);
  check("a free lattice parameter is edited, the tied ones follow", Math.abs(edit.a - 3.2) < 1e-9 && Math.abs(edit.b - 3.2) < 1e-9, JSON.stringify(edit));

  // nickel, centrosymmetric, for the way out its electrons have: one hemisphere shown, no difference to show
  await pick("4320486");
  await evaluate(`${setField("halfw", 40)} ${setField("escape_nm", 0)} ${setField("energy_binwidth_keV", 1)} ${setField("relative_image_stop", 0.01)}`);
  await click("#btn-simulate");
  await until(NOT_BUSY, 300);
  const ni = await evaluate(`
    const meta = window.es.meta(), d = await window.es.electrons();
    return { status: document.getElementById("status").textContent, half: document.querySelector("#view-half [aria-pressed=true]").dataset.half, stopped: meta.stopped_by_relative_change, bins: meta.n_bins_run,
      way: meta.bin_escape_nm.every((v, i) => Math.abs(v - d.bins[i].escape_nm.elastic) < 1e-3), diffOff: document.querySelector('#view-half [data-half="diff"]').disabled, sites: document.getElementById("master-site").hidden };`);
  check("a centrosymmetric crystal has no difference to show", /energy bins in/.test(ni.status) && ni.half === "both" && ni.diffOff && ni.sites && ni.stopped && ni.bins < 20 && ni.way, JSON.stringify(ni));

  // Stop: the energy bins done so far stay, and can be saved; stopped before the first the last pattern stays
  const stop = await evaluate(`
    ${setField("halfw", 500)}
    ${setField("relative_image_stop", 0)}
    const app = document.getElementById("app"), press = () => document.getElementById("btn-stop").click();
    const over = async () => { for (let i = 0; i < 3000 && app.dataset.busy === "1"; i++) await new Promise((r) => setTimeout(r, 20)); return document.getElementById("status").textContent; };
    document.getElementById("btn-simulate").click();
    for (let i = 0; i < 10000 && !document.querySelector("#energy-e .bin.on + .bin.now"); i++) await new Promise((r) => setTimeout(r, 2));
    press();
    const status = await over(), run = window.es.meta().n_bins_run, bars = document.querySelectorAll("#energy-e .bin.on").length;
    const size = window.es.simulationNpz().length;
    document.getElementById("btn-simulate").click();
    press();
    return { status, run, bars, size, early: await over(), after: window.es.meta().n_bins_run, save: !document.getElementById("btn-sim-save").disabled };`);
  check("a simulation stopped on the way keeps the energy bins it finished", /stopped after \d+ of 20 energy bins/.test(stop.status) && stop.run > 0 && stop.run < 20 && stop.bars === stop.run && stop.size > 10000
    && /^Stopped$/.test(stop.early) && stop.after === stop.run && stop.save, JSON.stringify(stop));

  // another crystal: the pattern on show is marked, and keeps the energy bins it was made with
  const bars = () => evaluate(`return [...document.querySelectorAll("#energy-e .bin i")].map((e) => e.style.height).join();`);
  const old = () => evaluate(`return !document.getElementById("dock-old").hidden;`);
  const marked = [await old(), await bars()];
  await pick("7234259");
  await sleep(500);
  marked.push(await old(), await bars());
  check("a pattern of another crystal is marked", !marked[0] && marked[2] && marked[1].length > 10 && marked[1] === marked[3], JSON.stringify(marked));

  // one with many atom sites
  await pick("1000005");
  await click('#tabs [data-tab="pattern"]');
  await evaluate(`${setField("per_site", false)} ${setField("halfw", 30)} ${setField("escape_nm", 0)} ${setField("marginal_coverage", 0.2)} document.getElementById("btn-simulate").click();`);
  await sleep(100);
  await until(NOT_BUSY);
  const many = await evaluate(`const m = window.es.meta(); return { status: document.getElementById("status").textContent, sites: m.cell.n_sites, apart: m.n_sites, menu: document.getElementById("master-site").hidden, lost: m.fail_k, how: m.bin_solvers[0] };`);
  check("a crystal with 33 atom sites", /energy bins? in/.test(many.status) && many.sites === 33 && many.apart === 1 && many.menu && many.lost === 0, JSON.stringify(many));

  // a source depth other than the usual one is marked, and gone again with it
  const press = (text) => evaluate(`const d = document.getElementById("depth-pick"); d.value = [...d.options].find((o) => o.textContent === ${JSON.stringify(text)}).value; d.dispatchEvent(new Event("change", { bubbles: true })); return [...document.querySelectorAll("#foot-chips .chip.warn")].map((c) => c.textContent);`);
  const [between, deepest, usual] = [await press("Thermal, no loss"), await press("Thermal"), await press("Elastic")];
  check("an unusual source depth is marked", between.includes("Thermal, no loss") && deepest.includes("Thermal") && !usual.some((t) => /^Thermal/.test(t)), JSON.stringify([between, deepest, usual]));

  // the self-check: a hard crystal (BaTiO3 in the cold) is computed finer, and marked
  await pick("9014645");
  await evaluate(`const d = document.getElementById("depth-pick"); d.value = "thermal"; d.dispatchEvent(new Event("change", { bubbles: true })); ${setField("halfw", 60)} ${setField("marginal_coverage", 0.01)} ${setField("relative_image_stop", 0.01)}`);
  await click("#btn-simulate");
  await until(NOT_BUSY, 300);
  const hard = await evaluate(`const c = document.getElementById("dock-check"); return { text: c.textContent, hidden: c.hidden, warn: c.classList.contains("warn"), tip: c.dataset.tip, how: window.es.meta().bin_solvers[0] };`);
  check("a hard crystal is computed finer, and its error shown", /^Error \d+ %$/.test(hard.text) && !hard.hidden && hard.warn && /Standard: \d+ %, so computed finer/.test(hard.tip) && /256 beams/.test(hard.how), JSON.stringify(hard));
  await evaluate(`const d = document.getElementById("depth-pick"); d.value = "elastic"; d.dispatchEvent(new Event("change", { bubbles: true })); ${setField("marginal_coverage", 1)}`);

  // light and dark: the viewers follow the theme
  const theme = await steady("#master-well");
  await click("#btn-theme");
  // all beams, one direction at a time: slow, tells how far it is within an energy bin, and close to the others
  await pick("4320486");
  await evaluate(`const d = document.getElementById("depth-pick"); d.value = "elastic"; d.dispatchEvent(new Event("change", { bubbles: true })); ${setField("halfw", 40)} ${setField("marginal_coverage", 0.01)} document.querySelector('#level-pick [data-level="standard"]').click();`);
  await click("#btn-simulate"); await sleep(200); await until(NOT_BUSY, 60);
  await evaluate(`window.__std = (await es.sheets({ bin: 0 })).sheets; document.querySelector('#level-pick [data-level="highest"]').click();`);
  await evaluate(`window.__said = new Set(); window.__watch = new MutationObserver(() => window.__said.add(document.getElementById("status").textContent)); window.__watch.observe(document.getElementById("status"), { childList: true, characterData: true, subtree: true });`);
  await click("#btn-simulate"); await sleep(200); await until(NOT_BUSY, 100);
  const slow = await evaluate(`window.__watch.disconnect(); const v = (await es.sheets({ bin: 0 })).sheets, m = es.meta(); let d = 0; v.forEach((x, i) => { d += (x - window.__std[i]) ** 2; });
    document.querySelector('#level-pick [data-level="standard"]').click();
    return { apart: Math.sqrt(d / v.length), how: m.bin_solvers[0], within: [...window.__said].some((t) => /energy bin 1 of 1, \\d+ %/.test(t)), error: document.getElementById("dock-check").textContent, under: document.getElementById("energy-how").textContent, status: document.getElementById("status").textContent };`);
  check("the highest level, with all beams", slow.apart > 0 && slow.apart < 0.15 && /^all beams, \d+ beams, 96 products/.test(slow.how) && /^Error \d %$/.test(slow.error) && /beams/.test(slow.under), JSON.stringify(slow));

  check("the viewers follow the theme", await changed("#master-well", theme));

  // the two solvers share only the crystal: a browser that computes one of them wrongly shows here
  // (Direct3D cuts numbers off where Vulkan rounds them, and folded waves once went wrong by 0.45)
  // (at nickel's own escape depth, where both hold)
  await pick("4320486");
  const agree = await evaluate(`
    const es = window.es, sheets = {};
    for (const solver of ["folded", "tiles"]) {
      es.configure({ halfw: 60, voltage_kv: 20, energy_binwidth_keV: 20, escape_nm: 4.6, level: "standard", solver });
      await es.simulateMaster();
      sheets[solver] = (await es.sheets({ bin: 0 })).sheets;
    }
    let d = 0;
    sheets.folded.forEach((v, i) => { d += (v - sheets.tiles[i]) ** 2; });
    return Math.sqrt(d / sheets.folded.length);`);
  check("the two solvers give the same pattern in the browser", agree < 0.2, `apart by ${agree.toFixed(3)} of the contrast`);

  const errs = await evaluate(`return [...document.querySelectorAll("#log .err")].map((e) => e.textContent);`);
  check("no errors in the log", errs.length === 0 && pageErrors.length === 0, [...errs, ...pageErrors].join(" | "));

  if (savePipelines) {
    const rec = await evaluate(`return window.es.warmList();`);
    check("the pipelines it compiled", rec?.list?.length > 0, `${rec?.list?.length} pipelines → ${savePipelines}`);
    if (rec?.list?.length) writeFileSync(savePipelines, JSON.stringify(rec));
  }
} catch (e) {
  check("the browser run", false, String(e.stack || e));
} finally {
  ws.close();
  cleanup();
}
console.log("web", failures.length ? `FAILED: ${failures.join(", ")}` : "OK");
process.exit(failures.length ? 1 : 0);
