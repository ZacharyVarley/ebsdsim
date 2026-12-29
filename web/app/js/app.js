// The ebsdsim app: a page over the engine (ebsdsim.wasm through ebsdsim.js). The left column holds the
// crystal, the beam and the pattern's quality; the tabs show the crystal, the backscattered electrons and
// the master pattern. Every number on the page is the engine's.
import { Ebsdsim, WAYS } from "../ebsdsim/ebsdsim.js";
import { AUTO, buildFields } from "./fields.js";
import { LEVELS, LEVEL_TITLE, correlation, levelRows, solverRows, solverWords } from "./levels.js";
import { MasterView, PROJECTIONS } from "./masterview.js";
import { CellView } from "./cellview.js";
import { ElectronsView, KINDS } from "./electrons.js";
import { LibraryPanel, formulaNodes, marks, chip } from "./library.js";
import { MAPS } from "./colormaps.js";
import { num, pct, tip, noTip, wireTips, download } from "./plot.js";

const $ = (id) => document.getElementById(id);
const app = $("app");
const TABS = ["crystal", "electrons", "pattern"];
const SIZES = [100, 250, 500];
const FIRST_CRYSTAL = 4320486; // nickel
// (CITATION.cff has the same)
const BIBTEX = String.raw`@software{varley_ebsdsim_2026,
  author    = {Varley, Zachary and {\AA}nes, H{\aa}kon Wiik},
  title     = {{ebsdsim}: {GPU}-accelerated dynamical simulation of {EBSD} {Kikuchi} master patterns},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.21908721},
  url       = {https://doi.org/10.5281/zenodo.21908721}
}`;
// what the mouse does in a view (rotate.js)
const mouseRows = (locked = false) => JSON.stringify([["Drag", locked ? "Move" : "Turn"], ["Shift or right drag", "Move"], ["Scroll or pinch", "Zoom"], ["Ctrl + scroll", "Twist"], ["Double-click", "Reset"]]);
// the settings the electrons depend on, and with the rest the pattern
const ELECTRON_KEYS = ["voltage_kv", "sigma_deg", "energy_binwidth_keV", "band_gap_ev"];
const PATTERN_KEYS = [...ELECTRON_KEYS, "depth", "level", "solver", "dmin", "escape_nm", "halfw", "relative_image_stop", "marginal_coverage", "self_check", "per_site"];

const st = {
  es: null,
  failed: "",
  tab: "crystal",
  settings: {},
  crystal: null,        // the engine's crystal (crystal()), or null
  name: "",             // the crystal's name, for files and the status line
  title: "",            // its longer name, and its COD number when it is from there
  cod: 0,
  thermal: null,        // what is known of its thermal factors (library.js marks)
  typedB: new Set(),    // the sites whose B was typed in
  crystalRev: 0,        // counts every change of the crystal
  cellInfo: null,
  // the electrons: electrons()'s answer and what it was computed for
  el: { data: null, key: "", want: "", running: false, error: "" },
  // the pattern shown: the last simulation's, or a file's: { ...summary, name, voltageKv,
  // key, elKey, binKv, sites, centro }
  sim: null,
  simulating: false,
  drawn: { at: 0, ms: 0 }, // the last picture of the pattern: when it was ready, and how long it took
  stop: false,          // Stop was pressed during this simulation
  progress: null,       // while it runs: { bin (the one being solved), bins }
  simBin: null,         // one energy bin's pattern alone (its index), or null for all of them
  simSite: null,        // one site's alone, or null
  half: "both",         // the hemispheres shown
  projection: "globe",
  busy: 0,
  gpuLost: false,
  unseen: 0,
  masterView: null,
  cellViews: [],
  electronsView: null,
  library: null,
};
let fields = null;

const store = {
  get(k, d = "") { try { return localStorage.getItem(`ebsdsim.${k}`) ?? d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem(`ebsdsim.${k}`, v); } catch { /* private window: not kept */ } },
};
const make = (tag, cls = "", text = "") => { const e = document.createElement(tag); if (cls) e.className = cls; if (text) e.textContent = text; return e; };
const press = (el, on) => el.setAttribute("aria-pressed", String(!!on));
const pressed = (el) => el.getAttribute("aria-pressed") === "true";
/** A row of buttons: `pick(value)` hears of the one clicked, its data-`key`. */
const wireSeg = (el, key, pick) => el.addEventListener("click", (e) => { const b = e.target.closest("button"); if (b && !b.disabled) pick(b.dataset[key]); });
const showSeg = (el, key, value) => { for (const b of el.children) press(b, b.dataset[key] === String(value)); };

// ── status, log, busy ──

let noticeTimer = 0;
function status(text, err = false) {
  if (st.gpuLost) { text = "GPU lost. Reload the page."; err = true; }
  const el = $("status");
  el.textContent = text;
  el.title = text;
  el.classList.toggle("err", err);
  // an error is also said over the view for a while
  clearTimeout(noticeTimer);
  $("notice").hidden = !err || !text;
  if (err && text) { $("notice-text").textContent = text; noticeTimer = setTimeout(() => { $("notice").hidden = true; }, 12000); }
}

// The engine may still be suspended. Only touch JavaScript and DOM state here.
function deviceLost({ reason, message }) {
  st.gpuLost = true;
  for (const control of document.querySelectorAll(".rail input, .rail select, .rail button:not(#btn-theme), .side input, #btn-sim-save")) control.disabled = true;
  log(`GPU device lost: ${JSON.stringify({ reason, message, adapter: st.es?.adapterInfo })}`, true);
  $("compile").hidden = true;
  progress(null);
  status("");
}

function log(text, err = false) {
  const el = $("log");
  const line = make("div", err ? "err" : "");
  line.append(make("span", "t", `${new Date().toLocaleTimeString([], { hour12: false })} `), make("span", "", text));
  el.append(line);
  el.scrollTop = el.scrollHeight;
  // an error while the log is closed: counted on the bar until it is opened
  if (err && $("console").dataset.open !== "1") {
    st.unseen += 1;
    $("log-badge").textContent = String(st.unseen);
    $("log-badge").hidden = false;
  }
}

/** Open or close the log above the status bar. */
function openLog(open = $("console").dataset.open !== "1") {
  $("console").dataset.open = open ? "1" : "0";
  $("console-bar").setAttribute("aria-expanded", String(open));
  if (open) {
    st.unseen = 0;
    $("log-badge").hidden = true;
    requestAnimationFrame(() => { $("log").scrollTop = $("log").scrollHeight; });
  }
}

function progress(frac) {
  $("progress").hidden = frac === null;
  if (frac !== null) $("progress-bar").style.width = `${(100 * Math.max(0, Math.min(1, frac))).toFixed(1)}%`;
}

const seconds = (ms) => (ms < 1000 ? `${Math.round(ms)} ms` : `${(ms / 1000).toFixed(ms < 9950 ? 2 : 1)} s`);

// the engine's short names for what went wrong, in words
const WORDS = {
  CellTooLargeForFoldedWaves: "Cell too large for folded waves at this escape depth. Use the automatic solver or tiles.",
  TooLargePerSite: "Pattern per site: too much memory for this crystal. Smaller size, or off (Advanced).",
  NoEnergyBins: "No backscattered electrons at these settings.",
  BadSetting: "Value out of range.",
};
const inWords = (e) => { const msg = String(e.message || e), name = /: (\w+)$/.exec(msg)?.[1]; return WORDS[name] ?? msg; };

/** Run one engine job: the inputs are off and Stop is on while it runs. `fn` may return what the
 *  status line says at the end. */
async function busy(label, fn) {
  if (st.busy || st.gpuLost) return false;
  st.busy = 1;
  app.dataset.busy = "1";
  status(label);
  showState();
  const t0 = performance.now();
  try {
    const said = await fn();
    if (st.gpuLost) return false;
    status(said || `${label.replace(/…$/, "")}: ${seconds(performance.now() - t0)}`);
    return true;
  } catch (e) {
    const msg = inWords(e);
    if (!st.gpuLost && /Cancelled/.test(msg)) status("Stopped"); else { status(msg, true); log(msg, true); console.error(e); }
    return false;
  } finally {
    st.busy = 0;
    app.dataset.busy = "0";
    progress(null);
    if (st.gpuLost) status("");
    showState();
  }
}

// ── tabs, and what the buttons can do now ──

const electronKey = () => `${st.crystalRev}|${ELECTRON_KEYS.map((k) => st.settings[k]).join("/")}`;
const patternKey = () => `${st.crystalRev}|${PATTERN_KEYS.map((k) => st.settings[k]).join("/")}`;
const stale = () => !!st.sim && !st.simulating && st.sim.key !== patternKey();
const pixels = (halfw) => `${2 * halfw + 1} × ${2 * halfw + 1}`;

function goto(tab) {
  if (!TABS.includes(tab)) return;
  st.tab = tab;
  app.dataset.tab = tab;
  noTip();
  for (const b of $("tabs").children) b.setAttribute("aria-selected", String(b.dataset.tab === tab));
  if (tab === "electrons") st.electronsView.drawPictures();
}

function showState() {
  const tab = (name, state, say) => { const b = $("tabs").querySelector(`[data-tab="${name}"]`); b.dataset.state = state; if (say) b.dataset.tip = say; else delete b.dataset.tip; };
  tab("electrons", st.el.running ? "run" : st.el.error ? "old" : "", st.el.error);
  tab("pattern", st.simulating ? "run" : stale() ? "old" : "", stale() ? "Settings changed since this pattern" : "");
  $("btn-simulate").hidden = !!st.busy;
  $("btn-stop").hidden = !st.busy;
  $("btn-simulate").disabled = !st.crystal || st.gpuLost || !st.es;
  // (a pattern on show that the crystal and the settings no longer give)
  $("dock-old").hidden = !stale();
  app.dataset.sim = st.sim ? "1" : "0";
  $("btn-sim-save").disabled = !st.sim || st.simulating || st.gpuLost;
}

// ── settings ──

/** Give the engine a setting (null: only show the engine's values again; `why` says what was wrong). */
function applySetting(key, value, why = "") {
  if (st.gpuLost || !st.es) return;
  if (why) status(why, true);
  if (key !== null) {
    try {
      st.es.configure({ [key]: value });
      if ($("status").classList.contains("err")) status(""); // (what was wrong is put right)
    } catch (e) {
      status(inWords(e), true);
    }
  }
  afterSettings();
}

/** Show the engine's settings again and bring what depends on them up to date. */
function afterSettings() {
  st.settings = st.es.settings;
  const s = st.settings;
  fields.show(s);
  showSeg($("level-pick"), "level", s.level);
  $("depth-pick").value = s.depth;
  showSeg($("size-pick"), "halfw", s.halfw);
  showFoot();
  scheduleElectrons();
  showElectrons();
  showStrip();
  showState();
}

function buildChoices() {
  const button = (text, data, say) => { const b = make("button", "", text); b.type = "button"; Object.assign(b.dataset, data); if (say) b.dataset.tip = say; return b; };
  $("level-pick").replaceChildren(...Object.entries(LEVELS).map(([level, l]) => button(l.name, { level, rows: JSON.stringify(levelRows(l)) }, LEVEL_TITLE)));
  $("size-pick").replaceChildren(...SIZES.map((h) => button(String(2 * h + 1), { halfw: h })));
  wireSeg($("level-pick"), "level", (v) => applySetting("level", v));
  $("depth-pick").addEventListener("change", (e) => applySetting("depth", e.target.value));
  wireSeg($("size-pick"), "halfw", (v) => applySetting("halfw", +v));
  // the color maps: viridis for densities, gray for patterns, each kept for the next visit
  for (const [id, first, use] of [["el-map", "viridis", (m) => st.electronsView.setMap(m)], ["master-map", "gray", (m) => st.masterView.setMap(m)]]) {
    const el = $(id);
    el.append(...MAPS.map((m) => new Option(m[0].toUpperCase() + m.slice(1), m)));
    const kept = store.get(id, first);
    el.value = MAPS.includes(kept) ? kept : first;
    use(el.value);
    el.addEventListener("change", () => { store.set(id, el.value); use(el.value); });
  }
}

// ── the electrons ──

let elTimer = 0, elToken = 0;

/** Compute the electrons again a moment after the last change of what they depend on. */
function scheduleElectrons() {
  clearTimeout(elTimer);
  if (!st.crystal || st.gpuLost) { st.el = { data: null, key: "", want: "", running: false, error: "" }; return; }
  const want = electronKey();
  if (st.el.key === want && st.el.data) { st.el.running = false; st.el.want = want; elToken++; return; }
  if (st.el.want === want && (st.el.running || st.el.error)) { if (st.el.running && !st.el.now) elTimer = setTimeout(computeElectrons, 250); return; }
  st.el.want = want;
  st.el.running = true;
  st.el.now = null;
  st.el.error = "";
  elTimer = setTimeout(computeElectrons, 250);
}

/** Compute them now (or wait for the run that is on its way). */
function computeElectrons() {
  clearTimeout(elTimer);
  if (!st.crystal || (!st.el.running && st.el.data)) return Promise.resolve();
  if (st.el.now) return st.el.now;
  const token = ++elToken, want = st.el.want, name = st.name;
  const run = (async () => {
    let data = null, error = "";
    try { data = await st.es.electrons(); } catch (e) { error = inWords(e); }
    if (token !== elToken || st.el.want !== want) return;
    st.el.running = false;
    st.el.now = null;
    st.el.error = error;
    if (data) { st.el.data = data; st.el.key = want; st.el.name = name; log(`electrons ${name}: yield ${num(data.electrons_back)}, ${seconds(data.time_ms)}`); }
    if (error) { log(`electrons: ${error}`, true); if (!st.busy) status(error, true); }
    showElectrons();
    showStrip();
    showState();
  })();
  st.el.now = run;
  return run;
}

function showElectrons() {
  const has = !!st.crystal && !!st.el.data && !st.el.error;
  $("el").hidden = !has;
  $("el-blank").hidden = has;
  $("el-blank").replaceChildren(st.el.running && !st.el.error ? make("i", "spin") : make("span", "", st.el.error || (st.crystal ? "" : "No crystal")));
  $("el").dataset.old = st.el.running ? "1" : "0";
  if (has) st.electronsView.show(st.el.data, st.el.name, st.settings.depth ?? "elastic");
}

// ── the pattern ──

/** An energy bin's voltage: the pattern's own, else the electrons' (same inputs). */
const binKv = (i) => st.sim?.binKv[i] ?? (st.simulating || st.sim?.elKey === st.el.key ? st.el.data?.bins[i]?.kv : undefined);

/** The pattern: every energy bin and site together, or one bin's and one site's alone. */
async function showMaster() {
  const sim = st.sim, sites = sim ? sim.sites : [], pick = $("master-site");
  pick.hidden = sites.length < 2;
  pick.replaceChildren(new Option("All sites", ""), ...sites.map((q, i) => new Option(`${q.symbol}${sites.filter((s) => s.symbol === q.symbol).length > 1 ? ` (site ${i + 1})` : ""}`, String(i))));
  pick.value = st.simSite === null ? "" : String(st.simSite);
  pick.disabled = st.simulating;
  showHalf();
  showCheck(sim);
  $("dock-meta").textContent = sim ? [sim.name, `${sim.voltageKv} kV`, pixels(sim.halfw), ...(st.simBin === null ? [] : [binKv(st.simBin) !== undefined ? `${num(binKv(st.simBin))} keV bin` : `bin ${st.simBin + 1}`]), ...(st.simSite === null ? [] : [`${sites[st.simSite].symbol}, site ${st.simSite + 1}`])].join("  ·  ") : "";
  const blank = $("master-blank");
  if (sim) blank.replaceChildren();
  else if (st.failed) blank.replaceChildren(make("span", "", "WebGPU not available. Needs Chrome or Edge 137 or later."));
  else if (st.simulating) blank.replaceChildren(make("i", "spin"));
  else blank.replaceChildren(make("span", "", st.crystal ? "Not simulated yet" : "No crystal"));
  await drawMaster();
}

/** What the self-check found: the error of the pattern, orange when it may be wrong. */
function showCheck(sim) {
  const el = $("dock-check"), percent = (x) => `${Math.round(100 * x)} %`;
  el.hidden = !sim || !(sim.off >= 0);
  if (el.hidden) return;
  const wrong = !sim.bound && Math.hypot(sim.off, sim.doubt) > 0.4;
  el.classList.toggle("warn", wrong);
  el.textContent = `Error ${sim.bound ? "< " : ""}${percent(sim.off)}`;
  el.dataset.tip = [
    `Of the contrast, ± ${percent(sim.doubt)}: correlation with the exact pattern ${sim.bound ? "at least" : "about"} ${correlation(sim.off)}. Measured on 512 directions.`,
    sim.rung !== sim.level ? `${LEVELS[WAYS[sim.level]].name}: ${percent(sim.offAsked)}, so computed finer.` : "",
    wrong ? "Pattern may be wrong." : "",
  ].filter(Boolean).join(" ");
}

/** Hand the pattern's sheets to the view. */
async function drawMaster() {
  if (!st.sim || !st.es || st.gpuLost) { st.masterView.load(null); return; }
  const t0 = performance.now(), sim = st.sim;
  const sheets = await st.es.sheets({ bin: st.simBin, site: st.simSite });
  if (st.sim === null || (st.sim !== sim && !st.simulating)) return;
  const sector = st.es.sector();
  st.masterView.load(sheets, sector);
  // (a crystal without symmetry: the sector is the whole sphere)
  $("btn-sector").disabled = !sector.length;
  st.drawn = { at: performance.now(), ms: performance.now() - t0 };
}

/** The hemispheres shown: both, unless another choice was made. */
function showHalf() {
  const centro = !!st.sim?.centro;
  // (a center of symmetry leaves no difference to show)
  const half = centro && st.half === "diff" ? "both" : st.half;
  // (the globe and the joint square show all of the sphere: only the difference is a choice there.
  // What is no choice is off, not gone: the bar stays as it is from one projection to the next)
  const whole = st.projection === "globe" || st.projection === "joint";
  for (const b of $("view-half").children) {
    const h = b.dataset.half;
    press(b, h === (whole && half !== "diff" ? "both" : half));
    b.disabled = h === "diff" ? centro : whole && h !== "both";
  }
  // (the difference has a color map of its own, blue to red)
  $("master-map").disabled = half === "diff";
  st.masterView.setShown(half === "south" ? 2 : half === "both" ? 0 : 1, half === "diff");
}

/** Show the pattern of one energy bin (or site) alone, or all of them again. */
function pickPart({ bin = st.simBin, site = st.simSite }) {
  if (!st.sim || st.simulating) return;
  st.simBin = bin;
  st.simSite = site;
  showMaster();
  showStrip();
  showSiteMarks();
}

/** How the sphere is drawn (kept for the next visit). */
function setProjection(p) {
  if (!PROJECTIONS.includes(p)) p = "globe";
  st.projection = p;
  store.set("projection", p);
  showSeg($("view-mode"), "view", p);
  st.masterView.setProjection(p);
  showLock();
  showHalf();
}

/** The lock applies to the flat projections only; while it holds, the buttons that would rotate
 *  the sphere are off (the first view is still there). The stereogram and the crystal beside it are the globe's. */
function showLock() {
  const flat = st.projection !== "globe";
  $("view-lock").disabled = !flat;
  $("view-stereo").disabled = $("view-crystal").disabled = flat;
  app.dataset.cell = !flat && pressed($("view-crystal")) ? "1" : "0";
  st.masterView.setLocked(pressed($("view-lock")));
  for (const b of $("view-look").children) b.disabled = st.masterView.isLocked();
  $("view-reset").dataset.rows = mouseRows(st.masterView.isLocked());
  const on = !flat && pressed($("view-stereo"));
  $("stereo-bar").hidden = !on;
  const dist = +$("stereo-dist").value, ipd = +$("stereo-ipd").value;
  $("stereo-dist-out").textContent = `${dist} mm`;
  $("stereo-ipd-out").textContent = `${ipd} mm`;
  st.masterView.setStereo(on, dist, ipd, $("stereo-swap").checked);
}

/** The energy bins with the share that each has in a pattern: for a source depth without a later loss only the
 *  electrons count that had none. */
function shares(bins, depth) {
  const n = bins.map((b) => b.weight * (depth === "thermal_no_loss" ? b.share_no_loss ?? 1 : 1)), all = n.reduce((a, b) => a + b, 0);
  return bins.map((b, i) => ({ ...b, weight: n[i] / all }));
}

/** The energy bins under the pattern: a bar each, as high as its share of the electrons, blue
 *  once it is in the picture; a click shows it alone. */
function showStrip() {
  const sim = st.sim;
  $("strip").hidden = !sim && !st.simulating;
  if ($("strip").hidden) return;
  // the electrons' shares, kept with the pattern they were used for
  if (sim && !st.simulating && !sim.bins && st.el.data && sim.elKey === st.el.key) sim.bins = shares(st.el.data.bins, st.settings.depth);
  const el = st.simulating ? st.el.data && shares(st.el.data.bins, st.settings.depth) : sim.bins ?? null;
  const solved = sim ? sim.nBinsRun : 0;
  const n = Math.max(solved, st.simulating ? st.progress?.bins ?? 0 : 0, el ? el.length : 0);
  const top = el ? Math.max(...el.map((b) => b.weight)) : 1;
  const every = Math.ceil(n / Math.max(4, Math.floor(($("energy-e").clientWidth || 800) / 46)));
  $("energy-e").dataset.one = st.simBin === null ? "0" : "1";
  $("energy-e").replaceChildren(...Array.from({ length: n }, (_, i) => {
    const b = make("button");
    b.type = "button";
    const on = i < solved, now = st.simulating && st.progress?.bin === i && !on;
    b.className = `bin${on ? " on" : ""}${on && !st.simulating ? " pickable" : ""}${now ? " now" : ""}${st.simBin === i ? " picked" : ""}`;
    b.disabled = !on || st.simulating;
    b.dataset.bin = i;
    const fill = make("i"), col = make("span", "col"), kv = binKv(i);
    fill.style.height = el ? `${Math.max(2, 100 * (el[i]?.weight ?? 0) / top).toFixed(1)}%` : "60%";
    col.append(fill);
    b.append(col, make("small", "", i % every === 0 && kv !== undefined ? num(kv) : "\u00a0"));
    b.setAttribute("aria-label", kv !== undefined ? `${num(kv)} keV` : `Bin ${i + 1}`);
    press(b, st.simBin === i);
    const way = sim?.way?.[i] ?? el?.[i]?.escape_nm?.[st.settings.depth];
    const say = (ev) => tip(ev, "", [
      ...(kv !== undefined ? [["Energy", `${num(kv)} keV`]] : [["Bin", String(i + 1)]]),
      ...(el?.[i] ? [["Share", pct(el[i].weight)]] : []),
      ...(way ? [["Escape depth", `${num(way)} nm`]] : []),
      ...solverRows(sim?.how?.[i] ?? ""),
    ]);
    b.addEventListener("pointermove", say);
    b.addEventListener("pointerleave", noTip);
    return b;
  }));
  $("energy-all").disabled = !sim || st.simulating;
  press($("energy-all"), st.simBin === null);
  // the beams, of the bin shown (of the first, for the sum), and what the engine chose for dmin
  const how = sim && !st.simulating ? sim.how?.[st.simBin ?? 0] ?? "" : "", rows = solverRows(how);
  $("energy-how").textContent = solverWords(how);
  Object.assign($("energy-how").dataset, { tip: st.simBin === null ? "First energy bin" : `${num(binKv(st.simBin) ?? 0)} keV`, rows: JSON.stringify(rows) });
  fields.chose("dmin", Object.fromEntries(rows).dmin?.replace(" nm", ""));
  // (some files of ebsdsim 0.2 hold only the sum of the bins)
  $("energy-readout").textContent = sim && !solved ? "Sum only" : `${solved} of ${n}${st.simulating || binKv(0) === undefined ? "" : ", keV"}`;
}

/** Step the energy bin with the arrow keys: right toward less energy, left toward more, past
 *  the first back to all of them. */
function stepBin(dir) {
  if (!st.sim || st.simulating || st.tab !== "pattern") return false;
  const at = st.simBin === null ? -1 : st.simBin;
  const next = Math.max(-1, Math.min(st.sim.nBinsRun - 1, at + dir));
  if (next !== at) pickPart({ bin: next < 0 ? null : next });
  return true;
}

// ── the crystal ──

const fixed = (v, d) => (Math.abs(v - Math.round(v)) < 1e-9 ? String(Math.round(v)) : v.toFixed(d));
const cleanError = (e, what) => String(e.message || e).replace(new RegExp(`^${what}: (${what}: )?`), "");

/** Change the crystal (its free lattice parameters, a site's occupancy or B): the engine ties
 *  what the crystal's family ties, and keeps how it was read. */
function editCrystal(edit, said) {
  try {
    st.crystal = st.es.editCrystal(edit);
    st.crystalRev++;
    log(`crystal ${st.name}: ${said}`);
    status(`${st.name}: ${said}`);
  } catch (e) {
    const msg = cleanError(e, "edit_crystal");
    status(msg, true);
    log(msg, true);
  }
  showCrystal();
}

/** What there is to know about the thermal factors, once some were typed in. */
function thermalMarks() {
  const c = st.crystal;
  if (!c || !st.thermal) return [];
  if (st.typedB.size && st.typedB.size >= c.sites.length) return [{ text: "B edited", tip: "Debye-Waller factors typed in" }];
  return marks(st.thermal);
}

/** What is out of the ordinary, above the Simulate button. */
function showFoot() {
  const deeper = {
    thermal_no_loss: { text: "Thermal, no loss", tip: "Not the usual source depth. Escape path typically 1.5 times longer than elastic: different pattern, slower.", warn: true },
    thermal: { text: "Thermal", tip: "Not the usual source depth. Escape path typically 3.5 times longer than elastic, more than published work supports: slower, about one pattern in ten wrong.", warn: true },
  }[st.settings?.depth];
  $("foot-chips").replaceChildren(...[...(st.crystal ? thermalMarks().filter((m) => m.warn) : []), ...(deeper ? [deeper] : [])].map(chip));
}

/** The crystal the engine has: its name and group, its cell (the free parameters editable) and
 *  sites (occupancy and B editable), its cell drawn; then the electrons in it. */
function showCrystal() {
  const c = st.crystal;
  app.dataset.crystal = c ? "1" : "0";
  $("crystal").hidden = !c;
  st.cellInfo = null;
  if (c) try { st.cellInfo = st.es.cellInfo(); } catch (e) { log(String(e.message || e), true); }
  for (const v of st.cellViews) v.show(st.cellInfo, c ? c.cell : null);
  showCells();
  scheduleElectrons();
  showElectrons();
  showState();
  if (!st.sim) showMaster();
  if (!c) return;
  // (a long formula may break between two elements)
  $("crystal-name").replaceChildren(...formulaNodes(st.name).flatMap((n) => (n.nodeName === "SUB" ? [n, make("wbr")] : [n])));
  $("crystal-name").dataset.long = st.name.length > 20 ? "1" : "0";
  $("crystal-title").textContent = $("crystal-title").title = st.title;
  $("crystal-group").textContent = `${c.name} (${c.space_group})`;
  $("crystal-density").textContent = `${c.density.toFixed(2)} g/cm³`;
  const say = thermalMarks(), chips = say.map(chip);
  if (st.cod) {
    const a = make("a", "chip", `COD ${st.cod}`);
    a.href = `https://www.crystallography.net/cod/${st.cod}.html`; a.target = "_blank"; a.rel = "noopener";
    const b = make("button", "chip", "CIF");
    b.type = "button"; b.dataset.tip = "Save as .cif";
    b.addEventListener("click", async () => { const cod = st.cod; download(`${cod}.cif`, await st.library.cif(cod), "text/plain"); });
    chips.push(a, b);
  }
  $("crystal-chips").replaceChildren(...chips);
  showFoot();
  const pick = (el, what) => {
    el.addEventListener("mouseenter", () => { for (const v of st.cellViews) v.pick(what); });
    el.addEventListener("mouseleave", () => { for (const v of st.cellViews) v.pick(null); });
  };
  const number = (value, step, name, apply) => {
    const input = make("input");
    input.type = "number";
    input.step = String(step);
    input.min = "0";
    input.value = String(value);
    input.setAttribute("aria-label", name);
    input.addEventListener("change", () => { const v = +input.value; if (Number.isFinite(v) && input.value !== "") apply(v); else input.value = String(value); });
    return input;
  };
  // the cell: the free parameters to type in, the tied ones following them
  const names = [["a", "a", "Å"], ["b", "b", "Å"], ["c", "c", "Å"], ["α", "alpha", "°"], ["β", "beta", "°"], ["γ", "gamma", "°"]];
  $("cellpars").replaceChildren(...names.map(([sym, key, unit], i) => {
    const el = make("label", `par${c.free[i] ? " free" : ""}`), v = +c.cell[i].toFixed(unit === "Å" ? 4 : 3);
    el.append(make("i", "", sym), c.free[i]
      ? number(v, unit === "Å" ? 0.001 : 0.01, `${sym}, ${unit}`, (x) => { const cell = c.cell.slice(); cell[i] = x; editCrystal({ cell }, `${sym} = ${x} ${unit}`); })
      : make("span", "", String(v)));
    pick(el, key);
    return el;
  }));
  // the sites: occupancy and B to type in
  const head = make("div", "site head");
  head.append(...["", "", "x y z", "Occ.", "B, Å²"].map((s) => make("span", "", s)));
  const edits = () => c.sites.map((q) => ({ occupancy: q.occupancy, b_iso: q.b_iso }));
  const guessed = st.thermal?.b === "none";
  $("crystal-sites").replaceChildren(head, ...c.sites.map((q, i) => {
    const row = make("div", "site");
    row.dataset.site = String(i);
    const dot = make("span", "dot");
    dot.style.background = st.cellInfo?.sites[i]?.colour || "#888";
    const sym = make("span", "", q.symbol);
    sym.append(make("small", "", ` ×${q.multiplicity}`));
    const at = make("span", "at", q.xyz.map((v) => fixed(v, 3)).join(" "));
    at.title = q.xyz.map((v) => fixed(v, 5)).join(", ");
    const occ = number(+q.occupancy.toFixed(4), 0.01, `Occupancy, ${q.symbol}`, (v) => { const s = edits(); s[i].occupancy = v; editCrystal({ sites: s }, `${q.symbol} (site ${i + 1}) occupancy ${v}`); });
    const b = number(+q.b_iso.toFixed(3), 0.05, `B, ${q.symbol}, Å²`, (v) => {
      const s = edits(); s[i].b_iso = v;
      st.typedB.add(i);
      editCrystal({ sites: s }, `${q.symbol} (site ${i + 1}) B ${v} Å²`);
    });
    b.classList.toggle("guess", guessed && !st.typedB.has(i));
    row.append(dot, sym, at, occ, b);
    pick(row, i);
    return row;
  }));
  showSiteMarks();
}

/** The site whose pattern is shown alone, marked in the list. */
function showSiteMarks() {
  for (const row of $("crystal-sites").querySelectorAll(".site[data-site]")) row.dataset.picked = st.simSite !== null && +row.dataset.site === st.simSite ? "1" : "0";
}

/** The cells along a, b and c, as the views draw them. */
function showCells() {
  const n = st.cellViews[0].cells;
  [...$("cells").querySelectorAll("input")].forEach((el, i) => { el.value = String(n[i]); });
}

/** A CIF's text to the engine, which reads it (or says why not). `row`: the library's entry. */
function loadCif(text, file, row = null) {
  if (!st.es || st.gpuLost || st.busy) return;
  try {
    st.crystal = st.es.readCif(text, row ? `${row.formula.replaceAll(" ", "")} (COD ${row.cod_id})` : file);
  } catch (e) {
    const msg = cleanError(e, "read_cif");
    status(`${file}: ${msg}`, true);
    log(`${file}: ${msg}`, true);
    return;
  }
  st.crystalRev++;
  st.typedB = new Set();
  const c = st.crystal, r = c.reading;
  st.name = row ? row.formula.replace(/\s+/g, "") : file.replace(/\.cif$/i, "");
  st.title = row ? row.mineral || row.name : "";
  st.cod = row ? row.cod_id : 0;
  const T = r?.temperature_K ?? null;
  st.thermal = row ?? { b: r?.sites_given_default_b ? "none" : T === null ? "unknown" : T >= 285 && T <= 305 ? "room" : "other", temperature_K: T, pressure_kPa: null, doubtful: false };
  log(`crystal ${st.name}: space group ${c.space_group} (${c.name}), ${c.sites.length} site(s), ${thermalMarks().map((m) => m.text).join(", ")}`);
  // how the file was read
  if (r) {
    log(`  symmetry: ${r.symmetry_provenance}`);
    log(`  setting: ${r.setting}${r.setting_note ? ` (${r.setting_note})` : ""}`);
    if (r.cell_as_read.some((v, i) => Math.abs(v - c.cell[i]) > 1e-6)) log(`  cell as read: ${r.cell_as_read.map((v) => fixed(v, 4)).join(" ")}`);
    if (r.sites_as_read !== c.sites.length) log(`  ${r.sites_as_read} sites as read, ${c.sites.length} in the asymmetric unit`);
    if (r.sites_given_default_b) log(`  B = 0.5 Å² given to ${r.sites_given_default_b} of ${r.sites_as_read} sites`);
  }
  status(`${st.name}, ${c.name}`);
  for (const v of st.cellViews) v.rot = null;
  showCrystal();
}

async function loadEntry(row) {
  if (!row) return;
  try { loadCif(await st.library.cif(row.cod_id), `${row.cod_id}.cif`, row); } catch (e) { status(String(e.message || e), true); }
}

// ── simulating, opening and saving ──

/** The energy bin a simulation is at: on the bars and the status line. */
function showProgress(bin, bins) {
  st.progress = { bin, bins };
  progress(bin / bins);
  if (bin < bins) status(`${st.name}: energy bin ${bin + 1} of ${bins}${binKv(bin) !== undefined ? `, ${num(binKv(bin))} keV` : ""}`);
  showStrip();
}

/** The pattern on screen is a new one: all of it. */
function showNewMaster(r, from = "") {
  st.simBin = null;
  st.simSite = null;
  showSiteMarks();
  // (how each bin was solved, and for which escape depth: files of ebsdsim 0.2 do not say)
  const meta = st.es.meta();
  st.sim.how = meta.bin_solvers ?? [];
  st.sim.way = meta.bin_escape_nm ?? [];
  // ("tiles, 192 beams, the top 5.9 nm by folded waves": both)
  const solvers = ["folded waves", "tiles"].filter((x) => st.sim.how.some((h) => h.includes(x)));
  log(`pattern ${st.sim.name}${from}: ${[
    `${r.nBinsRun} of ${r.nBins} energy bins${r.cancelled ? ", stopped" : r.stopped ? `, last change ${num(100 * r.lastChange, 2)} %` : ""}`,
    `${r.nK.toLocaleString("en-US")} directions`, solvers.join(" and "), r.ms ? seconds(r.ms) : "", r.failed ? `${r.failed.toLocaleString("en-US")} directions filled in from neighbors` : "",
  ].filter(Boolean).join("; ")}`);
  showMaster();
  showStrip();
  showState();
}

async function runSimulate() {
  if (!st.crystal || st.busy) return;
  const name = st.name;
  st.library.close();
  goto("pattern");
  await busy(`${name}…`, async () => {
    st.simulating = true;
    st.stop = false;
    st.progress = null;
    showState();
    let begun = false, done = false, said = "";
    try {
      await computeElectrons();
      // (stopped before the engine began: the last pattern stays)
      if (st.stop) throw new Error("Cancelled");
      begun = true;
      const before = st.sim, centro = !!st.crystal.centrosymmetric;
      const again = before && before.name === name && before.centro === centro;
      st.sim = null;
      st.simBin = st.simSite = null;
      showMaster();
      if (st.el.data) showProgress(0, st.el.data.bins.length);
      const s = st.settings, key = patternKey(), elKey = electronKey();
      const sites = st.crystal.sites.map((q) => ({ symbol: q.symbol }));
      const take = (r) => { st.sim = { ...r, name, level: WAYS.indexOf(s.level), voltageKv: s.voltage_kv, key, elKey, centro, sites: r.nSites > 1 ? sites : [], binKv: (st.el.data?.bins ?? []).map((b) => b.kv), bins: st.el.data ? shares(st.el.data.bins, s.depth) : null }; };
      const r = await st.es.simulateMaster({
        // the picture so far: after every energy bin, or after a few when they are solved faster
        // than a large picture is made (at most a third of the time goes into pictures)
        onBin: async (sum) => {
          const first = !st.sim;
          take(sum);
          if (first && !again) st.masterView.resetLayout();
          showProgress(sum.nBinsRun, sum.more ? sum.nBins : sum.nBinsRun);
          if (first) await showMaster();
          else if (performance.now() - st.drawn.at > 2 * st.drawn.ms) await drawMaster();
        },
      });
      take(r);
      done = true;
      st.simulating = false;
      showNewMaster(r);
      said = r.cancelled ? `${name}: stopped after ${r.nBinsRun} of ${r.nBins} energy bins` : `${name}: ${r.nBinsRun} energy bins in ${seconds(r.ms)}`;
    } finally {
      st.simulating = false;
      st.progress = null;
      // (failed on the way: the bins done so far stay)
      if (begun && !done && st.sim) showNewMaster(st.sim, " (incomplete)");
      if (!begun || !st.sim) { showMaster(); showStrip(); }
    }
    return said;
  });
}

/** A pattern's .npz (this app's, or the Python package's): the crystal and the settings it was
 *  made with become the engine's, so that Simulate makes it again. */
async function openNpz(file) {
  await busy(`${file.name}…`, async () => {
    const r = st.es.loadNpz(await file.arrayBuffer());
    const meta = st.es.meta();
    const name = file.name.replace(/\.npz$/i, "");
    const cell = meta.cell;
    if (cell?.sites?.length) {
      try {
        st.crystal = st.es.setCrystal({
          space_group: cell.space_group ?? meta.space_group,
          cell: [cell.a_angstrom, cell.b_angstrom, cell.c_angstrom, cell.alpha_deg, cell.beta_deg, cell.gamma_deg],
          sites: cell.sites.map((q) => ({ symbol: q.symbol, xyz: q.fract, occupancy: q.occupancy ?? 1, b_iso: q.b_iso_angstrom_sq ?? 0 })),
          source: meta.source || name,
        });
        st.name = name;
        st.title = meta.source || "";
        st.cod = 0;
        st.thermal = null;
        st.typedB = new Set();
        st.crystalRev++;
      } catch (e) { log(`${file.name}: its crystal could not be set (${cleanError(e, "set_crystal")})`, true); }
    }
    // the settings it was made with, each the engine has and takes
    const have = st.es.settings;
    for (const [k, x] of Object.entries(meta)) {
      const v = x === null && AUTO.includes(k) ? 0 : x; // (left to the engine)
      if (!(k in have) || v === null || typeof v === "object" || v === have[k]) continue;
      try { st.es.configure({ [k]: v }); } catch { /* out of this version's range: left as it is */ }
    }
    st.settings = st.es.settings;
    const bins = Array.isArray(meta.bin_voltages_kv) ? meta.bin_voltages_kv : [];
    st.sim = { ...r, name, voltageKv: meta.voltage_kv ?? st.settings.voltage_kv, key: patternKey(), elKey: electronKey(),
      centro: !!(meta.is_centrosymmetric ?? st.crystal?.centrosymmetric), binKv: bins, sites: (r.nSites > 1 ? cell?.sites || [] : []).map((q) => ({ symbol: q.symbol })) };
    log(`${file.name}: ${meta.engine || meta.format || "master pattern"}${meta.source ? `, ${meta.source}` : ""}`);
    for (const v of st.cellViews) v.rot = null;
    showCrystal();
    afterSettings();
    st.masterView.resetLayout();
    goto("pattern");
    showNewMaster(r, " (opened)");
    return file.name;
  });
}

function saveNpz() {
  if (!st.sim || st.gpuLost || st.busy) return;
  const name = st.sim.name.replace(/[\\/:*?"<>|]/g, "_"), file = `${name}${/\d\s?kv/i.test(name) ? "" : `_${st.sim.voltageKv}kV`}.npz`;
  try { download(file, st.es.simulationNpz()); status(file); } catch (e) { status(String(e.message || e), true); }
}

async function takeFiles(files) {
  if (st.gpuLost || st.busy || !st.es) return;
  const cif = files.find((f) => /\.cif$/i.test(f.name)), npz = files.find((f) => /\.npz$/i.test(f.name));
  if (cif) { loadCif(await cif.text(), cif.name); if (!npz) goto("crystal"); }
  if (npz) await openNpz(npz);
  if (!cif && !npz) status(`${files.map((f) => f.name).join(", ")}: not a .cif or .npz file`, true);
}

// ── the frame: the theme, the bars between the panes, the controls ──

function setTheme(theme, keep = true) {
  document.documentElement.dataset.theme = theme;
  if (keep) store.set("theme", theme);
  st.electronsView?.drawPictures();
  st.masterView?.refresh();
  for (const v of st.cellViews) v.refresh();
}

/** A bar between two panes: drag to resize, double-click for the default. The width is kept. */
function wireSplit(el, box, name, width) {
  let w = +store.get(name, 0) || 0;
  const apply = () => { if (w > 0) box.style.setProperty(`--${name}`, `${w}px`); else box.style.removeProperty(`--${name}`); };
  apply();
  el.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    el.setPointerCapture(e.pointerId);
    document.body.dataset.resize = "col";
    el.dataset.drag = "1";
    const move = (ev) => { w = Math.round(width(ev.clientX, box.getBoundingClientRect())); apply(); };
    const up = () => { el.removeEventListener("pointermove", move); delete document.body.dataset.resize; el.dataset.drag = "0"; store.set(name, String(w)); };
    el.addEventListener("pointermove", move);
    el.addEventListener("pointerup", up, { once: true });
  });
  el.addEventListener("dblclick", () => { w = 0; apply(); store.set(name, "0"); });
}

function wire() {
  wireTips();
  wireSeg($("tabs"), "tab", goto);
  $("btn-theme").addEventListener("click", () => setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", (e) => { if (!store.get("theme")) setTheme(e.matches ? "dark" : "light", false); });
  $("btn-open").addEventListener("click", () => $("file").click());
  $("advanced").open = store.get("advanced", "0") === "1";
  $("advanced").addEventListener("toggle", (e) => store.set("advanced", e.target.open ? "1" : "0"));
  $("file").addEventListener("change", (e) => { const f = [...e.target.files]; e.target.value = ""; if (f.length) takeFiles(f); });
  $("btn-simulate").addEventListener("click", runSimulate);
  $("btn-sim-save").addEventListener("click", saveNpz);
  $("btn-stop").addEventListener("click", () => { st.stop = true; st.es.cancel(); status("Stopping…"); });

  wireSeg($("view-mode"), "view", setProjection);
  wireSeg($("view-look"), "look", (d) => st.masterView.lookAlong(d.split(",").map(Number)));
  $("view-reset").addEventListener("click", () => st.masterView.reset());
  wireSeg($("view-half"), "half", (h) => { st.half = h; store.set("half", h); showHalf(); });
  const showSector = (on) => { press($("btn-sector"), on); st.masterView.setSector(on); };
  showSector(store.get("sector", "0") === "1");
  $("btn-sector").addEventListener("click", () => { const on = !pressed($("btn-sector")); showSector(on); store.set("sector", on ? "1" : "0"); });
  $("master-site").addEventListener("change", (e) => pickPart({ site: e.target.value === "" ? null : +e.target.value }));
  for (const id of ["view-crystal", "view-stereo", "view-lock"]) $(id).addEventListener("click", (e) => { press(e.target, !pressed(e.target)); showLock(); });
  for (const id of ["stereo-dist", "stereo-ipd", "stereo-swap"]) $(id).addEventListener("input", showLock);

  $("cells").addEventListener("change", (e) => {
    const all = [...$("cells").querySelectorAll("input")];
    const n = pressed($("cells-link")) ? all.map(() => +e.target.value) : all.map((el) => +el.value);
    for (const v of st.cellViews) v.setCells(n);
    showCells();
  });
  $("cells-link").addEventListener("click", (e) => { const b = e.currentTarget; press(b, !pressed(b)); });
  for (const seg of document.querySelectorAll(".look")) wireSeg(seg, "look", (k) => st.cellViews[+seg.dataset.view].lookAlong(+k));
  for (const b of document.querySelectorAll("[data-reset]")) b.addEventListener("click", () => st.cellViews[+b.dataset.reset].reset());
  for (const b of document.querySelectorAll("[data-reset]")) b.dataset.rows = mouseRows();

  $("energy-all").addEventListener("click", () => pickPart({ bin: null }));
  $("energy-e").addEventListener("click", (e) => { const b = e.target.closest(".bin.pickable"); if (b) { const i = +b.dataset.bin; pickPart({ bin: st.simBin === i ? null : i }); $("energy-e").children[i]?.focus({ preventScroll: true }); } });

  $("console-bar").addEventListener("click", () => openLog());
  $("console-bar").addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); openLog(); } });
  $("notice-close").addEventListener("click", () => { $("notice").hidden = true; });
  $("btn-log-close").addEventListener("click", () => openLog(false));
  const copy = (id, text) => $(id).addEventListener("click", async (e) => { const b = e.currentTarget, name = b.textContent; await navigator.clipboard.writeText(text()); b.textContent = "Copied"; setTimeout(() => { b.textContent = name; }, 1500); });
  copy("cite-copy", () => $("cite-text").textContent);
  copy("cite-bibtex", () => BIBTEX);
  $("btn-log-copy").addEventListener("click", () => navigator.clipboard?.writeText($("log").innerText));
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && $("console").dataset.open === "1") { openLog(false); return; }
    if (e.altKey || e.metaKey) return;
    if (e.ctrlKey) { if (e.key === "Enter") { e.preventDefault(); runSimulate(); } return; }
    if (e.target.closest?.("input, select, textarea, [contenteditable]")) return;
    // 1, 2, 3 for the tabs, / for the search; the arrow keys step the energy bin
    if (["1", "2", "3"].includes(e.key)) { goto(TABS[+e.key - 1]); return; }
    if (e.key === "/") { e.preventDefault(); $("lib-text").focus(); $("lib-text").select(); return; }
    const d = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (d && stepBin(d)) e.preventDefault();
  });
  new ResizeObserver(() => showStrip()).observe($("strip"));

  // drop files anywhere
  let depth = 0;
  window.addEventListener("dragenter", (e) => { if (e.dataTransfer?.types.includes("Files")) { depth++; $("dropveil").hidden = false; e.preventDefault(); } });
  window.addEventListener("dragleave", () => { depth = Math.max(0, depth - 1); if (!depth) $("dropveil").hidden = true; });
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => { e.preventDefault(); depth = 0; $("dropveil").hidden = true; if (e.dataTransfer?.files.length) takeFiles([...e.dataTransfer.files]); });
}

async function main() {
  fields = buildFields(document, applySetting);
  st.electronsView = new ElectronsView();
  // the crystal beside the globe is locked to it (both are in the crystal's Cartesian frame: one rotation turns both)
  st.masterView = new MasterView($("master-well"), (rot) => { if (st.projection === "globe") st.cellViews[1].setRotation(rot); });
  st.cellViews = [new CellView($("cell-well")), new CellView($("cell-well-2"), (rot) => st.masterView.setRotation(rot), () => st.masterView.state.globe.rot)];
  buildChoices();
  st.half = store.get("half", "both");
  setProjection(store.get("projection", "globe"));
  const wide = (min, keep) => (v, r) => Math.max(min, Math.min(r.width - keep, v));
  wireSplit($("split-rail"), app, "rail-w", (x, r) => wide(290, 620)(x - r.left, r));
  wireSplit($("split-xtal"), document.querySelector('.view[data-for="pattern"]'), "xtal-w", (x, r) => wide(260, 380)(r.right - x, r));
  wire();
  st.library = new LibraryPanel({ store, pick: loadEntry, ready: (n, e) => (e ? log(`crystal library: ${e.message}`, true) : log(`crystal library: ${n.toLocaleString("en-US")} crystals`)) });
  showCrystal();
  try {
    st.es = await Ebsdsim.create({ wasm: new URL("../ebsdsim/ebsdsim.wasm", import.meta.url) });
  } catch (e) {
    st.failed = String(e.message || e);
    status(`${st.failed}. WebGPU needs Chrome or Edge 137 or later.`, true);
    $("btn-open").disabled = true;
    showMaster();
    return;
  }
  const es = st.es;
  window.es = es; // for the console and the browser test
  window.views = { pattern: st.masterView, cells: st.cellViews };
  $("adapter").textContent = es.adapter;
  st.masterView.use(es.device);
  for (const v of st.cellViews) v.use(es.device);
  es.onCompile(({ done: n, total }) => {
    if (st.gpuLost) return;
    $("compile").hidden = n >= total;
    $("compile").textContent = `Compiling ${n} of ${total}`;
  });
  es.onEvent((ev) => {
    if (ev.kind === "deviceLost") { deviceLost(ev); return; }
    if (st.gpuLost) return;
    if (ev.kind === "log") log(ev.text);
    // (within a bin too: with all beams one takes minutes)
    if (ev.kind === "progress" && st.simulating && ev.total) {
      progress(ev.done / ev.total);
      if (st.progress) status(`${st.name}: energy bin ${ev.bin + 1} of ${ev.bins}, ${Math.round(100 * (ev.done / ev.total * ev.bins - ev.bin))} %`);
    }
  });
  if (es.deviceLost) deviceLost(es.deviceLost);
  afterSettings();
  status("Ready");
  log(`ebsdsim ${es.version} on ${es.adapter}`);
  // nickel to begin with, unless a file came first
  try { await st.library.opened; if (!st.crystal) await loadEntry(await st.library.entry(FIRST_CRYSTAL)); } catch { /* said in the log */ }
}

main();
