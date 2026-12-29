// The crystal library's panel: search as you type, filters, a list of every entry found (only the rows in
// sight are made), and the marks that say what an entry's thermal factors are worth.

const ROW = 40, PAGE = 80, HEAD = 34;
const $ = (id) => document.getElementById(id);
const make = (tag, cls = "", text = "") => { const e = document.createElement(tag); if (cls) e.className = cls; if (text) e.textContent = text; return e; };

/** The worker that holds the library. */
export class LibraryClient {
  constructor() {
    this.worker = new Worker(new URL("./libworker.js", import.meta.url), { type: "module" });
    this.waiting = new Map();
    this.id = 0;
    this.worker.onmessage = ({ data: { id, answer, error } }) => { const w = this.waiting.get(id); this.waiting.delete(id); if (error) w.no(new Error(error)); else w.yes(answer); };
    this.worker.onerror = (e) => { for (const w of this.waiting.values()) w.no(new Error(e.message || "the library could not be loaded")); this.waiting.clear(); };
  }

  ask(what, args = {}) { return new Promise((yes, no) => { this.waiting.set(++this.id, { yes, no }); this.worker.postMessage({ id: this.id, what, args }); }); }
}

/** Formula with its numbers lowered, as nodes. */
export function formulaNodes(text) {
  return text.split(/([\d.]+)/).filter(Boolean).map((s) => (/^[\d.]+$/.test(s) ? make("sub", "", s) : document.createTextNode(s.replace(/\s+/g, ""))));
}

/** A cell's edges, each length once: "a 3.523", "a 3.189, c 5.185". */
function edges([a, b, c]) {
  const t = (v) => v.toFixed(3), x = [`a ${t(a)}`];
  if (t(b) !== t(a)) x.push(`b ${t(b)}`);
  if (t(c) !== t(a)) x.push(`c ${t(c)}`);
  return x.join(", ");
}

/** What to know about a crystal, as marks { text, warn, tip }. `b`, its thermal factors: "room", "other",
 *  "unknown" (temperature not given) or "none" (not measured). */
export function marks({ b, temperature_K: t, pressure_kPa: p, doubtful }) {
  const out = [];
  const T = t === null || t === undefined ? "" : `${+t.toFixed(t % 1 ? 1 : 0)} K`;
  if (b === "none") out.push({ text: "B assumed", warn: true, tip: "No measured Debye-Waller factors: B = 0.5 Å²" });
  else if (b === "unknown") out.push({ text: "T not given", tip: "Debye-Waller factors measured, temperature not reported" });
  else if (b === "other") out.push({ text: `B at ${T}`, warn: true, tip: `Debye-Waller factors from ${T}, not from room temperature` });
  else if (b === "room") out.push({ text: `B at ${T}`, tip: "Debye-Waller factors from room temperature" });
  if (p > 1000) out.push({ text: `${+(p / 1e6).toPrecision(3)} GPa`, warn: true, tip: "Structure measured under pressure" });
  if (doubtful) out.push({ text: "Atoms missing", warn: true, tip: "Listed atoms do not add up to the reported density" });
  return out;
}

export function chip({ text, warn, tip }) {
  const c = make("span", `chip${warn ? " warn" : ""}`, text);
  if (tip) c.dataset.tip = tip;
  return c;
}

// the table of the elements: [row, first column, symbols]
const TABLE = [
  [1, 1, "H"], [1, 18, "He"], [2, 1, "Li Be"], [2, 13, "B C N O F Ne"], [3, 1, "Na Mg"], [3, 13, "Al Si P S Cl Ar"],
  [4, 1, "K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr"], [5, 1, "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe"],
  [6, 1, "Cs Ba"], [6, 4, "Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn"], [7, 1, "Fr Ra"],
  [8, 4, "La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu"], [9, 4, "Ac Th Pa U Np Pu Am Cm Bk Cf"],
];
const ORDER = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba "
  + "La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf").split(" ");

const SYSTEMS = ["triclinic", "monoclinic", "orthorhombic", "tetragonal", "trigonal", "hexagonal", "cubic"];
// heading, what it sorts by, and the width in pixels. Formula and name: 90 % of the entries fit (of those that have a
// name). The last one takes what is left, at least this
const COLUMNS = [["Formula", "formula", 144], ["Name", "name", 250], ["Space group", "space_group", 116], ["g/cm³", "density", 58], ["Atoms", "atoms", 54], ["Entries", "entries", 64], ["B factors", "temperature", 92]];
const NARROW = 40, WIDE = 1200, GAP = 12, PAD = 32;

export class LibraryPanel {
  /** `pick(row)` hears of the entry chosen; `ready(count)` of the library once it is there. `store` keeps the columns'
   *  widths, and whether the filters show, for the next visit. */
  constructor({ pick, ready, store }) {
    this.store = store;
    this.client = new LibraryClient();
    this.panel = $("library");
    this.text = $("lib-text");
    this.list = $("lib-rows");
    this.space = $("lib-space");
    this.pick = pick;
    this.found = 0;
    this.pages = new Map(); // page → rows, or "asked"
    this.at = 0; // the row marked for the keyboard
    this.serial = 0;
    this.sort = null; // [column, down]
    this.elements = new Map(); // Z → "with" | "without"
    this.mode = "with";
    this.within = null; // the crystal whose entries are listed, instead of the crystals
    this.total = 0;
    this.build();
    this.opened = this.client.ask("open", { wasm: new URL("../ebsdsim/ebsdsim.wasm", import.meta.url).href, file: new URL("../crystals.npz", import.meta.url).href })
      .then((n) => { this.total = n; this.text.placeholder = `Search ${n.toLocaleString("en-US")} crystals`; ready(n); return this.search(); });
    this.opened.catch((e) => { this.text.placeholder = "Crystal library not available"; this.text.disabled = true; ready(0, e); });
  }

  build() {
    $("lib-elements").replaceChildren(...TABLE.flatMap(([row, col, list]) => list.split(" ").map((s, i) => {
      const b = make("button", "", s);
      b.type = "button";
      b.style.gridArea = `${row} / ${col + i}`;
      b.dataset.z = ORDER.indexOf(s) + 1;
      return b;
    })));
    $("lib-elements").addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      const z = +b.dataset.z;
      if (this.elements.get(z) === this.mode) { this.elements.delete(z); delete b.dataset.is; } else { this.elements.set(z, this.mode); b.dataset.is = this.mode; }
      this.leave();
    });
    $("lib-mode").addEventListener("click", (e) => { const b = e.target.closest("button"); if (!b) return; this.mode = b.dataset.mode; for (const c of $("lib-mode").children) c.setAttribute("aria-pressed", String(c === b)); });
    const select = (id, name, options) => { const l = make("label", "", name), s = make("select"); s.id = id; s.append(...options.map(([v, t]) => new Option(t, v))); l.append(s); return l; };
    const pair = (id, name) => {
      const l = make("label", "", name), p = make("span", "pair");
      const input = (end) => { const i = make("input"); i.type = "number"; i.step = "any"; i.id = `${id}-${end}`; i.setAttribute("aria-label", `${name}, ${end === "lo" ? "from" : "to"}`); return i; };
      p.append(input("lo"), "to", input("hi"));
      l.append(p);
      return l;
    };
    const group = make("label", "", "Space group no."), g = make("input");
    g.type = "number"; g.min = "1"; g.max = "230"; g.id = "lib-group";
    group.append(g);
    $("lib-fields").append(
      select("lib-system", "Crystal system", [["", "Any"], ...SYSTEMS.map((s) => [s, s[0].toUpperCase() + s.slice(1)])]), group,
      pair("lib-density", "Density, g/cm³"), pair("lib-atoms", "Atoms per cell"),
      pair("lib-temp", "Temperature, K"), select("lib-b", "Debye-Waller factors", [["any", "Any"], ["measured", "Measured"], ["room", "Measured at 285 to 305 K"]]));
    for (const el of [$("lib-only"), ...$("lib-fields").querySelectorAll("input, select")]) el.addEventListener("input", () => this.leave());
    $("lib-back").addEventListener("click", () => this.leave());
    $("lib-reset").addEventListener("click", () => {
      this.elements.clear();
      for (const b of $("lib-elements").children) delete b.dataset.is;
      for (const el of $("lib-fields").querySelectorAll("input")) el.value = "";
      for (const el of $("lib-fields").querySelectorAll("select")) el.selectedIndex = 0;
      $("lib-only").checked = false;
      this.leave();
    });
    $("lib-cols").replaceChildren(...COLUMNS.map(([name, key], i) => {
      const cell = make("span"), b = make("button", "", name);
      b.type = "button";
      b.dataset.key = key;
      cell.append(b);
      if (i < COLUMNS.length - 1) cell.append(this.grip(i));
      return cell;
    }));
    this.heads = [...$("lib-cols").querySelectorAll("button")];
    let kept = {};
    try { kept = JSON.parse(this.store.get("lib-widths", "{}")) ?? {}; } catch { /* not ours */ }
    this.widths = COLUMNS.map(([, key, w]) => (kept[key] >= NARROW && kept[key] <= WIDE ? kept[key] : w));
    this.fit();
    // (on a small screen the list needs all of it)
    const filters = this.store.get("lib-filters") || (matchMedia("(max-width: 1500px)").matches ? "0" : "1");
    const show = (on) => { this.panel.dataset.filters = on; $("lib-filter").setAttribute("aria-pressed", String(on === "1")); };
    show(filters);
    $("lib-filter").addEventListener("click", () => { show(this.panel.dataset.filters === "1" ? "0" : "1"); this.store.set("lib-filters", this.panel.dataset.filters); });
    $("lib-cols").addEventListener("click", (e) => {
      const b = e.target.closest("button");
      if (!b) return;
      // up, down, then back to the best match first
      const [key, down] = this.sort ?? [];
      this.sort = key !== b.dataset.key ? [b.dataset.key, false] : down ? null : [key, true];
      for (const c of this.heads) { if (this.sort?.[0] === c.dataset.key) c.dataset.dir = this.sort[1] ? "down" : "up"; else delete c.dataset.dir; }
      this.search();
    });
    this.text.addEventListener("focus", () => this.open());
    this.text.addEventListener("click", () => this.open());
    this.text.addEventListener("input", () => { this.open(); this.leave(); });
    this.text.addEventListener("keydown", (e) => {
      const d = { ArrowDown: 1, ArrowUp: -1, PageDown: 10, PageUp: -10 }[e.key];
      if (d && !this.panel.hidden) { e.preventDefault(); this.at = Math.max(0, Math.min(this.found - 1, this.at + d)); this.reveal(); }
      else if (e.key === "Enter") { e.preventDefault(); this.choose(this.at); }
      else if (e.key === "Escape") { this.close(); this.text.blur(); }
    });
    $("lib-close").addEventListener("click", () => this.close());
    this.panel.addEventListener("keydown", (e) => { if (e.key === "Escape") this.close(); });
    document.addEventListener("pointerdown", (e) => { if (!this.panel.hidden && !this.panel.contains(e.target) && !$("search").contains(e.target)) this.close(); });
    this.list.addEventListener("scroll", () => this.draw());
    this.list.addEventListener("click", (e) => {
      const el = e.target.closest(".lib-row");
      if (!el) return;
      if (e.target.closest(".more")) this.enter(this.row(+el.dataset.i)); else this.choose(+el.dataset.i);
    });
    new ResizeObserver(() => this.draw()).observe(this.list);
  }

  /** The columns as wide as they are set. */
  fit() {
    const w = this.widths, last = w.length - 1;
    this.panel.style.setProperty("--lib-cols", w.map((x, i) => (i < last ? `${x}px` : `minmax(${x}px, 1fr)`)).join(" "));
    this.panel.style.setProperty("--lib-w", `${w.reduce((a, b) => a + b, last * GAP + PAD)}px`);
  }

  /** The edge after column `i`: dragged, or moved with the arrow keys; a double click gives the usual width. */
  grip(i) {
    const [name, , usual] = COLUMNS[i], el = make("i");
    el.tabIndex = 0;
    el.setAttribute("role", "separator");
    el.setAttribute("aria-orientation", "vertical");
    el.setAttribute("aria-label", `Width of ${name}`);
    const set = (w) => { this.widths[i] = Math.round(Math.max(NARROW, Math.min(WIDE, w))); this.fit(); };
    const keep = () => this.store.set("lib-widths", JSON.stringify(Object.fromEntries(COLUMNS.map(([, k, w], j) => [k, this.widths[j], w]).filter(([, now, w]) => now !== w).map(([k, now]) => [k, now]))));
    el.addEventListener("pointerdown", (e) => {
      if (e.button !== 0) return;
      e.preventDefault();
      el.setPointerCapture(e.pointerId);
      el.dataset.drag = "1";
      document.body.dataset.resize = "col";
      const from = e.clientX + this.list.scrollLeft, w = this.widths[i];
      const move = (ev) => set(w + ev.clientX + this.list.scrollLeft - from);
      const up = () => { el.removeEventListener("pointermove", move); el.dataset.drag = "0"; delete document.body.dataset.resize; keep(); };
      el.addEventListener("pointermove", move);
      el.addEventListener("lostpointercapture", up, { once: true });
    });
    el.addEventListener("dblclick", () => { set(usual); keep(); });
    el.addEventListener("keydown", (e) => { const d = { ArrowLeft: -10, ArrowRight: 10 }[e.key]; if (d) { e.preventDefault(); set(this.widths[i] + d); keep(); } });
    return el;
  }

  /** How many filters narrow the list. */
  narrowed() {
    const filled = [...$("lib-fields").querySelectorAll("input")].filter((e) => e.value !== "").map((e) => e.id.replace(/-(lo|hi)$/, ""));
    return this.elements.size + new Set(filled).size + ($("lib-only").checked ? 1 : 0) + [...$("lib-fields").querySelectorAll("select")].filter((e) => e.selectedIndex > 0).length;
  }

  open() { if (this.panel.hidden && this.total) { this.panel.hidden = false; this.draw(); } }
  close() { this.panel.hidden = true; }

  /** List every entry of a crystal, or the crystals again. */
  enter(r) { this.show(r); }
  leave() { this.show(null); }
  show(crystal) {
    // (a column that the other list does not have orders nothing)
    if (!crystal !== !this.within && ["entries", "cod_id"].includes(this.sort?.[0])) { this.sort = null; for (const c of this.heads) delete c.dataset.dir; }
    this.within = crystal;
    this.search();
  }

  query() {
    const order = { sort: this.sort?.[0] ?? "relevance", descending: !!this.sort?.[1] };
    if (this.within) return { same_as: this.within.same_as, ...order };
    const range = (id) => { const lo = $(`${id}-lo`).value, hi = $(`${id}-hi`).value; return lo === "" && hi === "" ? null : [lo === "" ? 0 : +lo, hi === "" ? 1e30 : +hi]; };
    const pickZ = (what) => [...this.elements].filter(([, v]) => v === what).map(([z]) => z);
    const group = +$("lib-group").value;
    return {
      text: this.text.value.trim(), elements: pickZ("with"), only: $("lib-only").checked, without: pickZ("without"),
      density: range("lib-density"), atoms: range("lib-atoms"), temperature: range("lib-temp"),
      space_groups: group >= 1 && group <= 230 ? [Math.round(group)] : [], system: $("lib-system").value || null, b: $("lib-b").value,
      ...order,
    };
  }

  async search() {
    const serial = ++this.serial;
    const { found, rows } = await this.client.ask("search", { query: this.query(), count: PAGE });
    // (an answer that comes after the next question is dropped)
    if (serial !== this.serial) return;
    this.found = found;
    this.pages = new Map([[0, rows]]);
    this.at = 0;
    const w = this.within, n = found.toLocaleString("en-US");
    $("lib-count").replaceChildren(...(w ? [...formulaNodes(w.formula), `, ${w.symbol}: ${n} entries`] : [`${n} ${found === 1 ? "crystal" : "crystals"}`]));
    $("lib-back").hidden = !w;
    const on = this.narrowed();
    $("lib-filter").textContent = on ? `Filters (${on})` : "Filters";
    const cols = this.heads;
    cols[1].textContent = w ? "Cell, Å" : "Name";
    cols[5].textContent = w ? "COD" : "Entries";
    cols[5].dataset.key = w ? "cod_id" : "entries";
    this.space.style.height = `${found * ROW}px`;
    this.list.scrollTop = 0;
    this.draw();
  }

  row(i) {
    const page = Math.floor(i / PAGE), rows = this.pages.get(page);
    if (Array.isArray(rows)) return rows[i - page * PAGE];
    if (!rows) {
      this.pages.set(page, "asked");
      const serial = this.serial;
      this.client.ask("rows", { from: page * PAGE, count: PAGE }).then((r) => { if (serial === this.serial) { this.pages.set(page, r); this.draw(); } });
    }
    return null;
  }

  draw() {
    if (this.panel.hidden) return;
    const from = Math.max(0, Math.floor(this.list.scrollTop / ROW) - 4), to = Math.min(this.found, Math.ceil((this.list.scrollTop + this.list.clientHeight - HEAD) / ROW) + 4);
    const out = [];
    for (let i = from; i < to; i++) {
      const r = this.row(i);
      if (!r) continue;
      const el = make("div", "lib-row");
      el.style.top = `${i * ROW}px`;
      el.dataset.i = i;
      if (i === this.at) el.dataset.at = "1";
      const f = make("span", "f"), title = this.within ? edges(r.cell) : r.mineral || r.name;
      f.append(...formulaNodes(r.formula));
      f.title = r.formula;
      const n = make("span", "n", title), b = make("span", "b");
      n.title = title;
      const notes = marks(r), T = r.temperature_K;
      if (this.within && r.b === "none" && T !== null) notes.push({ text: `${+T.toFixed(T % 1 ? 1 : 0)} K`, tip: "Structure measured at this temperature" });
      b.append(...notes.map(chip));
      const more = make("span", "d", String(this.within ? r.cod_id : r.entries));
      if (!this.within && r.entries > 1) {
        const m = make("button", "more", String(r.entries));
        m.type = "button";
        m.dataset.tip = "List all entries of this crystal";
        more.replaceChildren(m);
      }
      const g = make("span", "g", r.symbol);
      g.title = `${r.symbol} (${r.space_group})`;
      g.append(make("span", "no", ` (${r.space_group})`));
      el.append(f, n, g, make("span", "d", r.density ? r.density.toFixed(2) : ""), make("span", "d", String(r.atoms)), more, b);
      out.push(el);
    }
    this.space.replaceChildren(...out);
  }

  /** The marked row into sight. */
  reveal() {
    const y = this.at * ROW, h = this.list.clientHeight - HEAD;
    if (y < this.list.scrollTop) this.list.scrollTop = y;
    else if (y + ROW > this.list.scrollTop + h) this.list.scrollTop = y + ROW - h;
    this.draw();
  }

  choose(i) {
    const r = this.found ? this.row(i) : null;
    if (!r) return;
    this.at = i;
    this.close();
    this.text.blur();
    this.pick(r);
  }

  cif(cod) { return this.client.ask("cif", { cod }); }

  /** One entry by its COD number. */
  async entry(cod) {
    const { rows } = await this.client.ask("search", { query: { text: String(cod), every: true }, count: 5 });
    const r = rows.find((q) => q.cod_id === cod);
    // (the panel's own list again)
    await this.search();
    return r ?? null;
  }
}
