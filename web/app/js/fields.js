// The app's number and choice controls, one per engine setting (src/settings.zig): the key is
// the setting's name, the control shows the engine's value and writes the engine's value.
// Nothing here has a default of its own.

export const FIELDS = {
  beam: [
    { key: "voltage_kv", label: "Beam", unit: "kV", type: "num", step: 1, min: 2, max: 32 },
    { key: "sigma_deg", label: "Tilt", unit: "°", type: "num", step: 1, min: 0, max: 80 },
  ],
  // (auto: 0 is the engine's own choice, shown as an empty box)
  advanced: [
    { key: "solver", label: "Solver", type: "enum", options: [["auto", "Automatic"], ["folded", "Folded waves"], ["tiles", "Tiles"]], tip: "Automatic: folded waves for short escape depths, tiles for long ones." },
    { key: "dmin", label: "dmin", unit: "nm", type: "num", step: 0.005, min: 0.01, max: 0.5, auto: true, tip: "Smallest spacing of the lattice planes included. Empty: chosen for each crystal, typically 0.02 to 0.03. At 0.05 the error is often 20 to 30 %." },
    { key: "escape_nm", label: "Escape depth", unit: "nm", type: "num", step: 0.5, min: 0.1, max: 1000, auto: true, tip: "One value for all energy bins. Empty: from the electron transport." },
    { key: "band_gap_ev", label: "Band gap", unit: "eV", type: "num", step: 0.1, min: 0, max: 19.9, tip: "Smallest possible energy loss. 0 for metals." },
    { key: "energy_binwidth_keV", label: "Bin width", unit: "keV", type: "num", step: 0.5, min: 0.05, tip: "Width of an energy bin." },
    { key: "relative_image_stop", label: "Min. bin change", type: "num", step: 0.005, min: 0, tip: "Bins are added until one changes the pattern by less than this fraction. 0: all bins." },
    { key: "marginal_coverage", label: "Electron share", type: "num", step: 0.01, min: 0.01, max: 1, tip: "Fraction of the backscattered electrons to include." },
    { key: "halfw", label: "Half size", unit: "px", type: "int", min: 8, max: 2000, tip: "Patterns have 2n + 1 pixels a side." },
    { key: "self_check", label: "Self-check", type: "bool", tip: "Measures the error on 512 directions and computes finer when it is too large." },
    { key: "per_site", label: "Per site", type: "bool", tip: "A pattern of every atom site too. Slower for large cells." },
  ],
};

/** The settings where 0 leaves the choice to the engine. */
export const AUTO = Object.values(FIELDS).flat().filter((f) => f.auto).map((f) => f.key);

/** Build the controls of every `.fields[data-group]`; `apply(key, value)` sets the engine's value. */
export function buildFields(root, apply) {
  const inputs = [];
  for (const box of root.querySelectorAll(".fields[data-group]")) {
    for (const f of FIELDS[box.dataset.group] || []) {
      const el = document.createElement("label");
      el.className = "field";
      el.dataset.key = f.key;
      let input;
      if (f.type === "bool") {
        input = document.createElement("input");
        input.type = "checkbox";
        el.classList.add("tick");
      } else if (f.type === "enum") {
        input = document.createElement("select");
        for (const [v, text] of f.options) {
          const opt = document.createElement("option");
          opt.value = String(v);
          opt.textContent = text;
          input.append(opt);
        }
      } else {
        input = document.createElement("input");
        input.type = "number";
        input.step = f.type === "int" ? "1" : String(f.step ?? "any");
        if (f.min !== undefined) input.min = String(f.min);
        if (f.max !== undefined) input.max = String(f.max);
        if (f.auto) input.placeholder = "auto";
      }
      const span = document.createElement("span");
      span.textContent = f.label;
      if (f.tip) { const i = document.createElement("i"); i.className = "info"; i.tabIndex = 0; i.textContent = "i"; i.dataset.tip = f.tip; span.append(i); }
      if (f.type === "bool") el.append(input, span); else el.append(span, input);
      if (input.type === "number" && f.unit) {
        const unit = document.createElement("em");
        unit.textContent = f.unit;
        el.append(unit);
      }
      box.append(el);
      inputs.push({ f, input, el });
      input.addEventListener("change", () => {
        if (f.type === "bool") { apply(f.key, input.checked); return; }
        if (f.auto && +input.value === 0 && !input.validity.badInput) { apply(f.key, 0); return; }
        const v = f.type === "enum" ? input.value : f.type === "int" ? Math.round(+input.value) : +input.value;
        if (f.type !== "enum" && (!Number.isFinite(v) || input.value === "")) { apply(null); return; }
        if (v < f.min || v > f.max) { apply(null, null, `${f.label}: ${v < f.min ? `at least ${f.min}` : `at most ${f.max}`}${f.unit ? (f.unit === "°" ? "°" : ` ${f.unit}`) : ""}`); return; }
        apply(f.key, v);
      });
    }
  }
  return {
    /** What the engine chose for a setting left to it (null: not known). */
    chose(key, value) {
      const x = inputs.find(({ f }) => f.key === key);
      x.input.placeholder = value ? `auto, ${value}` : "auto";
    },
    /** Show the engine's values (a setting the engine does not have: its control is hidden). */
    show(settings) {
      for (const { f, input, el } of inputs) {
        el.hidden = !(f.key in settings);
        if (el.hidden) continue;
        const v = settings[f.key];
        if (f.type === "bool") input.checked = v; else input.value = f.auto && v === 0 ? "" : typeof v === "number" ? String(+v.toPrecision(8)) : String(v);
      }
    },
  };
}
