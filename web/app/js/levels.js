// The four qualities of a pattern: how close each comes to the exact pattern, roughly. From ten crystals at 20 kV that were
// integrated with all beams: the median and the hardest. error: rms difference over the pattern's contrast. work: time, over Fast's.
export const LEVELS = {
  fast: { name: "Fast", error: [0.13, 0.33], work: 1 },
  standard: { name: "Standard", error: [0.09, 0.23], work: 2 },
  accurate: { name: "Accurate", error: [0.07, 0.17], work: 6 },
  highest: { name: "Highest", error: [0.04, 0.09], work: 3000 },
};
export const LEVEL_TITLE = "Compared with the exact pattern";
/** The correlation of two patterns that are `e` of their contrast apart. */
export const correlation = (e) => { const r = Math.max(0, 1 - e * e / 2); return r > 0.9995 ? "> 0.999" : r.toFixed(r > 0.99 ? 3 : 2); };
const percent = (e) => `${Math.round(100 * e)} %`;
export const levelRows = (l) => [
  ["Correlation", `≈ ${correlation(l.error[0])}, hard crystals ${correlation(l.error[1])}`],
  ["Contrast error", `≈ ${percent(l.error[0])}, hard crystals ${percent(l.error[1])}`],
  ["Time", l.work === 1 ? "shortest" : `≈ ${l.work.toLocaleString("en-US")} × Fast`],
];

/** How a bin was solved (the file's bin_solvers) in rows for the tooltip, and in a few words. */
export function solverRows(how) {
  const n = (x) => (+x).toLocaleString("en-US");
  let m = /^tiles, (\d+) beams(?:, (\d+) folded in)?(?:, (\d+) in all, dmin ([\d.]+) nm)?(?:, the top ([\d.]+) nm by folded waves)?/.exec(how);
  if (m) return [["Solver", m[5] ? `Tiles, folded waves for the top ${m[5]} nm` : "Tiles"], ["Beams solved", n(m[1])], ...(m[2] ? [["Beams folded in", n(m[2])]] : []), ...(m[3] ? [["Beams in all", n(m[3])], ["dmin", `${m[4]} nm`]] : [])];
  m = /^all beams, (\d+) beams, (\d+) products, dmin ([\d.]+) nm/.exec(how);
  if (m) return [["Solver", "All beams"], ["Beams solved", n(m[1])], ["Beams in all", n(m[1])], ["Products", m[2]], ["dmin", `${m[3]} nm`]];
  m = /^folded waves, \w+, (\d+) normals(?:, (\d+) waves each, dmin ([\d.]+) nm)?/.exec(how);
  if (m) return [["Solver", "Folded waves"], ["Normals", m[1]], ...(m[2] ? [["Waves per normal", n(m[2])], ["dmin", `${m[3]} nm`]] : [])];
  return how ? [["Solver", how]] : [];
}
export function solverWords(how) {
  const r = Object.fromEntries(solverRows(how ?? ""));
  if (!r.dmin) return "";
  return `${r["Beams solved"] ? `${r["Beams solved"]} of ${r["Beams in all"]} beams` : `${r["Waves per normal"]} waves`}  ·  dmin ${r.dmin}`;
}
