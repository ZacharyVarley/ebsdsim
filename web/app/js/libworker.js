// The crystal library in a worker of its own: reading and searching it never holds up the page.
import { Library } from "../ebsdsim/ebsdsim.js";

let lib = null;
const does = {
  open: async ({ wasm, file }) => { lib = await Library.open({ wasm, file }); return lib.search({}); },
  // (a search answers with its first rows, so that the list never shows those of another)
  search: ({ query, count }) => { const found = lib.search(query); return { found, rows: lib.rows(0, count) }; },
  rows: ({ from, count }) => lib.rows(from, count),
  cif: ({ cod }) => lib.cif(cod),
};
onmessage = async ({ data: { id, what, args } }) => {
  try { postMessage({ id, answer: await does[what](args) }); } catch (e) { postMessage({ id, error: String(e.message || e) }); }
};
