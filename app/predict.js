// Evaluates the exported LightGBM trees. Works in the browser (window.PriceModel) and in Node.
(function (root) {
  function walk(n, x) {
    while (Array.isArray(n)) {
      const [f, thr, dl, mt, l, r] = n;
      let v = x[f], left;
      if (Array.isArray(thr)) {
        left = v != null && !Number.isNaN(v) && v >= 0 && thr.includes(v);
      } else {
        if (v == null || Number.isNaN(v)) {
          if (mt === 2) { n = dl ? l : r; continue; }
          v = 0;
        }
        if (mt === 1 && Math.abs(v) <= 1e-35) { n = dl ? l : r; continue; }
        left = v <= thr;
      }
      n = left ? l : r;
    }
    return n;
  }
  function encode(m, row) {
    return m.features.map(f => {
      if (m.categorical.includes(f)) { const i = m.cats[f].indexOf(row[f]); return i < 0 ? NaN : i; }
      return row[f] == null ? NaN : +row[f];
    });
  }
  function predictLog(m, row) { const x = encode(m, row); let s = 0; for (const t of m.trees) s += walk(t, x); return s; }
  const api = { predictLog, price: (m, row) => Math.exp(predictLog(m, row)) };
  if (typeof module !== 'undefined') module.exports = api; else root.PriceModel = api;
})(this);
