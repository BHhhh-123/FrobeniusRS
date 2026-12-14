"use strict";

// The same GF(8) code as examples/recover.py. Bit j corresponds to X^j.
const FrobeniusDemo = (() => {
  const n = 6;
  const k = 3;
  const s = 3;
  const preset = [1, 2, 4, 1, 2, 4];
  function multiply(a, b) {
    let result = 0;
    while (b) {
      if (b & 1) result ^= a;
      b >>= 1;
      a <<= 1;
      if (a & 8) a ^= 11;
    }
    return result;
  }

  const product = Array.from({length: 8}, (_, a) =>
    Array.from({length: 8}, (_, b) => multiply(a, b)));
  const inverse = product.map(row => row.indexOf(1));

  function encode(message) {
    return Array.from({length: n}, (_, x) =>
      message.reduceRight((value, coefficient) => product[value][x] ^ coefficient, 0));
  }

  const word = encode([1, 2, 4]);
  const generators = Array.from({length: s * k}, (_, bit) => {
    const message = Array(k).fill(0);
    message[Math.floor(bit / s)] = 1 << (bit % s);
    return encode(message);
  });

  function popcount(value) {
    let count = 0;
    while (value) {
      value &= value - 1;
      count++;
    }
    return count;
  }

  function binaryCompletion(masks, received) {
    const pivots = new Map();
    for (let symbol = 0; symbol < n; symbol++) {
      for (let bit = 0; bit < s; bit++) {
        if (masks[symbol] & (1 << bit)) continue;
        let row = (received[symbol] >> bit) & 1;
        for (let j = 0; j < generators.length; j++) {
          row |= ((generators[j][symbol] >> bit) & 1) << (j + 1);
        }
        while (row > 1) {
          const leading = 31 - Math.clz32(row);
          if (!pivots.has(leading)) {
            pivots.set(leading, row);
            break;
          }
          row ^= pivots.get(leading);
        }
        if (row === 1) return null;
      }
    }
    let solved = 1;
    for (const column of [...pivots.keys()].sort((a, b) => a - b)) {
      solved |= (popcount(solved & pivots.get(column)) % 2) << column;
    }
    const message = Array.from({length: k}, (_, i) => (solved >> (1 + s * i)) & 7);
    const dimension = s * k - pivots.size;
    return {dimension, count: 2 ** dimension, word: encode(message)};
  }

  function rank(rows, width) {
    let rank = 0;
    for (let col = 0; col < width && rank < rows.length; col++) {
      const pivot = rows.findIndex((row, i) => i >= rank && row[col]);
      if (pivot === -1) continue;
      [rows[rank], rows[pivot]] = [rows[pivot], rows[rank]];
      const inv = inverse[rows[rank][col]];
      for (let i = rank + 1; i < rows.length; i++) {
        const scale = product[rows[i][col]][inv];
        if (!scale) continue;
        for (let j = col; j < width; j++) rows[i][j] ^= product[scale][rows[rank][j]];
      }
      rank++;
    }
    return rank;
  }

  function depthProfile(masks) {
    const nodes = Array.from({length: n}, (_, i) => i);
    const counts = masks.map(popcount);
    const largest = [...counts].sort((a, b) => b - a).slice(0, n - k);
    const total = counts.reduce((a, b) => a + b, 0);
    const layers = [];
    for (let depth = 1; depth <= s; depth++) {
      const removed = new Set(nodes.filter(i => counts[i] >= depth)
        .sort((a, b) => counts[b] - counts[a] || a - b).slice(0, n - k));
      const retained = nodes.filter(i => !removed.has(i));
      const erased = retained.flatMap(i =>
        [0, 1, 2].filter(b => masks[i] & (1 << b)).map(b => [i, b]));
      const weights = retained.map(i => inverse[retained.reduce(
        (value, j) => i === j ? value : product[value][i ^ j], 1)]);
      const base = [];
      for (let power = 0; power < retained.length - k; power++) {
        base.push(erased.map(([i, bit]) => product[weights[retained.indexOf(i)]][1 << bit]));
        retained.forEach((i, j) => { weights[j] = product[weights[j]][i]; });
      }
      const rows = [];
      let block = base;
      for (let level = 0; level < depth; level++) {
        rows.push(...block);
        block = block.map(row => row.map(value => product[value][value]));
      }
      const width = 2 ** depth;
      const nullity = erased.length - rank(rows, erased.length);
      const bound = Math.max(width, total - (n - k) * depth -
        largest.reduce((a, b) => a + Math.max(0, b - depth), 0));
      layers.push({depth, width, nullity, score: Math.max(width, nullity), bound});
    }
    const order = [...layers].sort((a, b) => a.bound - b.bound || a.depth - b.depth);
    let selected = order[0];
    const checked = [];
    for (const layer of order) {
      if (checked.length && layer.bound >= selected.score) break;
      checked.push(layer.depth);
      if (layer.score < selected.score) selected = layer;
    }
    return {layers, selected, checked};
  }

  return {word, preset, n, k, s, popcount, binaryCompletion, depthProfile};
})();

if (typeof module !== "undefined") module.exports = FrobeniusDemo;
