"use strict";

const {word, preset, n, k, s, popcount, binaryCompletion, depthProfile} = FrobeniusDemo;
const byId = id => document.getElementById(id);
const text = (id, value) => { byId(id).textContent = value; };
let language = navigator.language.toLowerCase().startsWith("zh") ? "zh" : "en";
let masks = [...preset];

function localized(english, chinese) {
  return language === "zh" ? chinese : english;
}

const buttons = word.map((_, symbol) => {
  const card = document.createElement("div");
  card.className = "symbol";
  const label = document.createElement("span");
  label.className = "symbol-label";
  label.textContent = "S" + (symbol + 1);
  card.append(label);
  byId("grid").append(card);
  return Array.from({length: s}, (_, i) => {
    const bit = s - 1 - i;
    const button = document.createElement("button");
    button.type = "button";
    button.className = "bit";
    button.addEventListener("click", () => {
      masks[symbol] ^= 1 << bit;
      render();
    });
    card.append(button);
    return {button, bit};
  });
});

function render() {
  const erasedBits = masks.reduce((sum, mask) => sum + popcount(mask), 0);
  const damagedSymbols = masks.filter(Boolean).length;
  text("counts", localized(
    erasedBits + " erased bits · " + damagedSymbols + " damaged symbols",
    erasedBits + " 位擦除 · " + damagedSymbols + " 个受损符号"));
  buttons.forEach((group, symbol) => {
    group.forEach(({button, bit}) => {
      const erased = Boolean(masks[symbol] & (1 << bit));
      button.textContent = erased ? "?" : (word[symbol] >> bit) & 1;
      button.setAttribute("aria-pressed", String(erased));
      button.setAttribute("aria-label", localized(
        "Symbol " + (symbol + 1) + ", bit " + bit + (erased ? ", erased" : ", known"),
        "符号 " + (symbol + 1) + "，第 " + bit + " 位，" + (erased ? "已擦除" : "已知")));
    });
  });

  const redundancy = n - k;
  const enoughSymbols = damagedSymbols <= redundancy;
  text("symbol-outcome", enoughSymbols
    ? localized("Unique recovery", "可唯一恢复")
    : localized("Too many symbol erasures", "整符号擦除数超限"));
  text("symbol-explanation", localized(
    damagedSymbols + " symbol erasures with a budget of " + redundancy + ".",
    "共有 " + damagedSymbols + " 个整符号擦除，最多允许 " + redundancy + " 个。"));

  const received = word.map((value, i) => value & ~masks[i]);
  const result = binaryCompletion(masks, received);
  text("bit-outcome", result.dimension === 0 ? localized("Unique recovery", "可唯一恢复")
    : localized("Multiple completions", "存在多个相容码字"));
  text("bit-explanation", localized(
    "Binary dimension " + result.dimension + " · " + result.count + " compatible " +
      (result.count === 1 ? "word" : "words") + ".",
    "二进制解空间维数 " + result.dimension + "，共有 " + result.count + " 个相容码字。"));
  text("recovered", result.word.map(value => value.toString(2).padStart(s, "0")).join("  "));
  byId("recovered").setAttribute("aria-label", localized("One compatible codeword", "一个相容码字"));

  const {layers, selected, checked} = depthProfile(masks);
  text("selected", localized(
    "Selected depth " + selected.depth + " · ranks checked at " + checked.join(", "),
    "选择第 " + selected.depth + " 层 · 验秩层数 " + checked.join("、")));
  byId("depths").replaceChildren(...layers.map(layer => {
    const row = document.createElement("tr");
    if (layer.depth === selected.depth) {
      row.className = "chosen";
      row.setAttribute("aria-label", localized("Selected depth", "所选层数"));
    }
    for (const value of [layer.depth, layer.width, layer.nullity, layer.score]) {
      const cell = document.createElement("td");
      cell.textContent = value;
      row.append(cell);
    }
    return row;
  }));
}

// Each row uses the per-input warm medians from the archived benchmark.
// Grid ms, M4RI ms, paired median ratio, intact count, binary unknowns, grid wins, pairs.
const timings = [
  [36.91, 107.96, 2.92, 0, 8192, 14, 14],
  [44.70, 52.20, 1.17, 2048, 6144, 7, 7],
  [43.98, 22.16, 0.50, 4096, 4096, 0, 7],
  [43.97, 10.95, 0.25, 5472, 2720, 0, 7],
  [39.23, 126.64, 3.22, 0, 8192, 7, 7],
  [46.91, 59.07, 1.25, 2048, 6144, 7, 7],
  [47.11, 24.42, 0.52, 4096, 4096, 0, 7],
  [38.76, 97.16, 2.51, 1, 8191, 5, 5],
  [46.17, 105.19, 2.27, 1, 8191, 5, 5],
  [46.42, 2715.73, 58.28, 1, 8191, 5, 5],
];
const starts = [0, 4, 7, timings.length];
let caseIndex = 0;
const cases = document.querySelectorAll(".cases button");
function renderTiming() {
  const [grid, bin, ratio, intact, variables, wins, total] = timings[caseIndex];
  const fmt = x => x.toLocaleString("en-US");
  const study = Number(byId("study").value);
  const limit = caseIndex === 9 ? 2800 : 130;
  text("bar-scale", `0–${fmt(limit)} ms · ${localized("shorter is faster", "越短越快")}`);
  cases.forEach((button, i) => {
    button.hidden = i < starts[study] || i >= starts[study + 1];
    button.setAttribute("aria-pressed", String(i === caseIndex));
  });
  for (const [id, ms] of [["grid", grid], ["bin", bin]]) {
    text(id + "-time", ms.toFixed(2) + " ms");
    byId(id + "-bar").style.width = (100 * ms / limit) + "%";
  }
  text("ratio", `M4RI / ${localized("grid", "网格")} · ${ratio.toFixed(2)}×`);
  const verdict = ratio > 1 ? localized("Grid wins", "网格法胜出") : localized("M4RI wins", "M4RI 胜出");
  const score = `${ratio > 1 ? wins : total - wins}/${total}`;
  const notes = [
    localized("The grid covers 16,384 slots.", "网格始终覆盖 16,384 个位置。"),
    localized("Exactly 16,384 missing bits in each trial. Each intact symbol is paired with one double loss.", "每组恰好缺失 16,384 位。每增加一个完整符号，就有另一个符号缺两位。"),
    caseIndex === 7 ? localized("Only node zero is intact. The other symbols each lose a random bit.", "仅位置 0 完整，其余符号各随机缺一位。")
      : localized("Same data, different order: M4RI needed 106,496 rows in label order and 8,199 after reordering. The large ratio depends on that choice.", "数据相同，顺序不同。M4RI 按原顺序需要 106,496 行，重排后只需 8,199 行。高倍率依赖这一实现细节。")
  ];
  text("comparison", localized(
    `${verdict} ${score} pairs. Median: ${fmt(intact)} intact, ${fmt(variables)} binary unknowns. `,
    `${verdict} ${score} 组。完整符号和二进制未知位的中位数分别为 ${fmt(intact)} 和 ${fmt(variables)}。`) + notes[study]);
}
byId("study").addEventListener("change", () => {
  caseIndex = starts[Number(byId("study").value)];
  renderTiming();
});
cases.forEach((button, i) => button.addEventListener("click", () => {
  caseIndex = i;
  renderTiming();
}));

function renderLanguage() {
  renderTiming();
  document.documentElement.lang = language === "zh" ? "zh-CN" : "en";
  for (const item of document.querySelectorAll("[data-en]")) item.textContent = item.dataset[language];
  text("language", localized("中文", "EN"));
  byId("language").setAttribute("aria-label", localized("切换为中文", "Switch to English"));
  render();
}

byId("language").addEventListener("click", () => {
  language = language === "en" ? "zh" : "en";
  renderLanguage();
});
byId("preset").addEventListener("click", () => { masks = [...preset]; render(); });
byId("erase").addEventListener("click", () => { masks = Array(n).fill(2 ** s - 1); render(); });
byId("clear").addEventListener("click", () => { masks = Array(n).fill(0); render(); });
renderLanguage();
