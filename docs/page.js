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

function renderLanguage() {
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
