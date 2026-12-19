"""Render the paired depth-two comparison from the archived JSON files."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


matplotlib.rcParams["pdf.fonttype"] = 42
root = Path(__file__).parent


def data(name):
    for cell in json.loads((root / f"grid_{name}.json").read_text())["cells"]:
        for row in cell["rows"]:
            assert row["used_grid"] and not row["grid_fallback"]
            grid, binary = [median(x[0] for x in row[key]["warm"]) for key in ("grid", "planes")]
            yield cell["n"], binary / grid


def plot():
    by_size = defaultdict(list)
    for file in ("dense", "gap"):
        for n, ratio in data(file):
            by_size[n].append(ratio)
    labels = sorted(by_size)
    by_mask = [by_size[16384]] + [[r for _, r in data(file)]
                                  for file in ("fraction_0.875", "fraction_0.75", "iid")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9), gridspec_kw={"width_ratios": [1.15, 1]})
    fig.subplots_adjust(left=.085, right=.97, bottom=.24, top=.70, wspace=.43)
    ink = "#16314c"
    fig.text(.025, .89, "Depth-two projection versus optimized binary recovery",
             color=ink, size=17, weight="bold")
    fig.text(.025, .81, "Warm time ratio: M4RI / projection.   Above 1× favors projection; below 1× favors M4RI.",
             color="#3e536b", size=11)
    for ax, groups, names, title in [
        (axes[0], [by_size[n] for n in labels], [f"{n:,}" for n in labels],
         "One bit missing per symbol  /  block length"),
        (axes[1], by_mask, ["100%", "87.5%", "75%", "i.i.d.\n7.5%"],
         "16,384 symbols  /  erasure pattern")]:
        ax.set_yscale("log", base=2)
        ax.set_ylim(.19, 4.5)
        ax.set_yticks([.25, .5, 1, 2, 4], ["0.25×", "0.5×", "1×", "2×", "4×"])
        ax.set_xticks(range(len(names)), names)
        ax.axhline(1, color=ink, lw=1)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce6eb")
        ax.set_title(title, loc="left", size=11, weight="bold", color=ink, pad=13)
        ax.set_xlim(-.5, len(names)-.5)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors="#42586c", labelsize=10, pad=6)
        for j, group in enumerate(groups):
            mid = median(group)
            color = "#087565" if mid > 1 else "#b15325"
            ax.bar(j, mid-1, bottom=1, width=.6, color=color, alpha=.19)
            ax.scatter([j + (i/(len(group)-1)-.5)*.36 for i in range(len(group))],
                       group, color=color, s=13, alpha=.65)
            ax.hlines(mid, j-.3, j+.3, color=color, lw=2)
            ax.text(j, max(group)*1.13 if mid > 1 else min(group)*.9, f"{mid:.2f}×",
                    va="bottom" if mid > 1 else "top", ha="center", color=color, weight="bold")
    fig.text(.025, .075, "Dots: paired inputs. Labels: median ratios. Rate 1/2. The first three masks at right lose one bit in the indicated share of symbols.",
             color="#42586c", size=10)
    for ext in ("png", "pdf"):
        fig.savefig(root / f"grid_results.{ext}", dpi=155)


if __name__ == "__main__":
    plot()
