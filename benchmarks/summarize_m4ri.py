"""Validate saved cells and print medians of per-input medians, in milliseconds."""

import argparse
import json
from pathlib import Path
from statistics import median


def report(data):
    if isinstance(data, list):
        for name in dict.fromkeys(r["method"] for r in data):
            rows = [r for r in data if r["method"] == name]
            for key in ("commit", "rss"):
                deltas = [(r["after"]["peak_"+key]-r["before"][key])/2**20 for r in rows]
                new = sum(r["after"]["peak_"+key] > r["before"]["peak_"+key] for r in rows)
                print(name, key, "new peaks", new, "/", len(rows), "MiB min/median/max",
                      *(round(f(deltas), 3) for f in (min, median, max)))
        return
    opts = data["options"]
    assert len(data["cells"]) == len(opts["sizes"]) * len(opts["seeds"])
    for cell in data["cells"]:
        rows = cell["rows"]
        assert len(rows) == opts["samples"]
        print("n", cell["n"], "seed", cell["seed"], "depths", [r.get("depth") for r in rows],
              "fallbacks", sum(bool(r.get("fallback")) for r in rows))
        for r in rows:
            assert sorted(r["order"]) == sorted(opts["methods"])
            for method in opts["methods"]:
                assert len(r[method]["warm"]) == opts["repeats"]
                for call in [r[method]["cold"], *r[method]["warm"]]:
                    assert len(call) == 4 and call[0] >= sum(call[1:]) and min(call) >= 0
        reference = "grid" if "grid" in opts["methods"] else "projected"
        for name in opts["methods"]:
            warm = [[median(col) for col in zip(*r[name]["warm"])] for r in rows]
            cold = [r[name]["cold"][0] for r in rows]
            print(name, "cold", round(median(cold), 3), "warm (total, setup, solve, recover)",
                  *(round(median(col), 3) for col in zip(*warm)))
            if name != reference and reference in opts["methods"]:
                ratios = [t[0] / median(run[0] for run in r[reference]["warm"])
                          for t, r in zip(warm, rows)]
                print(" ", reference, "wins C/W", sum(r[reference]["cold"][0] < t
                      for t, r in zip(cold, rows)), sum(x > 1 for x in ratios),
                      "paired control/reference", round(median(ratios), 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    for path in parser.parse_args().files:
        print(path.name)
        report(json.loads(path.read_text(encoding="utf-8")))
