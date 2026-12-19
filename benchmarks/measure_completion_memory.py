"""Windows peak private commit and working set, one cold call per fresh process."""

import argparse
import ctypes as ct
import json
from pathlib import Path
import subprocess
import sys

from compare_m4ri import METHODS, ProjectedDecoder, instance


class Counters(ct.Structure):
    _fields_ = [("cb", ct.c_uint32), ("faults", ct.c_uint32)] + [
        (name, ct.c_size_t) for name in (
            "peak_rss", "rss", "peak_pool", "pool", "peak_nonpaged", "nonpaged",
            "commit", "peak_commit", "private")
    ]


def counters():
    stats = Counters()
    stats.cb = ct.sizeof(stats)
    if not ct.windll.psapi.GetProcessMemoryInfo(ct.c_void_p(-1), ct.byref(stats), stats.cb):
        raise ct.WinError()
    return {key: getattr(stats, key) for key in ("peak_rss", "rss", "commit", "peak_commit", "private")}


def measure(build, n, seed, sample, method):
    decoder = ProjectedDecoder(build / "projected.dll", adapter=build / "m4ri_adapter.dll")
    code, word, observed, masks = instance(n, None, seed, sample)
    counters()  # Bind system calls before sampling.
    before = counters()
    result = decoder.decode(code, observed, masks, **METHODS[method])
    after = counters()
    if result.dimension != 0 or result.recovered_word != word or result.fallback:
        raise ValueError("invalid recovery or projected fallback")
    return dict(n=n, seed=seed, sample=sample, method=method, before=before, after=after)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=Path("build/direct"))
    parser.add_argument("--n", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=27182818)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--child", choices=METHODS)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=["projected", "avx2", "four"])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.child:
        print(json.dumps(measure(args.build, args.n, args.seed, args.samples, args.child)))
        return
    if not args.out:
        parser.error("--out is required")
    rows = []
    for sample in range(args.samples):
        for method in args.methods:
            raw = subprocess.check_output([
                sys.executable, __file__, "--build", str(args.build), "--n", str(args.n),
                "--seed", str(args.seed), "--samples", str(sample), "--child", method])
            row = json.loads(raw)
            rows.append(row)
            print(sample, method, "peak commit minus starting commit (MiB)",
                  round((row["after"]["peak_commit"] - row["before"]["commit"]) / 2**20, 2),
                  flush=True)
            args.out.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
