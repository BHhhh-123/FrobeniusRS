"""End-to-end comparison on identical observations, including native phase counters."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
from random import Random
from statistics import median
from time import perf_counter_ns

from compare_projected import instance
from frobeniusrs.projected import ProjectedDecoder


METHODS = {"projected": {}, "avx2": {"systematic": True},
           "auto": {"systematic": True, "solver": "auto"},
           "four": {"systematic": True, "solver": "four"},
           "direct": {"systematic": True, "solver": "direct"},
           "grid": {"fft": True},
           "planes": {"systematic": True, "solver": "direct", "fft": True}}


def paired(args, decoder, n, seed, sample, *, inputs=None):
    if inputs is None:
        inputs = instance(n, args.erasure, seed, sample, code_rate=args.code_rate,
                          spread_fraction=args.fraction, dense=args.dense)
    code, word, received, masks = inputs
    order = args.methods.copy()
    Random(f"order/{seed}/{sample}/{n}").shuffle(order)
    row = dict(seed=seed, sample=sample, order=order, k=code.dimension, q=code.field.size,
               missing=sum(m.bit_count() for m in masks), intact=masks.count(0))
    for method in order:
        decoder.clear()
        runs = []
        options = METHODS[method]
        for _ in range(args.repeats + 1):
            start = perf_counter_ns()
            result = decoder.decode(code, received, masks, **options)
            elapsed = perf_counter_ns() - start
            if result.dimension != 0 or result.recovered_word != word:
                raise ValueError((n, seed, sample, method, result.dimension))
            runs.append([v / 1e6 for v in (elapsed, *result.phase_ns)])
        if method in ("projected", "grid"):
            row.update(depth=result.depth, fallback=result.fallback, d=result.residual_dimension)
            row[method+"_fallback"] = result.fallback
            if method == "grid":
                row["used_grid"] = result.grid_projection
                row["aligned_projection"] = result.aligned_projection
        else:
            row["unknown"] = result.binary_variables
            row[method+"_equations"] = result.constraints
        row[method] = dict(cold=runs[0], warm=runs[1:])
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=Path("build/direct"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--methods", nargs="+", choices=METHODS,
                        default=["projected", "avx2", "auto", "four"])
    parser.add_argument("--code-rate", type=float)
    parser.add_argument("--dense", action="store_true", help="uniform coefficients and random node order")
    model = parser.add_mutually_exclusive_group()
    model.add_argument("--fraction", type=float, default=1.0)
    model.add_argument("--erasure", type=float, help="independent bit erasure probability")
    args = parser.parse_args()
    if (min(args.sizes) < 64 or max(args.sizes) > 16384 or min(args.samples, args.repeats) < 1
            or not 0 < args.fraction <= 1 or (args.erasure is not None and not 0 < args.erasure < 1)
            or (args.code_rate is not None and not 17 <= min(args.sizes)*args.code_rate < min(args.sizes))):
        parser.error("invalid length, dimension, probability, samples or repeats")
    decoder = ProjectedDecoder(args.build / "projected.dll", adapter=args.build / "m4ri_adapter.dll",
                               profile=True)
    hashes = {name: sha256((args.build / name).read_bytes()).hexdigest()
              for name in ("projected.dll", "m4ri_adapter.dll", "m4ri-2.dll")}
    data = dict(platform=platform.platform(), python=platform.python_version(), hashes=hashes,
                options={k: v for k, v in vars(args).items() if k not in ("build", "out")},
                columns_ms=["total", "setup", "solve", "recovery"], cells=[])
    for seed in args.seeds:
        for n in args.sizes:
            rows = []
            data["cells"].append(dict(n=n, seed=seed, rows=rows))
            for sample in range(args.samples):
                row = paired(args, decoder, n, seed, sample)
                rows.append(row)
                args.out.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
                print(seed, n, sample, {m: round(median(t[0] for t in row[m]["warm"]), 2)
                                        for m in args.methods}, flush=True)


if __name__ == "__main__":
    main()
