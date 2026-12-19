"""Paired exact completion: projected interpolation and two binary controls."""

import argparse
import json
from pathlib import Path
from functools import lru_cache
import platform
from random import Random
from statistics import median
from time import perf_counter_ns

from frobeniusrs import BinaryField, GRSCode
from frobeniusrs.decoder import _parity_weights
from frobeniusrs.projected import ProjectedDecoder
from packed_native import PackedBinary


MODULI = {64: 67, 128: 131, 256: 285, 512: 529, 1024: 1033, 2048: 2053,
          4096: 4179, 8192: 8219, 16384: 17475}


@lru_cache(maxsize=12)
def _powers(f):
    import numpy as np
    period = f.size - 1
    for generator in range(2, f.size):
        powers = [1]
        while (v := f.mul(powers[-1], generator)) != 1:
            powers.append(v)
        if len(powers) == period:
            log = np.zeros(f.size, dtype=np.int32)
            log[powers] = np.arange(period)
            log[0] = 2*period
            return log, np.array(powers*2 + [0]*(2*period+1), dtype=np.int32)
    raise ValueError("no field generator")


def _dense_word(code, rng):
    """Independent Horner evaluation of a uniform message, outside timing."""
    import numpy as np
    f = code.field
    log, exp = _powers(f)
    coefficients = [rng.randrange(f.size) for _ in range(code.dimension)]
    xlog = log[list(code.nodes)]
    values = np.zeros(code.length, dtype=np.int32)
    for coefficient in reversed(coefficients):
        values = exp[xlog + log[values]] ^ coefficient
    word = exp[log[list(code.multipliers)] + log[values]].tolist()
    for i in (0, code.length - 1):
        check = 0
        for coefficient in reversed(coefficients):
            check = f.mul(check, code.nodes[i]) ^ coefficient
        assert word[i] == f.mul(check, code.multipliers[i])
    return word


def instance(n, rate, seed, sample, *, code_rate=None, spread_fraction=1.0, dense=False):
    q = 1 << (n - 1).bit_length()
    f = BinaryField(MODULI[q])
    rng = Random(f"{seed}/{n}/{rate}/{sample}")
    dimension = n//2 if rate is None else n*2//3
    if code_rate is not None:
        dimension = int(n * code_rate)
    nodes = rng.sample(range(q), n) if dense else range(n)
    code = GRSCode(f, dimension, nodes, [rng.randrange(1, q) for _ in range(n)])
    if dense:
        word = _dense_word(code, rng)
    else:
        message = [rng.randrange(q) for _ in range(16)]
        word = []
        for x, multiplier in zip(code.nodes, code.multipliers):
            value = 0
            for coefficient in reversed(message):
                value = f.mul(value, x) ^ coefficient
            # The first three instances replay the archived sweep exactly.
            if sample >= 3 or rate is None:
                value ^= f._power(x, code.dimension - 1)
            word.append(f.mul(value, multiplier))
    if rate is None:
        masks = [1 << rng.randrange(f.degree) for _ in range(n)]
        if spread_fraction < 1:
            for i in rng.sample(range(n), n - round(n * spread_fraction)):
                masks[i] = 0
    else:
        masks = [sum((rng.random() < rate) << b for b in range(f.degree)) for _ in range(n)]
    return code, tuple(word), [v & ~m for v, m in zip(word, masks)], masks


def trial(n, rate, seed, sample, native, binary, repeats):
    code, word, observed, masks = instance(n, rate, seed, sample)
    record = {"sample": sample, "erased": sum(m.bit_count() for m in masks),
              "max_degree_message": sample >= 3 or rate is None}
    methods = {
        "projected": lambda: native.decode(code, observed, masks),
        "systematic": lambda: native.decode(code, observed, masks, systematic=True),
    }
    if rate is not None:
        methods["packed"] = lambda: binary.decode(code, observed, masks)
    order = list(methods)
    Random(seed + sample + n).shuffle(order)
    record["order"] = order
    for name in order:
        call = methods[name]
        native.clear()
        binary.parity.cache_clear()
        _parity_weights.cache_clear()
        times = []
        for _ in range(repeats + 1):
            start = perf_counter_ns()
            result = call()
            times.append((perf_counter_ns() - start) / 1e6)
            if name == "packed":
                recovered, dimension = result
            else:
                recovered, dimension = result.recovered_word, result.dimension
            if (recovered, dimension) != (word, 0):
                raise ValueError(f"unexpected output: {n=} {rate=} {sample=} {name=} {dimension=}")
        if name == "projected":
            record.update(depth=result.depth, residual_dimension=result.residual_dimension,
                          constraints=result.constraints, fallback=result.fallback)
        elif name == "systematic":
            record["systematic_bits"] = result.binary_variables
        record[name+"_cold_ms"] = times[0]
        record[name+"_warm_ms"] = median(times[1:])
        record[name+"_repeat_ms"] = times[1:]
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dll", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sizes", nargs="+", type=int, choices=list(MODULI),
                        default=[128, 256, 512, 1024, 2048])
    parser.add_argument("--rates", nargs="+", type=float, default=[0.06, 0.10])
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=901715)
    parser.add_argument("--spread", action="store_true",
                        help="compare both reduced methods at rate 1/2 with one missing bit per symbol")
    args = parser.parse_args()
    if args.samples < 1 or args.repeats < 1 or any(not 0 < x < 1/3 for x in args.rates):
        parser.error("use positive samples and repeats, and rates between 0 and 1/3")
    dll = args.dll.resolve()
    native = ProjectedDecoder(dll)
    binary = PackedBinary(dll)
    data = {"python": platform.python_version(), "platform": platform.platform(),
            "spread": args.spread,
            "seed": args.seed, "samples": args.samples, "repeats": args.repeats, "cells": []}
    for n in args.sizes:
        for rate in ([None] if args.spread else args.rates):
            rows = [trial(n, rate, args.seed, i, native, binary, args.repeats)
                    for i in range(args.samples)]
            times = {key: median(row[key] for row in rows) for key in rows[0]
                     if key.endswith(("_warm_ms", "_cold_ms"))}
            cell = dict(n=n, rate=rate, rows=rows, medians=times)
            data["cells"].append(cell)
            args.out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            print(n, rate, "depth", [row["depth"] for row in rows],
                  "fallbacks", sum(row["fallback"] for row in rows),
                  {k: round(v, 3) for k, v in times.items()}, flush=True)


if __name__ == "__main__":
    main()
