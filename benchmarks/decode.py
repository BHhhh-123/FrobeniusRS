"""Measure exact decode latency on a deterministic mix of bit-erasure masks."""

import argparse
import json
import random
from statistics import median
from time import perf_counter

from frobeniusrs import BinaryField, GRSCode, decode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--samples", type=int, default=5)
    args = parser.parse_args()
    if args.max_length < 32 or args.samples < 1:
        parser.error("use a maximum length of at least 32 and at least one sample")
    rng = random.Random(715)
    field = BinaryField(285)
    results = {}
    for n in (32, 64, 128, 256):
        if n > args.max_length:
            break
        code = GRSCode(field, n * 2 // 3, range(n),
                       multipliers=[rng.randrange(1, field.size) for _ in range(n)])
        word = code.encode([rng.randrange(field.size) for _ in range(code.dimension)])
        workloads = {
            "spread": [1 << rng.randrange(8) for _ in range(n)],
            "mixed": [
                sum(1 << bit for bit in range(8) if rng.random() < 0.16)
                for _ in range(n)
            ],
            "whole": [255] * (n // 4) + [0] * (n - n // 4),
            "none": [0] * n,
        }
        results[n] = {}
        for kind, masks in workloads.items():
            received = [value & ~mask for value, mask in zip(word, masks)]
            samples = []
            for trial in range(args.samples + 1):
                start = perf_counter()
                result = decode(code, received, masks)
                elapsed = perf_counter() - start
                assert result.recovered_word == word and result.dimension == 0
                if trial:
                    samples.append(elapsed * 1000)
            results[n][kind] = round(median(samples), 3)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
