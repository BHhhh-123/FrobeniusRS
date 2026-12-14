# Decoder benchmark

Install the version you want to measure, then run from this directory's parent.

```sh
python benchmarks/decode.py --max-length 128 --samples 3
```

These are median elapsed times in milliseconds after one unmeasured warm-up
per case, using Python 3.12.13 on an AMD Ryzen 7 5800H under Windows.
Both versions used the same deterministic GF(256) codes, messages and masks.
All timed decodes returned the transmitted word with binary dimension zero.

| Mask | 32 symbols, previous | 32 symbols, optimized | 64 symbols, previous | 64 symbols, optimized | 128 symbols, previous | 128 symbols, optimized |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| One erased bit per symbol | 105.8 | 8.4 | 774.7 | 33.9 | 5990.3 | 171.4 |
| Independent per-bit erasures at 16% | 75.6 | 16.8 | 542.6 | 77.2 | 2926.1 | 135.9 |
| First quarter of symbols fully erased | 11.6 | 8.7 | 43.9 | 34.0 | 175.0 | 139.5 |
| No erasures | 9.6 | 2.8 | 31.0 | 10.1 | 125.4 | 39.4 |

The previous implementation is v0.1.0. These timings measure changes to the
dense reference solver. The first call on a new field or code can take longer
because it builds multiplication rows and parity weights.
