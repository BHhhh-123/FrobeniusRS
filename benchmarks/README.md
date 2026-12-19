# Benchmarks

**v0.2.0:** [Depth-two grid transfers vs. optimized M4RI](grid_projection.md) covers the native build, raw data, paired timing, memory measurements and independent checks. Run `python benchmarks/audit_grid.py` from the repository root to recompute all paired figures using the standard library.

## Portable Python decoder (v0.1.0–v0.1.1)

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

### Direct binary baseline

```sh
python benchmarks/decode.py --max-length 128 --samples 5 --compare-binary
```

The [direct baseline](binary_baseline.py) builds the complete GRS parity
system over GF(2). Rows are packed into Python integers. It returns one
compatible codeword and the exact binary dimension. The FrobeniusRS column
also includes selecting and certifying a depth, which is part of its public
decode call. The direct method caches its code-dependent parity rows and
FrobeniusRS caches its parity weights and field arithmetic tables. Each case
uses the median of five timed calls after one warm-up. The deterministic
codes, masks and offsets are identical. Every returned word and dimension
was checked. Times below are from a separate run on the machine described
above and are in milliseconds.

| Mask at n = 128 | FrobeniusRS v0.1.1 | Packed GF(2) | FrobeniusRS time / GF(2) time |
| --- | ---: | ---: | ---: |
| One erased bit per symbol | 175.350 | 3.292 | 53.26脳 |
| Independent per-bit erasures at 16% | 141.230 | 3.347 | 42.20脳 |
| First quarter of symbols fully erased | 138.358 | 2.586 | 53.51脳 |
| No erasures | 39.863 | 0.157 | 253.74脳 |

The measured times include per-mask solving and final output. Cold start
costs, memory, and the fast Popov solver described in the paper are outside
this timing comparison.
