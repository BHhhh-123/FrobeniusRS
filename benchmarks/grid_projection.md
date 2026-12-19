# Depth-two GRS completion by block transfers on an additive grid

On a Ryzen 7 5800H the depth-two grid solver returned the full codeword
and exact binary dimension in **36.91 ms** versus **107.96 ms** for the
strengthened information-set M4RI implementation, at rate 1/2, length
16,384 and one random erased bit per symbol. It won all 14 fresh pairs
both cold and warm. With independent 7.5% bit erasures at the same length
and rate, M4RI won all seven pairs. These are measured GRS completion
times, not QR image recognition times or claims about all binary solvers.

![Paired runtime ratios by length and mask](grid_results.png)

## Timing and memory

Each method sees identical nodes, multipliers, received word and masks.
Timers include input conversion, setup, solving, recovery, verification
of observed bits and returning the full word and dimension. DLL loading,
generation of the inputs and comparing to ground truth are outside the
timer. Cold calls include field and code preparation. Warm calls reuse
only code/field data. Each instance has one cold call and five warm calls
per method (two warm calls in the replay); order is shuffled by instance.
Times are medians over inputs after taking the warm median per input.
Ratios are medians of **paired** binary/grid times.

New inputs use uniform random polynomial coefficients, distinct random
nodes in a field of size q, and independent uniform nonzero multipliers.
Ground truth uses a separate vectorized Horner evaluator with scalar
checks at two positions. Two seeds, seven samples each per length.
Every symbol loses one random bit. The 10,240 cell was added after
observing the field-size jump. All rates are 1/2.

| n | q | Grid ms | M4RI ms | Paired ratio | Grid warm wins |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 2,048 | 2.95 | 1.62 | 0.55 | 0/14 |
| 4,096 | 4,096 | 6.93 | 5.37 | 0.75 | 1/14 |
| 8,192 | 8,192 | 15.77 | 20.28 | 1.29 | 14/14 |
| 10,240 | 16,384 | 43.21 | 34.04 | 0.79 | 0/14 |
| 12,288 | 16,384 | 43.38 | 51.90 | 1.19 | 14/14 |
| 16,384 | 16,384 | 36.91 | 107.96 | 2.92 | 14/14 |

At 16,384 the fresh cold medians were 40.48 and 111.67 ms. Warm paired
ratios ranged from 2.87 to 3.19. Full grids benefit from a long run of
identical pivots. Partial grids process empty slots too. Raw observations:
[main sweep](grid_dense.json), [additional length](grid_gap.json).

Mask sensitivity at n = 16,384, seven paired inputs each. The first two
rows use the same codewords with different numbers of intact symbols.
The final row uses independent bit erasures. All selected depth two.

| Mask | Intact (median) | Binary variables | Grid ms | M4RI ms | Grid wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| [One bit in 87.5% of symbols](grid_fraction_0.875.json) | 2,048 | 6,144 | 44.70 | 52.20 | 7/7 |
| [One bit in 75% of symbols](grid_fraction_0.75.json) | 4,096 | 4,096 | 43.98 | 22.16 | 0/7 |
| [Independent 7.5% per bit](grid_iid.json) | 5,472 | 2,720 | 43.97 | 10.95 | 0/7 |

The [seven-case replay](grid_replay.json) uses the previous sparse
messages and ordered full field. In the same run the old projected
kernel took 681.70 ms, the grid solver 40.10 ms, the earlier direct
M4RI control 322.63 ms and its strengthened version 120.02 ms. The
median paired old/new projected ratio was 16.94. Across all 112
timed inputs, all 1,344 calls returned the transmitted word and binary
dimension zero. Every grid run used depth two without fallback.

In [separate fresh processes](grid_memory.json) on the replay inputs,
additional peak private commit (peak after one cold call minus current
before it) was 1.645 vs 10.832 MiB, about 85% less for grid. Additional
peak working set was 1.695 vs 10.379 MiB. All calls set new process peaks.
These are Windows process increments, not total memory or worst-case bounds.

## Fixed loss and fixed code checks

[Fixed loss](fixed_budget.json): the same seven dense GRS words per row.
Start with one missing bit per symbol and move one bit from each donor to
a second missing coordinate on a distinct receiver. All rows have 16,384
missing bits, `n = 16,384`, `k = 8,192` and `m = 2d` at depth two.

| Intact | Single | Double | Grid ms | M4RI ms | Paired ratio | Grid wins |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 16,384 | 0 | 39.23 | 126.64 | 3.22 | 7/7 |
| 2,048 | 12,288 | 2,048 | 46.91 | 59.07 | 1.25 | 7/7 |
| 4,096 | 8,192 | 4,096 | 47.11 | 24.42 | 0.52 | 0/7 |

[Fixed RS](fixed_rs.json): standard polynomial basis, all multipliers one,
full field in label order. Node zero stays intact. Other nodes each lose
one bit. The three rows share five uniform messages. For the last row we
permute the nonzero nodes of the second row along with their observations.

| Pattern | Last binary matrix rows | Grid ms | M4RI ms | Paired ratio | Grid wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random bit | 8,199 | 38.76 | 97.16 | 2.51 | 5/5 |
| Bit zero | 106,496 | 46.42 | 2,715.73 | 58.28 | 5/5 |
| Bit zero, reordered | 8,199 | 46.17 | 105.19 | 2.27 | 5/5 |

The middle row stresses a particular policy. The first 8,199 equations
were rank deficient, so the binary solver rebuilt the matrix with every
equation. Permuting the same problem avoided rebuilding on all five inputs.
The two bit-zero rows used the subspace lift after the grid stage.
The random-coordinate row is outside the uniform effective-direction model.
Every call in both checks returned the original word with dimension zero.

The original grid sweep, replay, fixed-loss and new-seed runs used the
zero-freedom implementation at `28a24c0` (see DLL hashes per archive).
The fixed-RS comparison uses the release implementation with the line
and common-subspace solvers. The older timed inputs needed neither path.

## Rebuild and validation

A fresh build with seed 20261220 gave these **separate** results (five new inputs per setting, five warm calls each). [Structured data](review_spread.json) · [Independent data](review_iid.json).

| n | Erasures | Grid ms | M4RI ms | Paired ratio | Grid warm wins |
| ---: | --- | ---: | ---: | ---: | ---: |
| 10,240 | One bit per symbol | 43.78 | 33.91 | 0.79 | 0/5 |
| 16,384 | One bit per symbol | 38.24 | 119.57 | 3.06 | 5/5 |
| 16,384 | Independent 7.5% per bit | 45.87 | 11.21 | 0.24 | 0/5 |

All 180 calls returned the original word and dimension zero. The driver checks every answer before storing the input's timings and final path flags. [Audit the paired data](audit_grid.py) without compiling either library. The seven sparse replays predate the `dense` option and are excluded from the main sweep.

[Scalar verification](../tests/check_transfers.cpp) applies row operations at every point independently of the block implementation. It checked 504 blocks and 13,886 point evaluations, including sibling extensions, zero leading terms and conflicts. [Codebook tests](../tests/test_projected.py) filter all 16 words of a GF(4) code on all 6,561 partial observations.

## Why the grid path works

Take the first depth t with `sum(min(b_i,t)) <= t*(n-k)`, where b_i counts missing bits. Interpolate intact positions and factor out their vanishing polynomial.
Let d be the remaining dimension. At depth two write the unknown residual
as A(Z) + x B(Z), Z = x², and use C(Z) for its conjugate layer. The
capacities are ceil(d/2), floor(d/2), d. A node with one missing bit
has normalized erased direction u and offset y. It gives a single column
`(u, ux, 1, y(y+u))` acting on `(A,B,C,1)`. Nodes with at least two
missing bits supply no depth-two condition; empty locations have zero
columns. Squaring permutes the field, so no two columns occupy one slot.

1. Choose a nonzero homogeneous discrepancy with largest positive
   capacity (index breaks ties). Clear the other discrepancies by scaled
   additions and multiply pivot row p by `Z+a` at point a. This is the
   same bounded interpolation step as before, processing columns in grid
   order. The affine column of the update matrix stays the last unit vector.
   A block can therefore store just 12 entries per point.
2. For an aligned block of b = 2^h points, let T be the product of its
   updates. Each update has degree at most one with linear coefficient
   the diagonal projector E_pp, or is the identity at a skipped point.
   Consequently the degree-b coefficient of T is E_pp if every step
   used p and zero otherwise. Values on the block plus this one flag
   determine T exactly. For a constant pivot run, each local ratio
   already determines the evaluated transfer at its own point, since
   the pivot row vanishes at all previously visited points.
3. Write S_h for the monic polynomial vanishing on labels 0 through b−1.
   It satisfies `S_0(X)=X`, `S_(h+1)=S_h(S_h+S_h(b))` (a product), so is
   additive. In coordinates relative to the block origin, inverse additive
   FFT recovers the remainder modulo S_h. Forward FFT on the sibling
   gives that remainder there; restore the missing leading term by adding
   `S_h(b) E_pp` if flagged. This correction matters even for a single
   pivot. The FFT basis consists of products of normalized S_j selected
   by the bits of the coefficient index.
4. Extend the left transfer to the right half, apply it to the right
   discrepancies, solve the right half and extend its transfer to the left.
   Pointwise multiplication in the order **right times left** gives the
   parent. With a unique solution only the affine row's first two entries are needed.
   Exhausting all 2d capacities proves field uniqueness; check all known
   bits of the reconstructed word. With one unit left, a nonzero homogeneous
   row and a singleton determine two candidate words to check. With more
   freedom try the common-space lift below before full binary elimination.
   A nonzero affine residual with no possible pivot certifies inconsistency.

The transfer recurrence is `T(q) = 2T(q/2) + O(q log q)` for fixed width.
This gives **O(q log² q) field operations and O(q) auxiliary field elements**
for the depth-two grid stage with field arithmetic available. The old
sequential updates can cost Θ(d²). At q = Θ(n), d = Θ(n) this improves
that implementation's order. It does not lower the preprint's general
bound, and excludes field initialization and any binary fallback.

Both new paths use the same fast interpolation for known anchors.
On the full field, if W interpolates weights a_j then at a non-anchor (a_i = 0)
`W'(x_i) = sum_{j != i} a_j/(x_i+x_j)` by Lagrange interpolation on
`X^q+X`. Put the weighted anchor values at the anchors and zero elsewhere.
Differentiate after the inverse FFT, deleting each set bit of a basis
index in turn and multiplying by the normalized subspace polynomial's
constant derivative. A forward FFT returns all required sums.
The strengthened binary control also forms 32 columns together using
AVX2 bit planes, assembles them directly into M4RI and includes packed
back substitution and full verification.

### Fixed masks

Write `m` for the number of singly erased symbols. The second depth is
selected when `d > 0` and `m >= 2d`. For any chosen `2d` singletons with
independent uniform nonzero effective directions, the probability of at
least two free field parameters is `O(q^-2)` (Theorem 7). Thus even a cubic
fallback costs only quasi-linear work in expectation when `q` is proportional
to `n`. The bound assumes standard field arithmetic with supplied generator
or tables; it does not analyze the DLL's search for a generator.

For repeated losses, suppose enough observations of a polynomial `L` with
`K` coefficients lie in known cosets of a binary space `U` of dimension `b`.
The additive polynomial `P(Y) = product(Y + u for u in U)` is constant on
each coset. From `2**b * (K-1) + 1` such nodes interpolate `W = P(L)`.
Its derivative gives the odd part `X W'(X)/P'(0)` of `L`. Remove that part,
relabel by squaring and repeat. This determines every nonconstant term;
one observation leaves just `b` binary variables for the constant.
The decoder checks degree and every known bit. It tests the joint span on
the original message and after removing intact symbols. At depth two it
also tests a frequent direction on a subset. These tests are sufficient;
they do not search all subsets. The [independent small-field check](../experiments/grid_tail.py)
and [codebook tests](../tests/test_projected.py) cover both cases.

## Run it

Use `decoder.decode(code, received, masks, fft=True)` for grid projection.
Check `result.grid_projection` and `result.fallback` separately. Depth one
uses fast evaluation. Higher depths try the subspace lift before sequential
interpolation or binary fallback. `subspace_projection` identifies this
lift, including `aligned_projection` for a repeated singleton direction.
The new binary control uses `systematic=True, solver="direct", fft=True`.
Only the M4RI controls require the adapter. See [grid transfer](../src/frobeniusrs/native/grid_projection.h),
[transforms](../src/frobeniusrs/native/additive_grid.h) and
[integration](../src/frobeniusrs/native/projected.cpp).

The grid implementation uses [divide-and-conquer interpolation](https://arxiv.org/abs/1406.0053) and an [additive FFT basis](https://arxiv.org/abs/1404.3458). Compare the [evaluated transition matrices](https://arxiv.org/abs/2207.11079) for the RS key equation. Here a pivot flag supplies the missing leading term. See [the revision, §5.2](https://github.com/BHhhh-123/FrobeniusRS/releases/download/v0.2.0/Rank_Loss_Hu_v2.pdf).

### Reproduce the measurements

Windows x64, Ryzen 7 5800H, MSVC 14.43 `/O2 /arch:AVX2`, CPython 3.12.13, NumPy 2.5.5. Use an AVX2/BMI2 CPU and x64 Visual Studio C++ build tools. Install Matplotlib to regenerate the [figure](grid_results.pdf). The optional [M4RI](https://github.com/malb/m4ri) comparison uses conda-forge win-64 `m4ri-20260122-h26c196c_0.conda` (GPL-2.0-or-later, SHA256 `5ecd5862748229c8a0ac1bb7163bbd849b24f79fb129dd21ef9ba2c1a5313d71`). Its headers report OpenMP and SSE2 configuration flags off. No external binaries are distributed here. The grid and built-in fallback do not require M4RI.

Run PowerShell from the repository root, with the pinned package extracted under `build/m4ri` or substitute the `Library` directory of a conda environment containing that package. For example, `conda create -p ./build/m4ri -c conda-forge m4ri=20260122=h26c196c_0`. The comparison calls `mzd_echelonize_m4ri(A,0,0)`.

```powershell
cmd /c benchmarks\build_projected.cmd build\grid check
cmd /c benchmarks\build_m4ri.cmd build\grid build\m4ri\Library
$env:PYTHONPATH = 'src'
$env:RS_PROJECTED_DLL = 'build/grid/projected.dll'
$env:RS_M4RI_ADAPTER = 'build/grid/m4ri_adapter.dll'
python -m unittest discover -s tests -v
python benchmarks/compare_m4ri.py --build build/grid --sizes 16384 --seeds 31415926 --methods projected grid direct planes --out build/replay_grid.json
python benchmarks/compare_m4ri.py --build build/grid --sizes 2048 4096 8192 12288 16384 --seeds 9041327 6109213 --dense --repeats 5 --methods grid planes --out build/dense_grid.json
python benchmarks/compare_m4ri.py --build build/grid --sizes 10240 --seeds 9041327 6109213 --dense --repeats 5 --methods grid planes --out build/gap_grid.json
python benchmarks/compare_m4ri.py --build build/grid --sizes 16384 --seeds 483211 --dense --code-rate 0.5 --erasure 0.075 --repeats 5 --methods grid planes --out build/iid_grid.json
foreach ($fraction in ('0.75','0.875')) {
    python benchmarks/compare_m4ri.py --build build/grid --sizes 16384 --seeds 483211 --dense --fraction $fraction --repeats 5 --methods grid planes --out "build/fraction_$fraction.json"
}
python benchmarks/measure_completion_memory.py --build build/grid --seed 31415926 --methods grid planes --out build/grid_memory.json
python benchmarks/summarize_m4ri.py build/dense_grid.json build/gap_grid.json build/replay_grid.json build/iid_grid.json build/fraction_0.75.json build/fraction_0.875.json build/grid_memory.json
python benchmarks/compare_m4ri.py --build build/grid --sizes 10240 16384 --seeds 20261220 --dense --samples 5 --repeats 5 --methods grid planes --out build/review_spread.json
python benchmarks/compare_m4ri.py --build build/grid --sizes 16384 --seeds 20261220 --dense --samples 5 --repeats 5 --methods grid planes --code-rate 0.5 --erasure 0.075 --out build/review_iid.json
python benchmarks/fixed_budget.py --build build/grid --out build/fixed_budget.json
python benchmarks/fixed_rs.py --build build/grid --out build/fixed_rs.json
python experiments/grid_tail.py
python benchmarks/audit_grid.py
python benchmarks/plot_grid.py
```

The plotting script reads the archived `benchmarks/grid_*.json` files.
