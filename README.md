# FrobeniusRS

FrobeniusRS completes Reed–Solomon and generalized Reed–Solomon codewords
when the positions of missing bits are known and the observed bits are
assumed correct. It keeps the readable bits inside damaged symbols and
returns one compatible codeword plus the exact binary solution-space
dimension. The dimension tells you whether recovery is unique and how many
compatible words exist.

[Interactive example](https://bhhhh-123.github.io/FrobeniusRS/) · [Revised PDF](https://github.com/BHhhh-123/FrobeniusRS/releases/download/v0.2.0/Rank_Loss_Hu_v2.pdf) · [Performance](#when-can-the-method-be-faster) · [Native build](#native-grid-decoder) · [Benchmarks](benchmarks/grid_projection.md) · [中文简介](#中文简介)

## When can it help?

| Input | What you can do |
| --- | --- |
| A GRS-coded data block with known bit losses | Recover a compatible block using the code parameters, received symbols, and one erasure mask per symbol. |
| A partly readable QR code | After another tool extracts and deinterleaves the QR codewords and maps unknown modules to bit erasures, this approach can be applied to individual RS blocks using the matching code parameters. |
| A damaged file, packet, or image | Use this library at the codeword level if the data were protected by a compatible RS code and you can identify the missing bits. File repair, image detection, and unknown-error correction require separate tools. |

**Example.** In a six-symbol RS block with three redundant symbols, suppose
each symbol loses one bit. A decoder that marks every touched symbol as
entirely erased sees six erasures and cannot uniquely recover the block.
The remaining 12 bits in the [example mask](examples/recover.py) are sufficient
for a unique bit-level recovery.

## When can the method be faster?

**At 16,384 symbols, one missing bit in every symbol, the native grid decoder was 2.92× faster than our optimized M4RI decoder.** With independent 7.5% bit loss at the same length, the binary decoder was about four times faster. Both return a complete word and the exact dimension.

| Symbols | Missing bits | Grid | Binary (M4RI) | Grid wins |
| ---: | --- | ---: | ---: | ---: |
| 2,048 | One per symbol | 2.95 ms | 1.62 ms | 0/14 |
| 8,192 | One per symbol | 15.77 ms | 20.28 ms | 14/14 |
| 10,240 | One per symbol | 43.21 ms | 34.04 ms | 0/14 |
| 16,384 | One per symbol | **36.91 ms** | 107.96 ms | **14/14** |
| 16,384 | One in 75% of symbols | 43.98 ms | 22.16 ms | 0/7 |
| 16,384 | Independent 7.5% per bit | 43.97 ms | **10.95 ms** | **0/7** |

Why the reversal? The binary solver picks the half of the symbols with the fewest missing bits. If every symbol loses one bit, it still has **8,192 unknowns**. Independent losses leave many symbols intact, reducing that number to **2,720** at the median. The grid solver processes all **16,384 slots** either way. The next power of two also matters: at 10,240 symbols the solver already pays for a 16,384-point grid.

**The pattern matters even at equal loss.** With exactly 16,384 missing bits on each of seven codewords, moving some losses onto already damaged symbols created 0, 2,048 or 4,096 intact symbols. Paired M4RI/grid ratios fell from **3.22×** to **1.25×** to **0.52×**. [Matched inputs and results](benchmarks/grid_projection.md#fixed-loss-and-fixed-code-checks).

![Paired times: the grid wins at some lengths but loses with more intact symbols](benchmarks/grid_results.png)

These are warm end-to-end medians for rate-1/2 GRS codes, random nodes, multipliers and messages on a Ryzen 7 5800H. Ratios are medians of paired ratios. The [full results and reproduction commands](benchmarks/grid_projection.md) include cold calls, a new-seed check and raw timings. The [portable Python comparison](benchmarks/README.md) covers different solvers at short lengths. No QR image processing is timed.

## What does the paper add?

Exact bit-level decoding already exists. The preprint bounds the rank lost
over the actual finite field when the Frobenius system is truncated. For
random GRS multipliers and independent bit erasures, the erasure counts
identify two candidate depths with high probability. The depth check
certifies a choice for an individual mask by minimizing
`max(2**depth, field_nullity)`, a proxy for the size of the interpolation and
binary elimination problems.

At depth two, three polynomial components and an affine constant describe the field constraints. Instead of updating every later constraint at each step, the native solver combines blocks on an additive grid. For a field of size $q$, this stage takes $O(q\log^2 q)$ field operations and $O(q)$ auxiliary field elements. Field setup and binary fallback are separate. The general expected bit bound $\widetilde O(n^{1+(\omega-1)\epsilon/\rho_n})$ in the paper uses fast shifted Popov interpolation under **independent** bit loss and random multipliers. The one-bit-per-symbol timing uses a different mask model.

### What if the losses are correlated?

The revision gives two guarantees for **fixed masks**. Both count complete recovery, including the dimension. They assume the field size is proportional to the code length and standard field arithmetic is available.

* **Varied directions (Theorem 7).** After using the intact symbols, suppose `d > 0` message coefficients remain. If `2*d` symbols each lose one bit and their effective directions are independent and uniform over nonzero field elements, expected work is quasi-linear. Other nodes may have different losses. Random multipliers can provide this condition; choosing a random bit of a fixed basis alone does not.
* **Repeated directions (Theorem 8).** Suppose the missing directions on a known set of nodes fit in a common binary space of dimension `b` after removing the code scaling. For a polynomial with `K` coefficients, `2**b * (K-1) + 1` such nodes suffice for deterministic quasi-linear completion. Only `b` binary unknowns remain. This includes ordinary RS with the same missing bit across symbols, as well as some multi-bit patterns. The required number of nodes grows rapidly with `b`.

For instance, in ordinary RS(16,384, 8,192), erase bit zero everywhere. Adding the constant 1 preserves every known bit, so there are exactly two answers. Keep one symbol intact and the answer becomes unique. In the [fixed-code experiment](benchmarks/grid_projection.md#fixed-loss-and-fixed-code-checks) the latter case took **46.17 ms** versus **105.19 ms** after permuting the nonzero nodes (paired ratio **2.27×**). The binary solver was sensitive to row order.

## Install and run

Python 3.10 or newer. The library has no runtime dependencies.

```sh
python -m pip install "git+https://github.com/BHhhh-123/FrobeniusRS.git@v0.2.0"
```

From a checkout, run `python -m pip install .`.

```python
from frobeniusrs import BinaryField, GRSCode, decode

# GF(8) with x^3 + x + 1 and the default polynomial basis.
code = GRSCode(BinaryField(0b1011), dimension=3, nodes=range(6))
original = code.encode([1, 2, 4])
erasure_masks = [1, 2, 4, 1, 2, 4]
received = [value & ~mask for value, mask in zip(original, erasure_masks)]

result = decode(code, received, erasure_masks)
assert result.recovered_word == original
assert result.status == "unique"
assert result.dimension == 0
```

Set mask bit `j` to 1 when coordinate `j` of the physical basis is unknown.
The decoder ignores the received value in those positions. If the dimension
is `d`, there are `2**d` compatible codewords. An inconsistent observation
has status `inconsistent` and returns `None` for both word and dimension.
Call `select_depth(code, erasure_masks)` to obtain the depth, field nullity,
size proxy and checked depths separately.

For a custom code, pass `multipliers` for the factors in `c_i * f(x_i)` and
`bases` for the ordered binary basis at each position. Nodes, multipliers,
basis elements and message coefficients use polynomial-basis field integers.
Encoded and received symbols use packed coordinates in the physical bases.

## Native grid decoder

Optional, from a source checkout on Windows x64, with MSVC C++17, AVX2, BMI2 and POPCNT. Supports $1\le s\le 14$. The portable `decode` above stays available without a compiler. From the repository root in PowerShell:

```powershell
python -m pip install .
cmd /c benchmarks\build_projected.cmd build\grid check
python examples/grid.py
```

```python
from frobeniusrs.projected import ProjectedDecoder

decoder = ProjectedDecoder("build/grid/projected.dll")
result = decoder.decode(code, received, erasure_masks, fft=True)
print(result.recovered_word, result.dimension, result.grid_projection, result.fallback)
```

This path chooses the first count crossing. Depth one uses fast evaluation. Depth two uses grid transfers and resolves a single free field parameter by checking at most two words. With more freedom it tries repeated directions and the common subspace test. At higher depths it tests the common space before the sequential path (depths three through five). If these paths do not apply, an exact built-in binary solver takes over. `grid_projection` records a depth-two grid attempt, `subspace_projection` records a subspace lift, and `fallback` identifies the full binary solver. Inconsistent input returns `None` for the word and dimension. M4RI is optional and only needed for the [benchmark comparison](benchmarks/grid_projection.md).

## 中文简介

FrobeniusRS 用于已知缺失位置的 RS / GRS 码字恢复。它保留每个受损符号中还能读出的位，返回一个相容码字，并告诉你答案是否唯一。二维码需要先定位、提取和拆分码块，再把未知模块映射到擦除位。

v0.2.0 新增可选的 Windows 原生后端。码率 1/2、码长 16,384 时，若每个符号都缺一位，网格法比本项目的 M4RI 二进制实现快 **2.92 倍**；若每一位独立地以 7.5% 的概率缺失，二进制实现反而约快 **4 倍**。区别在于后者留下了大量完整符号，二进制算法需要求解的未知数更少。[完整结果与复现命令](benchmarks/grid_projection.md)。

**不要求损坏位置随机。** 修订稿定理 7 只对部分单比特受损位置的有效方向作随机性假设。定理 8 则允许完全固定的编码和擦除方式：若换算到消息多项式后，足够多位置的缺失方向落在同一个低维二进制子空间内，就能确定全部非常数项。普通 RS 码总是丢同一位，是最直观的例子。任意掩码仍可精确求解，但不保证都有准线性速度。

## Reproduce and cite

Run `python -m unittest discover -s tests -v` after installation. The tests
include exhaustive small-code comparisons and the depth-selection
counterexample from the paper. The [paper experiments](experiments/)
reproduce the original ranks, held-out runs, completion checks, and figures.

The [revision accompanying v0.2.0](https://github.com/BHhhh-123/FrobeniusRS/releases/tag/v0.2.0) adds the grid proof and timing study. The DOI below identifies the original preprint by Mingjie Hu:
[*Rank Loss and Depth Selection for Bit Erasures in Generalized Reed–Solomon Codes*](https://doi.org/10.5281/zenodo.25206500)
(Zenodo, 2026). [CITATION.cff](CITATION.cff) describes both the software and
the paper. The software is under the [MIT License](LICENSE).
