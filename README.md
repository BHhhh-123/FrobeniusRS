# FrobeniusRS

FrobeniusRS completes Reed–Solomon and generalized Reed–Solomon codewords
when the positions of missing bits are known and the observed bits are
assumed correct. It keeps the readable bits inside damaged symbols and
returns one compatible codeword plus the exact binary solution-space
dimension. The dimension tells you whether recovery is unique and how many
compatible words exist.

[Interactive example](https://bhhhh-123.github.io/FrobeniusRS/) · [Preprint](https://doi.org/10.5281/zenodo.25206500) · [Performance](#when-can-the-method-be-faster) · [Benchmarks](benchmarks/) · [中文简介](#中文简介)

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

The candidate use case is **long GRS blocks with independent bit erasures
well below the code's redundancy**. The preprint analyzes codes over
$\mathrm{GF}(2^{\lceil\log_2 n\rceil})$, with independent uniformly random
nonzero GRS multipliers chosen when the code is designed. Here $n$ is the
number of symbols. With lighter erasures, a shorter Frobenius stack can
leave few free variables and keep the interpolation system narrow. This
gives fast shifted Popov interpolation less work as the block length grows.
Standard QR blocks have fixed code parameters, so the theorem does not
predict their runtime.

### Scaling compared with the quadratic bound

For a fixed positive bit erasure probability $\epsilon$ below the limiting
redundancy $\rho$, the fast algorithm's expected bit complexity is
$\widetilde O(n^{1+(\omega-1)\epsilon/\rho_n})$, where
$\rho_n=(n-k)/n\to\rho$ and $\omega$ is a feasible matrix multiplication
exponent. Logarithmic factors in $n$ are suppressed. Its exponent is
below two if $\epsilon/\rho<1/(\omega-1)$. Appendix A of the
[preprint](https://doi.org/10.5281/zenodo.25206500) gives a
$\widetilde O(n^2)$ black-box reference bound for the same recovery task.

For redundancy near one-third and $\omega=2.4$, the leading powers give
the following growth factors when the block length increases tenfold.

| Bit erasure probability | Fast algorithm's exponent | Growth from that exponent | Growth from a quadratic exponent |
| --- | ---: | ---: | ---: |
| 5% | 1.21 | 16× | 100× |
| 10% | 1.42 | 26× | 100× |
| 20% | 1.84 | 69× | 100× |

At 10% erasure, the quadratic power grows about **3.8 times as much** per
tenfold increase in length. These figures compare growth rates of the
leading powers. Actual runtimes depend on the implementation, constants,
and logarithmic factors. An end-to-end crossover has yet to be measured.

## How fast is the current implementation?

The current Python release uses dense elimination. Both implementations
below receive the same GRS code, mask, and observations and return the
complete codeword and exact binary dimension. These are warm median decode
times from the 128-symbol GF(256) benchmark.

| Erasure pattern | FrobeniusRS v0.1.1 | Direct packed GF(2) elimination | Time ratio |
| --- | ---: | ---: | --- |
| One missing bit per symbol | 175.35 ms | 3.29 ms | Direct elimination is **53.3× faster** |
| Independent bit erasures at 16% | 141.23 ms | 3.35 ms | Direct elimination is **42.2× faster** |

The comparison uses Python integers to pack binary matrix rows. Both solvers
can reuse code-dependent data after warm-up. FrobeniusRS **v0.1.1 runs about
35× faster than v0.1.0** in the earlier one-bit-per-symbol benchmark at the
same length. The [benchmark write-up](benchmarks/) gives the scripts and
conditions for both comparisons.

## What does the paper add?

Exact bit-level decoding already exists. The preprint bounds the rank lost
over the actual finite field when the Frobenius system is truncated. For
random GRS multipliers and independent bit erasures, the erasure counts
identify two candidate depths with high probability. The depth check
certifies a choice for an individual mask by minimizing
`max(2**depth, field_nullity)`, a proxy for the size of the interpolation and
binary elimination problems.

## Install and run

Python 3.10 or newer. The library has no runtime dependencies.

```sh
python -m pip install "git+https://github.com/BHhhh-123/FrobeniusRS.git@v0.1.1"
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

## 中文简介

FrobeniusRS 解决的是 **已用 RS 或 GRS 编码、且知道哪些比特丢失** 时的精确恢复问题。
它保留受损字节中的可读位，返回一个相容码字，并判断解是否唯一。二维码需要先把图像里的未知模块
映射到 RS 码块和擦除位，普通文件也需要有可用的 RS 冗余。

六个符号各丢一位时，按整符号擦除会超出三个符号的预算。保留其余比特后，同一个例子可以唯一恢复。
对于同样保留比特的经典二进制消元，当前 Python 参考实现的两个 128 符号样例分别耗时约 53 倍和 42 倍。
理论优势最可能出现在**码长大、随机逐位擦除率明显低于冗余率的 GRS 码**。
例如冗余约三分之一、擦除率 10% 时，取矩阵乘法指数 2.4，快速算法的主幂次约为 1.42。
码长增加十倍时，按这个幂次计算的增长因子约为 26，论文二次黑箱对照的增长因子为 100。
这两个数字比较的是增长趋势，实际速度交叉点还没有测出。

## Reproduce and cite

Run `python -m unittest discover -s tests -v` after installation. The tests
include exhaustive small-code comparisons and the depth-selection
counterexample from the paper. The [paper experiments](experiments/)
reproduce the original ranks, held-out runs, completion checks, and figures.

Cite Mingjie Hu's preprint
[*Rank Loss and Depth Selection for Bit Erasures in Generalized Reed–Solomon Codes*](https://doi.org/10.5281/zenodo.25206500)
(Zenodo, 2026). [CITATION.cff](CITATION.cff) describes both the software and
the paper. The software is under the [MIT License](LICENSE).
