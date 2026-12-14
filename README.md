# FrobeniusRS

[Interactive demo in English and Chinese](https://bhhhh-123.github.io/FrobeniusRS/)

FrobeniusRS recovers generalized Reed--Solomon (GRS) codewords from known bit
erasures. It uses the bits that remain inside damaged symbols and returns one
compatible codeword together with the exact binary dimension of the solution
space. The depth selector certifies a minimizer of the paper's size proxy
`max(2**depth, field_nullity)` for each input mask.

This is a Python reference implementation for research and small instances.
It uses dense elimination over the extension field and binary elimination for
the final solve. The paper's asymptotic speed bound uses a fast shifted Popov
solver, which is outside this release. Inputs are GRS symbols and erasure
masks. Image processing, QR layout extraction and correction of unreliable
bits marked as known are outside this interface.

## Install

Python 3.10 or newer. The library has no runtime dependencies.

```sh
python -m pip install "git+https://github.com/BHhhh-123/FrobeniusRS.git@v0.1.1"
```

From a checkout, run `python -m pip install .`.

## Recover a codeword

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
print(result.optimal_depth, result.selection.checked_depths)
```

All six symbols in the example have one erased bit. At the symbol level there
are six erasures and only three redundant symbols. The known bits still
identify a unique codeword.

Each received symbol and erasure mask is a nonnegative integer below the field
size. Mask bit `j` is 1 when the coordinate of basis element `j` is unknown.
The corresponding received bit is ignored. Call
`select_depth(code, erasure_masks)` to obtain the certified depth, field
nullity, size proxy and checked depths without decoding a received word.

When `status` is `multiple`, `dimension` is the binary affine dimension
`d` and there are `2**d` compatible codewords. When `status` is
`inconsistent`, both `recovered_word` and `dimension` are `None`.

To specify a custom code, pass `multipliers` for the factors in
`c_i * f(x_i)` and `bases` for the ordered binary basis at each position.
Nodes, multipliers, basis elements and message coefficients use
polynomial-basis field integers. Encoded and received symbols use packed
coordinates in the supplied physical bases.

## Tests and paper experiments

Run `python -m unittest discover -s tests -v` after installation. The tests
compare the implementation with exhaustive codeword search on small codes and
include the depth-selection counterexample from the paper.

The [experiment scripts](experiments/) reproduce the rank calculations, held-out
runs, completion checks and figures from the manuscript. They use separate
simulation code and pin the Python dependencies used for the original runs.

## Why depth selection matters

Treating the six damaged symbols above as whole erasures discards twelve
known bits. Exact bit-level decoding retains those observations and can
recover a unique word for this mask. Bit-level erasure decoding itself has
prior work. The preprint studies the rank loss of a truncated Frobenius
system and proves when erasure counts can predict a depth that balances
interpolation width and the size of the remaining binary solve.

The reference solver reuses elimination results from the selected depth.
It uses cached multiplication rows for fields with at most 256 elements and
reuses full-code parity weights after puncturing. See the
[benchmark](benchmarks/) for the measured effect on this implementation.

## Citation

If you use this work, cite Mingjie Hu's preprint
[*Rank Loss and Depth Selection for Bit Erasures in Generalized Reed–Solomon Codes*](https://doi.org/10.5281/zenodo.25206500)
(Zenodo, 2026). See [CITATION.cff](CITATION.cff) for the citation metadata for
both the software and the preprint. The software is released under the MIT
License.
