"""Dense reference implementation of certified Frobenius depth selection."""

from collections.abc import Sequence
from dataclasses import dataclass
from operator import index

from .code import GRSCode, _combine
from .field import BinaryField


@dataclass(frozen=True)
class DepthSelection:
    depth: int
    field_nullity: int
    size_proxy: int
    checked_depths: tuple[int, ...]


@dataclass(frozen=True)
class DecodeResult:
    """A compatible word and binary dimension, or None for both if inconsistent."""

    recovered_word: tuple[int, ...] | None
    dimension: int | None
    selection: DepthSelection

    @property
    def status(self) -> str:
        if self.dimension is None:
            return "inconsistent"
        return "unique" if self.dimension == 0 else "multiple"

    @property
    def optimal_depth(self) -> int:
        return self.selection.depth


def _masks(code: GRSCode, masks: Sequence[int]) -> tuple[int, ...]:
    result = tuple(code.field.element(mask) for mask in masks)
    if len(result) != code.length:
        raise ValueError("supply one erasure mask per symbol")
    return result


def _rref(
    field: BinaryField, rows: list[list[int]], variables: int
) -> list[int]:
    pivots = []
    for column in range(variables):
        start = len(pivots)
        pivot = next((i for i in range(start, len(rows)) if rows[i][column]), None)
        if pivot is None:
            continue
        rows[start], rows[pivot] = rows[pivot], rows[start]
        inverse = field.inverse(rows[start][column])
        lead = [field.mul(value, inverse) for value in rows[start]]
        rows[start] = lead
        for i, row in enumerate(rows):
            if i != start and row[column]:
                scale = row[column]
                rows[i] = [a ^ field.mul(scale, b) for a, b in zip(row, lead)]
        pivots.append(column)
    return pivots


@dataclass
class _Stack:
    retained: tuple[int, ...]
    erased: tuple[tuple[int, int], ...]
    rows: list[list[int]]
    rhs: list[int]


def _stack(
    code: GRSCode, masks: tuple[int, ...], depth: int,
    offsets: tuple[int, ...] | None,
) -> _Stack:
    field = code.field
    counts = [mask.bit_count() for mask in masks]
    redundancy = code.length - code.dimension
    heavy = sorted(
        (i for i, count in enumerate(counts) if count >= depth),
        key=lambda i: (-counts[i], i),
    )
    removed = set(heavy[:redundancy])
    retained = tuple(i for i in range(code.length) if i not in removed)
    erased = tuple(
        (i, bit) for i in retained for bit in range(field.degree) if masks[i] >> bit & 1
    )
    rows, right = [], []
    if len(retained) == code.dimension:
        return _Stack(retained, erased, rows, right)

    weights: dict[int, int] = {}
    for i in retained:
        product = code.multipliers[i]
        for j in retained:
            if i != j:
                product = field.mul(product, code.nodes[i] ^ code.nodes[j])
        weights[i] = field.inverse(product)
    base_rows, base_rhs = [], []
    for _ in range(len(retained) - code.dimension):
        base_rows.append([field.mul(weights[i], code.bases[i][b]) for i, b in erased])
        rhs = 0
        if offsets is not None:
            for i in retained:
                rhs ^= field.mul(weights[i], _combine(offsets[i], code.bases[i]))
        base_rhs.append(rhs)
        weights = {i: field.mul(w, code.nodes[i]) for i, w in weights.items()}
    for _ in range(depth):
        rows.extend(base_rows)
        right.extend(base_rhs)
        base_rows = [[field.mul(value, value) for value in row] for row in base_rows]
        base_rhs = [field.mul(value, value) for value in base_rhs]
    return _Stack(retained, erased, rows, right)


def _select(
    code: GRSCode, masks: tuple[int, ...],
) -> DepthSelection:
    redundancy = code.length - code.dimension
    counts = sorted((mask.bit_count() for mask in masks), reverse=True)
    total = sum(counts)
    bounds = sorted(
        (max(1 << t, total - redundancy * t - sum(max(0, b - t) for b in counts[:redundancy])), t)
        for t in range(1, code.field.degree + 1)
    )
    checked = []
    best: tuple[int, int, int] | None = None
    for lower_bound, depth in bounds:
        if best is not None and lower_bound >= best[0]:
            break
        stack = _stack(code, masks, depth, None)
        nullity = len(stack.erased) - len(_rref(code.field, stack.rows, len(stack.erased)))
        checked.append(depth)
        score = max(1 << depth, nullity)
        if best is None or score < best[0]:
            best = score, depth, nullity
    assert best is not None
    score, depth, nullity = best
    return DepthSelection(depth, nullity, score, tuple(checked))


def select_depth(code: GRSCode, erasure_masks: Sequence[int]) -> DepthSelection:
    """Certify a minimizer of max(2**depth, truncated field nullity)."""
    return _select(code, _masks(code, erasure_masks))


def _affine_basis(
    field: BinaryField, stack: _Stack
) -> tuple[list[int], list[list[int]]] | None:
    size = len(stack.erased)
    rows = [row + [rhs] for row, rhs in zip(stack.rows, stack.rhs)]
    pivots = _rref(field, rows, size)
    if any(row[-1] for row in rows[len(pivots):]):
        return None
    free = sorted(set(range(size)).difference(pivots))
    particular = [0] * size
    directions = []
    for pivot, row in zip(pivots, rows):
        particular[pivot] = row[-1]
    for column in free:
        vector = [0] * size
        vector[column] = 1
        for pivot, row in zip(pivots, rows):
            vector[pivot] = row[column]
        directions.append(vector)
    return particular, directions


def _evaluation_rows(
    code: GRSCode, anchors: tuple[int, ...], destinations: tuple[int, ...]
) -> dict[int, list[int]]:
    """Lagrange map from any k retained physical field values to omitted values."""
    field = code.field
    weights = []
    for i in anchors:
        factor = code.multipliers[i]
        for j in anchors:
            if i != j:
                factor = field.mul(factor, code.nodes[i] ^ code.nodes[j])
        weights.append(field.inverse(factor))

    result = {}
    for i in destinations:
        differences = [code.nodes[i] ^ code.nodes[j] for j in anchors]
        product = code.multipliers[i]
        for difference in differences:
            product = field.mul(product, difference)
        result[i] = [
            field.mul(product, field.mul(weight, field.inverse(difference)))
            for weight, difference in zip(weights, differences)
        ]
    return result


def _binary_solution(rows: list[int]) -> tuple[int, int] | None:
    # Bit zero holds the right-hand side. Higher bits hold GF(2) coefficients.
    pivots: dict[int, int] = {}
    for row in rows:
        while row > 1:
            leading = row.bit_length() - 1
            if leading not in pivots:
                pivots[leading] = row
                break
            row ^= pivots[leading]
        if row == 1:
            return None
    solution = 1
    for leading in sorted(pivots):
        solution |= ((pivots[leading] & solution).bit_count() % 2) << leading
    return len(pivots), solution >> 1


def decode(
    code: GRSCode,
    received: Sequence[int],
    erasure_masks: Sequence[int],
) -> DecodeResult:
    """Return one compatible word and the exact binary ambiguity dimension.

    The two input sequences are packed physical coordinates. A set mask bit
    means erased. The corresponding received bit can have either value.
    """
    masks = _masks(code, erasure_masks)
    received = tuple(code.field.element(word) for word in received)
    if len(received) != code.length:
        raise ValueError("supply one received value per symbol")
    offsets = tuple(word & ~mask for word, mask in zip(received, masks))
    selection = _select(code, masks)
    stack = _stack(code, masks, selection.depth, offsets)
    basis = _affine_basis(code.field, stack)
    if basis is None:
        return DecodeResult(None, None, selection)
    particular, directions = basis
    field = code.field
    degree = field.degree
    anchors = stack.retained[:code.dimension]
    omitted = tuple(sorted(set(range(code.length)).difference(stack.retained)))
    evaluation = _evaluation_rows(code, anchors, omitted)

    def evaluate(coefficients: list[int], origin: tuple[int, ...]) -> list[int]:
        values = [_combine(word, basis) for word, basis in zip(origin, code.bases)]
        for (i, bit), coefficient in zip(stack.erased, coefficients):
            values[i] ^= field.mul(coefficient, code.bases[i][bit])
        for i, weights in evaluation.items():
            values[i] = 0
            for j, weight in zip(anchors, weights):
                values[i] ^= field.mul(values[j], weight)
        return [_combine(value, basis) for value, basis in zip(values, code._inverse_bases)]

    origin = evaluate(particular, offsets)
    images = [evaluate(vector, (0,) * code.length) for vector in directions]
    constraints = []
    for i, value in enumerate(particular):
        for bit in range(1, degree):
            row = value >> bit & 1
            for j, vector in enumerate(directions):
                for k in range(degree):
                    product = field.mul(vector[i], 1 << k)
                    row |= (product >> bit & 1) << (1 + j * degree + k)
            constraints.append(row)

    # Precompute each binary direction of the affine family at the punctures
    # and retained nodes. Scaling takes place in polynomial-basis coordinates.
    binary_images = []
    for values in images:
        physical = [_combine(value, basis) for value, basis in zip(values, code.bases)]
        for k in range(degree):
            binary_images.append([
                _combine(field.mul(value, 1 << k), basis)
                for value, basis in zip(physical, code._inverse_bases)
            ])
    for i in omitted:
        for bit in range(degree):
            if not (masks[i] >> bit & 1):
                row = (origin[i] ^ offsets[i]) >> bit & 1
                for j, vector in enumerate(binary_images):
                    row |= (vector[i] >> bit & 1) << (1 + j)
                constraints.append(row)
    solution = _binary_solution(constraints)
    if solution is None:
        return DecodeResult(None, None, selection)
    rank, bits = solution
    for j, vector in enumerate(binary_images):
        if bits >> j & 1:
            origin = [a ^ b for a, b in zip(origin, vector)]
    return DecodeResult(tuple(origin), len(binary_images) - rank, selection)
