"""Dense reference implementation of certified Frobenius depth selection."""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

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


@lru_cache(maxsize=512)
def _multiplication_row(field: BinaryField, scale: int) -> bytes:
    return bytes(field.mul(scale, value) for value in range(field.size))


def _eliminate(
    field: BinaryField, rows: list[list[int]], variables: int, *, reduced: bool
) -> list[int]:
    pivots = []
    for column in range(variables):
        start = len(pivots)
        if start == len(rows):
            break
        pivot = next((i for i in range(start, len(rows)) if rows[i][column]), None)
        if pivot is None:
            continue
        rows[start], rows[pivot] = rows[pivot], rows[start]
        tail = rows[start][column + 1:]
        if reduced:
            inverse = field.inverse(rows[start][column])
            if inverse != 1:
                tail = _scaled(field, inverse, tail)
            rows[start][column:] = [1, *tail]
        else:
            inverse = field.inverse(rows[start][column])
        for i in range(0 if reduced else start + 1, len(rows)):
            row = rows[i]
            if i == start or not row[column]:
                continue
            scale = row[column] if reduced else field.mul(row[column], inverse)
            row[column] = 0
            row[column + 1:] = [
                a ^ b for a, b in zip(row[column + 1:], _scaled(field, scale, tail))
            ]
        pivots.append(column)
    return pivots


def _scaled(field: BinaryField, scale: int, values: list[int]) -> list[int]:
    if scale == 1:
        return values
    if field.degree <= 8:
        table = _multiplication_row(field, scale)
        return [table[value] for value in values]
    return [field.mul(scale, value) for value in values]


@lru_cache(maxsize=16)
def _parity_weights(
    field: BinaryField, nodes: tuple[int, ...], multipliers: tuple[int, ...]
) -> tuple[int, ...]:
    if len(nodes) == field.size:
        # The derivative of X**q - X is 1 in characteristic two.
        return tuple(field.inverse(multiplier) for multiplier in multipliers)
    weights = []
    for i, point in enumerate(nodes):
        product = multipliers[i]
        for j, other in enumerate(nodes):
            if i != j:
                product = field.mul(product, point ^ other)
        weights.append(field.inverse(product))
    return tuple(weights)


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

    full_weights = _parity_weights(field, code.nodes, code.multipliers)
    weights = {}
    for i in retained:
        weight = full_weights[i]
        for j in removed:
            weight = field.mul(weight, code.nodes[i] ^ code.nodes[j])
        weights[i] = weight
    observations = (
        {i: _combine(offsets[i], code.bases[i]) for i in retained}
        if offsets is not None else {}
    )
    base_rows, base_rhs = [], []
    for _ in range(len(retained) - code.dimension):
        base_rows.append([field.mul(weights[i], code.bases[i][b]) for i, b in erased])
        rhs = 0
        for i, value in observations.items():
            rhs ^= field.mul(weights[i], value)
        base_rhs.append(rhs)
        weights = {i: field.mul(w, code.nodes[i]) for i, w in weights.items()}
    for level in range(depth):
        rows.extend(base_rows)
        right.extend(base_rhs)
        if level + 1 == depth:
            break
        base_rows = [[field.mul(value, value) for value in row] for row in base_rows]
        base_rhs = [field.mul(value, value) for value in base_rhs]
    return _Stack(retained, erased, rows, right)


def _select(
    code: GRSCode, masks: tuple[int, ...], offsets: tuple[int, ...] | None = None,
) -> tuple[DepthSelection, tuple[_Stack, list[int]]]:
    redundancy = code.length - code.dimension
    counts = sorted((mask.bit_count() for mask in masks), reverse=True)
    total = sum(counts)
    largest_counts = counts[:redundancy]
    bounds = sorted(
        (max(1 << t, total - redundancy * t - sum(max(0, b - t) for b in largest_counts)), t)
        for t in range(1, code.field.degree + 1)
    )
    checked = []
    best: tuple[int, int, int] | None = None
    system: tuple[_Stack, list[int]] | None = None
    solve = offsets is not None
    for lower_bound, depth in bounds:
        if best is not None and lower_bound >= best[0]:
            break
        stack = _stack(code, masks, depth, offsets)
        variables = len(stack.erased)
        if solve:
            for row, rhs in zip(stack.rows, stack.rhs):
                row.append(rhs)
        pivots = _eliminate(code.field, stack.rows, variables, reduced=solve)
        nullity = variables - len(pivots)
        checked.append(depth)
        score = max(1 << depth, nullity)
        if best is None or score < best[0]:
            best = score, depth, nullity
            system = stack, pivots
    assert best is not None and system is not None
    score, depth, nullity = best
    return DepthSelection(depth, nullity, score, tuple(checked)), system


def select_depth(code: GRSCode, erasure_masks: Sequence[int]) -> DepthSelection:
    """Certify a minimizer of max(2**depth, truncated field nullity)."""
    return _select(code, _masks(code, erasure_masks))[0]


def _affine_basis(
    stack: _Stack, pivots: list[int]
) -> tuple[list[int], list[list[int]]] | None:
    size = len(stack.erased)
    rows = stack.rows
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
    selection, (stack, pivots) = _select(code, masks, offsets)
    basis = _affine_basis(stack, pivots)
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
        rows = [(value >> bit) & 1 for bit in range(1, degree)]
        for j, vector in enumerate(directions):
            if not vector[i]:
                continue
            for k in range(degree):
                product = field.mul(vector[i], 1 << k)
                coefficient = 1 << (1 + j * degree + k)
                for bit in range(1, degree):
                    if product >> bit & 1:
                        rows[bit - 1] |= coefficient
        constraints.extend(rows)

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
