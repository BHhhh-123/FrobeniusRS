"""Direct binary-image Gaussian elimination for the decoder benchmark."""

from functools import lru_cache

from frobeniusrs import GRSCode


@lru_cache(maxsize=16)
def binary_parity_rows(code: GRSCode) -> tuple[int, ...]:
    """Expand the GRS dual checks into packed GF(2) rows."""
    field = code.field
    degree = field.degree
    if code.length == code.dimension:
        return ()
    weights = []
    for i, node in enumerate(code.nodes):
        product = code.multipliers[i]
        for j, other in enumerate(code.nodes):
            if i != j:
                product = field.mul(product, node ^ other)
        weights.append(field.inverse(product))

    checks = []
    for _ in range(code.length - code.dimension):
        block = [0] * degree
        for i, (weight, basis) in enumerate(zip(weights, code.bases)):
            for bit, direction in enumerate(basis):
                column = field.mul(weight, direction)
                while column:
                    lsb = column & -column
                    block[lsb.bit_length() - 1] |= 1 << (degree * i + bit)
                    column ^= lsb
        checks.extend(block)
        weights = [field.mul(weight, node) for weight, node in zip(weights, code.nodes)]
    return tuple(checks)


def decode_binary(
    code: GRSCode, received: list[int], masks: list[int]
) -> tuple[tuple[int, ...] | None, int | None]:
    """Recover one word and its binary dimension using whole-code parity checks."""
    degree = code.field.degree
    unknown = 0
    observed = 0
    for i, (value, mask) in enumerate(zip(received, masks)):
        unknown |= mask << (i * degree)
        observed |= (value & ~mask) << (i * degree)

    pivots = {}
    for check in binary_parity_rows(code):
        row = ((check & unknown) << 1) | ((check & observed).bit_count() % 2)
        while row > 1:
            leading = row.bit_length() - 1
            if leading not in pivots:
                pivots[leading] = row
                break
            row ^= pivots[leading]
        if row == 1:
            return None, None

    solution = 1
    for leading in sorted(pivots):
        solution |= ((pivots[leading] & solution).bit_count() % 2) << leading
    packed = observed | (solution >> 1)
    field_mask = code.field.size - 1
    word = tuple((packed >> (degree * i)) & field_mask for i in range(code.length))
    return word, unknown.bit_count() - len(pivots)
