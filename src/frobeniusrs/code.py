"""Generalized Reed--Solomon encoding with per-symbol binary bases."""

from collections.abc import Sequence
from dataclasses import dataclass, field as attribute
from operator import index

from .field import BinaryField


def _combine(bits: int, basis: Sequence[int]) -> int:
    value = 0
    while bits:
        bit = bits & -bits
        value ^= basis[bit.bit_length() - 1]
        bits ^= bit
    return value


def _inverse_basis(basis: tuple[int, ...]) -> tuple[int, ...]:
    pivots: dict[int, tuple[int, int]] = {}
    for position, original in enumerate(basis):
        value, coefficient = original, 1 << position
        while value:
            leading = value.bit_length() - 1
            if leading not in pivots:
                pivots[leading] = value, coefficient
                break
            pivot, pivot_coefficient = pivots[leading]
            value ^= pivot
            coefficient ^= pivot_coefficient
        if not value:
            raise ValueError("each physical basis must be binary linearly independent")
    inverse = []
    for leading in range(len(basis)):
        value, coefficient = pivots[leading]
        inverse.append(coefficient ^ _combine(value ^ (1 << leading), inverse))
    return tuple(inverse)


@dataclass(frozen=True)
class GRSCode:
    """Evaluation code c_i f(x_i), with field-valued message coefficients.

    Encoded and received symbols are packed coordinates in the physical bases.
    """

    field: BinaryField
    dimension: int
    nodes: Sequence[int]
    multipliers: Sequence[int] | None = None
    bases: Sequence[Sequence[int]] | None = None
    _inverse_bases: tuple[tuple[int, ...], ...] = attribute(init=False, repr=False)

    def __post_init__(self) -> None:
        nodes = tuple(self.field.element(x) for x in self.nodes)
        dimension = index(self.dimension)
        if not 1 <= dimension <= len(nodes) or len(set(nodes)) != len(nodes):
            raise ValueError("require distinct nodes and 1 <= dimension <= length")
        multipliers = (
            (1,) * len(nodes) if self.multipliers is None
            else tuple(self.field.element(c) for c in self.multipliers)
        )
        if len(multipliers) != len(nodes) or not all(multipliers):
            raise ValueError("supply one nonzero multiplier per node")
        default = tuple(1 << bit for bit in range(self.field.degree))
        bases = (
            (default,) * len(nodes) if self.bases is None
            else tuple(tuple(self.field.element(x) for x in basis) for basis in self.bases)
        )
        if len(bases) != len(nodes) or any(len(basis) != len(default) for basis in bases):
            raise ValueError("supply one full binary basis per node")
        object.__setattr__(self, "nodes", nodes)
        object.__setattr__(self, "dimension", dimension)
        object.__setattr__(self, "multipliers", multipliers)
        object.__setattr__(self, "bases", bases)
        object.__setattr__(self, "_inverse_bases", tuple(map(_inverse_basis, bases)))

    @property
    def length(self) -> int:
        return len(self.nodes)

    def encode(self, coefficients: Sequence[int]) -> tuple[int, ...]:
        """Encode exactly k coefficients, starting at the constant term."""
        coeffs = tuple(self.field.element(c) for c in coefficients)
        if len(coeffs) != self.dimension:
            raise ValueError("supply exactly dimension coefficients")
        word = []
        for point, multiplier, inverse in zip(
            self.nodes, self.multipliers, self._inverse_bases
        ):
            value = 0
            for coefficient in reversed(coeffs):
                value = self.field.mul(value, point) ^ coefficient
            word.append(_combine(self.field.mul(value, multiplier), inverse))
        return tuple(word)
