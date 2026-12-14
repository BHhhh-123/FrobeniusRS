"""Polynomial-basis arithmetic over a binary extension field."""

from dataclasses import dataclass
from operator import index


def _remainder(poly: int, modulus: int) -> int:
    while poly.bit_length() >= modulus.bit_length():
        poly ^= modulus << (poly.bit_length() - modulus.bit_length())
    return poly


def _gcd(left: int, right: int) -> int:
    while right:
        left, right = right, _remainder(left, right)
    return left


@dataclass(frozen=True)
class BinaryField:
    """GF(2^s), given a monic irreducible binary polynomial as an integer."""

    modulus: int

    def __post_init__(self) -> None:
        modulus = index(self.modulus)
        object.__setattr__(self, "modulus", modulus)
        if modulus < 2:
            raise ValueError("modulus must have positive degree")
        x = _remainder(2, modulus)
        power = x
        for step in range(1, self.degree + 1):
            power = self.mul(power, power)
            if step <= self.degree // 2 and _gcd(power ^ x, modulus) != 1:
                raise ValueError("modulus must be irreducible over GF(2)")
        if power != x:
            raise ValueError("modulus must be irreducible over GF(2)")

    @property
    def degree(self) -> int:
        return self.modulus.bit_length() - 1

    @property
    def size(self) -> int:
        return 1 << self.degree

    def element(self, value: int) -> int:
        value = index(value)
        if not 0 <= value < self.size:
            raise ValueError(f"field elements must be integers in [0, {self.size})")
        return value

    def mul(self, a: int, b: int) -> int:
        """Multiply two field elements in polynomial-basis representation."""
        a, b = self.element(a), self.element(b)
        result = 0
        while b:
            if b & 1:
                result ^= a
            b >>= 1
            a <<= 1
            if a & self.size:
                a ^= self.modulus
        return result

    def inverse(self, value: int) -> int:
        value = self.element(value)
        if not value:
            raise ZeroDivisionError("zero has no field inverse")
        return self._power(value, self.size - 2)

    def _power(self, value: int, exponent: int) -> int:
        result = 1
        while exponent:
            if exponent & 1:
                result = self.mul(result, value)
            value = self.mul(value, value)
            exponent >>= 1
        return result
