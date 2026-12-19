"""Native AVX2 and BMI2 backend for parity assembly and exact GF(2) solving."""

from ctypes import CDLL, POINTER, c_int, c_uint32, c_uint64
from functools import lru_cache

from frobeniusrs.decoder import _parity_weights


U64 = POINTER(c_uint64)
U32 = POINTER(c_uint32)


def _pack(values, degree):
    result = 0
    for value in reversed(values):
        result = (result << degree) | value
    return result


def _words(bits):
    return (bits+63)//64


def _unsigned(bits, count):
    data = bits.to_bytes(count*8, "little")
    return (c_uint64*count).from_buffer_copy(data)


class PackedBinary:
    def __init__(self, library):
        self.lib = CDLL(str(library))
        self.lib.parity.argtypes = [U64, c_int, c_int, c_int, c_int, c_uint32, U32, U32, U32]
        self.lib.parity.restype = None
        self.lib.restrict_columns.argtypes = [U64, c_int, c_int, U64, U64, U64, c_int]
        self.lib.restrict_columns.restype = None
        self.lib.solve.argtypes = [U64, c_int, c_int, c_int, POINTER(c_int), U64]
        self.lib.solve.restype = c_int
        self.parity = lru_cache(maxsize=1)(self.parity)

    def parity(self, code):
        field = code.field
        n, degree = code.length, field.degree
        if degree > 30:
            raise ValueError("native baseline supports field degree at most 30")
        rows = (n-code.dimension)*degree
        stride = _words(n*degree)
        matrix = (c_uint64*(rows*stride))()
        if rows:
            nodes = (c_uint32*n)(*code.nodes)
            weights = (c_uint32*n)(*_parity_weights(field, code.nodes, code.multipliers))
            bases = (c_uint32*(n*degree))(*(x for basis in code.bases for x in basis))
            self.lib.parity(matrix, stride, n, n-code.dimension, degree, field.modulus,
                            nodes, weights, bases)
        return matrix, rows, stride

    def _solve(self, matrix, row_count, variables, stride):
        pivots = (c_int*min(row_count, variables))()
        solution = (c_uint64*stride)()
        rank = self.lib.solve(matrix, row_count, variables, stride, pivots, solution)
        if rank < 0:
            return None
        return rank, int.from_bytes(bytes(solution), "little") >> 1

    def solve_rows(self, rows, variables):
        stride = _words(variables+1)
        data = b"".join(row.to_bytes(stride*8, "little") for row in rows)
        matrix = (c_uint64*(len(rows)*stride)).from_buffer_copy(data)
        return self._solve(matrix, len(rows), variables, stride)

    def decode(self, code, received, masks):
        degree = code.field.degree
        unknown = _pack(masks, degree)
        observed = _pack([word & ~mask for word, mask in zip(received, masks)], degree)
        variables = unknown.bit_count()
        parity, row_count, width = self.parity(code)
        stride = _words(variables+1)
        matrix = (c_uint64*(row_count*stride))()
        self.lib.restrict_columns(parity, row_count, width, _unsigned(unknown, width),
                                  _unsigned(observed, width), matrix, stride)
        solution = self._solve(matrix, row_count, variables, stride)
        if solution is None:
            return None, None
        rank, bits = solution
        word = []
        position = 0
        for value, mask in zip(received, masks):
            value &= ~mask
            while mask:
                bit = mask & -mask
                if (bits >> position) & 1:
                    value |= bit
                position += 1
                mask ^= bit
            word.append(value)
        return tuple(word), variables-rank
