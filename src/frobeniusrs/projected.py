"""Windows x64 projected interpolation with an exact information-set control."""

from array import array
from ctypes import CDLL, POINTER, c_int, c_int64, c_uint16, c_void_p
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from weakref import finalize

from .code import GRSCode

_m4ri_lock = RLock()  # The benchmark build uses M4RI's shared matrix cache.


@dataclass(frozen=True)
class Completion:
    recovered_word: tuple[int, ...] | None
    dimension: int | None
    depth: int | None
    residual_dimension: int
    constraints: int
    binary_variables: int
    fallback: bool
    phase_ns: tuple[int, int, int] | None = None
    grid_projection: bool = False
    aligned_projection: bool = False
    subspace_projection: bool = False


class ProjectedDecoder:
    """Reuse only field and code data between independent calls."""

    def __init__(self, library, *, adapter=None, profile=False):
        self.lib = lib = CDLL(str(Path(library).resolve()))
        lib.make_field.argtypes = [c_int, c_int]
        lib.make_field.restype = c_void_p
        lib.free_field.argtypes = [c_void_p]
        lib.free_field.restype = None
        lib.complete.argtypes = [
            c_void_p, c_int, c_int, *([POINTER(c_uint16)] * 7), POINTER(c_int), c_int,
        ]
        lib.complete.restype = c_int
        self._profile = profile
        self.has_grid = hasattr(lib, "grid_version")
        self._solvers = {}
        if adapter:
            self._adapter = CDLL(str(Path(adapter).resolve()))
            self._solvers = {"auto": self._adapter.solve_auto, "four": self._adapter.solve_four}
        if adapter or profile:
            lib.complete_ex.argtypes = [*lib.complete.argtypes, c_void_p, POINTER(c_int64)]
            lib.complete_ex.restype = c_int
        if adapter and hasattr(self._adapter, "direct_four") and hasattr(lib, "complete_direct"):
            self._adapter.direct_four.argtypes = []
            self._adapter.direct_four.restype = c_void_p
            self._solvers["direct"] = self._adapter.direct_four()
            lib.complete_direct.argtypes = lib.complete_ex.argtypes
            lib.complete_direct.restype = c_int
        self._code = None
        self._release = None
        self._lock = RLock()

    def clear(self):
        with self._lock:
            if self._release is not None:
                self._release()
                self._release = None
            self._code = None

    def _prepare(self, code: GRSCode):
        self.clear()
        degree = code.field.degree
        if degree > 14:
            raise ValueError("projected decoder supports binary field degrees 1 through 14")
        field = self.lib.make_field(degree, code.field.modulus)
        if not field:
            raise RuntimeError("failed to initialize finite field")
        self._release = finalize(self, self.lib.free_field, field)
        self._array = c_uint16 * code.length
        self._field = field
        self._nodes = self._array.from_buffer(array("H", code.nodes))
        self._multipliers = self._array.from_buffer(array("H", code.multipliers))
        standard = tuple(1 << j for j in range(degree))
        self._bases = self._inverse = None
        if any(basis != standard for basis in code.bases):
            basis_array = c_uint16 * (degree * code.length)
            self._bases = basis_array(*(v for basis in code.bases for v in basis))
            self._inverse = basis_array(*(v for basis in code._inverse_bases for v in basis))
        self._code = code

    def decode(self, code: GRSCode, received, masks, *, systematic=False, solver=None,
               fft=False) -> Completion:
        """fft enables depth-two grid projection or fast evaluation in the binary control."""
        if fft and not self.has_grid:
            raise ValueError("rebuild projected.dll with additive grid support")
        if solver is not None and (not systematic or solver not in self._solvers):
            raise ValueError("M4RI requires systematic=True and an adapter supporting the solver")
        if len(received) != code.length or len(masks) != code.length:
            raise ValueError("supply one received value and mask per symbol")
        with self._lock:
            if self._code is not code:
                self._prepare(code)
            return self._decode(code, received, masks, systematic, solver, fft)

    def _decode(self, code, received, masks, systematic, solver, fft):
        # array('H', bytes) would reinterpret adjacent byte symbols as one.
        if isinstance(received, (bytes, bytearray)):
            received = list(received)
        if isinstance(masks, (bytes, bytearray)):
            masks = list(masks)
        try:
            observations = self._array.from_buffer(array("H", received))
            erased = self._array.from_buffer(array("H", masks))
        except OverflowError as exc:
            raise ValueError("symbol or mask outside the field") from exc
        word = self._array()
        stats = (c_int * 6)()
        args = (
            self._field, code.length, code.dimension, self._nodes, self._multipliers,
            self._bases, self._inverse, observations, erased, word, stats,
            int(bool(systematic)) + 2 * int(bool(fft)),
        )
        phases = (c_int64 * 3)() if self._profile else None
        if solver:
            complete = self.lib.complete_direct if solver == "direct" else self.lib.complete_ex
            with _m4ri_lock:
                dimension = complete(*args, self._solvers[solver], phases)
        elif self._profile:
            dimension = self.lib.complete_ex(*args, None, phases)
        else:
            dimension = self.lib.complete(*args)
        if dimension == -4:
            raise ValueError("symbol or mask outside the field")
        if dimension < -1:
            raise RuntimeError("native completion failed")
        return Completion(
            tuple(word) if dimension >= 0 else None, dimension if dimension >= 0 else None,
            stats[0] or None, stats[1], stats[2], stats[4], bool(stats[5]),
            tuple(phases) if phases is not None else None,
            stats[3] in (-1, -2, -3), stats[3] == -2, stats[3] in (-2, -3, -4),
        )
