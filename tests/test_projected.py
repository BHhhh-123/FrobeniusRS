"""Cross-check native interpolation and the information-set control."""

import itertools
import ctypes as ct
import os
from pathlib import Path
import random
import sys
import unittest

from frobeniusrs import BinaryField, GRSCode
from frobeniusrs.projected import ProjectedDecoder

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from binary_baseline import decode_binary
from packed_native import PackedBinary


@unittest.skipUnless(os.environ.get("RS_PROJECTED_DLL"), "requires the native DLL")
class ProjectedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(os.environ["RS_PROJECTED_DLL"]).resolve()
        cls.adapter = os.environ.get("RS_M4RI_ADAPTER")
        cls.decoder = ProjectedDecoder(path, adapter=cls.adapter, profile=bool(cls.adapter))
        cls.packed = PackedBinary(path)

    def compare(self, code, received, masks, reference=decode_binary):
        expected, dimension = reference(code, received, masks)
        modes = [(True, "auto"), (True, "four"), (True, "direct")] if self.adapter else []
        variants = [(sy, sol, False) for sy, sol in modes + [(True, None), (False, None)]]
        if self.decoder.has_grid:
            variants.extend([(True, "direct" if self.adapter else None, True), (False, None, True)])
        for systematic, solver, fft in variants:
            result = self.decoder.decode(code, received, masks, systematic=systematic,
                                         solver=solver, fft=fft)
            self.assertEqual(result.dimension, dimension)
            if not dimension:
                self.assertEqual(result.recovered_word, expected)
            else:
                self.assertTrue(all(
                    not ((x ^ y) & ~m)
                    for x, y, m in zip(result.recovered_word, received, masks)
                ))
                self.assertEqual(
                    reference(code, result.recovered_word, [0]*code.length)[1], 0
                )
        return result

    def test_grid_partial_nodes_odd_capacity_and_rank_loss(self):
        if not self.decoder.has_grid:
            self.skipTest("requires additive grid")
        rng = random.Random(647825)
        for modulus in (19, 37, 131, 285, 1033):
            f = BinaryField(modulus)
            for _ in range(15):
                n = rng.randint(11, min(f.size, 150))
                intact = rng.randrange(n // 4 + 1)
                d = rng.randrange(1, (n-intact)//2, 2)
                basis = [(2 << i) - 1 for i in range(f.degree)]
                code = GRSCode(f, intact+d, rng.sample(range(f.size), n),
                               [rng.randrange(1, f.size) for _ in range(n)],
                               [rng.sample(basis, f.degree) for _ in range(n)])
                masks = [0]*intact + [1 << rng.randrange(f.degree) for _ in range(2*d)]
                masks += [f.size-1]*(n-len(masks))
                rng.shuffle(masks)
                word = code.encode([rng.randrange(f.size) for _ in range(code.dimension)])
                for observed in (word, [rng.randrange(f.size) for _ in range(n)]):
                    result = self.compare(code, observed, masks, self.packed.decode)
                    self.assertTrue(result.grid_projection)
        # All multipliers equal and the same erased direction everywhere:
        # the two compatible constant words force a nontrivial nullspace.
        code = GRSCode(BinaryField(285), 128, range(256))
        result = self.compare(code, [0]*256, [1]*256, self.packed.decode)
        self.assertTrue(result.grid_projection and result.aligned_projection)
        self.assertFalse(result.fallback)
        self.assertEqual(result.dimension, 1)

    def test_aligned_directions_before_and_after_factoring(self):
        rng = random.Random(721346)
        for modulus in (19, 37, 131, 285):
            f = BinaryField(modulus)
            for k in (6, 7, f.size//2):
                n = 2*k
                nodes = rng.sample(range(f.size), n)
                # Ordinary RS with a fixed lost coordinate, one anchor or
                # one outlier. The latter two break the constant ambiguity.
                code = GRSCode(f, k, nodes)
                word = code.encode([rng.randrange(f.size) for _ in range(k)])
                for last in (2, 0, 1):
                    masks = [2]*(n-1) + [last]
                    result = self.compare(code, word, masks, self.packed.decode)
                    self.assertTrue(result.aligned_projection and not result.fallback)
                    self.assertEqual(result.dimension, int(last == 2))
                # Normalize by the locator of two anchors. Vary the physical
                # coordinates so equality is visible only in the field.
                basis = [(2 << j)-1 for j in range(f.degree)]
                bases = [rng.sample(basis, f.degree) for _ in nodes]
                masks = [0, 0] + [1 << rng.randrange(f.degree) for _ in range(n-2)]
                multipliers = [1, 1]
                for i in range(2, n):
                    loc = f.mul(nodes[i] ^ nodes[0], nodes[i] ^ nodes[1])
                    e = bases[i][masks[i].bit_length()-1]
                    multipliers.append(f.mul(e, f.inverse(f.mul(3, loc))))
                code = GRSCode(f, k, nodes, multipliers, bases)
                word = code.encode([rng.randrange(f.size) for _ in range(k)])
                result = self.compare(code, word, masks, self.packed.decode)
                self.assertTrue(result.aligned_projection and not result.fallback)
                self.assertEqual(result.dimension, 1)
        # At m=2d-2 aligned points there is no degree certificate. Two
        # different directions do not necessarily remove all field freedom.
        code = GRSCode(BinaryField(37), 16, range(32))
        result = self.compare(code, [0]*32, [1]*30+[2,4])
        self.assertTrue(result.grid_projection and result.fallback)
        self.assertFalse(result.aligned_projection)

    def test_aligned_inconsistent_without_grid_conflict(self):
        # W is prescribed by values in the image of y^2+y. Enumerate
        # observations of a fixed GF(8) code and filter the codebook by bits.
        code = GRSCode(BinaryField(11), 3, range(6))
        words = [code.encode(m) for m in itertools.product(range(8), repeat=3)]
        counts = {}
        for word in words:
            key = tuple(v & ~1 for v in word)
            counts.setdefault(key, []).append(word)
        rejected = 0
        for obs in itertools.product(range(0, 8, 2), repeat=6):
            result = self.decoder.decode(code, obs, [1]*6, fft=True)
            self.assertFalse(result.fallback)
            if obs in counts:
                self.assertIn(result.recovered_word, counts[obs])
                self.assertEqual(1 << result.dimension, len(counts[obs]))
            else:
                rejected += 1
                self.assertIsNone(result.dimension)
        self.assertEqual(rejected, 4**6-len(counts))
        # A two-bit erasure is invisible to the grid. Its known third bit
        # rules out both lifts of the all-zero singleton observations.
        code = GRSCode(BinaryField(11), 3, range(7))
        result = self.compare(code, [0]*6+[4], [1]*6+[3])
        self.assertTrue(result.aligned_projection and not result.fallback)
        self.assertIsNone(result.dimension)

    def test_multibit_common_subspace(self):
        # Sharp interpolation threshold: 4*(2-1)+1 = 5 points.
        code = GRSCode(BinaryField(11), 2, [7, 3, 1, 4, 0])
        words = [code.encode(m) for m in itertools.product(range(8), repeat=2)]
        for obs in itertools.product((0, 4), repeat=5):
            result = self.decoder.decode(code, obs, [3]*5, fft=True)
            valid = [w for w in words if all((v & 4) == z for v,z in zip(w,obs))]
            self.assertTrue(result.subspace_projection and not result.fallback)
            if valid:
                self.assertIn(result.recovered_word, valid)
                self.assertEqual(1 << result.dimension, len(valid))
            else:
                self.assertIsNone(result.dimension)
        rng = random.Random(13579)
        f = BinaryField(285)
        for b in (2, 3, 4, 5):
            k, n = 6, (5 << b)+1
            code = GRSCode(f, k, rng.sample(range(256), n))
            word = code.encode([rng.randrange(256) for _ in range(k)])
            for known in range(b+1):
                masks = [(1 << b)-1]*n
                for i in range(known):
                    masks[i] ^= 1 << i
                result = self.compare(code, word, masks, self.packed.decode)
                self.assertTrue(result.subspace_projection and not result.fallback)
                self.assertEqual(result.dimension, b-known)
                corrupt = list(word)
                corrupt[-1] ^= 128
                self.compare(code, corrupt, masks, self.packed.decode)
        # Degree zero: even if every bit is missing the constant is free.
        code = GRSCode(f, 1, range(5))
        result = self.compare(code, [0]*5, [255]*5)
        self.assertTrue(result.subspace_projection and not result.fallback)
        self.assertEqual(result.dimension, 8)

    @unittest.skipUnless(os.environ.get("RS_M4RI_ADAPTER"), "requires M4RI")
    def test_m4ri_augmented_matrices(self):
        rng = random.Random(948270)
        lib = ct.CDLL(str(Path(self.adapter).resolve()))
        for n in (1, 7, 62, 63, 64, 65, 127, 128, 129, 255, 513, 1024):
            stride = n // 64 + 1
            for m in (0, n // 2, n, n + 9):
                a = [rng.getrandbits(n) for _ in range(m)]
                x = rng.getrandbits(n)
                rows = [(v << 1) | ((v & x).bit_count() & 1) for v in a]
                # Dependence and a contradictory pair, including rank-zero inputs.
                for equations in (rows, rows + rows[:3], rows + [3, 2], [0, 0], [1]):
                    pivots = {}
                    for r in equations:
                        while r > 1 and r.bit_length() in pivots:
                            r ^= pivots[r.bit_length()]
                        if r == 1:
                            rank = -1
                            break
                        if r:
                            pivots[r.bit_length()] = r
                    else:
                        rank = len(pivots)
                    raw = b"".join(r.to_bytes(8*stride, "little") for r in equations)
                    for solve in (lib.solve_auto, lib.solve_four):
                        solution = (ct.c_uint64 * stride)()
                        matrix = ct.create_string_buffer(raw)
                        got = solve(matrix, len(equations), n, stride, None, solution)
                        self.assertEqual(got, rank, (n, m, solve.__name__))
                        if got >= 0:
                            value = int.from_bytes(bytes(solution), "little")
                            self.assertEqual(value & 1, 1)
                            self.assertLess(value, 2 << n)
                            self.assertTrue(all((r & value).bit_count() % 2 == 0 for r in equations))

    def test_exhaustive(self):
        code = GRSCode(BinaryField(7), 2, [3, 0, 2], [2, 3, 1],
                       [(3, 2), (2, 1), (1, 3)])
        for obs in itertools.product(range(3), repeat=6):
            masks = [sum((obs[2*i+b] == 2) << b for b in range(2)) for i in range(3)]
            received = [sum((obs[2*i+b] != 0) << b for b in range(2)) for i in range(3)]
            self.compare(code, received, masks)

    def test_all_observations_against_codebook(self):
        # No parity solver: filter the entire codebook on all 3^8 observations.
        code = GRSCode(BinaryField(7), 2, [2, 0, 1, 3], [3, 1, 2, 1],
                       [(2, 3), (1, 3), (3, 2), (1, 2)])
        words = [code.encode(m) for m in itertools.product(range(4), repeat=2)]
        branches = set()
        for obs in itertools.product(range(3), repeat=8):
            masks = [sum((obs[2*i+b] == 2) << b for b in range(2)) for i in range(4)]
            received = [sum((obs[2*i+b] != 0) << b for b in range(2)) for i in range(4)]
            compatible = [w for w in words if all(not ((x ^ y) & ~m)
                          for x, y, m in zip(w, received, masks))]
            result = self.decoder.decode(code, received, masks, fft=True)
            branches.add((result.grid_projection, result.fallback))
            if compatible:
                self.assertIn(result.recovered_word, compatible)
                self.assertEqual(1 << result.dimension, len(compatible))
            else:
                self.assertIsNone(result.dimension)
                self.assertIsNone(result.recovered_word)
        self.assertIn((True, False), branches)

    def test_one_field_parameter_without_binary_fallback(self):
        # x-independent message, one missing direction at all singletons.
        # Their field equations coincide. The last node may resolve the bit.
        code = GRSCode(BinaryField(11), 1, [4, 1, 6, 7])
        for received, masks, dimension in [
            ([6]*4, [1]*4, 1),
            ([6, 6, 6, 7], [1, 1, 1, 6], 0),
            ([6, 6, 6, 2], [1, 1, 1, 3], None),
        ]:
            result = self.compare(code, received, masks)
            self.assertTrue(result.grid_projection)
            self.assertFalse(result.fallback)
            self.assertEqual(result.dimension, dimension)

    def test_arbitrary_bases_and_partial_node_sets(self):
        rng = random.Random(4470)
        for modulus in (2, 3, 11, 19, 37, 67, 131, 285, 529):
            f = BinaryField(modulus)
            for _ in range(80):
                n = rng.randint(1, min(23, f.size))
                k = rng.randint(1, n)
                basis = [(1 << (j+1)) - 1 for j in range(f.degree)]
                code = GRSCode(f, k, rng.sample(range(f.size), n),
                               [rng.randrange(1, f.size) for _ in range(n)],
                               [rng.sample(basis, f.degree) for _ in range(n)])
                word = code.encode([rng.randrange(f.size) for _ in range(k)])
                masks = [rng.randrange(f.size) for _ in range(n)]
                self.compare(code, word, masks)
                self.compare(code, [rng.randrange(f.size) for _ in range(n)], masks)

    def test_vectorized_depth_and_full_degree(self):
        rng = random.Random(191)
        for modulus in (285, 1033, 8219, 17475):
            f = BinaryField(modulus)
            n, k = 128, 62
            for t in range(2, 6):
                code = GRSCode(f, k, rng.sample(range(f.size), n),
                               [rng.randrange(1, f.size) for _ in range(n)])
                word = code.encode([rng.randrange(f.size) for _ in range(k-1)] + [1])
                masks = [sum(1 << j for j in rng.sample(range(f.degree), t//2 + (
                    t % 2 and i < 23))) for i in range(n)]
                result = self.compare(code, word, masks, self.packed.decode)
                self.assertEqual(result.depth, t)
                self.assertFalse(result.fallback)
                corrupted = list(word)
                corrupted[0] ^= (f.size-1) ^ masks[0]
                self.compare(code, corrupted, masks, self.packed.decode)

    def test_dependent_constraints_and_large_nullity(self):
        code = GRSCode(BinaryField(37), 26, range(32))
        result = self.compare(code, [0]*32, [1]*32)
        self.assertTrue(result.fallback)
        self.assertGreater(result.dimension, 0)
        self.compare(code, [31]*32, [31]*32)
        for value in (-1, 32, 65536):
            with self.assertRaises(ValueError):
                self.decoder.decode(code, [value]*32, [0]*32)

    def test_byte_inputs(self):
        code = GRSCode(BinaryField(285), 14, range(32))
        self.compare(code, bytes(code.encode(range(14))), bytearray(1 << (i % 8) for i in range(32)))
