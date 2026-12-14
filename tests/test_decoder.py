import itertools
import random
import unittest

from frobeniusrs import BinaryField, GRSCode, decode, select_depth


def compatible(code, masks, received, words):
    known = [value & ~mask for value, mask in zip(received, masks)]
    return {
        word for word in words
        if all(value & ~mask == target for value, mask, target in zip(word, masks, known))
    }


class DecoderTests(unittest.TestCase):
    def test_exhaustive_with_distinct_bases(self):
        code = GRSCode(
            BinaryField(0b111), 2, [3, 0, 2],
            [2, 3, 1], [(3, 2), (2, 1), (1, 3)],
        )
        # GF(4) lookup for x*x and x*x^2, independent of library arithmetic.
        multiply = ((0, 0, 0, 0), (0, 1, 2, 3), (0, 2, 3, 1), (0, 3, 1, 2))
        words = set()
        for a, b in itertools.product(range(4), repeat=2):
            packed = []
            for x, c, (u, v) in zip(code.nodes, code.multipliers, code.bases):
                value = multiply[c][a ^ multiply[b][x]]
                packed.append((0, u, v, u ^ v).index(value))
            expected = tuple(packed)
            self.assertEqual(code.encode([a, b]), expected)
            words.add(expected)

        for masks in itertools.product(range(4), repeat=3):
            choices = [[value for value in range(4) if not value & mask] for mask in masks]
            for received in itertools.product(*choices):
                with self.subTest(masks=masks, received=received):
                    expected = compatible(code, masks, received, words)
                    # Deliberately send ones at erased positions as placeholders.
                    filled = tuple(value | mask for value, mask in zip(received, masks))
                    result = decode(code, filled, masks)
                    if expected:
                        self.assertIn(result.recovered_word, expected)
                        self.assertEqual(1 << result.dimension, len(expected))
                    else:
                        self.assertEqual(result.status, "inconsistent")
                        self.assertIsNone(result.recovered_word)

    def test_random_masks_and_full_rate(self):
        rng = random.Random(27273)
        field = BinaryField(0b1011)
        for k in (1, 3, 5):
            code = GRSCode(field, k, [7, 0, 4, 6, 1], [1, 3, 5, 6, 2])
            words = {code.encode(message) for message in itertools.product(range(8), repeat=k)}
            for trial in range(36):
                masks = tuple(rng.randrange(8) for _ in range(5))
                received = (
                    code.encode([rng.randrange(8) for _ in range(k)])
                    if trial % 2 else tuple(rng.randrange(8) for _ in range(5))
                )
                expected = compatible(code, masks, received, words)
                result = decode(code, received, masks)
                self.assertEqual(0 if result.dimension is None else 1 << result.dimension,
                                 len(expected))
                if expected:
                    self.assertIn(result.recovered_word, expected)

    def test_depth_counterexample(self):
        selection = select_depth(GRSCode(BinaryField(37), 26, range(32)), [1] * 32)
        self.assertEqual(selection.checked_depths, (3, 4))
        self.assertEqual((selection.depth, selection.field_nullity, selection.size_proxy),
                         (4, 18, 18))

    def test_degree_one_and_validation(self):
        code = GRSCode(BinaryField(0b11), 1, [0, 1])
        result = decode(code, [0, 1], [1, 0])
        self.assertEqual(result.recovered_word, (1, 1))
        self.assertEqual(result.dimension, 0)
        self.assertEqual(decode(code, [0, 1], [1, 1]).dimension, 1)
        with self.assertRaisesRegex(ValueError, "irreducible"):
            BinaryField(0b101)
        with self.assertRaisesRegex(ValueError, "independent"):
            GRSCode(BinaryField(0b111), 1, [0], bases=[(1, 1)])
        with self.assertRaisesRegex(ValueError, "one erasure mask"):
            decode(code, [0, 1], [0])


if __name__ == "__main__":
    unittest.main()
