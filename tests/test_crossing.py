import unittest
from crossing import CrossingCounter, signed_side


class CrossingTests(unittest.TestCase):
    def test_signed_sides(self):
        self.assertEqual(signed_side((5, -5), (0, 0), (10, 0)), -1)
        self.assertEqual(signed_side((5, 5), (0, 0), (10, 0)), 1)
        self.assertEqual(signed_side((5, 0), (0, 0), (10, 0)), 0)

    def test_one_direction_once(self):
        count = CrossingCounter((0, 0), (10, 0))
        self.assertFalse(count.update(1, (5, -5)))
        self.assertFalse(count.update(1, (5, 0)))
        self.assertTrue(count.update(1, (5, 5)))
        self.assertFalse(count.update(1, (5, -5)))
        self.assertFalse(count.update(1, (5, 5)))
        self.assertEqual(count.counted_ids, {1})

    def test_initial_and_reverse(self):
        count = CrossingCounter((0, 0), (10, 0))
        self.assertFalse(count.update(2, (5, 5)))
        self.assertFalse(count.update(2, (5, -5)))
        self.assertTrue(count.update(2, (5, 5)))

    def test_independent_ids(self):
        count = CrossingCounter((0, 0), (10, 0))
        for track_id in [1, 2]:
            self.assertFalse(count.update(track_id, (5, -5)))
            self.assertTrue(count.update(track_id, (5, 5)))
        self.assertEqual(count.counted_ids, {1, 2})

    def test_pixel_tolerance(self):
        self.assertEqual(signed_side((50, 2), (0, 0), (100, 0), 3, True), 0)
        self.assertEqual(signed_side((50, 4), (0, 0), (100, 0), 3, True), 1)

    def test_invalid_line(self):
        with self.assertRaises(ValueError):
            signed_side((0, 0), (1, 1), (1, 1))


if __name__ == "__main__":
    unittest.main()
