import unittest

from kv_cache_calculator import calculate_kv_cache


class KVCacheTest(unittest.TestCase):
    def test_baseline(self):
        self.assertEqual(calculate_kv_cache(32, 1, 8192, 8, 128, 2), 2**30)

    def test_parameter_scaling(self):
        for args, expected in [
            ((32, 8, 8192, 8, 128, 2), 8 * 2**30),
            ((32, 1, 16384, 8, 128, 2), 2 * 2**30),
            ((32, 1, 8192, 32, 128, 2), 4 * 2**30),
            ((32, 1, 8192, 8, 128, 1), 2**29),
        ]:
            with self.subTest(args=args):
                self.assertEqual(calculate_kv_cache(*args), expected)

    def test_invalid_parameters(self):
        for invalid in (0, -1, 1.5, True):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    calculate_kv_cache(32, 1, invalid, 8, 128, 2)


if __name__ == "__main__":
    unittest.main()
