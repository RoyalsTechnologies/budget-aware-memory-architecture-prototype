import unittest

from baham.integrations.indicators import compute_rsi, rsi_signal


class RsiTest(unittest.TestCase):
    def test_returns_none_without_enough_data(self):
        self.assertIsNone(compute_rsi([1.0, 2.0, 3.0], period=14))

    def test_all_gains_saturates_high(self):
        closes = [float(i) for i in range(1, 20)]
        rsi = compute_rsi(closes, period=14)
        self.assertEqual(rsi, 100.0)

    def test_all_losses_saturates_low(self):
        closes = [float(i) for i in range(20, 1, -1)]
        rsi = compute_rsi(closes, period=14)
        self.assertIsNotNone(rsi)
        self.assertLess(rsi, 1.0)

    def test_known_wilder_series(self):
        # Classic Wilder worked example (first 15 closes -> RSI ~ 70.53).
        closes = [
            44.34,
            44.09,
            44.15,
            43.61,
            44.33,
            44.83,
            45.10,
            45.42,
            45.84,
            46.08,
            45.89,
            46.03,
            45.61,
            46.28,
            46.28,
        ]
        rsi = compute_rsi(closes, period=14)
        self.assertIsNotNone(rsi)
        self.assertAlmostEqual(rsi, 70.53, delta=0.5)

    def test_signal_classification(self):
        self.assertEqual(rsi_signal(75.0), "overbought")
        self.assertEqual(rsi_signal(25.0), "oversold")
        self.assertEqual(rsi_signal(50.0), "neutral")


if __name__ == "__main__":
    unittest.main()
