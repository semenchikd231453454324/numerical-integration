import math
import unittest

import numpy as np

np.seterr(divide="ignore", invalid="ignore", over="ignore")

from integration import methods as m
from integration import problems as p


class NewtonCotes(unittest.TestCase):
    def test_exact_for_their_degree(self):
        line = lambda x: 3 - 2 * x
        cubic = lambda x: 1 + x - 2 * x ** 2 + 0.5 * x ** 3
        cubic_exact = 3 + 9 / 2 - 2 * 27 / 3 + 0.5 * 81 / 4
        self.assertAlmostEqual(m.midpoint(line, 0.0, 1.5, 3), 3 * 1.5 - 1.5 ** 2, places=13)
        self.assertAlmostEqual(m.trapezoid(line, 0.0, 1.5, 3), 3 * 1.5 - 1.5 ** 2, places=13)
        self.assertAlmostEqual(m.simpson(cubic, 0.0, 3.0, 4), cubic_exact, places=12)

    def test_left_rectangles_first_order(self):
        e1 = abs(m.left_rectangles(np.exp, 0.0, 1.0, 100) - (math.e - 1))
        e2 = abs(m.left_rectangles(np.exp, 0.0, 1.0, 200) - (math.e - 1))
        self.assertAlmostEqual(e1 / e2, 2.0, places=2)

    def test_simpson_equals_richardson_of_trapezoid(self):
        x, y = p.TABLE_X, p.TABLE_Y
        fine, coarse = m.trapezoid_table(x, y), m.trapezoid_table(x[::2], y[::2])
        self.assertAlmostEqual(m.richardson(fine, coarse, 2), m.simpson_table(x, y), places=14)
        self.assertAlmostEqual((coarse + 2 * m.midpoint_table(x, y)) / 3, m.simpson_table(x, y), places=14)

    def test_table_is_sinc(self):
        np.testing.assert_allclose(p.sinc(p.TABLE_X), p.TABLE_Y, atol=5e-7)


class Gauss(unittest.TestCase):
    def test_closed_form_nodes(self):
        known = {2: ([-1 / math.sqrt(3), 1 / math.sqrt(3)], [1, 1]),
                 3: ([-math.sqrt(0.6), 0, math.sqrt(0.6)], [5 / 9, 8 / 9, 5 / 9]),
                 4: ([-math.sqrt(3 / 7 + 2 / 7 * math.sqrt(1.2)), -math.sqrt(3 / 7 - 2 / 7 * math.sqrt(1.2)),
                      math.sqrt(3 / 7 - 2 / 7 * math.sqrt(1.2)), math.sqrt(3 / 7 + 2 / 7 * math.sqrt(1.2))],
                     [(18 - math.sqrt(30)) / 36, (18 + math.sqrt(30)) / 36,
                      (18 + math.sqrt(30)) / 36, (18 - math.sqrt(30)) / 36])}
        for n, (x, w) in known.items():
            nodes, weights = m.gauss_legendre(n)
            np.testing.assert_allclose(nodes, x, atol=1e-15)
            np.testing.assert_allclose(weights, w, atol=1e-15)

    def test_exact_for_degree_2n_minus_1(self):
        for n in range(1, 11):
            x, w = m.gauss_legendre(n)
            for k in range(2 * n):
                exact = 2 / (k + 1) if k % 2 == 0 else 0.0
                self.assertAlmostEqual(np.sum(w * x ** k), exact, places=13)

    def test_composite_on_interval(self):
        self.assertAlmostEqual(m.gauss(np.exp, 1.0, 3.0, 4, 7), math.exp(3) - math.e, places=12)


class References(unittest.TestCase):
    def test_series_match_quadrature(self):
        self.assertAlmostEqual(p.SINC_EXACT, m.gauss(p.sinc, 0.0, 2.0, 8, 8), places=14)
        self.assertAlmostEqual(p.SINGULAR_EXACT, m.gauss(p.cos_of_square, 0.0, 1.0, 8, 8), places=14)
        self.assertAlmostEqual(p.SINGULAR_EXACT, 2 + m.gauss(p.cos_over_sqrt_regular, 0.0, 1.0, 8, 4000), places=9)

    def test_region_exact(self):
        x = np.linspace(-3, 1, 200001)
        inner = x * (3 - 2 * x - x * x) - ((2 - x * x) ** 2 - (2 * x - 1) ** 2) / 2
        self.assertAlmostEqual(m.simpson_table(x, inner), p.REGION_EXACT, places=10)


class Filon(unittest.TestCase):
    def test_coefficients_continuous(self):
        below = m.filon_coefficients(0.05 - 1e-12)
        above = m.filon_coefficients(0.05 + 1e-12)
        np.testing.assert_allclose(below, above, rtol=1e-9)

    def test_exact_for_quadratic(self):
        f = lambda x: 1 + 2 * x - 3 * x * x
        reference = m.gauss(lambda x: f(x) * np.sin(37 * x), 0.0, 2.0, 10, 400)
        for n in (2, 6, 40):
            self.assertAlmostEqual(m.filon_sin(f, 0.0, 2.0, 37, n), reference, places=13)

    def test_matches_oscillating_reference(self):
        self.assertAlmostEqual(m.filon_sin(p.envelope, 0.0, 1.0, p.OMEGA, 4096), p.OSCILLATING_REFERENCE, places=13)


class MonteCarlo(unittest.TestCase):
    def test_error_within_four_sigma(self):
        rng = np.random.default_rng(7)
        value, sigma = m.monte_carlo(p.sinc, [(0.0, 2.0)], 200_000, rng)
        self.assertLess(abs(value - p.SINC_EXACT), 4 * sigma)
        value, sigma = m.monte_carlo(p.region_integrand, p.REGION_BOX, 200_000, rng, p.region_inside)
        self.assertLess(abs(value - p.REGION_EXACT), 4 * sigma)


if __name__ == "__main__":
    unittest.main()
