# -*- coding: utf-8 -*-
"""The pure-Python distributions against SciPy (when installed) and against textbook values."""
import math
import unittest

import helpers                      # noqa: F401  (first: it puts the source of this checkout on the import path)

from expost import _dist

try:
    from scipy import special as sp
    from scipy import stats as ss
except Exception:                                      # pragma: no cover
    ss = sp = None
try:
    import mpmath
except Exception:                                      # pragma: no cover
    mpmath = None


def close(a, b, rel=1e-9, tol=1e-13):
    if math.isinf(a) or math.isinf(b):
        return a == b
    return abs(a - b) <= max(rel * max(abs(a), abs(b)), tol)


class TestKnownValues(unittest.TestCase):
    def test_t_quantiles(self):
        self.assertAlmostEqual(_dist.t_ppf(0.975, 4), 2.7764451052, places=8)
        self.assertAlmostEqual(_dist.t_ppf(0.975, 9), 2.2621571628, places=8)
        self.assertAlmostEqual(_dist.t_ppf(0.975, 1), 12.7062047362, places=7)
        self.assertAlmostEqual(_dist.t_ppf(0.95, 2), 2.9199855804, places=8)
        self.assertEqual(_dist.t_ppf(0.5, 7), 0.0)
        self.assertAlmostEqual(_dist.t_ppf(0.025, 4), -2.7764451052, places=8)

    def test_t_pvalues(self):
        self.assertAlmostEqual(_dist.t_two_sided(2.7764451052, 4), 0.05, places=9)
        self.assertAlmostEqual(_dist.t_sf(0.0, 3), 0.5, places=12)
        self.assertAlmostEqual(_dist.t_cdf(1.0, 1), 0.75, places=12)

    def test_cauchy_is_exact(self):
        # one degree of freedom is the Cauchy distribution, which has closed forms
        for t in [1e-8, 1e-3, 0.5, 3.0, 1e4]:
            self.assertAlmostEqual(_dist.t_sf(t, 1), 0.5 - math.atan(t) / math.pi, places=14)
            self.assertAlmostEqual(_dist.t_sf(-t, 1), 0.5 + math.atan(t) / math.pi, places=14)
        for q in [1e-10, 0.01, 0.3, 0.9, 1 - 1e-7]:
            self.assertAlmostEqual(_dist.t_cdf(_dist.t_ppf(q, 2), 2), q, places=13)

    def test_chi2_f_normal(self):
        self.assertAlmostEqual(_dist.chi2_sf(3.841458820694124, 1), 0.05, places=10)
        self.assertAlmostEqual(_dist.chi2_sf(5.991464547107979, 2), 0.05, places=10)
        self.assertAlmostEqual(_dist.f_sf(4.0, 1, 4), _dist.t_two_sided(2.0, 4), places=12)
        self.assertAlmostEqual(_dist.norm_ppf(0.975), 1.959963984540054, places=10)
        self.assertAlmostEqual(_dist.norm_sf(1.959963984540054), 0.025, places=12)

    def test_edges(self):
        self.assertTrue(math.isnan(_dist.t_sf(float('nan'), 3)))
        self.assertEqual(_dist.t_sf(float('inf'), 3), 0.0)
        self.assertEqual(_dist.t_ppf(1.0, 3), float('inf'))
        self.assertEqual(_dist.betainc(2, 3, 0.0), 0.0)
        self.assertEqual(_dist.betainc(2, 3, 1.0), 1.0)
        self.assertEqual(_dist.binom_cdf(-1, 5), 0.0)
        self.assertEqual(_dist.binom_cdf(5, 5), 1.0)
        self.assertAlmostEqual(_dist.binom_cdf(0, 5), 1 / 32.0)


@unittest.skipIf(mpmath is None, 'mpmath is not installed')
class TestAgainstMpmath(unittest.TestCase):
    """Arbitrary-precision reference, including very large degrees of freedom."""

    def test_t_sf_high_precision(self):
        mpmath.mp.dps = 40
        for df in [3, 30, 1000, 1e5, 2e6, 5e8]:
            for t in [1e-8, 0.3, 1.0, 2.0, 5.0, 12.0]:
                x = mpmath.mpf(df) / (mpmath.mpf(df) + mpmath.mpf(t) ** 2)
                want = float(mpmath.betainc(mpmath.mpf(df) / 2, mpmath.mpf(1) / 2, 0, x, regularized=True) / 2)
                self.assertTrue(close(_dist.t_sf(t, df), want, rel=2e-12), (t, df, _dist.t_sf(t, df), want))
                self.assertTrue(close(_dist.t_two_sided(t, df), 2 * want, rel=2e-12), (t, df))

    def test_incomplete_beta_large_arguments(self):
        mpmath.mp.dps = 40
        checked = 0
        for a, b, x in [(300.0, 4.0, 0.98), (2e4, 3e4, 0.4), (150.0, 150.0, 0.52), (5e4, 2.5, 0.9999), (40.0, 900.0, 0.05)]:
            try:
                want = float(mpmath.betainc(a, b, 0, mpmath.mpf(x), regularized=True))
            except mpmath.libmp.libhyper.NoConvergence:    # mpmath's own series gives up on some of these
                continue
            checked += 1
            self.assertTrue(close(_dist.betainc(a, b, x), want, rel=5e-10), (a, b, x, _dist.betainc(a, b, x), want))
        self.assertGreaterEqual(checked, 3)

    def test_f_with_one_numerator_df_is_t_squared(self):
        for d2 in [3, 40, 2e6]:
            for t in [0.2, 1.5, 4.0]:
                self.assertTrue(close(_dist.f_sf(t * t, 1, d2), _dist.t_two_sided(t, d2), rel=1e-12))


@unittest.skipIf(ss is None, 'SciPy is not installed')
class TestAgainstScipy(unittest.TestCase):
    DFS = [0.5, 1, 2, 2.5, 3, 4, 5, 7.5, 10, 29, 30, 100, 1000, 1e5, 2e6]
    TS = [-300, -50, -5, -1, -0.1, 0, 1e-8, 0.3, 1, 2, 2.776, 5, 10, 40, 300]

    def test_t_sf(self):
        for df in self.DFS:
            for t in self.TS:
                # next to t = 0 SciPy itself is only good to about 1e-8 (see test_cauchy_is_exact)
                tol = 1e-8 if abs(t) < 1e-6 else 1e-13
                self.assertTrue(close(_dist.t_sf(t, df), float(ss.t.sf(t, df)), tol=tol),
                                (t, df, _dist.t_sf(t, df), ss.t.sf(t, df)))
                self.assertTrue(close(_dist.t_two_sided(t, df), float(2 * ss.t.sf(abs(t), df)), tol=2 * tol), (t, df))

    def test_t_ppf(self):
        for df in [1, 2, 2.5, 3, 4, 9, 29, 120, 1e4]:
            for q in [1e-10, 1e-5, 0.001, 0.025, 0.2, 0.5, 0.8, 0.975, 0.999, 1 - 1e-9]:
                got, want = _dist.t_ppf(q, df), float(ss.t.ppf(q, df))
                self.assertTrue(close(got, want, rel=1e-8, tol=1e-10), (q, df, got, want))

    def test_chi2_sf(self):
        for df in [1, 2, 3, 5, 10, 49, 200]:
            for x in [1e-6, 0.1, 1, 3.84, 10, 50, 300, 1000]:
                self.assertTrue(close(_dist.chi2_sf(x, df), float(ss.chi2.sf(x, df))), (x, df))

    def test_f_sf(self):
        for d1 in [1, 2, 5, 9, 40]:
            for d2 in [1, 4, 12, 60, 500]:
                for f in [1e-3, 0.5, 1, 2.5, 4, 10, 100]:
                    self.assertTrue(close(_dist.f_sf(f, d1, d2), float(ss.f.sf(f, d1, d2))), (f, d1, d2))

    def test_incomplete_functions(self):
        for a in [0.5, 1, 2.5, 20, 500]:
            for b in [0.5, 1, 3, 40]:
                for x in [1e-6, 0.01, 0.3, 0.5, 0.9, 1 - 1e-6]:
                    self.assertTrue(close(_dist.betainc(a, b, x), float(sp.betainc(a, b, x))), (a, b, x))
        for a in [0.5, 1, 4.5, 30, 250]:
            for x in [1e-4, 0.5, 2, 10, 60, 400]:
                self.assertTrue(close(_dist.gammaincc(a, x), float(sp.gammaincc(a, x))), (a, x))

    def test_normal_and_binomial(self):
        for p in [1e-12, 1e-4, 0.01, 0.3, 0.5, 0.77, 0.999, 1 - 1e-10]:
            self.assertTrue(close(_dist.norm_ppf(p), float(ss.norm.ppf(p)), rel=1e-9, tol=1e-12), p)
        for z in [-8, -2, 0, 0.5, 3, 9]:
            self.assertTrue(close(_dist.norm_sf(z), float(ss.norm.sf(z))), z)
        for n in [1, 5, 12, 40]:
            for k in range(-1, n + 1):
                self.assertTrue(close(_dist.binom_cdf(k, n), float(ss.binom.cdf(k, n, 0.5))), (k, n))
                self.assertTrue(close(_dist.binom_cdf(k, n, 0.3), float(ss.binom.cdf(k, n, 0.3)), rel=1e-8), (k, n))


if __name__ == '__main__':
    unittest.main()
