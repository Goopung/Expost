# -*- coding: utf-8 -*-
"""Statistics: hand-checked values, properties, and agreement with SciPy when it is installed."""
import math
import unittest
import warnings

import helpers                      # noqa: F401  (first: it puts the source of this checkout on the import path)

import numpy as np

from expost import stats as st

try:
    from scipy import stats as ss
except Exception:                                      # pragma: no cover
    ss = None


def close(a, b, rel=1e-8, tol=1e-12):
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    return abs(a - b) <= max(rel * max(abs(a), abs(b)), tol)


def samples(seed, n1, n2=None, shift=0.4, ties=False):
    rng = np.random.default_rng(seed)
    a = rng.normal(0.0, 1.0, n1)
    b = rng.normal(shift, 1.3, n1 if n2 is None else n2)
    if ties:
        a, b = np.round(a, 0), np.round(b, 0)
    return a, b


class TestDescriptive(unittest.TestCase):
    def test_sample_std_not_population(self):
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        m, s = st.mean_std(x)
        self.assertEqual(m, 3.0)
        self.assertAlmostEqual(s, math.sqrt(2.5))          # ddof=1; numpy's default would give sqrt(2.0)
        self.assertAlmostEqual(st.sem(x), math.sqrt(2.5 / 5))

    def test_mean_ci(self):
        m, lo, hi = st.mean_ci([1.0, 2.0, 3.0, 4.0, 5.0])
        h = 2.7764451052 * math.sqrt(2.5 / 5)
        self.assertAlmostEqual(lo, 3.0 - h, places=8)
        self.assertAlmostEqual(hi, 3.0 + h, places=8)

    def test_describe_handles_nan_and_small_n(self):
        s = st.describe([1.0, float('nan'), 3.0])
        self.assertEqual(s.n, 2)
        self.assertEqual(s.mean, 2.0)
        one = st.describe([4.2])
        self.assertEqual(one.n, 1)
        self.assertTrue(math.isnan(one.std) and math.isnan(one.ci_low))
        self.assertEqual(st.describe([]).n, 0)
        with self.assertRaises(ValueError):
            st.describe([1.0, float('inf')])

    def test_iqm_and_ranks(self):
        self.assertEqual(st.iqm([1, 2, 3, 4, 5, 6, 7, 100]), 4.5)
        np.testing.assert_allclose(st.rankdata([10, 20, 20, 5]), [2.0, 3.5, 3.5, 1.0])


class TestTTests(unittest.TestCase):
    def test_paired_by_hand(self):
        a = [5.1, 4.9, 5.6, 5.0, 5.4]
        b = [4.6, 4.7, 5.0, 4.8, 4.9]
        res = st.ttest_paired(a, b)
        d = np.array(a) - np.array(b)
        t = d.mean() / (d.std(ddof=1) / math.sqrt(5))
        self.assertAlmostEqual(res.statistic, t, places=12)
        self.assertEqual(res.df, 4)
        self.assertAlmostEqual(res.estimate, d.mean(), places=12)
        self.assertAlmostEqual(res.effect, d.mean() / d.std(ddof=1), places=12)
        stat, p = res                                     # unpacks like SciPy
        self.assertEqual((stat, p), (res.statistic, res.pvalue))
        self.assertTrue(res.ci[0] < res.estimate < res.ci[1])

    def test_alternatives_are_consistent(self):
        a, b = samples(1, 8)
        two = st.ttest_paired(a, b).pvalue
        gr = st.ttest_paired(a, b, alternative='greater').pvalue
        le = st.ttest_paired(a, b, alternative='less').pvalue
        self.assertAlmostEqual(gr + le, 1.0, places=12)
        self.assertAlmostEqual(two, 2 * min(gr, le), places=12)
        with self.assertRaises(ValueError):
            st.ttest_paired(a, b, alternative='bigger')

    def test_degenerate_cases(self):
        same = st.ttest_paired([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
        self.assertEqual(same.pvalue, 1.0)
        self.assertTrue(same.notes)
        const = st.ttest_paired([2.0, 3.0, 4.0], [1.0, 2.0, 3.0])
        self.assertEqual(const.pvalue, 0.0)
        self.assertTrue(math.isinf(const.statistic) and const.notes)
        one = st.ttest_paired([1.0], [2.0])
        self.assertTrue(math.isnan(one.pvalue) and one.notes)
        with self.assertRaises(ValueError):
            st.ttest_paired([1.0, 2.0], [1.0, 2.0, 3.0])

    def test_nan_pairs_are_dropped_together(self):
        a = [1.0, 2.0, float('nan'), 4.0, 6.0]
        b = [0.5, 2.5, 3.0, float('nan'), 4.0]
        res = st.ttest_paired(a, b)
        self.assertEqual(res.n, (3, 3))

    def test_from_stats_matches_raw(self):
        a, b = samples(3, 6, 9)
        raw = st.ttest_welch(a, b)
        summ = st.ttest_from_stats(a.mean(), a.std(ddof=1), 6, b.mean(), b.std(ddof=1), 9)
        self.assertAlmostEqual(raw.statistic, summ.statistic, places=10)
        self.assertAlmostEqual(raw.pvalue, summ.pvalue, places=10)


class TestRankAndPermutation(unittest.TestCase):
    def test_five_seeds_cannot_reach_005(self):
        a = [1.0, 2.0, 3.0, 4.0, 5.0]
        b = [0.0, 0.5, 1.1, 1.9, 2.2]                      # a beats b on every seed
        w = st.wilcoxon(a, b)
        self.assertAlmostEqual(w.pvalue, 0.0625)
        self.assertTrue(any('0.0625' in n for n in w.notes))
        self.assertAlmostEqual(st.sign_test(a, b).pvalue, 0.0625)
        self.assertAlmostEqual(st.permutation_test(a, b, paired=True).pvalue, 0.0625)
        self.assertAlmostEqual(st.min_pvalue('wilcoxon', 5), 0.0625)
        self.assertAlmostEqual(st.min_pvalue('mannwhitney', 5, 5), 2 / 252.0)
        self.assertLess(st.ttest_paired(a, b).pvalue, 0.05)

    def test_wilcoxon_zeros(self):
        res = st.wilcoxon([1, 2, 3, 4], [1, 2, 3, 4])
        self.assertEqual(res.pvalue, 1.0)
        res = st.wilcoxon([1.0, 2.0, 3.5, 4.0, 6.0], [1.0, 1.0, 3.0, 5.5, 3.0])
        self.assertEqual(res.extra['n_zero'], 1)
        self.assertEqual(res.extra['n_used'], 4)

    def test_permutation_exact_matches_enumeration(self):
        a = np.array([3.1, 2.2, 4.0])
        b = np.array([1.0, 2.5, 1.7, 0.4])
        res = st.permutation_test(a, b)
        pooled = np.concatenate([a, b])
        import itertools
        obs = a.mean() - b.mean()
        diffs = []
        for idx in itertools.combinations(range(7), 3):
            m = np.zeros(7, bool)
            m[list(idx)] = True
            diffs.append(pooled[m].mean() - pooled[~m].mean())
        diffs = np.array(diffs)
        want = min(1.0, 2 * min(np.mean(diffs >= obs - 1e-12), np.mean(diffs <= obs + 1e-12)))
        self.assertAlmostEqual(res.pvalue, want, places=12)
        self.assertAlmostEqual(st.permutation_test(a, b, alternative='greater').pvalue, np.mean(diffs >= obs - 1e-12))
        self.assertIn('exact', res.method)

    def test_permutation_monte_carlo_is_reproducible(self):
        a, b = samples(5, 40, 35)
        p1 = st.permutation_test(a, b, n_resamples=999, seed=3).pvalue
        p2 = st.permutation_test(a, b, n_resamples=999, seed=3).pvalue
        self.assertEqual(p1, p2)
        self.assertTrue(0 < p1 <= 1)
        med = st.permutation_test(a, b, statistic='median', n_resamples=199).pvalue
        self.assertTrue(0 < med <= 1)


class TestCorrectionsAndEffects(unittest.TestCase):
    def test_holm_by_hand(self):
        np.testing.assert_allclose(st.adjust_pvalues([0.01, 0.04, 0.03, 0.005], 'holm'), [0.03, 0.06, 0.06, 0.02])

    def test_other_corrections(self):
        p = [0.01, 0.04, 0.03, 0.005]
        np.testing.assert_allclose(st.adjust_pvalues(p, 'bonferroni'), [0.04, 0.16, 0.12, 0.02])
        np.testing.assert_allclose(st.adjust_pvalues(p, 'bh'), [0.02, 0.04, 0.04, 0.02])
        np.testing.assert_allclose(st.adjust_pvalues(p, 'hochberg'), [0.03, 0.04, 0.04, 0.02])
        np.testing.assert_allclose(st.adjust_pvalues(p, 'none'), p)
        self.assertTrue((st.adjust_pvalues([0.5, 0.9], 'bonferroni') <= 1.0).all())
        out = st.adjust_pvalues([0.01, float('nan'), 0.02], 'holm')
        self.assertTrue(math.isnan(out[1]))
        np.testing.assert_allclose(out[[0, 2]], [0.02, 0.02])
        for method in ('holm', 'hochberg', 'bh', 'by', 'sidak'):
            adj = st.adjust_pvalues(p, method)
            self.assertTrue((adj >= np.array(p) - 1e-15).all(), method)
        with self.assertRaises(ValueError):
            st.adjust_pvalues(p, 'magic')

    def test_effect_sizes(self):
        a = [2.0, 4.0, 6.0, 8.0]
        b = [1.0, 2.0, 3.0, 4.0]
        sp = math.sqrt((np.var(a, ddof=1) * 3 + np.var(b, ddof=1) * 3) / 6)
        self.assertAlmostEqual(st.cohens_d(a, b), (5.0 - 2.5) / sp)
        self.assertAlmostEqual(st.hedges_g(a, b), st.cohens_d(a, b) * (1 - 3 / (4 * 6 - 1)))
        d = np.array(a) - np.array(b)
        self.assertAlmostEqual(st.cohens_d(a, b, paired=True), d.mean() / d.std(ddof=1))
        self.assertEqual(st.cliffs_delta([5, 6, 7], [1, 2, 3]), 1.0)
        self.assertEqual(st.prob_superiority([1, 2, 3], [1, 2, 3]), 0.5)

    def test_marks(self):
        self.assertEqual(st.significance_marks(0.2), '')
        self.assertEqual(st.significance_marks(0.03), '*')
        self.assertEqual(st.significance_marks(0.003), '**')
        self.assertEqual(st.significance_marks(0.0003), '***')
        self.assertEqual(st.significance_marks(float('nan')), '')


class TestRanksAcrossDatasets(unittest.TestCase):
    def test_nemenyi_matches_demsar(self):
        # Demsar (2006), Section 3.2.2: four classifiers on 14 data sets, alpha = 0.05 -> CD = 1.25
        self.assertAlmostEqual(st.nemenyi_cd(4, 14, 0.05), 1.25, places=2)
        self.assertAlmostEqual(st.nemenyi_q(10, 0.05), 3.164, places=3)
        self.assertAlmostEqual(st.nemenyi_q(5, 0.10), 2.459, places=3)

    def test_rank_matrix_and_cliques(self):
        m = [[0.9, 0.8, 0.7], [0.6, 0.6, 0.5]]
        np.testing.assert_allclose(st.rank_matrix(m, higher_is_better=True), [[1, 2, 3], [1.5, 1.5, 3]])
        np.testing.assert_allclose(st.rank_matrix(m, higher_is_better=False), [[3, 2, 1], [2.5, 2.5, 1]])
        self.assertEqual(st.cd_cliques([1.0, 1.4, 2.6, 2.9, 4.5], 0.5), [[0, 1], [2, 3]])
        self.assertEqual(st.cd_cliques([1.0, 2.0, 3.0], 0.5), [])
        self.assertEqual(st.cd_cliques([3.0, 1.0, 2.0], 5.0), [[1, 2, 0]])

    def test_choose_test(self):
        self.assertEqual(st.choose_test(5, paired=True)[0], 'paired-t')
        self.assertEqual(st.choose_test(5, 7)[0], 'welch')
        self.assertIsNone(st.choose_test(1, paired=True)[0])


class TestBootstrapAndCorrelation(unittest.TestCase):
    def test_bootstrap_reproducible_and_sensible(self):
        rng = np.random.default_rng(0)
        x = rng.normal(10, 2, 60)
        a = st.bootstrap_ci(x, n_resamples=2000)
        b = st.bootstrap_ci(x, n_resamples=2000)
        self.assertEqual((a.low, a.high), (b.low, b.high))
        m, lo, hi = st.mean_ci(x)
        self.assertLess(abs(a.low - lo), 0.25)
        self.assertLess(abs(a.high - hi), 0.25)
        low, high = a
        self.assertTrue(low < a.estimate < high)
        for method in ('basic', 'bca'):
            iv = st.bootstrap_ci(x, stat=np.median, n_resamples=1500, method=method)
            self.assertTrue(iv.low < iv.high)

    def test_bootstrap_two_samples(self):
        a, b = samples(8, 30)
        iv = st.bootstrap_ci(a, b, stat=lambda u, v: u.mean() - v.mean(), paired=True, n_resamples=800)
        self.assertTrue(iv.low < iv.estimate < iv.high)
        iv = st.bootstrap_ci(a, b[:20], stat=lambda u, v: u.mean() - v.mean(), n_resamples=800)
        self.assertTrue(iv.low < iv.estimate < iv.high)

    def test_perfect_and_constant_correlation(self):
        x = [1, 2, 3, 4, 5]
        self.assertAlmostEqual(st.spearmanr(x, [2, 4, 5, 9, 20]).r, 1.0)
        self.assertAlmostEqual(st.pearsonr(x, [-1, -2, -3, -4, -5]).r, -1.0)
        self.assertTrue(math.isnan(st.pearsonr(x, [3, 3, 3, 3, 3]).r))
        r = st.spearmanr(x, [2, 1, 4, 3, 5], ci='bootstrap', n_resamples=300)
        self.assertTrue(r.ci[0] <= r.r <= r.ci[1])

    def test_partial_correlation_removes_confounder(self):
        rng = np.random.default_rng(4)
        z = rng.normal(size=300)
        x = z + 0.3 * rng.normal(size=300)
        y = z + 0.3 * rng.normal(size=300)
        self.assertGreater(st.spearmanr(x, y).r, 0.8)
        self.assertLess(abs(st.partial_corr(x, y, z).r), 0.15)
        self.assertLess(abs(st.partial_corr(x, y, [z], method='pearson').r), 0.15)


@unittest.skipIf(ss is None, 'SciPy is not installed')
class TestAgainstScipy(unittest.TestCase):
    ALTS = ('two-sided', 'greater', 'less')

    def test_ttests(self):
        for seed, (n1, n2) in enumerate([(3, 3), (5, 5), (5, 9), (12, 7), (40, 40)]):
            a, b = samples(seed, n1, n2)
            for alt in self.ALTS:
                for eq in (False, True):
                    mine = st.ttest_ind(a, b, equal_var=eq, alternative=alt)
                    ref = ss.ttest_ind(a, b, equal_var=eq, alternative=alt)
                    self.assertTrue(close(mine.statistic, float(ref.statistic)))
                    self.assertTrue(close(mine.pvalue, float(ref.pvalue)), (n1, n2, alt, eq))
                    self.assertTrue(close(float(mine.df), float(ref.df)))
                if n1 == n2:
                    mine = st.ttest_paired(a, b, alternative=alt)
                    ref = ss.ttest_rel(a, b, alternative=alt)
                    self.assertTrue(close(mine.statistic, float(ref.statistic)))
                    self.assertTrue(close(mine.pvalue, float(ref.pvalue)))
                mine = st.ttest_1samp(a, 0.2, alternative=alt)
                ref = ss.ttest_1samp(a, 0.2, alternative=alt)
                self.assertTrue(close(mine.pvalue, float(ref.pvalue)))
            ci = ss.ttest_ind(a, b, equal_var=False).confidence_interval(0.95)
            mine = st.ttest_welch(a, b)
            self.assertTrue(close(mine.ci[0], float(ci.low)) and close(mine.ci[1], float(ci.high)))
            if n1 == n2:
                ci = ss.ttest_rel(a, b).confidence_interval(0.9)
                mine = st.ttest_paired(a, b, level=0.9)
                self.assertTrue(close(mine.ci[0], float(ci.low)) and close(mine.ci[1], float(ci.high)))
        ref = ss.ttest_ind_from_stats(1.0, 0.5, 5, 1.4, 0.9, 8, equal_var=False)
        mine = st.ttest_from_stats(1.0, 0.5, 5, 1.4, 0.9, 8)
        self.assertTrue(close(mine.pvalue, float(ref.pvalue)))

    def test_wilcoxon_exact_and_asymptotic(self):
        for seed, n in enumerate([4, 5, 6, 9, 15, 25]):
            a, b = samples(100 + seed, n)
            for alt in self.ALTS:
                mine = st.wilcoxon(a, b, alternative=alt, method='exact')
                ref = ss.wilcoxon(a, b, alternative=alt, method='exact')
                self.assertTrue(close(mine.pvalue, float(ref.pvalue)), (n, alt, mine.pvalue, ref.pvalue))
                self.assertTrue(close(mine.statistic, float(ref.statistic)))
        for seed, n in enumerate([12, 30, 80]):
            for ties in (False, True):
                a, b = samples(200 + seed, n, ties=ties)
                for alt in self.ALTS:
                    for cc in (False, True):
                        for zm in ('wilcox', 'pratt'):
                            mine = st.wilcoxon(a, b, alternative=alt, method='asymptotic', correction=cc, zero_method=zm)
                            with warnings.catch_warnings():
                                warnings.simplefilter('ignore')
                                ref = ss.wilcoxon(a, b, alternative=alt, method='asymptotic', correction=cc, zero_method=zm)
                            self.assertTrue(close(mine.pvalue, float(ref.pvalue)), (n, ties, alt, cc, zm, mine.pvalue, ref.pvalue))

    def test_mannwhitney(self):
        for seed, (n1, n2) in enumerate([(3, 4), (5, 5), (8, 6), (12, 20)]):
            a, b = samples(300 + seed, n1, n2)
            for alt in self.ALTS:
                mine = st.mannwhitney(a, b, alternative=alt, method='exact')
                ref = ss.mannwhitneyu(a, b, alternative=alt, method='exact')
                self.assertTrue(close(mine.pvalue, float(ref.pvalue)), (n1, n2, alt, mine.pvalue, ref.pvalue))
                self.assertTrue(close(mine.statistic, float(ref.statistic)))
        for seed, (n1, n2) in enumerate([(9, 9), (25, 40)]):
            for ties in (False, True):
                a, b = samples(400 + seed, n1, n2, ties=ties)
                for alt in self.ALTS:
                    for cc in (True, False):
                        mine = st.mannwhitney(a, b, alternative=alt, method='asymptotic', continuity=cc)
                        ref = ss.mannwhitneyu(a, b, alternative=alt, method='asymptotic', use_continuity=cc)
                        self.assertTrue(close(mine.pvalue, float(ref.pvalue)), (n1, n2, ties, alt, cc))

    def test_sign_test_and_permutation(self):
        a, b = samples(7, 11)
        d = a - b
        ref = ss.binomtest(int((d > 0).sum()), int((d != 0).sum()), 0.5)
        self.assertTrue(close(st.sign_test(a, b).pvalue, float(ref.pvalue)))
        a, b = samples(9, 6)
        ref = ss.permutation_test((a, b), lambda x, y: np.mean(x - y), permutation_type='samples', n_resamples=10 ** 6)
        self.assertTrue(close(st.permutation_test(a, b, paired=True).pvalue, float(ref.pvalue)))
        a, b = samples(10, 5, 6)
        ref = ss.permutation_test((a, b), lambda x, y: np.mean(x) - np.mean(y), permutation_type='independent',
                                  n_resamples=10 ** 6)
        self.assertTrue(close(st.permutation_test(a, b).pvalue, float(ref.pvalue)))

    def test_k_sample_tests(self):
        rng = np.random.default_rng(11)
        groups = [rng.normal(m, 1, n) for m, n in ((0, 6), (0.5, 9), (1.2, 7))]
        f = st.anova_oneway(*groups)
        ref = ss.f_oneway(*groups)
        self.assertTrue(close(f.statistic, float(ref.statistic)) and close(f.pvalue, float(ref.pvalue)))
        for g in (groups, [np.round(x) for x in groups]):
            h = st.kruskal(*g)
            ref = ss.kruskal(*g)
            self.assertTrue(close(h.statistic, float(ref.statistic)) and close(h.pvalue, float(ref.pvalue)))

    def test_friedman(self):
        rng = np.random.default_rng(12)
        for ties in (False, True):
            m = rng.normal(size=(9, 4)) + np.array([0.0, 0.3, 0.9, 1.5])
            if ties:
                m = np.round(m, 0)
            res = st.friedman(m)
            ref = ss.friedmanchisquare(*m.T)
            self.assertTrue(close(res.statistic, float(ref.statistic)), (res.statistic, ref.statistic))
            self.assertTrue(close(res.pvalue, float(ref.pvalue)))
            self.assertAlmostEqual(float(res.mean_ranks.sum()), 4 * 5 / 2.0)

    def test_nemenyi_table_against_studentized_range(self):
        for alpha in (0.10, 0.05, 0.01):
            for k in (2, 3, 7, 20, 50):
                want = float(ss.studentized_range.ppf(1 - alpha, k, np.inf) / math.sqrt(2))
                self.assertAlmostEqual(st.nemenyi_q(k, alpha), want, places=3)
        self.assertAlmostEqual(st.nemenyi_q(4, 0.2), float(ss.studentized_range.ppf(0.8, 4, np.inf) / math.sqrt(2)), places=6)

    def test_correlations(self):
        rng = np.random.default_rng(13)
        for n in (5, 12, 60):
            for ties in (False, True):
                x = rng.normal(size=n)
                y = 0.5 * x + rng.normal(size=n)
                if ties:
                    x, y = np.round(x, 0), np.round(y, 0)
                r = st.pearsonr(x, y)
                ref = ss.pearsonr(x, y)
                self.assertTrue(close(r.r, float(ref.statistic)) and close(r.pvalue, float(ref.pvalue)))
                ci = ref.confidence_interval(0.95)
                if n > 3:
                    self.assertTrue(close(r.ci[0], float(ci.low)) and close(r.ci[1], float(ci.high)))
                s = st.spearmanr(x, y)
                ref = ss.spearmanr(x, y)
                self.assertTrue(close(s.r, float(ref.statistic)) and close(s.pvalue, float(ref.pvalue)), (n, ties))
                k = st.kendalltau(x, y)
                ref = ss.kendalltau(x, y, method='asymptotic')
                self.assertTrue(close(k.r, float(ref.statistic)) and close(k.pvalue, float(ref.pvalue)), (n, ties))

    def test_misc(self):
        rng = np.random.default_rng(14)
        x = rng.normal(size=23)
        self.assertTrue(close(st.trim_mean(x, 0.1), float(ss.trim_mean(x, 0.1))))
        self.assertTrue(close(st.iqm(x), float(ss.trim_mean(x, 0.25))))
        y = np.round(rng.normal(size=40), 1)
        np.testing.assert_allclose(st.rankdata(y), ss.rankdata(y))
        p = rng.uniform(size=15) ** 2
        np.testing.assert_allclose(st.adjust_pvalues(p, 'bh'), ss.false_discovery_control(p, method='bh'))
        np.testing.assert_allclose(st.adjust_pvalues(p, 'by'), ss.false_discovery_control(p, method='by'))
        self.assertTrue(close(st.shapiro(x).pvalue, float(ss.shapiro(x).pvalue)))
        ref = ss.bootstrap((x,), np.mean, n_resamples=4000, method='BCa', random_state=np.random.default_rng(1))
        mine = st.bootstrap_ci(x, n_resamples=4000, method='bca')
        width = float(ref.confidence_interval.high - ref.confidence_interval.low)
        self.assertLess(abs(mine.low - float(ref.confidence_interval.low)), 0.1 * width)
        self.assertLess(abs(mine.high - float(ref.confidence_interval.high)), 0.1 * width)


if __name__ == '__main__':
    unittest.main()
