# -*- coding: utf-8 -*-
"""Statistics for experiment results.

Everything works on plain sequences or NumPy arrays and needs only NumPy. Conventions, chosen so that the
numbers can go straight into a paper:

* Standard deviations are *sample* standard deviations (``ddof=1``). ``numpy.std`` defaults to ``ddof=0``,
  which understates the spread of five seeds by about 11%.
* ``NaN`` is a missing value and is dropped (pairwise for paired tests). Infinite values raise an error.
* A difference is always ``a - b``; ``alternative="greater"`` means that ``a`` tends to be larger than ``b``.
* Resampling methods take ``seed=0`` by default, so a table comes out the same every time it is built.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import _dist

__all__ = [
    'Summary', 'TestResult', 'CorrResult', 'Interval', 'FriedmanResult',
    'describe', 'mean_std', 'sem', 'mean_ci', 'trim_mean', 'iqm', 'rankdata',
    'ttest_paired', 'ttest_ind', 'ttest_welch', 'ttest_1samp', 'ttest_from_stats',
    'wilcoxon', 'mannwhitney', 'sign_test', 'permutation_test', 'anova_oneway', 'kruskal', 'shapiro',
    'bootstrap_ci', 'adjust_pvalues', 'significance_marks',
    'cohens_d', 'hedges_g', 'cliffs_delta', 'prob_superiority',
    'pearsonr', 'spearmanr', 'kendalltau', 'partial_corr', 'corr',
    'rank_matrix', 'friedman', 'nemenyi_q', 'nemenyi_cd', 'cd_cliques', 'choose_test', 'min_pvalue',
]

NAN = float('nan')
_ALTERNATIVES = ('two-sided', 'greater', 'less')


# ================================================================================================ helpers
def _clean(x, name='sample'):
    a = np.asarray(x, dtype=float).ravel()
    a = a[~np.isnan(a)]
    if np.isinf(a).any():
        raise ValueError('%s contains infinite values' % name)
    return a


def _clean_pair(a, b):
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if a.shape != b.shape:
        raise ValueError('paired samples must have the same length (got %d and %d)' % (a.size, b.size))
    keep = ~(np.isnan(a) | np.isnan(b))
    a, b = a[keep], b[keep]
    if np.isinf(a).any() or np.isinf(b).any():
        raise ValueError('samples contain infinite values')
    return a, b


def _check_alt(alternative):
    if alternative not in _ALTERNATIVES:
        raise ValueError("alternative must be one of %s, got %r" % (', '.join(_ALTERNATIVES), alternative))


def _t_pvalue(t, df, alternative):
    if math.isnan(t):
        return NAN
    if alternative == 'two-sided':
        return _dist.t_two_sided(t, df)
    return _dist.t_sf(t, df) if alternative == 'greater' else _dist.t_cdf(t, df)


def _z_pvalue(z, alternative):
    if math.isnan(z):
        return NAN
    if alternative == 'two-sided':
        return min(1.0, 2.0 * _dist.norm_sf(abs(z)))
    return _dist.norm_sf(z) if alternative == 'greater' else _dist.norm_cdf(z)


def rankdata(x):
    """Ranks starting at 1, ties receive their average rank."""
    x = np.asarray(x, dtype=float).ravel()
    n = x.size
    if n == 0:
        return np.empty(0)
    order = np.argsort(x, kind='mergesort')
    xs = x[order]
    first = np.r_[True, xs[1:] != xs[:-1]]
    dense = first.cumsum()
    bounds = np.r_[np.nonzero(first)[0], n]
    avg = 0.5 * (bounds[dense] + bounds[dense - 1] + 1)
    ranks = np.empty(n)
    ranks[order] = avg
    return ranks


def _tie_term(values):
    """sum(t^3 - t) over groups of tied values."""
    _, counts = np.unique(values, return_counts=True)
    counts = counts.astype(float)
    return float((counts ** 3 - counts).sum())


def significance_marks(p, alpha=(0.05, 0.01, 0.001), marks=('*', '**', '***')):
    """The mark for a p-value: ``marks[i]`` for the smallest threshold ``alpha[i]`` that ``p`` is below."""
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return ''
    out = ''
    for a, m in zip(alpha, marks):
        if p < a:
            out = m
    return out


def min_pvalue(test, n1, n2=None, alternative='two-sided'):
    """Smallest p-value that an exact rank or sign-flip test can produce for the given sample sizes.

    With five paired seeds the Wilcoxon signed-rank test, the sign test and the sign-flip permutation test
    cannot go below ``2 / 2**5 = 0.0625`` two-sided, whatever the data.
    """
    sides = 2.0 if alternative == 'two-sided' else 1.0
    if test in ('wilcoxon', 'sign', 'permutation-paired'):
        return min(1.0, sides / float(2 ** int(n1)))
    if test in ('mannwhitney', 'permutation'):
        if n2 is None:
            raise ValueError('n2 is required for an unpaired test')
        return min(1.0, sides / float(math.comb(int(n1) + int(n2), int(n1))))
    raise ValueError('unknown test %r' % (test,))


# ================================================================================================ results
@dataclass
class Summary:
    """Descriptive statistics of one sample."""
    n: int
    mean: float
    std: float
    sem: float
    ci_low: float
    ci_high: float
    median: float
    q1: float
    q3: float
    min: float
    max: float
    level: float = 0.95

    def as_dict(self):
        return dict(n=self.n, mean=self.mean, std=self.std, sem=self.sem, ci_low=self.ci_low, ci_high=self.ci_high,
                    median=self.median, q1=self.q1, q3=self.q3, min=self.min, max=self.max)

    def __str__(self):
        return '%.4g ± %.2g (n=%d)' % (self.mean, self.std, self.n)


@dataclass
class TestResult:
    """Outcome of a hypothesis test. Unpacks like SciPy: ``statistic, pvalue = ttest_paired(a, b)``."""
    __test__ = False                                   # not a pytest test class

    test: str
    statistic: float = NAN
    pvalue: float = NAN
    df: Any = NAN
    n: Tuple[int, ...] = ()
    estimate: float = NAN
    ci: Tuple[float, float] = (NAN, NAN)
    level: float = 0.95
    effect: float = NAN
    effect_name: str = ''
    alternative: str = 'two-sided'
    method: str = ''
    notes: List[str] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)

    def __iter__(self):
        yield self.statistic
        yield self.pvalue

    def marks(self, alpha=(0.05, 0.01, 0.001), marks=('*', '**', '***')):
        return significance_marks(self.pvalue, alpha, marks)

    def __str__(self):
        parts = ['%s: statistic = %.4g' % (self.test, self.statistic)]
        if isinstance(self.df, tuple):
            parts.append('df = (%s)' % ', '.join('%.4g' % d for d in self.df))
        elif not (isinstance(self.df, float) and math.isnan(self.df)):
            parts.append('df = %.4g' % self.df)
        parts.append('p = %.4g' % self.pvalue)
        if not math.isnan(self.estimate):
            parts.append('estimate = %.4g' % self.estimate)
            if not math.isnan(self.ci[0]):
                parts.append('%g%% CI [%.4g, %.4g]' % (100 * self.level, self.ci[0], self.ci[1]))
        if self.effect_name and not math.isnan(self.effect):
            parts.append('%s = %.3g' % (self.effect_name, self.effect))
        s = ', '.join(parts)
        if self.method:
            s += ' (%s)' % self.method
        for note in self.notes:
            s += '\n  note: ' + note
        return s


@dataclass
class CorrResult:
    """A correlation coefficient with its p-value and confidence interval. Unpacks as ``r, pvalue``."""
    method: str
    r: float = NAN
    pvalue: float = NAN
    n: int = 0
    ci: Tuple[float, float] = (NAN, NAN)
    level: float = 0.95
    ci_method: str = ''
    notes: List[str] = field(default_factory=list)

    def __iter__(self):
        yield self.r
        yield self.pvalue

    def __str__(self):
        s = '%s: r = %.3f, p = %.4g, n = %d' % (self.method, self.r, self.pvalue, self.n)
        if not math.isnan(self.ci[0]):
            s += ', %g%% CI [%.3f, %.3f] (%s)' % (100 * self.level, self.ci[0], self.ci[1], self.ci_method)
        return s


@dataclass
class Interval:
    """A point estimate with a confidence interval. Unpacks as ``low, high``."""
    estimate: float
    low: float
    high: float
    level: float = 0.95
    method: str = ''
    se: float = NAN

    def __iter__(self):
        yield self.low
        yield self.high

    def __str__(self):
        return '%.4g, %g%% CI [%.4g, %.4g] (%s)' % (self.estimate, 100 * self.level, self.low, self.high, self.method)


@dataclass
class FriedmanResult:
    """Friedman test over ``n`` blocks (datasets) and ``k`` treatments (methods)."""
    statistic: float
    pvalue: float
    df: int
    f_statistic: float
    f_pvalue: float
    f_df: Tuple[int, int]
    mean_ranks: np.ndarray
    n: int
    k: int

    def __iter__(self):
        yield self.statistic
        yield self.pvalue

    def __str__(self):
        return ('Friedman test: chi2 = %.4g, df = %d, p = %.4g; Iman-Davenport F = %.4g, df = (%d, %d), p = %.4g '
                '(n = %d blocks, k = %d treatments)' % (self.statistic, self.df, self.pvalue, self.f_statistic,
                                                        self.f_df[0], self.f_df[1], self.f_pvalue, self.n, self.k))


# ================================================================================================ descriptive
def mean_std(x, ddof=1):
    """Mean and sample standard deviation."""
    a = _clean(x)
    if a.size == 0:
        return NAN, NAN
    return float(a.mean()), (float(a.std(ddof=ddof)) if a.size > ddof else NAN)


def sem(x, ddof=1):
    """Standard error of the mean."""
    a = _clean(x)
    return float(a.std(ddof=ddof) / math.sqrt(a.size)) if a.size > ddof else NAN


def mean_ci(x, level=0.95):
    """Mean with its t-based confidence interval: ``(mean, low, high)``."""
    a = _clean(x)
    if a.size == 0:
        return NAN, NAN, NAN
    m = float(a.mean())
    if a.size < 2:
        return m, NAN, NAN
    h = _dist.t_ppf(0.5 + 0.5 * level, a.size - 1) * float(a.std(ddof=1)) / math.sqrt(a.size)
    return m, m - h, m + h


def describe(x, level=0.95, ddof=1):
    """Descriptive statistics of a sample as a :class:`Summary`."""
    a = _clean(x)
    n = int(a.size)
    if n == 0:
        return Summary(0, NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN, NAN, level)
    m = float(a.mean())
    sd = float(a.std(ddof=ddof)) if n > ddof else NAN
    se = sd / math.sqrt(n) if n > ddof else NAN
    if n >= 2:
        h = _dist.t_ppf(0.5 + 0.5 * level, n - 1) * float(a.std(ddof=1)) / math.sqrt(n)
        lo, hi = m - h, m + h
    else:
        lo = hi = NAN
    q1, med, q3 = (float(v) for v in np.percentile(a, [25, 50, 75]))
    return Summary(n, m, sd, se, lo, hi, med, q1, q3, float(a.min()), float(a.max()), level)


def trim_mean(x, proportion=0.25):
    """Mean after cutting ``floor(proportion * n)`` values from each end (same rule as SciPy)."""
    a = np.sort(_clean(x))
    if a.size == 0:
        return NAN
    cut = int(proportion * a.size)
    if 2 * cut >= a.size:
        raise ValueError('proportion too large for a sample of size %d' % a.size)
    return float(a[cut:a.size - cut].mean())


def iqm(x):
    """Interquartile mean: the mean of the middle half of the sample."""
    return trim_mean(x, 0.25)


# ================================================================================================ t-tests
def _degenerate(res, diff, alternative, what):
    """Fill a result for zero standard error."""
    if diff == 0:
        res.statistic, res.pvalue, res.effect = NAN, 1.0, 0.0
        res.notes.append('%s are all zero: there is nothing to test' % what)
    else:
        res.statistic = math.copysign(float('inf'), diff)
        res.effect = res.statistic
        res.pvalue = {'two-sided': 0.0, 'greater': 0.0 if diff > 0 else 1.0, 'less': 0.0 if diff < 0 else 1.0}[alternative]
        res.notes.append('%s have zero variance, so the t statistic is infinite and the p-value is degenerate' % what)
    return res


def ttest_paired(a, b, alternative='two-sided', level=0.95):
    """Paired t-test of ``a`` against ``b`` (same seeds, same order).

    The estimate is the mean of ``a - b`` with its confidence interval, the effect size is Cohen's
    ``d_z = mean(a - b) / sd(a - b)``.
    """
    _check_alt(alternative)
    a, b = _clean_pair(a, b)
    d = a - b
    n = int(d.size)
    res = TestResult('paired t-test', df=n - 1, n=(n, n), alternative=alternative, level=level, effect_name="Cohen's d_z")
    if n:
        res.estimate = float(d.mean())
    if n < 2:
        res.notes.append('fewer than two pairs: the test is undefined')
        return res
    md, sd = float(d.mean()), float(d.std(ddof=1))
    scale = max(float(np.abs(a).max()), float(np.abs(b).max()), 1e-300)
    if sd <= 1e-13 * scale:
        return _degenerate(res, md if abs(md) > 1e-13 * scale else 0.0, alternative, 'the paired differences')
    se = sd / math.sqrt(n)
    res.statistic = md / se
    res.pvalue = _t_pvalue(res.statistic, n - 1, alternative)
    h = _dist.t_ppf(0.5 + 0.5 * level, n - 1) * se
    res.ci = (md - h, md + h)
    res.effect = md / sd
    if n <= 3:
        res.notes.append('only %d pairs: the test has little power and leans on normality of the differences' % n)
    return res


def _ttest_moments(m1, v1, n1, m2, v2, n2, equal_var, alternative, level):
    name = "Student's t-test" if equal_var else "Welch's t-test"
    res = TestResult(name, n=(int(n1), int(n2)), alternative=alternative, level=level, effect_name="Cohen's d",
                     estimate=m1 - m2)
    if n1 < 2 or n2 < 2:
        res.notes.append('each sample needs at least two values')
        return res
    diff = m1 - m2
    if equal_var:
        df = n1 + n2 - 2.0
        se = math.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / df * (1.0 / n1 + 1.0 / n2))
    else:
        s1, s2 = v1 / n1, v2 / n2
        se = math.sqrt(s1 + s2)
        df = (s1 + s2) ** 2 / (s1 ** 2 / (n1 - 1) + s2 ** 2 / (n2 - 1)) if se > 0 else NAN
    res.df = df
    scale = max(abs(m1), abs(m2), 1e-300)
    if se <= 1e-13 * scale:
        return _degenerate(res, diff if abs(diff) > 1e-13 * scale else 0.0, alternative, 'both samples')
    res.statistic = diff / se
    res.pvalue = _t_pvalue(res.statistic, df, alternative)
    h = _dist.t_ppf(0.5 + 0.5 * level, df) * se
    res.ci = (diff - h, diff + h)
    sp = math.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2.0))
    res.effect = diff / sp if sp > 0 else NAN
    return res


def ttest_ind(a, b, equal_var=False, alternative='two-sided', level=0.95):
    """Two-sample t-test for independent samples. Welch's test (unequal variances) unless ``equal_var=True``."""
    _check_alt(alternative)
    a, b = _clean(a), _clean(b)
    if a.size < 2 or b.size < 2:
        res = TestResult("Student's t-test" if equal_var else "Welch's t-test", n=(int(a.size), int(b.size)),
                         alternative=alternative, level=level, effect_name="Cohen's d")
        if a.size and b.size:
            res.estimate = float(a.mean() - b.mean())
        res.notes.append('each sample needs at least two values')
        return res
    return _ttest_moments(float(a.mean()), float(a.var(ddof=1)), a.size, float(b.mean()), float(b.var(ddof=1)), b.size,
                          equal_var, alternative, level)


def ttest_welch(a, b, alternative='two-sided', level=0.95):
    """Welch's t-test for independent samples with possibly unequal variances."""
    return ttest_ind(a, b, equal_var=False, alternative=alternative, level=level)


def ttest_from_stats(mean1, std1, n1, mean2, std2, n2, equal_var=False, alternative='two-sided', level=0.95):
    """Two-sample t-test from summary statistics (sample standard deviations), for numbers taken from a paper."""
    _check_alt(alternative)
    res = _ttest_moments(float(mean1), float(std1) ** 2, float(n1), float(mean2), float(std2) ** 2, float(n2),
                         equal_var, alternative, level)
    res.method = 'from summary statistics'
    return res


def ttest_1samp(x, popmean=0.0, alternative='two-sided', level=0.95):
    """One-sample t-test of the mean of ``x`` against ``popmean``."""
    _check_alt(alternative)
    a = _clean(x)
    n = int(a.size)
    res = TestResult('one-sample t-test', df=n - 1, n=(n,), alternative=alternative, level=level, effect_name="Cohen's d")
    if n:
        res.estimate = float(a.mean())
    if n < 2:
        res.notes.append('fewer than two values: the test is undefined')
        return res
    m, sd = float(a.mean()), float(a.std(ddof=1))
    scale = max(float(np.abs(a).max()), abs(popmean), 1e-300)
    if sd <= 1e-13 * scale:
        return _degenerate(res, m - popmean if abs(m - popmean) > 1e-13 * scale else 0.0, alternative, 'the values')
    se = sd / math.sqrt(n)
    res.statistic = (m - popmean) / se
    res.pvalue = _t_pvalue(res.statistic, n - 1, alternative)
    h = _dist.t_ppf(0.5 + 0.5 * level, n - 1) * se
    res.ci = (m - h, m + h)
    res.effect = (m - popmean) / sd
    return res


# ================================================================================================ rank tests
def _subset_sum_pmf(weights):
    """Distribution of the sum of a random subset of integer weights (each kept with probability 1/2)."""
    total = int(weights.sum())
    counts = np.zeros(total + 1)
    counts[0] = 1.0
    for w in weights:
        w = int(w)
        if w == 0:
            counts = counts * 2.0
            continue
        new = counts.copy()
        new[w:] += counts[:total + 1 - w]
        counts = new
    return counts / counts.sum()


def wilcoxon(a, b=None, alternative='two-sided', zero_method='wilcox', method='auto', correction=False):
    """Wilcoxon signed-rank test for paired samples (or for one sample of differences when ``b`` is omitted).

    ``method="auto"`` uses the exact null distribution of the observed (mid)ranks for up to 50 non-zero
    differences and the normal approximation with tie correction beyond. The statistic follows SciPy:
    ``min(W+, W-)`` for a two-sided test and ``W+`` otherwise; both sums are in ``extra``. The effect size is
    the matched-pairs rank-biserial correlation ``(W+ - W-) / (W+ + W-)``.
    """
    _check_alt(alternative)
    if zero_method not in ('wilcox', 'pratt'):
        raise ValueError("zero_method must be 'wilcox' or 'pratt'")
    if method not in ('auto', 'exact', 'asymptotic'):
        raise ValueError("method must be 'auto', 'exact' or 'asymptotic'")
    if b is None:
        d = _clean(a)
    else:
        a, b = _clean_pair(a, b)
        d = a - b
    n_all = int(d.size)
    nonzero = d != 0
    n_zero = n_all - int(nonzero.sum())
    res = TestResult('Wilcoxon signed-rank test', n=(n_all, n_all), alternative=alternative,
                     effect_name='rank-biserial r')
    if n_all:
        res.estimate = float(np.median(d))
    if zero_method == 'pratt':
        ranks = rankdata(np.abs(d))[nonzero]
    else:
        ranks = rankdata(np.abs(d[nonzero]))
    dn = d[nonzero]
    n = int(dn.size)
    if n_zero:
        res.notes.append('%d zero difference(s) %s' % (n_zero, 'kept for ranking, then dropped (Pratt)'
                                                       if zero_method == 'pratt' else 'dropped'))
    if n == 0:
        res.pvalue = 1.0 if n_all else NAN
        res.notes.append('no non-zero differences: there is nothing to test')
        return res
    w_plus = float(ranks[dn > 0].sum())
    w_minus = float(ranks[dn < 0].sum())
    res.extra.update(w_plus=w_plus, w_minus=w_minus, n_used=n, n_zero=n_zero)
    res.statistic = min(w_plus, w_minus) if alternative == 'two-sided' else w_plus
    res.effect = (w_plus - w_minus) / (w_plus + w_minus)
    if method == 'auto':
        method = 'exact' if n <= 50 else 'asymptotic'
    if method == 'exact':
        r2 = np.rint(ranks * 2.0).astype(np.int64)
        pmf = _subset_sum_pmf(r2)
        cdf = np.cumsum(pmf)
        w2 = int(round(w_plus * 2.0))
        p_le = float(cdf[w2])
        p_ge = float(1.0 - (cdf[w2 - 1] if w2 > 0 else 0.0))
        if alternative == 'two-sided':
            res.pvalue = min(1.0, 2.0 * min(p_le, p_ge))
        else:
            res.pvalue = p_ge if alternative == 'greater' else p_le
        res.method = 'exact'
        floor = min_pvalue('wilcoxon', n, alternative=alternative)
        if floor > 0.05:
            res.notes.append('with %d non-zero pairs the smallest possible %s p-value is %.4g, so this test cannot '
                             'reach p < 0.05' % (n, alternative, floor))
    else:
        if zero_method == 'pratt':
            mn = n_all * (n_all + 1) / 4.0 - n_zero * (n_zero + 1) / 4.0
            var = n_all * (n_all + 1) * (2 * n_all + 1) / 24.0 - n_zero * (n_zero + 1) * (2 * n_zero + 1) / 24.0
        else:
            mn = n * (n + 1) / 4.0
            var = n * (n + 1) * (2 * n + 1) / 24.0
        var -= _tie_term(ranks) / 48.0
        if var <= 0:
            res.pvalue = NAN
            res.notes.append('zero variance of the rank statistic')
            return res
        cc = 0.0
        if correction:                                  # half a unit towards the null, as in SciPy
            cc = {'two-sided': 0.5 * float(np.sign(w_plus - mn)), 'greater': 0.5, 'less': -0.5}[alternative]
        z = (w_plus - mn - cc) / math.sqrt(var)
        res.pvalue = _z_pvalue(z, alternative)
        res.extra['z'] = float(z)
        res.method = 'normal approximation' + (' with continuity correction' if correction else '')
    return res


def _mwu_pmf(n1, n2):
    """Exact null distribution of the Mann-Whitney U statistic without ties: pmf over 0..n1*n2."""
    N = n1 + n2
    max_sum = sum(range(N - n1 + 1, N + 1))
    dp = np.zeros((n1 + 1, max_sum + 1))
    dp[0, 0] = 1.0
    for i in range(1, N + 1):
        for k in range(min(i, n1), 0, -1):
            dp[k, i:] += dp[k - 1, :max_sum + 1 - i]
    base = n1 * (n1 + 1) // 2
    counts = dp[n1, base:base + n1 * n2 + 1]
    return counts / counts.sum()


def mannwhitney(a, b, alternative='two-sided', method='auto', continuity=True):
    """Mann-Whitney U test (Wilcoxon rank-sum) for two independent samples.

    ``method="auto"`` is exact when there are no ties and both samples have at most 30 values, otherwise the
    normal approximation with tie and continuity correction (SciPy's approximation). The statistic is ``U``
    of the first sample. Effect size: Cliff's delta, ``2 U / (n1 n2) - 1``.
    """
    _check_alt(alternative)
    if method not in ('auto', 'exact', 'asymptotic'):
        raise ValueError("method must be 'auto', 'exact' or 'asymptotic'")
    a, b = _clean(a), _clean(b)
    n1, n2 = int(a.size), int(b.size)
    res = TestResult('Mann-Whitney U test', n=(n1, n2), alternative=alternative, effect_name="Cliff's delta")
    if n1 == 0 or n2 == 0:
        res.notes.append('empty sample')
        return res
    res.estimate = float(np.median(a) - np.median(b))
    ranks = rankdata(np.concatenate([a, b]))
    u1 = float(ranks[:n1].sum() - n1 * (n1 + 1) / 2.0)
    u2 = n1 * n2 - u1
    res.statistic = u1
    res.effect = 2.0 * u1 / (n1 * n2) - 1.0
    res.extra.update(u1=u1, u2=u2, prob_superiority=u1 / (n1 * n2))
    has_ties = np.unique(np.concatenate([a, b])).size < n1 + n2
    if method == 'auto':
        method = 'exact' if (not has_ties and n1 <= 30 and n2 <= 30) else 'asymptotic'
    if method == 'exact':
        if has_ties:
            res.notes.append('ties present: the exact distribution assumes none, so this p-value is approximate')
        pmf = _mwu_pmf(n1, n2)
        cdf = np.cumsum(pmf)
        u = int(round(u1))
        p_le = float(cdf[u])
        p_ge = float(1.0 - (cdf[u - 1] if u > 0 else 0.0))
        if alternative == 'two-sided':
            res.pvalue = min(1.0, 2.0 * min(p_le, p_ge))
        else:
            res.pvalue = p_ge if alternative == 'greater' else p_le
        res.method = 'exact'
        floor = min_pvalue('mannwhitney', n1, n2, alternative)
        if floor > 0.05:
            res.notes.append('with n = %d and %d the smallest possible %s p-value is %.4g' % (n1, n2, alternative, floor))
    else:
        N = n1 + n2
        mu = n1 * n2 / 2.0
        var = n1 * n2 / 12.0 * ((N + 1) - _tie_term(np.concatenate([a, b])) / (N * (N - 1.0)))
        if var <= 0:
            res.pvalue = 1.0
            res.notes.append('all values are identical')
            return res
        sd = math.sqrt(var)
        cc = 0.5 if continuity else 0.0
        if alternative == 'two-sided':
            z = (max(u1, u2) - mu - cc) / sd
            res.pvalue = min(1.0, 2.0 * _dist.norm_sf(z))
        elif alternative == 'greater':
            z = (u1 - mu - cc) / sd
            res.pvalue = _dist.norm_sf(z)
        else:
            z = (u2 - mu - cc) / sd
            res.pvalue = _dist.norm_sf(z)
        res.extra['z'] = float(z)
        res.method = 'normal approximation' + (' with continuity correction' if continuity else '')
    return res


def sign_test(a, b=None, alternative='two-sided'):
    """Exact sign test for paired samples: counts how often ``a > b``. Zero differences are dropped."""
    _check_alt(alternative)
    if b is None:
        d = _clean(a)
    else:
        a, b = _clean_pair(a, b)
        d = a - b
    pos, neg = int((d > 0).sum()), int((d < 0).sum())
    n = pos + neg
    res = TestResult('sign test', statistic=float(pos), n=(int(d.size), int(d.size)), alternative=alternative,
                     method='exact', effect_name='proportion positive')
    res.extra.update(n_positive=pos, n_negative=neg, n_zero=int(d.size) - n)
    if n == 0:
        res.pvalue = 1.0 if d.size else NAN
        res.notes.append('no non-zero differences')
        return res
    res.effect = pos / float(n)
    res.estimate = float(np.median(d))
    p_ge = 1.0 - _dist.binom_cdf(pos - 1, n)
    p_le = _dist.binom_cdf(pos, n)
    if alternative == 'two-sided':
        res.pvalue = min(1.0, 2.0 * min(p_le, p_ge))
    else:
        res.pvalue = p_ge if alternative == 'greater' else p_le
    floor = min_pvalue('sign', n, alternative=alternative)
    if floor > 0.05:
        res.notes.append('with %d non-zero pairs the smallest possible %s p-value is %.4g' % (n, alternative, floor))
    return res


def _perm_p(null, obs, alternative, exact):
    """p-value from a null distribution; Monte Carlo estimates use the (b + 1) / (m + 1) rule.
    Two-sided is twice the smaller tail (SciPy's convention), which also covers asymmetric nulls."""
    tol = 1e-12 * max(1.0, abs(obs))
    ge = int((null >= obs - tol).sum())
    le = int((null <= obs + tol).sum())
    if exact:
        p_ge, p_le = ge / float(null.size), le / float(null.size)
    else:
        p_ge, p_le = (ge + 1.0) / (null.size + 1.0), (le + 1.0) / (null.size + 1.0)
    if alternative == 'two-sided':
        return min(1.0, 2.0 * min(p_ge, p_le))
    return p_ge if alternative == 'greater' else p_le


def permutation_test(a, b, paired=False, statistic='mean', alternative='two-sided', n_resamples=9999, seed=0):
    """Permutation test for a difference between two samples.

    Paired samples: the sign of each paired difference is flipped (all ``2**n`` patterns for ``n <= 16``).
    Independent samples: the group labels are permuted (all splits when there are at most 200,000).
    Larger problems use ``n_resamples`` random permutations. ``statistic`` is ``"mean"``, ``"median"`` or a
    function ``f(x, y) -> float``; the test statistic is ``f(a) - f(b)`` for the two named ones. The two-sided
    p-value is twice the smaller one-sided p-value, as in ``scipy.stats.permutation_test``.
    """
    _check_alt(alternative)
    rng = np.random.default_rng(seed)
    if callable(statistic):
        fn, stat_name = statistic, getattr(statistic, '__name__', 'statistic')
    elif statistic == 'mean':
        fn, stat_name = None, 'mean'
    elif statistic == 'median':
        fn, stat_name = (lambda x, y: float(np.median(x) - np.median(y))), 'median'
    else:
        raise ValueError("statistic must be 'mean', 'median' or a callable")
    if paired:
        a, b = _clean_pair(a, b)
        n = int(a.size)
        res = TestResult('paired permutation test (%s)' % stat_name, n=(n, n), alternative=alternative)
        if n < 2:
            res.notes.append('fewer than two pairs')
            return res
        exact = n <= 16
        if exact:
            flips = ((np.arange(2 ** n)[:, None] >> np.arange(n)[None, :]) & 1).astype(bool)
        else:
            flips = rng.integers(0, 2, size=(int(n_resamples), n)).astype(bool)
        if fn is None:
            d = a - b
            obs = float(d.mean())
            null = np.where(flips, -d[None, :], d[None, :]).mean(axis=1)
        else:
            obs = float(fn(a, b))
            null = np.array([fn(np.where(f, b, a), np.where(f, a, b)) for f in flips], dtype=float)
        res.method = 'exact, %d sign patterns' % null.size if exact else 'Monte Carlo, %d resamples' % null.size
        floor = min_pvalue('permutation-paired', n, alternative=alternative)
    else:
        a, b = _clean(a), _clean(b)
        n1, n2 = int(a.size), int(b.size)
        res = TestResult('permutation test (%s)' % stat_name, n=(n1, n2), alternative=alternative)
        if n1 < 1 or n2 < 1 or n1 + n2 < 3:
            res.notes.append('samples too small')
            return res
        pooled = np.concatenate([a, b])
        N = n1 + n2
        exact = math.comb(N, n1) <= 200000
        if exact:
            idx = np.array(list(itertools.combinations(range(N), n1)), dtype=np.int64)
        else:
            idx = np.argsort(rng.random((int(n_resamples), N)), axis=1)[:, :n1]
        if fn is None:
            obs = float(a.mean() - b.mean())
            s1 = pooled[idx].sum(axis=1)
            null = s1 / n1 - (pooled.sum() - s1) / n2
        else:
            obs = float(fn(a, b))
            mask = np.zeros(N, dtype=bool)
            null = np.empty(idx.shape[0])
            for i, row in enumerate(idx):
                mask[:] = False
                mask[row] = True
                null[i] = fn(pooled[mask], pooled[~mask])
        res.method = 'exact, %d splits' % null.size if exact else 'Monte Carlo, %d resamples' % null.size
        floor = min_pvalue('permutation', n1, n2, alternative)
    res.statistic = obs
    res.estimate = obs
    res.pvalue = _perm_p(null, obs, alternative, exact)
    if exact and floor > 0.05:
        res.notes.append('the smallest possible %s p-value at these sample sizes is %.4g' % (alternative, floor))
    return res


# ================================================================================================ k samples
def anova_oneway(*groups):
    """One-way analysis of variance. Effect size: eta squared."""
    gs = [_clean(g) for g in groups]
    k = len(gs)
    sizes = tuple(int(g.size) for g in gs)
    N = sum(sizes)
    res = TestResult('one-way ANOVA', n=sizes, effect_name='eta squared')
    if k < 2 or min(sizes) < 1 or N - k < 1:
        res.notes.append('need at least two groups and more values than groups')
        return res
    grand = float(np.concatenate(gs).mean())
    ssb = float(sum(g.size * (g.mean() - grand) ** 2 for g in gs))
    ssw = float(sum(((g - g.mean()) ** 2).sum() for g in gs))
    dfb, dfw = k - 1, N - k
    res.df = (dfb, dfw)
    if ssw <= 0:
        res.statistic = float('inf') if ssb > 0 else NAN
        res.pvalue = 0.0 if ssb > 0 else 1.0
        res.notes.append('zero within-group variance')
        return res
    res.statistic = (ssb / dfb) / (ssw / dfw)
    res.pvalue = _dist.f_sf(res.statistic, dfb, dfw)
    res.effect = ssb / (ssb + ssw)
    return res


def kruskal(*groups):
    """Kruskal-Wallis H test (rank-based one-way ANOVA) with tie correction. Effect size: epsilon squared."""
    gs = [_clean(g) for g in groups]
    k = len(gs)
    sizes = tuple(int(g.size) for g in gs)
    N = sum(sizes)
    res = TestResult('Kruskal-Wallis test', n=sizes, df=k - 1, effect_name='epsilon squared',
                     method='chi-square approximation')
    if k < 2 or min(sizes) < 1:
        res.notes.append('need at least two non-empty groups')
        return res
    pooled = np.concatenate(gs)
    ranks = rankdata(pooled)
    h, start = 0.0, 0
    for g in gs:
        h += ranks[start:start + g.size].sum() ** 2 / g.size
        start += g.size
    h = 12.0 / (N * (N + 1.0)) * h - 3.0 * (N + 1.0)
    correction = 1.0 - _tie_term(pooled) / (N ** 3 - N) if N > 1 else 0.0
    if correction <= 0:
        res.pvalue = 1.0
        res.notes.append('all values are identical')
        return res
    h /= correction
    res.statistic = h
    res.pvalue = _dist.chi2_sf(h, k - 1)
    res.effect = h / (N - 1.0)
    return res


def shapiro(x):
    """Shapiro-Wilk test of normality. Needs SciPy; with a handful of seeds it has almost no power."""
    try:
        from scipy import stats as _ss
    except Exception as exc:                            # pragma: no cover - depends on the environment
        raise ImportError('shapiro() needs SciPy (pip install scipy)') from exc
    a = _clean(x)
    res = TestResult('Shapiro-Wilk test', n=(int(a.size),))
    if a.size < 3:
        res.notes.append('needs at least three values')
        return res
    w, p = _ss.shapiro(a)
    res.statistic, res.pvalue = float(w), float(p)
    if a.size < 8:
        res.notes.append('with n = %d the test can hardly detect non-normality; a large p-value is not evidence of '
                         'normality' % a.size)
    return res


# ================================================================================================ bootstrap
def _apply_stat(stat, samples):
    """stat over the last axis of a 2-D array of resamples; falls back to a Python loop."""
    try:
        out = np.asarray(stat(samples, axis=-1), dtype=float)
        if out.shape == (samples.shape[0],):
            return out
    except TypeError:
        pass
    return np.array([stat(row) for row in samples], dtype=float)


def bootstrap_ci(*samples, stat=np.mean, level=0.95, n_resamples=9999, method='percentile', paired=False, seed=0):
    """Bootstrap confidence interval for ``stat(*samples)``.

    One sample: ``bootstrap_ci(x, stat=np.median)``. Several samples: ``stat`` takes them as separate
    arguments, for example ``bootstrap_ci(a, b, stat=lambda a, b: a.mean() - b.mean(), paired=True)``.
    ``paired=True`` resamples the same indices from every sample. Methods: ``"percentile"``, ``"basic"`` and
    ``"bca"`` (bias-corrected and accelerated). With fewer than about ten values no bootstrap interval is
    reliable; prefer the t-based :func:`mean_ci` for the mean of a few seeds.
    """
    if method not in ('percentile', 'basic', 'bca'):
        raise ValueError("method must be 'percentile', 'basic' or 'bca'")
    if not samples:
        raise ValueError('at least one sample is required')
    rng = np.random.default_rng(seed)
    B = int(n_resamples)
    if paired or len(samples) == 1:
        arrs = [np.asarray(s, dtype=float).ravel() for s in samples]
        if len({a.size for a in arrs}) != 1:
            raise ValueError('paired samples must have the same length')
        keep = ~np.any([np.isnan(a) for a in arrs], axis=0)
        arrs = [a[keep] for a in arrs]
    else:
        arrs = [_clean(s) for s in samples]
    if min(a.size for a in arrs) < 2:
        raise ValueError('each sample needs at least two values')
    theta = float(stat(*arrs))
    if len(arrs) == 1:
        x = arrs[0]
        boot = _apply_stat(stat, x[rng.integers(0, x.size, size=(B, x.size))])
    else:
        boot = np.empty(B)
        n0 = arrs[0].size
        for i in range(B):
            if paired:
                idx = rng.integers(0, n0, size=n0)
                boot[i] = stat(*[a[idx] for a in arrs])
            else:
                boot[i] = stat(*[a[rng.integers(0, a.size, size=a.size)] for a in arrs])
    boot = boot[~np.isnan(boot)]
    if boot.size < 2:
        raise ValueError('the statistic is undefined on the bootstrap resamples')
    alpha = 1.0 - level
    if method == 'percentile':
        lo, hi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    elif method == 'basic':
        qlo, qhi = np.percentile(boot, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        lo, hi = 2 * theta - qhi, 2 * theta - qlo
    else:
        prop = (np.sum(boot < theta) + 0.5 * np.sum(boot == theta)) / boot.size
        prop = min(max(prop, 1.0 / (boot.size + 1)), 1.0 - 1.0 / (boot.size + 1))
        z0 = _dist.norm_ppf(prop)
        jack = []                                       # jackknife over observations (jointly when paired)
        if paired or len(arrs) == 1:
            for i in range(arrs[0].size):
                jack.append(stat(*[np.delete(a, i) for a in arrs]))
        else:
            for j, a in enumerate(arrs):
                for i in range(a.size):
                    jack.append(stat(*[np.delete(v, i) if k == j else v for k, v in enumerate(arrs)]))
        jack = np.asarray(jack, dtype=float)
        dev = jack.mean() - jack
        denom = 6.0 * float((dev ** 2).sum()) ** 1.5
        acc = float((dev ** 3).sum()) / denom if denom > 0 else 0.0
        zl, zh = _dist.norm_ppf(alpha / 2), _dist.norm_ppf(1 - alpha / 2)
        a1 = _dist.norm_cdf(z0 + (z0 + zl) / (1 - acc * (z0 + zl)))
        a2 = _dist.norm_cdf(z0 + (z0 + zh) / (1 - acc * (z0 + zh)))
        lo, hi = np.percentile(boot, [100 * a1, 100 * a2])
    return Interval(theta, float(lo), float(hi), level, 'bootstrap ' + method, float(boot.std(ddof=1)))


# ================================================================================================ corrections
def adjust_pvalues(pvalues, method='holm'):
    """Adjust p-values for multiple comparisons.

    Methods: ``"holm"`` (default; controls the family-wise error rate and is never less powerful than
    Bonferroni), ``"bonferroni"``, ``"sidak"``, ``"hochberg"``, ``"bh"`` (Benjamini-Hochberg false discovery
    rate), ``"by"`` (Benjamini-Yekutieli) and ``"none"``. ``NaN`` entries are ignored and stay ``NaN``.
    """
    p = np.asarray(pvalues, dtype=float)
    shape = p.shape
    p = p.ravel()
    out = np.full(p.size, NAN)
    ok = ~np.isnan(p)
    q = p[ok]
    m = q.size
    method = {'fdr_bh': 'bh', 'fdr': 'bh', 'benjamini-hochberg': 'bh', 'fdr_by': 'by', None: 'none'}.get(method, method)
    if m == 0 or method == 'none':
        out[ok] = q
        return out.reshape(shape)
    order = np.argsort(q, kind='mergesort')
    qs = q[order]
    i = np.arange(1, m + 1, dtype=float)
    if method == 'bonferroni':
        adj = qs * m
    elif method == 'sidak':
        adj = 1.0 - (1.0 - qs) ** m
    elif method == 'holm':
        adj = np.maximum.accumulate(qs * (m - i + 1))
    elif method == 'hochberg':
        adj = np.minimum.accumulate((qs * (m - i + 1))[::-1])[::-1]
    elif method in ('bh', 'by'):
        factor = float(np.sum(1.0 / i)) if method == 'by' else 1.0
        adj = np.minimum.accumulate((qs * m * factor / i)[::-1])[::-1]
    else:
        raise ValueError("unknown correction %r; use holm, bonferroni, sidak, hochberg, bh, by or none" % (method,))
    res = np.empty(m)
    res[order] = np.clip(adj, 0.0, 1.0)
    out[ok] = res
    return out.reshape(shape)


# ================================================================================================ effect sizes
def cohens_d(a, b, paired=False):
    """Cohen's d. Independent samples: difference of means over the pooled standard deviation.
    Paired samples: ``d_z``, the mean difference over the standard deviation of the differences."""
    if paired:
        a, b = _clean_pair(a, b)
        d = a - b
        if d.size < 2:
            return NAN
        sd = float(d.std(ddof=1))
        return float(d.mean()) / sd if sd > 0 else NAN
    a, b = _clean(a), _clean(b)
    if a.size < 2 or b.size < 2:
        return NAN
    sp = math.sqrt(((a.size - 1) * a.var(ddof=1) + (b.size - 1) * b.var(ddof=1)) / (a.size + b.size - 2.0))
    return float(a.mean() - b.mean()) / sp if sp > 0 else NAN


def hedges_g(a, b, paired=False):
    """Cohen's d with the small-sample correction ``1 - 3 / (4 df - 1)``; preferable with a few seeds."""
    d = cohens_d(a, b, paired=paired)
    if paired:
        df = _clean_pair(a, b)[0].size - 1.0
    else:
        df = _clean(a).size + _clean(b).size - 2.0
    if math.isnan(d) or df < 1:
        return NAN
    return d * (1.0 - 3.0 / (4.0 * df - 1.0))


def prob_superiority(a, b):
    """P(a > b) + 0.5 P(a = b) for one random value from each sample (Vargha-Delaney A12)."""
    a, b = _clean(a), _clean(b)
    if a.size == 0 or b.size == 0:
        return NAN
    ranks = rankdata(np.concatenate([a, b]))
    u1 = ranks[:a.size].sum() - a.size * (a.size + 1) / 2.0
    return float(u1 / (a.size * b.size))


def cliffs_delta(a, b):
    """Cliff's delta, P(a > b) - P(a < b); ranges from -1 to 1."""
    p = prob_superiority(a, b)
    return 2.0 * p - 1.0


# ================================================================================================ correlation
def _corr_p(r, n, k=0):
    """Two-sided p-value of a correlation by the t distribution, with k partialled-out covariates."""
    df = n - 2 - k
    if df < 1 or math.isnan(r):
        return 1.0 if (df == 0 and not math.isnan(r)) else NAN
    if abs(r) >= 1.0:
        return 0.0
    return _dist.t_two_sided(r * math.sqrt(df / (1.0 - r * r)), df)


def _pearson_raw(x, y):
    xm, ym = x - x.mean(), y - y.mean()
    sx, sy = math.sqrt(float(xm @ xm)), math.sqrt(float(ym @ ym))
    if sx == 0 or sy == 0:
        return NAN
    return max(-1.0, min(1.0, float(xm @ ym) / (sx * sy)))


def _fisher_ci(r, n, level, var_factor=1.0, k=0):
    if n - k < 4 or math.isnan(r) or abs(r) >= 1.0:
        return (NAN, NAN)
    z = math.atanh(r)
    h = _dist.norm_ppf(0.5 + 0.5 * level) * math.sqrt(var_factor / (n - k - 3.0))
    return (math.tanh(z - h), math.tanh(z + h))


def pearsonr(x, y, level=0.95):
    """Pearson correlation with its t-based p-value and Fisher-z confidence interval."""
    x, y = _clean_pair(x, y)
    res = CorrResult('Pearson', n=int(x.size), level=level, ci_method='Fisher z')
    if x.size < 2:
        res.notes.append('fewer than two points')
        return res
    res.r = _pearson_raw(x, y)
    if math.isnan(res.r):
        res.notes.append('one of the variables is constant')
        return res
    res.pvalue = _corr_p(res.r, x.size)
    res.ci = _fisher_ci(res.r, x.size, level)
    return res


def spearmanr(x, y, level=0.95, ci='fisher', n_resamples=4000, seed=0):
    """Spearman rank correlation with its t-based p-value.

    ``ci="fisher"`` gives the Fisher-z interval with the Fieller variance factor 1.06;
    ``ci="bootstrap"`` resamples the pairs (percentile interval); ``ci=None`` skips the interval.
    """
    x, y = _clean_pair(x, y)
    res = CorrResult('Spearman', n=int(x.size), level=level)
    if x.size < 2:
        res.notes.append('fewer than two points')
        return res
    res.r = _pearson_raw(rankdata(x), rankdata(y))
    if math.isnan(res.r):
        res.notes.append('one of the variables is constant')
        return res
    res.pvalue = _corr_p(res.r, x.size)
    if ci == 'fisher':
        res.ci, res.ci_method = _fisher_ci(res.r, x.size, level, 1.06), 'Fisher z'
    elif ci == 'bootstrap':
        rng = np.random.default_rng(seed)
        vals = []
        for _ in range(int(n_resamples)):
            idx = rng.integers(0, x.size, size=x.size)
            r = _pearson_raw(rankdata(x[idx]), rankdata(y[idx]))
            if not math.isnan(r):
                vals.append(r)
        if len(vals) >= 2:
            lo, hi = np.percentile(vals, [50 * (1 - level), 100 - 50 * (1 - level)])
            res.ci, res.ci_method = (float(lo), float(hi)), 'bootstrap percentile'
    elif ci is not None:
        raise ValueError("ci must be 'fisher', 'bootstrap' or None")
    return res


def kendalltau(x, y):
    """Kendall's tau-b with the normal-approximation p-value (tie-corrected variance)."""
    x, y = _clean_pair(x, y)
    n = int(x.size)
    res = CorrResult("Kendall tau-b", n=n)
    if n < 2:
        res.notes.append('fewer than two points')
        return res
    s = 0.0
    for i in range(n - 1):
        s += float(np.sum(np.sign(x[i + 1:] - x[i]) * np.sign(y[i + 1:] - y[i])))
    tx = np.unique(x, return_counts=True)[1].astype(float)
    ty = np.unique(y, return_counts=True)[1].astype(float)
    n0 = n * (n - 1) / 2.0
    n1, n2 = float((tx * (tx - 1)).sum()) / 2.0, float((ty * (ty - 1)).sum()) / 2.0
    denom = math.sqrt((n0 - n1) * (n0 - n2))
    if denom == 0:
        res.notes.append('one of the variables is constant')
        return res
    res.r = max(-1.0, min(1.0, s / denom))
    m = n * (n - 1.0)
    var = ((m * (2 * n + 5) - float((tx * (tx - 1) * (2 * tx + 5)).sum()) - float((ty * (ty - 1) * (2 * ty + 5)).sum())) / 18.0
           + 2.0 * n1 * n2 / m)
    if n > 2:
        var += float((tx * (tx - 1) * (tx - 2)).sum()) * float((ty * (ty - 1) * (ty - 2)).sum()) / (9.0 * m * (n - 2))
    res.pvalue = _z_pvalue(s / math.sqrt(var), 'two-sided') if var > 0 else NAN
    return res


def partial_corr(x, y, covars, method='spearman', level=0.95):
    """Correlation of ``x`` and ``y`` after removing the linear effect of the covariates.

    ``covars`` is one sequence or a list of sequences. With ``method="spearman"`` everything is ranked first
    (partial Spearman correlation). The p-value uses ``n - 2 - k`` degrees of freedom for ``k`` covariates.
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    covs = np.asarray(covars, dtype=float)
    covs = covs.reshape(1, -1) if covs.ndim == 1 else covs
    if covs.shape[1] != x.size or y.size != x.size:
        raise ValueError('x, y and every covariate must have the same length')
    keep = ~(np.isnan(x) | np.isnan(y) | np.isnan(covs).any(axis=0))
    x, y, covs = x[keep], y[keep], covs[:, keep]
    k = covs.shape[0]
    name = 'partial Spearman' if method == 'spearman' else 'partial Pearson'
    res = CorrResult(name, n=int(x.size), level=level, ci_method='Fisher z')
    if method == 'spearman':
        x, y = rankdata(x), rankdata(y)
        covs = np.vstack([rankdata(c) for c in covs])
    elif method != 'pearson':
        raise ValueError("method must be 'spearman' or 'pearson'")
    if x.size < k + 3:
        res.notes.append('too few points for %d covariate(s)' % k)
        return res
    design = np.column_stack([np.ones(x.size)] + [c for c in covs])
    rx = x - design @ np.linalg.lstsq(design, x, rcond=None)[0]
    ry = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    res.r = _pearson_raw(rx, ry)
    if math.isnan(res.r):
        res.notes.append('a variable is fully explained by the covariates')
        return res
    res.pvalue = _corr_p(res.r, x.size, k)
    res.ci = _fisher_ci(res.r, x.size, level, 1.06 if method == 'spearman' else 1.0, k)
    return res


def corr(x, y, method='spearman', **kwargs):
    """Correlation by name: ``"pearson"``, ``"spearman"`` or ``"kendall"``."""
    fn = {'pearson': pearsonr, 'spearman': spearmanr, 'kendall': kendalltau}.get(method)
    if fn is None:
        raise ValueError("method must be 'pearson', 'spearman' or 'kendall'")
    return fn(x, y, **kwargs)


# ================================================================================================ many datasets
# Critical values q_alpha of the Nemenyi test (studentized range at infinite degrees of freedom divided by
# sqrt(2)) for k = 2..50 treatments; they reproduce Table 5 of Demsar (2006) to the printed precision.
_NEMENYI_Q = {
    0.10: [1.6449, 2.0523, 2.2913, 2.4595, 2.5885, 2.6927, 2.7799, 2.8546, 2.9199, 2.9778, 3.0297, 3.0767, 3.1197, 3.1592,
           3.1957, 3.2297, 3.2615, 3.2912, 3.3192, 3.3457, 3.3707, 3.3945, 3.4171, 3.4387, 3.4593, 3.4790, 3.4979, 3.5160,
           3.5335, 3.5503, 3.5665, 3.5822, 3.5973, 3.6119, 3.6261, 3.6398, 3.6531, 3.6661, 3.6786, 3.6908, 3.7027, 3.7143,
           3.7256, 3.7366, 3.7473, 3.7578, 3.7680, 3.7780, 3.7877],
    0.05: [1.9600, 2.3437, 2.5690, 2.7278, 2.8497, 2.9483, 3.0309, 3.1017, 3.1637, 3.2187, 3.2680, 3.3127, 3.3536, 3.3912,
           3.4260, 3.4584, 3.4887, 3.5171, 3.5438, 3.5690, 3.5929, 3.6156, 3.6373, 3.6579, 3.6776, 3.6964, 3.7145, 3.7319,
           3.7486, 3.7647, 3.7802, 3.7952, 3.8097, 3.8237, 3.8373, 3.8504, 3.8632, 3.8756, 3.8876, 3.8993, 3.9107, 3.9219,
           3.9327, 3.9432, 3.9535, 3.9636, 3.9734, 3.9830, 3.9923],
    0.01: [2.5758, 2.9135, 3.1133, 3.2547, 3.3637, 3.4522, 3.5265, 3.5903, 3.6463, 3.6960, 3.7407, 3.7813, 3.8185, 3.8527,
           3.8843, 3.9138, 3.9414, 3.9674, 3.9918, 4.0148, 4.0367, 4.0575, 4.0773, 4.0962, 4.1142, 4.1315, 4.1481, 4.1641,
           4.1794, 4.1942, 4.2085, 4.2223, 4.2356, 4.2485, 4.2610, 4.2731, 4.2849, 4.2963, 4.3074, 4.3182, 4.3288, 4.3390,
           4.3490, 4.3587, 4.3683, 4.3775, 4.3866, 4.3955, 4.4041],
}


def rank_matrix(matrix, higher_is_better=False):
    """Rank the treatments within each block: rows are blocks (datasets), columns are treatments (methods).
    Rank 1 is the best; ties share the average rank."""
    m = np.asarray(matrix, dtype=float)
    if m.ndim != 2:
        raise ValueError('matrix must be two-dimensional (blocks x treatments)')
    if np.isnan(m).any():
        raise ValueError('the matrix has missing values; every treatment must be run on every block')
    return np.vstack([rankdata(-row if higher_is_better else row) for row in m])


def friedman(matrix, higher_is_better=False):
    """Friedman test for ``k`` methods on ``n`` datasets, with the Iman-Davenport F correction.

    Rows of ``matrix`` are datasets (blocks), columns are methods. The chi-square statistic is tie-corrected
    as in SciPy. Demsar (2006) recommends the F statistic, which is less conservative.
    """
    ranks = rank_matrix(matrix, higher_is_better)
    n, k = ranks.shape
    if k < 2 or n < 2:
        raise ValueError('need at least two methods and two datasets')
    sums = ranks.sum(axis=0)
    ties = float(sum(_tie_term(row) for row in np.asarray(matrix, dtype=float)))
    c = 1.0 - ties / (n * k * (k * k - 1.0))
    if c <= 0:
        return FriedmanResult(NAN, 1.0, k - 1, NAN, 1.0, (k - 1, (k - 1) * (n - 1)), sums / n, n, k)
    chi2 = (12.0 / (n * k * (k + 1.0)) * float((sums ** 2).sum()) - 3.0 * n * (k + 1.0)) / c
    p = _dist.chi2_sf(chi2, k - 1)
    denom = n * (k - 1.0) - chi2
    if denom > 0:
        f = (n - 1.0) * chi2 / denom
        pf = _dist.f_sf(f, k - 1, (k - 1) * (n - 1))
    else:
        f, pf = float('inf'), 0.0
    return FriedmanResult(float(chi2), float(p), k - 1, float(f), float(pf), (k - 1, (k - 1) * (n - 1)), sums / n, n, k)


def nemenyi_q(k, alpha=0.05):
    """Critical value q_alpha of the Nemenyi post-hoc test for ``k`` methods."""
    k = int(k)
    if k < 2:
        raise ValueError('k must be at least 2')
    for a, table in _NEMENYI_Q.items():
        if abs(a - alpha) < 1e-12 and k <= len(table) + 1:
            return table[k - 2]
    try:
        from scipy.stats import studentized_range
    except Exception as exc:                            # pragma: no cover - depends on the environment
        raise ValueError('built-in Nemenyi critical values cover alpha in {0.10, 0.05, 0.01} and k <= 50; '
                         'other settings need SciPy >= 1.7') from exc
    return float(studentized_range.ppf(1.0 - alpha, k, np.inf) / math.sqrt(2.0))


def nemenyi_cd(k, n, alpha=0.05):
    """Critical difference of average ranks: two of ``k`` methods compared on ``n`` datasets differ
    significantly when their average ranks differ by at least this much (Demsar, 2006)."""
    return nemenyi_q(k, alpha) * math.sqrt(k * (k + 1.0) / (6.0 * n))


def cd_cliques(mean_ranks, cd):
    """Maximal groups of methods whose average ranks all lie within ``cd`` of each other.

    Returns lists of indices into ``mean_ranks``; each list is one bar of a critical-difference diagram.
    """
    r = np.asarray(mean_ranks, dtype=float)
    order = np.argsort(r, kind='mergesort')
    rs = r[order]
    spans = []
    for i in range(rs.size):
        j = i
        while j + 1 < rs.size and rs[j + 1] - rs[i] < cd:
            j += 1
        if j > i:
            spans.append((i, j))
    maximal = [s for s in spans if not any(o != s and o[0] <= s[0] and s[1] <= o[1] for o in spans)]
    return [[int(order[t]) for t in range(i, j + 1)] for i, j in maximal]


# ================================================================================================ advice
def choose_test(n1, n2=None, paired=False):
    """Suggest a test for comparing two methods: ``(name, reason)``.

    The names are those accepted by :func:`expost.compare`. The advice follows the usual practice for a
    handful of training seeds: a t-test (paired when the seeds are shared), because rank tests cannot reach
    small p-values at such sample sizes.
    """
    n2 = n1 if n2 is None else n2
    if paired:
        if n1 < 2:
            return None, 'fewer than two shared seeds: no test is possible; report the numbers as they are'
        reason = ('the methods share %d seeds, so each seed is its own control and the paired t-test removes the '
                  'seed-to-seed variation' % n1)
        if n1 < 6:
            reason += ('; a Wilcoxon or sign-flip test cannot go below p = %.3g at this sample size'
                       % min_pvalue('wilcoxon', n1))
        return 'paired-t', reason
    if n1 < 2 or n2 < 2:
        return None, 'a method has fewer than two runs: no test is possible; report the numbers as they are'
    return 'welch', ('the runs are independent (%d and %d) and the variances need not be equal, so Welch\'s t-test '
                     'is the safe default' % (n1, n2))
