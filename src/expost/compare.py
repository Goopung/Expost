# -*- coding: utf-8 -*-
"""Comparing methods: pairwise tests with multiple-comparison correction, and ranks across datasets."""
from __future__ import annotations

import math

import numpy as np

from . import stats as _st
from ._frame import Frame
from .data import Results, _tidy, load

__all__ = ['compare', 'Comparison', 'rank_summary', 'RankSummary', 'TESTS']

TESTS = ('auto', 'paired-t', 'welch', 'student', 'wilcoxon', 'mannwhitney', 'permutation', 'sign')
_ALIASES = {'t': 'auto', 'ttest': 'auto', 'paired': 'paired-t', 'paired_t': 'paired-t', 'ttest_rel': 'paired-t',
            'ttest_paired': 'paired-t', 'ttest_ind': 'welch', 'welch-t': 'welch', 'unpaired': 'welch',
            'mwu': 'mannwhitney', 'mann-whitney': 'mannwhitney', 'ranksum': 'mannwhitney', 'signed-rank': 'wilcoxon',
            'perm': 'permutation'}
_PAIRED_ONLY = ('paired-t', 'wilcoxon', 'sign')
_TEST_TEXT = {'paired-t': 'paired t-test', 'welch': "Welch's t-test", 'student': "Student's t-test",
              'wilcoxon': 'Wilcoxon signed-rank test', 'mannwhitney': 'Mann-Whitney U test',
              'permutation': 'permutation test', 'sign': 'sign test'}
_CORRECTION_TEXT = {'holm': 'Holm', 'bonferroni': 'Bonferroni', 'sidak': 'Sidak', 'hochberg': 'Hochberg',
                    'bh': 'Benjamini-Hochberg', 'by': 'Benjamini-Yekutieli'}


class Comparison(Frame):
    """Table of pairwise comparisons, one row per pair ``(a, b)``; ``diff`` is ``mean(a) - mean(b)``.

    Columns: ``a, b, n_a, n_b, mean_a, mean_b, diff, ci_low, ci_high, test, statistic, df, p, p_adj, sig,
    effect, better, note`` (plus ``metric``, ``group`` and ``x`` when the results have them). ``p_adj`` is the
    p-value after the multiple-comparison correction and ``sig`` the marks it earns.
    """
    alpha = (0.05, 0.01, 0.001)
    correction = 'holm'
    family = 'group'
    alternative = 'two-sided'
    reference = None
    target = None
    against = None
    max_family = 0                      # size of the largest family of p-values that were corrected together
    notes = ()                          # what holds for the whole table, e.g. that the pairing was assumed

    def __str__(self):
        return self.to_text() + ''.join('\nnote: ' + n for n in self.notes)

    __repr__ = __str__

    def _repr_html_(self):
        import html
        return Frame._repr_html_(self) + ''.join('<p>note: %s</p>' % html.escape(n) for n in self.notes)

    def lookup(self, a, b, group=None, metric=None):
        """The row comparing ``a`` with ``b`` (in either order), or ``None``."""
        for r in self.rows:
            if group is not None and r.get('group', group) != group:
                continue
            if metric is not None and r.get('metric', metric) != metric:
                continue
            if (r['a'], r['b']) in ((a, b), (b, a)):
                return r
        return None

    def significant(self, alpha=0.05):
        """The rows whose adjusted p-value is below ``alpha``."""
        return self.where(p_adj=lambda p: p is not None and not math.isnan(p) and p < alpha)

    def describe(self):
        """One sentence stating the test and what was corrected, for a caption or the methods section.

        It says what was done, not what was asked for: when every family holds a single comparison (as with
        ``against="best"``, one test per data set), a correction "within each group" changes nothing, and
        the sentence says that the p-values are uncorrected.
        """
        tests = []
        for t in self.column('test'):
            if t and t not in tests:
                tests.append(t)
        if not tests:
            return 'No test could be run.'
        sided = {'two-sided': 'two-sided', 'greater': 'one-sided', 'less': 'one-sided'}[self.alternative]
        s = ' / '.join(tests) + ' (%s)' % sided
        tested = [r for r in self.rows if r.get('test')]
        if len(tested) == 1:
            return s + ', a single comparison'
        if not self.correction or self.correction == 'none':
            return s + ', no correction for multiple comparisons'
        name = _CORRECTION_TEXT.get(self.correction, self.correction)
        units = [u for u in ('group', 'metric') if len(set(r.get(u) for r in tested)) > 1]
        if self.family == 'group' and units:
            unit = ' and '.join(units)
            if self.max_family <= 1:
                return s + ', one comparison per %s, p-values not corrected for multiple comparisons' % unit
            return s + ', p-values %s-corrected within each %s' % (name, unit)
        return s + ', p-values %s-corrected over all %d comparisons' % (name, len(tested))


def _run_test(name, va, vb, paired_vals, alternative, level, seed):
    """Run one named test. ``paired_vals`` is (a, b) aligned on common seeds or None."""
    if name in _PAIRED_ONLY and paired_vals is None:
        raise ValueError("the %s needs runs that share seeds (give the results a seed column)" % _TEST_TEXT[name])
    if name == 'paired-t':
        return _st.ttest_paired(paired_vals[0], paired_vals[1], alternative=alternative, level=level), True
    if name == 'wilcoxon':
        return _st.wilcoxon(paired_vals[0], paired_vals[1], alternative=alternative), True
    if name == 'sign':
        return _st.sign_test(paired_vals[0], paired_vals[1], alternative=alternative), True
    if name == 'permutation':
        if paired_vals is not None:
            return _st.permutation_test(paired_vals[0], paired_vals[1], paired=True, alternative=alternative, seed=seed), True
        return _st.permutation_test(va, vb, paired=False, alternative=alternative, seed=seed), False
    if name == 'welch':
        return _st.ttest_ind(va, vb, equal_var=False, alternative=alternative, level=level), False
    if name == 'student':
        return _st.ttest_ind(va, vb, equal_var=True, alternative=alternative, level=level), False
    if name == 'mannwhitney':
        return _st.mannwhitney(va, vb, alternative=alternative), False
    raise ValueError('unknown test %r; choose from %s' % (name, ', '.join(TESTS)))


def compare(results, reference=None, target=None, against='all', metric=None, group=None, x=None, test='auto',
            alternative='two-sided', correction='holm', family='group', alpha=(0.05, 0.01, 0.001), level=0.95,
            higher_is_better=None, seed=0):
    """Test the differences between methods.

    Which pairs:

    * ``reference="Baseline"``: every other method against the baseline (``a`` = method, ``b`` = baseline).
    * ``target="Ours"``: your method against each other method (``against="all"``), against only the
      strongest other method of each group (``against="best"``, the convention of many result tables), or
      against the listed ones (``against=["A", "B"]``).
    * neither: all pairs.

    ``test="auto"`` runs a paired t-test when the two methods share seeds and Welch's t-test otherwise; the
    other names are ``paired-t``, ``welch``, ``student``, ``wilcoxon``, ``mannwhitney``, ``permutation`` and
    ``sign``. P-values are corrected for multiple comparisons with ``correction`` (default Holm) within each
    group (``family="group"``) or over the whole table (``family="all"``).

    With an ``x`` role (learning curves) the comparison is made at ``x`` (default: the last value).
    """
    R = load(results).require_values('a comparison')
    if reference is not None and target is not None:
        raise ValueError('give either reference= or target=, not both')
    test = _ALIASES.get(str(test).lower(), str(test).lower())
    if test not in TESTS:
        raise ValueError('unknown test %r; choose from %s' % (test, ', '.join(TESTS)))
    correction = {'fdr_bh': 'bh', 'fdr': 'bh', None: 'none', False: 'none'}.get(correction, correction)
    metrics = R.metrics if metric is None else [R._metric(metric)]
    groups = R.groups if group is None else ([R._group(g) for g in group] if isinstance(group, (list, tuple))
                                             else [R._group(group)])
    xv = R._xval(x)
    rows, blocks = [], []
    by_position = False                                  # a paired test ran on pairs that were only assumed
    for k in metrics:
        hib = higher_is_better if higher_is_better is not None else R.direction(k)
        if isinstance(hib, dict):
            hib = hib.get(k)
        for g in groups:
            present = [m for m in R.methods if (k, g, m, xv) in R._index() or (k, g, m, xv) in R._summ]
            if reference is not None:
                ref = R._method(reference)
                pairs = [(m, ref) for m in present if m != ref] if ref in present else []
            elif target is not None:
                tgt = R._method(target)
                others = [m for m in present if m != tgt]
                if tgt not in present:
                    pairs = []
                elif against == 'all':
                    pairs = [(tgt, m) for m in others]
                elif against == 'best':
                    if hib is None:
                        raise ValueError('against="best" needs to know which way is better: pass higher_is_better=')
                    if others:
                        means = [R.stat(m, g, k, xv).mean for m in others]
                        best = others[int(np.nanargmax(means) if hib else np.nanargmin(means))]
                        pairs = [(tgt, best)]
                    else:
                        pairs = []
                else:
                    wanted = [R._method(m) for m in ([against] if isinstance(against, str) else against)]
                    pairs = [(tgt, m) for m in wanted if m in others]
            else:
                pairs = [(a, b) for i, a in enumerate(present) for b in present[i + 1:]]
            block = []
            for a, b in pairs:
                sa, sb = R.stat(a, g, k, xv), R.stat(b, g, k, xv)
                row = {}
                if len(R.metrics) > 1:
                    row['metric'] = k
                if R.has_group:
                    row['group'] = g
                if R.has_x:
                    row['x'] = _tidy(xv)
                row.update(a=a, b=b, n_a=sa.n, n_b=sb.n, mean_a=sa.mean, mean_b=sb.mean, diff=sa.mean - sb.mean,
                           ci_low=float('nan'), ci_high=float('nan'), test='', statistic=float('nan'), df=float('nan'),
                           p=float('nan'), p_adj=float('nan'), sig='', effect=float('nan'), better='', note='')
                notes = []
                raw = R.has_raw(a, g, k, xv) and R.has_raw(b, g, k, xv)
                if raw:
                    va, vb = R.values(a, g, k, xv), R.values(b, g, k, xv)
                    pv = R.paired(a, b, g, k, xv)
                    if pv is not None and len(pv[2]) < 2:
                        pv = None
                    name = test
                    if name == 'auto':
                        name = 'paired-t' if pv is not None else 'welch'
                        if min(va.size, vb.size) < 2:
                            name = None
                            notes.append('fewer than two runs: no test')
                    if name is not None:
                        if pv is not None and (len(pv[2]) < va.size or len(pv[2]) < vb.size) and \
                                (name in _PAIRED_ONLY or name == 'permutation'):
                            notes.append('paired on the %d common seeds' % len(pv[2]))
                        res, was_paired = _run_test(name, va, vb, (pv[0], pv[1]) if pv is not None else None,
                                                    alternative, level, seed)
                        row.update(test=_TEST_TEXT[name], statistic=res.statistic, p=res.pvalue,
                                   df=res.df if not isinstance(res.df, tuple) else float('nan'))
                        if name in ('paired-t', 'welch', 'student'):
                            row.update(ci_low=res.ci[0], ci_high=res.ci[1], effect=res.effect)
                        else:
                            row['effect'] = (_st.cohens_d(pv[0], pv[1], paired=True) if was_paired
                                             else _st.cohens_d(va, vb))
                            if was_paired:
                                ci = _st.ttest_paired(pv[0], pv[1], level=level).ci
                            else:
                                ci = _st.ttest_ind(va, vb, level=level).ci
                            row.update(ci_low=ci[0], ci_high=ci[1])
                        if was_paired:
                            row['diff'] = float(np.mean(pv[0] - pv[1]))
                            by_position = by_position or bool(R.seeds_assumed)
                        notes.extend(res.notes)
                else:
                    if test not in ('auto', 'welch', 'student'):
                        raise ValueError('only summary statistics are stored for %s or %s; use test="welch"' % (a, b))
                    if sa.n >= 2 and sb.n >= 2 and not (math.isnan(sa.std) or math.isnan(sb.std)):
                        res = _st.ttest_from_stats(sa.mean, sa.std, sa.n, sb.mean, sb.std, sb.n,
                                                   equal_var=(test == 'student'), alternative=alternative, level=level)
                        row.update(test=_TEST_TEXT['student' if test == 'student' else 'welch'], statistic=res.statistic,
                                   p=res.pvalue, df=res.df, ci_low=res.ci[0], ci_high=res.ci[1], effect=res.effect)
                        notes.append('from summary statistics')
                    else:
                        notes.append('summary statistics without a standard deviation or with n < 2: no test')
                if hib is not None and row['diff'] != 0 and not math.isnan(row['diff']):
                    row['better'] = a if (row['diff'] > 0) == bool(hib) else b
                row['note'] = '; '.join(notes)
                block.append(row)
            rows.extend(block)
            blocks.append(block)
    if family == 'all':
        blocks = [rows]
    elif family != 'group':
        raise ValueError("family must be 'group' or 'all'")
    for block in blocks:
        if not block:
            continue
        adj = _st.adjust_pvalues([r['p'] for r in block], correction)
        for r, p in zip(block, adj):
            r['p_adj'] = float(p)
            r['sig'] = _st.significance_marks(float(p), alpha)
    columns = [c for c in ('metric', 'group', 'x') if rows and c in rows[0]]
    columns += ['a', 'b', 'n_a', 'n_b', 'mean_a', 'mean_b', 'diff', 'ci_low', 'ci_high', 'test', 'statistic', 'df', 'p',
                'p_adj', 'sig', 'effect', 'better', 'note']
    out = Comparison(rows, columns)
    out.alpha, out.correction, out.family, out.alternative = tuple(alpha), correction, family, alternative
    out.reference, out.target = reference, target
    out.against = (against if isinstance(against, str) else list(against)) if target is not None else None
    out.max_family = max([sum(1 for r in block if r['test']) for block in blocks] or [0])
    if by_position:
        out.notes = ['no seeds were given, so the runs were paired by their position in the lists; load the results with '
                     'paired=False if the runs are independent']
    return out


class RankSummary(object):
    """Average ranks of the methods over the groups (datasets), with the Friedman test and Nemenyi's
    critical difference. ``frame`` lists the methods from best to worst; ``cliques`` are the groups of methods
    that the Nemenyi test cannot tell apart."""

    def __init__(self, methods, mean_ranks, friedman, cd, alpha, n, higher_is_better):
        self.methods = list(methods)
        self.mean_ranks = np.asarray(mean_ranks, dtype=float)
        self.friedman = friedman
        self.cd = cd
        self.alpha = alpha
        self.n = n
        self.higher_is_better = higher_is_better
        self.cliques = [[self.methods[i] for i in c] for c in _st.cd_cliques(self.mean_ranks, cd)]
        order = np.argsort(self.mean_ranks, kind='mergesort')
        self.frame = Frame([{'method': self.methods[i], 'mean_rank': float(self.mean_ranks[i])} for i in order])

    def __str__(self):
        s = self.frame.to_text() + '\n' + str(self.friedman)
        s += '\nNemenyi critical difference (alpha = %g): %.3f' % (self.alpha, self.cd)
        if self.cliques:
            s += '\nnot significantly different: ' + '; '.join(' ~ '.join(c) for c in self.cliques)
        return s

    __repr__ = __str__


def rank_summary(results, metric=None, alpha=0.05, higher_is_better=None, x=None):
    """Rank the methods within each group and average the ranks (Demsar, 2006).

    Each group is one block; a cell is summarised by its mean over seeds. The Friedman test asks whether the
    methods differ at all, and two methods differ under the Nemenyi test when their average ranks are more
    than ``cd`` apart. Meant for many groups (about five data sets or more); every method must be present in
    every group.
    """
    R = load(results).require_values('a ranking')
    k = R._metric(metric)
    hib = higher_is_better if higher_is_better is not None else R.direction(k)
    if hib is None:
        raise ValueError('ranking needs to know which way is better: pass higher_is_better=True or False')
    mat, methods, groups = R.matrix(k, x)
    if np.isnan(mat).any():
        missing = [(methods[i], groups[j]) for i, j in zip(*np.nonzero(np.isnan(mat)))][:3]
        raise ValueError('every method must have results in every group; missing e.g. %s' % (missing,))
    if len(groups) < 2 or len(methods) < 2:
        raise ValueError('ranking needs at least two methods and two groups')
    fr = _st.friedman(mat.T, higher_is_better=bool(hib))
    cd = _st.nemenyi_cd(len(methods), len(groups), alpha)
    return RankSummary(methods, fr.mean_ranks, fr, cd, alpha, len(groups), bool(hib))
