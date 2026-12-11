# -*- coding: utf-8 -*-
"""compare(): which pairs, which test, the correction; rank_summary()."""
import math
import unittest

import helpers                      # noqa: F401  (first: it puts the source of this checkout on the import path)

import numpy as np

from expost import Results, compare, rank_summary
from expost import stats as st


class TestPairs(unittest.TestCase):
    def setUp(self):
        self.R = Results.from_records(helpers.main_records(), value='rare_error')

    def test_reference(self):
        c = compare(self.R, reference='Baseline')
        self.assertEqual(len(c), 3 * 3)
        self.assertEqual(set(c['b']), {'Baseline'})
        self.assertEqual(c.columns[:3], ['group', 'a', 'b'])

    def test_target_against_all_best_and_list(self):
        self.assertEqual(len(compare(self.R, target='Ours')), 9)
        best = compare(self.R, target='Ours', against='best')
        self.assertEqual(len(best), 3)
        self.assertEqual(set(best['b']), {'R-Drop'})                       # the lowest error among the others
        self.assertEqual(set(compare(self.R, target='Ours', against=['Mixup'])['b']), {'Mixup'})
        self.assertEqual(set(compare(self.R, target='Ours', against='Mixup')['b']), {'Mixup'})

    def test_all_pairs(self):
        c = compare(self.R)
        self.assertEqual(len(c), 3 * 6)
        self.assertIsNotNone(c.lookup('Ours', 'Mixup', group='D2'))
        self.assertIs(c.lookup('Mixup', 'Ours', group='D2'), c.lookup('Ours', 'Mixup', group='D2'))
        self.assertIsNone(c.lookup('Ours', 'Nobody'))

    def test_one_group_only(self):
        self.assertEqual(set(compare(self.R, target='Ours', group='D2')['group']), {'D2'})
        self.assertEqual(set(compare(self.R, target='Ours', group=['D1', 'D3'])['group']), {'D1', 'D3'})

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            compare(self.R, reference='Baseline', target='Ours')
        with self.assertRaises(ValueError):
            compare(self.R, target='Ours', test='anova-of-doom')
        with self.assertRaises(KeyError):
            compare(self.R, target='Nobody')
        with self.assertRaises(ValueError):
            compare(self.R, target='Ours', family='planet')


class TestTests(unittest.TestCase):
    def setUp(self):
        self.R = Results.from_records(helpers.main_records(), value='rare_error')

    def test_auto_is_paired_t_on_shared_seeds(self):
        r = compare(self.R, target='Ours', against=['Baseline'], group='D1')[0]
        a, b = self.R.values('Ours', 'D1'), self.R.values('Baseline', 'D1')
        ref = st.ttest_paired(a, b)
        self.assertEqual(r['test'], 'paired t-test')
        self.assertAlmostEqual(r['statistic'], ref.statistic)
        self.assertAlmostEqual(r['p'], ref.pvalue)
        self.assertEqual(r['df'], 4)
        self.assertAlmostEqual(r['diff'], float(np.mean(a - b)))
        self.assertAlmostEqual(r['ci_low'], ref.ci[0])
        self.assertTrue(r['ci_low'] < r['diff'] < r['ci_high'])
        self.assertEqual(r['better'], 'Ours')                              # lower error is better
        self.assertEqual((r['n_a'], r['n_b']), (5, 5))

    def test_auto_is_welch_without_seeds(self):
        rows = [dict(r, seed=None) for r in helpers.main_records()]
        R = Results.from_records(rows, value='rare_error', seed=False)
        r = compare(R, target='Ours', against=['Baseline'], group='D1')[0]
        ref = st.ttest_ind(R.values('Ours', 'D1'), R.values('Baseline', 'D1'), equal_var=False)
        self.assertEqual(r['test'], "Welch's t-test")
        self.assertAlmostEqual(r['p'], ref.pvalue)
        with self.assertRaises(ValueError):
            compare(R, target='Ours', test='wilcoxon')                     # needs shared seeds

    def test_pairs_that_were_only_assumed_are_named(self):
        """Lists in a dict carry no seeds. When a paired test runs on them, the comparison says under its table
        that the pairs came from the position in the lists; nothing is added when the seeds were given."""
        data = {'Baseline': [71.2, 70.8, 71.5, 71.4], 'Ours': [72.9, 72.4, 73.1, 72.6]}
        c = compare(data, reference='Baseline')
        self.assertEqual(c[0]['test'], 'paired t-test')
        self.assertEqual(len(c.notes), 1)
        self.assertIn('paired by their position in the lists', c.notes[0])
        self.assertIn('paired=False', c.notes[0])
        self.assertEqual(str(c), c.to_text() + '\nnote: ' + c.notes[0])
        self.assertEqual(repr(c), str(c))
        self.assertIn('<p>note: no seeds were given', c._repr_html_())
        self.assertEqual(list(c.significant().notes), list(c.notes))       # a filtered copy keeps it
        for other in (compare(Results.from_dict(data, paired=False), reference='Baseline'),     # said to be independent
                      compare(Results.from_dict(data, paired=True), reference='Baseline'),      # said to be paired
                      compare(Results.from_dict(data), reference='Baseline', test='welch'),     # no paired test was run
                      compare(self.R, target='Ours', group='D1')):                               # real seeds
            self.assertEqual(list(other.notes), [])
            self.assertEqual(str(other), other.to_text())
            self.assertNotIn('<p>', other._repr_html_())
        self.assertEqual(compare(Results.from_dict(data, paired=False), reference='Baseline')[0]['test'], "Welch's t-test")

    def test_named_tests(self):
        for name, label in (('paired-t', 'paired t-test'), ('welch', "Welch's t-test"), ('student', "Student's t-test"),
                            ('wilcoxon', 'Wilcoxon signed-rank test'), ('mannwhitney', 'Mann-Whitney U test'),
                            ('permutation', 'permutation test'), ('sign', 'sign test')):
            c = compare(self.R, target='Ours', against=['Baseline'], group='D1', test=name)
            self.assertEqual(c[0]['test'], label, name)
            self.assertTrue(0.0 <= c[0]['p'] <= 1.0, name)
            self.assertFalse(math.isnan(c[0]['ci_low']), name)

    def test_wilcoxon_floor_with_five_pairs(self):
        r = compare(self.R, target='Ours', against=['Baseline'], group='D1', test='wilcoxon')[0]
        self.assertAlmostEqual(r['p'], 2.0 / 32.0)                         # 2 / 2^5: the smallest two-sided p there is
        self.assertEqual(r['sig'], '')

    def test_one_sided(self):
        two = compare(self.R, target='Ours', against=['Baseline'], group='D1')[0]['p']
        less = compare(self.R, target='Ours', against=['Baseline'], group='D1', alternative='less')[0]['p']
        greater = compare(self.R, target='Ours', against=['Baseline'], group='D1', alternative='greater')[0]['p']
        self.assertAlmostEqual(less, two / 2.0)
        self.assertAlmostEqual(greater, 1.0 - two / 2.0)

    def test_single_runs_get_no_test(self):
        R = Results.from_dict({'A': [1.0], 'B': [2.0]}, metric='accuracy')
        r = compare(R, reference='A')[0]
        self.assertTrue(math.isnan(r['p']))
        self.assertEqual(r['test'], '')
        self.assertIn('fewer than two runs', r['note'])
        self.assertEqual(r['better'], 'B')

    def test_summary_statistics(self):
        R = Results.from_summary({'A': (71.2, 0.4, 5), 'B': (72.9, 0.5, 5)}, metric='accuracy')
        r = compare(R, reference='A')[0]
        ref = st.ttest_from_stats(72.9, 0.5, 5, 71.2, 0.4, 5, equal_var=False)
        self.assertAlmostEqual(r['p'], ref.pvalue)
        self.assertIn('summary statistics', r['note'])
        with self.assertRaises(ValueError):
            compare(R, reference='A', test='wilcoxon')

    def test_at_last_x(self):
        R = Results.from_records(helpers.curve_records(), value='accuracy')
        c = compare(R, target='Ours')
        self.assertEqual(set(c['x']), {12000.0})
        self.assertEqual(len(c), 2)
        first = compare(R, target='Ours', x='first')
        self.assertEqual(set(first['x']), {1000.0})

    def test_several_metrics(self):
        R = Results.from_records(helpers.main_records())
        c = compare(R, target='Ours', against='best')
        self.assertEqual(len(c), 2 * 3)
        self.assertEqual(set(c['metric']), {'rare_error', 'accuracy'})
        self.assertEqual(set(c.where(metric='accuracy')['better']), {'Ours'})


class TestCorrection(unittest.TestCase):
    def setUp(self):
        self.R = Results.from_records(helpers.main_records(), value='rare_error')

    def test_holm_within_group(self):
        c = compare(self.R, target='Ours')
        for g in self.R.groups:
            rows = c.where(group=g)
            np.testing.assert_allclose(rows['p_adj'], st.adjust_pvalues(rows['p'], 'holm'))
        self.assertTrue(all(pa >= p for pa, p in zip(c['p_adj'], c['p'])))
        self.assertEqual(c.describe(), 'paired t-test (two-sided), p-values Holm-corrected within each group')

    def test_family_all_and_none(self):
        c = compare(self.R, target='Ours', family='all')
        np.testing.assert_allclose(c['p_adj'], st.adjust_pvalues(c['p'], 'holm'))
        self.assertEqual(c.describe(), 'paired t-test (two-sided), p-values Holm-corrected over all 9 comparisons')
        n = compare(self.R, target='Ours', correction='none')
        np.testing.assert_allclose(n['p_adj'], n['p'])
        self.assertIn('no correction', n.describe())
        np.testing.assert_allclose(compare(self.R, target='Ours', correction=None)['p_adj'], n['p'])
        with self.assertRaises(ValueError):
            compare(self.R, target='Ours', family='table')

    def test_the_description_says_what_was_done(self):
        """A correction over families of one p-value changes nothing, and the sentence must not claim it did."""
        best = compare(self.R, target='Ours', against='best')                 # one comparison per data set
        np.testing.assert_allclose(best['p_adj'], best['p'])
        self.assertEqual(best.max_family, 1)
        self.assertEqual(best.describe(), 'paired t-test (two-sided), one comparison per group, p-values not corrected for '
                                          'multiple comparisons')
        strict = compare(self.R, target='Ours', against='best', family='all')
        self.assertEqual(strict.describe(), 'paired t-test (two-sided), p-values Holm-corrected over all 3 comparisons')
        self.assertTrue(all(pa >= p for pa, p in zip(strict['p_adj'], strict['p'])))
        self.assertGreater(max(pa / p for pa, p in zip(strict['p_adj'], strict['p'])), 1.5)
        one = compare(self.R, target='Ours', against='Baseline', group='D1')
        self.assertEqual(one.describe(), 'paired t-test (two-sided), a single comparison')
        within = compare(self.R, target='Ours', group='D1')                   # one group, three comparisons
        self.assertEqual(within.describe(), 'paired t-test (two-sided), p-values Holm-corrected over all 3 comparisons')
        both = compare(Results.from_records(helpers.main_records()), target='Ours')
        self.assertEqual(both.describe(), 'paired t-test (two-sided), p-values Holm-corrected within each group and metric')
        self.assertEqual((best.against, both.against, compare(self.R, reference='Baseline').against), ('best', 'all', None))
        self.assertEqual(best.where(group='D1').describe(), 'paired t-test (two-sided), a single comparison')

    def test_other_corrections(self):
        base = compare(self.R, target='Ours', family='all', correction='none')['p']
        for name in ('bonferroni', 'fdr_bh', 'bh', 'by', 'hochberg', 'sidak'):
            c = compare(self.R, target='Ours', family='all', correction=name)
            canon = {'fdr_bh': 'bh'}.get(name, name)
            np.testing.assert_allclose(c['p_adj'], st.adjust_pvalues(base, canon), err_msg=name)

    def test_marks_follow_the_adjusted_p(self):
        c = compare(self.R, target='Ours', alpha=(0.05, 0.01, 0.001))
        for r in c:
            want = '*' * sum(1 for a in (0.05, 0.01, 0.001) if r['p_adj'] < a)
            self.assertEqual(r['sig'], want)
        self.assertEqual(len(c.significant(0.05)), sum(1 for p in c['p_adj'] if p < 0.05))


class TestRanks(unittest.TestCase):
    def test_clear_order(self):
        R = Results.from_records(helpers.many_dataset_records())
        rs = rank_summary(R)
        self.assertEqual(rs.n, 12)
        self.assertEqual(rs.frame['method'], ['Ours', 'MLP', 'Boosting', 'Forest', 'SVM', 'kNN'])
        np.testing.assert_allclose(rs.frame['mean_rank'], [1, 2, 3, 4, 5, 6])
        self.assertAlmostEqual(rs.cd, st.nemenyi_cd(6, 12, 0.05))
        self.assertLess(rs.friedman.pvalue, 1e-6)
        self.assertIn('Nemenyi critical difference', str(rs))
        for clique in rs.cliques:                                           # members are within one CD of each other
            ranks = [rs.mean_ranks[rs.methods.index(m)] for m in clique]
            self.assertLessEqual(max(ranks) - min(ranks), rs.cd + 1e-9)

    def test_direction(self):
        R = Results.from_records(helpers.main_records(n_datasets=5), value='rare_error')
        self.assertEqual(rank_summary(R).frame['method'][0], 'Ours')        # lower error ranks first
        self.assertEqual(rank_summary(R, higher_is_better=True).frame['method'][0], 'Baseline')

    def test_requirements(self):
        with self.assertRaises(ValueError):
            rank_summary(Results.from_dict({'A': {'x': [1, 2]}, 'B': {'x': [2, 3]}}, metric='accuracy'))   # one group
        with self.assertRaises(ValueError):
            rank_summary(Results.from_dict({'A': {'x': [1], 'y': [2]}, 'B': {'x': [2], 'y': [3]}}))        # direction
        rows = [r for r in helpers.many_dataset_records() if not (r['method'] == 'SVM' and r['dataset'] == 'D03')]
        with self.assertRaises(ValueError):
            rank_summary(Results.from_records(rows))                                                        # a hole


if __name__ == '__main__':
    unittest.main()
