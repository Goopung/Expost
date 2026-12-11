# -*- coding: utf-8 -*-
"""The chart recommender: what it measures, what it ranks first for each shape of data, and that every
form it suggests can actually be produced."""
import contextlib
import io
import os
import unittest
import warnings

import helpers                      # noqa: F401  (first: it puts the source of this checkout on the import path)

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                              # noqa: E402
import numpy as np                                                           # noqa: E402

import expost                                                                # noqa: E402
from expost import GOALS, Results, Table, auto_plot, profile, recommend, style   # noqa: E402


def shapes():
    """Named data shapes that the tests below go through."""
    rng = np.random.default_rng(7)
    return {
        'grid, small differences': Results.from_records(helpers.main_records()),
        'grid, large differences': Results.from_dict({'A': {'X': [10.0, 11.0, 12.0], 'Y': [14.0, 15.0, 16.0]},
                                                      'B': {'X': [30.0, 31.0, 29.0], 'Y': [35.0, 36.0, 34.0]},
                                                      'C': {'X': [20.0, 19.0, 21.0], 'Y': [26.0, 25.0, 27.0]}}, metric='loss'),
        'two methods, shared seeds': Results.from_dict({'Baseline': [10.0, 11.0, 12.0, 13.0, 14.0],
                                                        'Ours': [20.5, 21.0, 22.5, 23.0, 24.5]}, metric='accuracy'),
        'single runs': Results.from_dict({'A': [10.0], 'B': [30.0], 'C': [20.0]}, metric='accuracy'),
        'curves, one task': Results.from_records(helpers.curve_records(tasks=('T1',)), value='accuracy', group=False),
        'curves, several tasks': Results.from_records(helpers.curve_records(), value='accuracy'),
        'many data sets': Results.from_records(helpers.many_dataset_records()),
        'many runs': Results.from_records(helpers.many_run_records()),
        'quality and cost': Results.from_records(helpers.tradeoff_records()),
        'one sample': Results.from_dict({'values': rng.normal(size=6).tolist()}, paired=False),
        'one large sample': Results.from_dict({'values': rng.normal(size=200).tolist()}, paired=False),
        'summary only': Results.from_summary({'A': (71.2, 0.4, 5), 'B': (72.9, 0.5, 5), 'C': (70.5, 0.3, 5)}, metric='accuracy'),
        'different scales': Results.from_dict({'A': {'small': [1.0, 1.1, 1.2], 'large': [100.0, 110.0, 105.0]},
                                               'B': {'small': [1.4, 1.5, 1.3], 'large': [140.0, 150.0, 145.0]}}, metric='loss'),
        'unknown direction': Results.from_records([dict(r, value=r.pop('accuracy')) for r in helpers.many_dataset_records()]),
    }


class RecommendCase(unittest.TestCase):
    def setUp(self):
        style.reset_colors()
        style.use(venue='paper', palette='paper', style='paper', ours='auto')
        self.shapes = shapes()

    def tearDown(self):
        plt.close('all')
        style.reset_colors()

    def kinds(self, name, **kw):
        return [s.kind for s in recommend(self.shapes[name], **kw)]


class TestProfile(RecommendCase):
    def test_grid(self):
        P = profile(self.shapes['grid, small differences'])
        self.assertEqual((P.n_methods, P.n_groups, P.n_cells, P.n), (4, 3, 12, 5))
        self.assertEqual(P.metric, 'rare_error')
        self.assertEqual(P.metrics, ['rare_error', 'accuracy'])
        self.assertTrue(P.raw and P.paired and P.complete and P.has_seed)
        self.assertFalse(P.has_x or P.signed or P.unit_interval)
        self.assertIs(P.direction, False)
        self.assertEqual(P.group_name, 'dataset')
        self.assertTrue(0.05 < P.visible < 0.2)                               # differences are a small share of the level
        self.assertLess(P.scale_ratio, 1.5)
        self.assertEqual(P.total_runs, 60)
        self.assertIn('4 methods x 3 datasets', P.describe())
        self.assertIn('4 个方法 × 3 个 dataset', P.describe('zh'))

    def test_other_shapes(self):
        P = profile(self.shapes['curves, several tasks'])
        self.assertTrue(P.has_x and P.x_numeric)
        self.assertEqual((P.n_x, P.x_name, P.group_name), (12, 'step', 'task'))
        P = profile(self.shapes['summary only'])
        self.assertFalse(P.raw or P.paired)
        self.assertEqual(P.n, 5)
        P = profile(self.shapes['different scales'])
        self.assertGreater(P.scale_ratio, 50)
        P = profile(Results.from_dict({'A': [-1.0, -2.0], 'B': [1.0, 2.0]}))
        self.assertTrue(P.signed)
        self.assertIsNone(P.direction)
        P = profile(self.shapes['grid, small differences'], metric='accuracy')
        self.assertEqual(P.metric, 'accuracy')
        self.assertIs(P.direction, True)


class TestRules(RecommendCase):
    def test_small_differences_get_a_dot_plot_not_bars(self):
        rec = recommend(self.shapes['grid, small differences'])
        self.assertEqual([s.kind for s in rec], ['dot', 'table', 'facet:dot', 'forest'])
        self.assertEqual(rec.best.kwargs, {'metric': 'rare_error', 'sig': True})
        self.assertEqual(rec.best.code(), 'expost.dot(results, metric="rare_error", sig=True)')
        self.assertIn('bars starting at zero would flatten', rec.best.why)
        self.assertEqual(rec.best.title, 'Grouped dot plot')
        self.assertTrue(rec.best.is_figure)
        self.assertIs(rec.best_figure, rec.best)

    def test_large_differences_get_bars(self):
        self.assertEqual(self.kinds('grid, large differences')[0], 'bar')
        self.assertEqual(self.kinds('single runs')[0], 'bar')
        notes = ' '.join(recommend(self.shapes['single runs']).notes)
        self.assertIn('One run per cell', notes)

    def test_two_methods_on_shared_seeds_get_a_paired_plot(self):
        rec = recommend(self.shapes['two methods, shared seeds'])
        self.assertEqual(rec.best.kind, 'paired')
        self.assertIn('paired tests', ' '.join(rec.notes))
        self.assertIn('Wilcoxon signed-rank test cannot go below p = 0.0625', ' '.join(rec.notes))

    def test_ordered_setting_gets_lines(self):
        self.assertEqual(self.kinds('curves, one task')[0], 'line')
        rec = recommend(self.shapes['curves, several tasks'])
        self.assertEqual(rec.best.kind, 'facet:line')
        self.assertEqual(rec.best.code(), 'expost.facet(results, "line", metric="accuracy")')
        self.assertIn('fractions between 0 and 1', ' '.join(rec.notes))

    def test_many_data_sets_get_ranks_and_a_table(self):
        self.assertEqual(self.kinds('many data sets')[:3], ['cd', 'table', 'heatmap'])
        kinds = self.kinds('unknown direction')
        self.assertNotIn('cd', kinds)                                         # ranks need to know which way is better
        self.assertEqual(kinds[0], 'table')
        self.assertIn('whether higher is better', ' '.join(recommend(self.shapes['unknown direction']).notes))

    def test_many_runs_get_distributions(self):
        self.assertEqual(self.kinds('many runs'), ['box', 'violin', 'ecdf', 'hist'])
        self.assertEqual(self.kinds('one large sample')[0], 'hist')

    def test_quality_against_cost_gets_a_tradeoff_plot(self):
        rec = recommend(self.shapes['quality and cost'])
        self.assertEqual(rec.best.kind, 'tradeoff')
        self.assertEqual(rec.best.kwargs, {'x': 'latency_ms', 'y': 'accuracy'})
        self.assertIn('never two y axes', ' '.join(rec.notes))
        named = recommend(self.shapes['quality and cost'], metric='accuracy')
        self.assertNotEqual(named.best.kind, 'tradeoff')                      # one metric was asked for

    def test_one_number_is_not_a_figure(self):
        rec = recommend(self.shapes['one sample'])
        self.assertEqual(rec.best.kind, 'number')
        self.assertFalse(rec.best.is_figure)
        self.assertEqual(rec.best.code(), 'print(results.summary())')
        self.assertEqual(rec.best_figure.kind, 'strip')

    def test_summary_statistics_never_get_run_level_plots(self):
        kinds = self.kinds('summary only', top=20)
        self.assertEqual(kinds[0], 'dot')
        self.assertFalse(set(kinds) & {'box', 'violin', 'strip', 'hist', 'ecdf', 'paired', 'scatter'})

    def test_different_scales_get_their_own_axes(self):
        rec = recommend(self.shapes['different scales'])
        self.assertEqual(rec.best.kind, 'facet:dot')
        self.assertIs(rec.best.kwargs['sharey'], False)

    def test_the_note_on_pairing_says_what_compare_does(self):
        """Paired on shared seeds, paired on the common ones while runs are missing, unpaired otherwise: the
        note must describe the test that compare() will actually run on these data."""
        def data(seeds_of):
            return Results.from_records([{'method': m, 'seed': s, 'error': 30.0 - 2.0 * (m == 'Ours') + 0.3 * s + 0.07 * i * s}
                                         for i, (m, seeds) in enumerate(seeds_of.items()) for s in seeds])
        five = (1, 2, 3, 4, 5)
        cases = {'full': data({'Baseline': five, 'Other': five, 'Ours': five}),
                 'partial': data({'Baseline': five, 'Other': (1, 2, 3), 'Ours': (1, 2, 3, 4)}),
                 'none': data({'Baseline': (1, 2, 3), 'Other': (4, 5, 6), 'Ours': (7, 8, 9)})}
        said = {'full': 'All methods share their seeds, so comparisons use paired tests',
                'partial': 'The methods share only some of their seeds (3-5 runs per cell',
                'none': "so comparisons use Welch's unpaired t-test"}
        ran = {'full': {'paired t-test'}, 'partial': {'paired t-test'}, 'none': {"Welch's t-test"}}
        for name, R in cases.items():
            rec = recommend(R)
            self.assertEqual(rec.profile.pairing, name)
            notes = ' '.join(rec.notes)
            for other, phrase in said.items():
                self.assertEqual(phrase in notes, other == name, (name, other))
            self.assertEqual({r['test'] for r in expost.compare(R, target='Ours').rows}, ran[name])
        part = recommend(cases['partial'])
        self.assertIn('3-5 runs per cell on partly shared seeds', part.profile.describe())
        self.assertIn('每格 3-5 次运行（各方法部分共用种子）', part.profile.describe('zh'))
        self.assertIn('各方法只共用一部分种子', ' '.join(recommend(cases['partial'], lang='zh').notes))
        self.assertIn('the individual runs beside them', part.best.why)     # not "the 5 runs": some cells have 3
        self.assertIn('the 5 runs beside them', recommend(cases['full']).best.why)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')                                  # the loader warns about the pooled runs
            pooled = Results.from_records([{'method': m, 'kind': kd, 'seed': s, 'error': 30.0 - (m == 'Ours') + 0.2 * s + c}
                                           for m in ('Baseline', 'Ours') for kd, c in (('a', 0.0), ('b', 1.0))
                                           for s in (1, 2, 3)], value='error')
        rec = recommend(pooled)
        self.assertEqual((rec.profile.pairing, rec.profile.repeated), ('none', 2))
        self.assertIn('2 cells hold the same seed more than once', ' '.join(rec.notes))
        # lists in a dict carry no seeds: the note says that the pairs are an assumption, and how to drop it
        lists = {'Baseline': [30.0, 30.4, 30.9, 31.1], 'Ours': [28.1, 28.3, 28.9, 29.4]}
        rec = recommend(Results.from_dict(lists, metric='error'))
        self.assertTrue(rec.profile.paired and rec.profile.seeds_assumed)
        self.assertIn('4 runs per cell paired by position', rec.profile.describe())
        self.assertIn('每格 4 次运行（按位置配对）', rec.profile.describe('zh'))
        notes = ' '.join(rec.notes)
        self.assertIn('No seeds were given, so the runs are paired by their position in the lists', notes)
        self.assertIn('load them with paired=False', notes)
        self.assertNotIn('All methods share their seeds', notes)
        self.assertIn('a Wilcoxon signed-rank test cannot go below p = 0.125', notes)      # the rest of the note stays
        self.assertIn('按各列表中的位置配对', ' '.join(recommend(Results.from_dict(lists, metric='error'), lang='zh').notes))
        apart = recommend(Results.from_dict(lists, metric='error', paired=False))
        self.assertFalse(apart.profile.seeds_assumed)
        self.assertIn("so comparisons use Welch's unpaired t-test", ' '.join(apart.notes))

    def test_same_data_same_advice(self):
        a = recommend(self.shapes['grid, small differences']).to_text()
        b = recommend(Results.from_records(helpers.main_records())).to_text()
        self.assertEqual(a, b)

    def test_own_method_note(self):
        R = Results.from_dict({'Baseline': [1.0, 2.0, 3.0], 'MyNet': [2.0, 3.0, 4.5]}, metric='accuracy')
        self.assertIn('No method is marked as yours', ' '.join(recommend(R).notes))
        style.use(ours='MyNet')
        rec = recommend(R)
        self.assertNotIn('No method is marked as yours', ' '.join(rec.notes))
        style.use(ours=False)
        self.assertNotIn('No method is marked as yours', ' '.join(recommend(R).notes))


class TestGoalsAndOptions(RecommendCase):
    def test_goal_moves_matching_forms_up(self):
        grid = self.shapes['grid, small differences']
        self.assertEqual(recommend(grid, goal='table').best.kind, 'table')
        self.assertEqual(recommend(grid, goal='difference').best.kind, 'forest')
        self.assertEqual(recommend(grid, goal='ranking')[0].kind, 'table')
        self.assertIn('cd', [s.kind for s in recommend(grid, goal='ranking')])
        self.assertEqual(recommend(grid, goal='distribution').best.kind, 'facet:strip')
        self.assertEqual(recommend(grid, goal='relation').best.kind, 'scatter')
        self.assertEqual(recommend(grid, goal='tradeoff').best.kind, 'facet:tradeoff')
        self.assertEqual(recommend(self.shapes['curves, one task'], goal='trend').best.kind, 'line')

    def test_goal_that_does_not_fit(self):
        rec = recommend(self.shapes['two methods, shared seeds'], goal='trend')
        self.assertIn('None of the forms for the goal "trend" fits', rec.notes[0])
        self.assertTrue(any('no trend to draw' in n for n in rec.notes))
        with self.assertRaises(ValueError):
            recommend(self.shapes['many runs'], goal='beauty')
        self.assertEqual(sorted(GOALS), ['compare', 'difference', 'distribution', 'ranking', 'relation', 'table', 'tradeoff',
                                         'trend'])

    def test_group_metric_and_top(self):
        grid = self.shapes['grid, small differences']
        one = recommend(grid, group='D1', metric='rare_error')
        self.assertEqual(one.profile.n_groups, 1)
        self.assertEqual(one.best.kind, 'dot')
        self.assertEqual(len(recommend(grid, top=2)), 2)
        self.assertEqual(len(recommend(grid, top=0)), 1)
        with self.assertRaises(KeyError):
            recommend(grid, metric='nope')

    def test_plain_inputs(self):
        self.assertEqual(recommend({'Baseline': [71.2, 70.8, 71.5], 'Ours': [72.9, 72.4, 73.1]}).best.kind, 'dot')
        self.assertEqual(recommend([0.1, 0.4, 0.2]).best.kind, 'number')
        self.assertEqual(recommend(np.arange(50.0)).best.kind, 'hist')
        self.assertEqual(self.shapes['many runs'].recommend().best.kind, 'box')

    def test_chinese_output(self):
        rec = recommend(self.shapes['grid, small differences'], lang='zh')
        text = str(rec)
        self.assertIn('← 推荐', text)
        self.assertIn('分组点图', text)
        self.assertIn('备注', text)
        self.assertEqual(rec.best.title, '分组点图')
        english = str(recommend(self.shapes['grid, small differences']))
        self.assertIn('<- recommended', english)
        self.assertEqual([s.code() for s in rec], [s.code() for s in recommend(self.shapes['grid, small differences'])])

    def test_text_fits_the_terminal(self):
        """No line is wider than 96 columns (a CJK character takes two), none starts with closing punctuation."""
        for name, R in self.shapes.items():
            for lang in ('en', 'zh'):
                for line in str(recommend(R, lang=lang, top=20)).splitlines():
                    cols = sum(2 if ord(c) >= 0x2E80 else 1 for c in line)
                    self.assertLessEqual(cols, 96, '%s / %s: %r' % (name, lang, line))
                    self.assertNotIn(line.strip()[:1] or 'x', '，。；：、）》！？', '%s / %s: %r' % (name, lang, line))
        narrow = recommend(self.shapes['grid, small differences'], lang='zh').to_text(width=60)
        self.assertTrue(all(sum(2 if ord(c) >= 0x2E80 else 1 for c in line) <= 62 for line in narrow.splitlines()))

    def test_language_from_the_environment(self):
        old = os.environ.get('EXPOST_LANG')
        try:
            os.environ['EXPOST_LANG'] = 'zh_CN'
            self.assertEqual(recommend(self.shapes['many runs']).lang, 'zh')
            self.assertEqual(recommend(self.shapes['many runs'], lang='en').lang, 'en')
        finally:
            if old is None:
                os.environ.pop('EXPOST_LANG', None)
            else:
                os.environ['EXPOST_LANG'] = old


class TestEverySuggestionWorks(RecommendCase):
    def test_draw_all(self):
        """Whatever the recommender proposes can be produced, and the code line it prints does the same."""
        for name, R in self.shapes.items():
            rec = recommend(R, top=20)
            self.assertGreaterEqual(len(rec), 1, name)
            for s in rec:
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter('always')
                    out = s.draw(R)
                    if s.is_figure:
                        fig = out if hasattr(out, 'savefig') else out.figure
                        fig.canvas.draw()
                seen = [str(x.message) for x in w]
                if s.kind == 'table' and rec.profile.direction is None:      # the table says what it could not do
                    seen = [m for m in seen if 'cannot tell whether higher or lower is better' not in m]
                self.assertEqual(seen, [], '%s / %s' % (name, s.kind))
                if s.kind == 'table':
                    self.assertIsInstance(out, Table, name)
                elif s.kind == 'number':
                    self.assertGreaterEqual(len(out), 1, name)
                else:
                    self.assertTrue(expost.caption(out), '%s / %s' % (name, s.kind))
                plt.close('all')

    def test_code_lines_run(self):
        for name in ('grid, small differences', 'many data sets', 'quality and cost', 'curves, several tasks', 'one sample'):
            R = self.shapes[name]
            for s in recommend(R, top=20):
                with contextlib.redirect_stdout(io.StringIO()):
                    exec(s.code(), {'expost': expost, 'results': R})
                plt.close('all')

    def test_every_goal_on_every_shape(self):
        for name, R in self.shapes.items():
            for goal in GOALS:
                rec = recommend(R, goal=goal)
                self.assertGreaterEqual(len(rec), 1, '%s / %s' % (name, goal))
                self.assertTrue(str(rec).startswith('Data: '))


class TestAutoPlot(RecommendCase):
    def test_draws_the_first_figure(self):
        R = self.shapes['grid, small differences']
        ax = auto_plot(R)
        self.assertEqual(ax._expost_kind, 'dot')
        self.assertEqual(ax._expost_recommendation.best.kind, 'dot')
        fig = auto_plot(self.shapes['curves, several tasks'])
        self.assertTrue(hasattr(fig, 'savefig'))
        self.assertEqual(auto_plot(self.shapes['one sample'])._expost_kind, 'strip')   # the first form that is a figure

    def test_named_kind_and_overrides(self):
        R = self.shapes['grid, small differences']
        self.assertEqual(auto_plot(R, kind='bar', metric='accuracy').get_ylabel(), 'accuracy')
        self.assertTrue(hasattr(auto_plot(R, kind='facet:bar'), 'savefig'))
        ax = auto_plot(R, sig=False, highlight='Ours')
        self.assertNotIn('Brackets', expost.caption(ax))
        with self.assertRaises(ValueError):
            auto_plot(R, kind='pie')

    def test_explain_prints_the_choice(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            auto_plot(self.shapes['many runs'], explain=True)
        self.assertTrue(buf.getvalue().startswith('Chosen: Box plot\n    expost.box(results, metric="return")'))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            auto_plot(self.shapes['one sample'], explain=True, lang='zh')
        self.assertIn('自动选择', buf.getvalue())
        self.assertIn('排在最前的建议不是图', buf.getvalue())

    def test_results_shortcut(self):
        R = self.shapes['many runs']
        self.assertEqual(R.plot()._expost_kind, 'box')
        self.assertEqual(R.plot('ecdf')._expost_kind, 'ecdf')
        self.assertEqual(recommend(R).plot()._expost_kind, 'box')
        self.assertEqual(recommend(R).plot(2)._expost_kind, 'ecdf')


if __name__ == '__main__':
    unittest.main()
