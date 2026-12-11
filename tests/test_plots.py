# -*- coding: utf-8 -*-
"""Every plot draws on the Agg backend, shows the right numbers, and records its caption."""
import math
import re
import unittest
import warnings

import helpers                      # noqa: F401  (first: it puts the source of this checkout on the import path)

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                              # noqa: E402
import numpy as np                                                           # noqa: E402
from matplotlib.collections import PolyCollection                           # noqa: E402

import expost                                                                # noqa: E402
from expost import Results, plots, style                                     # noqa: E402


class PlotCase(unittest.TestCase):
    def setUp(self):
        style.reset_colors()
        style.use(venue='paper', palette='paper', style='paper', font='auto', fontsize='auto', ours='auto', grid='auto',
                  tex=False, cjk='auto', scale=1.0)
        self.main = Results.from_records(helpers.main_records())
        self.err = self.main.filter(metric='rare_error')
        self.one = self.err.filter(group='D1')
        self.curves = Results.from_records(helpers.curve_records(), value='accuracy')
        self.many = Results.from_records(helpers.many_run_records())

    def tearDown(self):
        plt.close('all')
        style.reset_colors()

    def render(self, obj, quiet=True):
        """Lay the figure out and rasterise it; nothing may warn on the way."""
        fig = obj if hasattr(obj, 'savefig') else obj.figure
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            fig.canvas.draw()
        if quiet:
            self.assertEqual([str(x.message) for x in w], [])
        return fig

    def texts(self, ax):
        return [t.get_text() for t in ax.texts]


class TestBarAndDot(PlotCase):
    def test_grouped_bars_show_the_means(self):
        ax = expost.bar(self.err)
        self.render(ax)
        self.assertEqual(len(ax.patches), 4 * 3)
        mat, _, _ = self.err.matrix()
        np.testing.assert_allclose(sorted(p.get_height() for p in ax.patches), sorted(mat.ravel()))
        self.assertEqual(ax.get_ylim()[0], 0.0)                               # bars start at zero
        self.assertEqual([t.get_text() for t in ax.get_xticklabels()], ['D1', 'D2', 'D3'])
        self.assertEqual(sorted(t.get_text() for t in ax.get_legend().get_texts()), sorted(helpers.METHODS))
        self.assertEqual(ax.get_ylabel(), 'rare_error')
        cap = expost.caption(ax)
        self.assertEqual(cap, 'Bars show the mean over 5 runs; error bars show ±1 standard deviation; small dots are the '
                              'individual runs.')
        self.assertEqual(len(ax.figure.axes), 1)                              # never a second axis

    def test_bar_colours_follow_the_methods(self):
        ax = expost.bar(self.err)
        want = style.colors_for(helpers.METHODS)
        got = {matplotlib.colors.to_hex(p.get_facecolor()).upper() for p in ax.patches}
        self.assertEqual(got, set(want.values()))
        self.assertEqual(want['Ours'], '#B2182B')

    def test_single_group_needs_no_legend(self):
        ax = expost.bar(self.one, values=True, fmt='%.1f')
        self.render(ax)
        self.assertIsNone(ax.get_legend())
        self.assertEqual([t.get_text() for t in ax.get_xticklabels()], helpers.METHODS)
        means = [float(np.mean(self.one.values(m))) for m in helpers.METHODS]
        self.assertEqual(self.texts(ax), ['%.1f' % m for m in means])

    def test_legend_reads_along_the_rows(self):
        """A legend with several rows lists the methods in the order of the plot when read like text
        (matplotlib alone fills column by column: Baseline, Method B, Ours / Method A, Method C)."""
        def reading_order(leg, fig):
            r = fig.canvas.get_renderer()
            boxes = [(t.get_text(), t.get_window_extent(r)) for t in leg.get_texts()]
            line = max(b.height for _, b in boxes)
            return [name for name, b in sorted(boxes, key=lambda nb: (-round(nb[1].y0 / line), nb[1].x0))]

        names = ['Baseline', 'Method A', 'Method B', 'Method C', 'Ours']
        R = Results.from_records([{'method': m, 'dataset': d, 'seed': s, 'rare_error': 40.0 - i + 0.1 * s + j,
                                   'accuracy': 60.0 + i - 0.1 * s - j}
                                  for i, m in enumerate(names) for j, d in enumerate(('D1', 'D2')) for s in (1, 2, 3)])
        ax = expost.bar(R, metric='rare_error')
        fig = self.render(ax)
        leg = ax.get_legend()
        rows = {round(t.get_window_extent(fig.canvas.get_renderer()).y0) for t in leg.get_texts()}
        self.assertGreater(len(rows), 1)                                      # five names do not fit one row here
        self.assertEqual(reading_order(leg, fig), R.methods)
        fig = expost.facet(R, 'bar', by='metric', width='single')             # the shared legend of a grid, too
        self.render(fig)
        self.assertEqual(len(fig.legends), 1)
        self.assertEqual(reading_order(fig.legends[0], fig), R.methods)
        from expost import _draw
        for n in range(1, 13):                                                # every shape of legend
            for ncol in range(1, 7):
                items = list(range(n))
                cols = [list(c) for c in np.array_split(_draw.by_rows(items, ncol), ncol) if len(c)]   # as matplotlib splits
                shown = [cols[c][r] for r in range(len(cols[0])) for c in range(len(cols)) if r < len(cols[c])]
                self.assertEqual(shown, items, (n, ncol))

    def test_value_labels_fit_their_marks(self):
        """Numbers at the marks are written upwards where the marks are too narrow for them, stay inside
        the frame, and keep clear of each other and of the significance marks."""
        def numbers(ax):
            return [t for t in ax.texts if re.match(r'^\d+\.\d+$', t.get_text())]

        def boxes(ax, texts):
            r = ax.figure.canvas.get_renderer()
            return [t.get_window_extent(r) for t in texts], ax.get_window_extent(r)

        narrow = expost.bar(self.err, values=True)                            # twelve bars in one column
        self.render(narrow)
        labels = numbers(narrow)
        self.assertEqual(len(labels), 12)
        self.assertEqual({t.get_rotation() for t in labels}, {90.0})
        bb, frame = boxes(narrow, labels)
        self.assertTrue(all(b.y1 <= frame.y1 + 0.5 for b in bb))
        self.assertFalse(any(a.overlaps(b) for i, a in enumerate(bb) for b in bb[i + 1:]))

        roomy = expost.bar(self.one, values=True)                             # four bars: upright numbers fit
        self.render(roomy)
        labels = numbers(roomy)
        self.assertEqual({t.get_rotation() for t in labels}, {0.0})
        bb, frame = boxes(roomy, labels)
        self.assertTrue(all(b.y1 <= frame.y1 + 0.5 for b in bb))
        self.assertFalse(any(a.overlaps(b) for i, a in enumerate(bb) for b in bb[i + 1:]))

        lying = expost.bar(self.one, values=True, orient='h')                 # the numbers follow the bars
        self.render(lying)
        bb, frame = boxes(lying, numbers(lying))
        self.assertTrue(all(b.x1 <= frame.x1 + 0.5 for b in bb))

        both = expost.bar(self.err, values=True, sig=True)                    # brackets start above the numbers
        self.render(both)
        nums, stars = numbers(both), [t for t in both.texts if set(t.get_text()) == {'*'}]
        self.assertTrue(stars)
        nb, frame = boxes(both, nums)
        sb, _ = boxes(both, stars)
        self.assertFalse(any(a.overlaps(b) for a in nb for b in sb))
        self.assertTrue(all(b.y1 <= frame.y1 + 0.5 for b in nb + sb))

    def test_horizontal_sorted_highlighted(self):
        ax = expost.bar(self.one, orient='h', sort=True, highlight='Ours')
        self.render(ax)
        self.assertEqual([t.get_text() for t in ax.get_yticklabels()], ['Ours', 'R-Drop', 'Mixup', 'Baseline'])
        self.assertEqual(ax.get_xlim()[0], 0.0)
        colours = [matplotlib.colors.to_hex(p.get_facecolor()).upper() for p in ax.patches]
        self.assertEqual(colours[0], '#B2182B')
        self.assertEqual(len(set(colours[1:])), 1)                            # the others share one grey

    def test_error_kinds(self):
        for error, text in (('sem', 'standard error'), ('ci', '95% confidence interval'), ('minmax', 'minimum to maximum'),
                            ('iqr', 'interquartile range')):
            ax = expost.bar(self.one, error=error)
            self.assertIn(text, expost.caption(ax), error)
        ax = expost.bar(self.one, error=None, points=False)
        self.assertEqual(expost.caption(ax), 'Bars show the mean over 5 runs.')
        self.assertIn('90% confidence', expost.caption(expost.bar(self.one, error='ci', level=0.9)))
        with self.assertRaises(ValueError):
            expost.bar(self.one, error='variance')

    def test_significance_brackets(self):
        ax = expost.bar(self.one, sig=True)
        self.render(ax)
        stars = [t for t in self.texts(ax) if set(t) == {'*'}]
        cmp_ = expost.compare(self.one, target='Ours')
        self.assertEqual(sorted(stars), sorted(r['sig'] for r in cmp_ if r['sig']))
        self.assertIn('Brackets: paired t-test (two-sided), p-values Holm-corrected', expost.caption(ax))
        top_of_bars = max(p.get_height() for p in ax.patches)
        self.assertGreater(ax.get_ylim()[1], top_of_bars)
        ax2 = expost.bar(self.one, sig={'reference': 'Baseline', 'test': 'welch'})
        self.assertIn("Welch's t-test", expost.caption(ax2))
        ax3 = expost.bar(self.one, sig=cmp_)
        self.assertEqual(expost.caption(ax3), expost.caption(ax))

    def test_dot_zooms_in_and_keeps_the_runs(self):
        ax = expost.dot(self.err, orient='v')
        self.render(ax)
        lo, hi = ax.get_ylim()
        self.assertGreater(lo, 20)                                            # no forced zero for a position encoding
        self.assertIn('Markers show the mean over 5 runs', expost.caption(ax))
        self.assertEqual(len(ax.get_legend().get_texts()), 4)
        ax = expost.dot(self.err, hue='group', connect=True, orient='v')
        self.render(ax)
        self.assertEqual([t.get_text() for t in ax.get_legend().get_texts()], ['D1', 'D2', 'D3'])
        self.assertEqual([t.get_text() for t in ax.get_xticklabels()], helpers.METHODS)

    def test_dot_turns_horizontal_for_long_names(self):
        R = Results.from_dict({'A rather long method name': [1.0, 2.0, 3.0], 'Short': [2.0, 3.0, 4.0]}, metric='loss')
        ax = expost.dot(R)
        self.render(ax)
        self.assertEqual([t.get_text() for t in ax.get_yticklabels()], ['A rather long method name', 'Short'])
        self.assertEqual(ax.get_xlabel(), 'loss')

    def test_summary_only_data(self):
        R = Results.from_summary({'A': (71.2, 0.4, 5), 'B': (72.9, 0.5, 5), 'C': (70.1, None, 1)}, metric='accuracy')
        ax = expost.bar(R)
        self.render(ax)
        self.assertEqual(sorted(p.get_height() for p in ax.patches), [70.1, 71.2, 72.9])
        self.assertIn('error bars', expost.caption(ax))
        self.assertNotIn('individual runs', expost.caption(ax))
        self.render(expost.dot(R))
        for fn in (expost.box, expost.violin, expost.strip, expost.hist, expost.ecdf):
            with self.assertRaises(ValueError):
                fn(R)

    def test_plain_dict_and_labels(self):
        ax = expost.bar({'base': [1.0, 2.0, 3.0], 'ours': [2.0, 3.0, 4.0]}, labels={'base': 'Baseline', 'value': 'Score'})
        self.assertEqual([t.get_text() for t in ax.get_xticklabels()], ['Baseline', 'ours'])
        self.assertEqual(ax.get_ylabel(), 'Score')

    def test_draws_into_given_axes(self):
        fig, axes = expost.subplots(1, 2)
        out = expost.bar(self.one, ax=axes[1])
        self.assertIs(out, axes[1])
        self.assertEqual(len(axes[0].patches), 0)

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            expost.bar(self.err, hue='seed')
        with self.assertRaises(ValueError):
            expost.bar(self.err, orient='diagonal')
        with self.assertRaises(KeyError):
            expost.bar(self.err, metric='nope')
        with self.assertRaises(KeyError):
            expost.bar(self.err, group='D9')
        with self.assertRaises(KeyError):
            expost.bar(self.one, highlight='Nobody')


class TestDistributions(PlotCase):
    def test_box(self):
        ax = expost.box(self.many)
        self.render(ax)
        boxes = [p for p in ax.patches if p.get_height() > 0]
        self.assertEqual(len(boxes), 3)
        v = self.many.values('Ours')
        q1, q3 = np.percentile(v, [25, 75])
        b = boxes[2]
        self.assertAlmostEqual(b.get_y(), q1)
        self.assertAlmostEqual(b.get_y() + b.get_height(), q3)
        self.assertIn('Boxes span the quartiles of 60 runs', expost.caption(ax))

    def test_violin_strip(self):
        ax = expost.violin(self.many)
        self.render(ax)
        self.assertEqual(len([c for c in ax.collections if isinstance(c, PolyCollection)]), 3)
        self.assertIn('kernel density estimate', expost.caption(ax))
        few = Results.from_dict({'A': [1.0, 2.0, 3.0], 'B': [2.0, 3.0, 4.0]})
        self.render(expost.violin(few))                                       # too few runs for a density: dots
        ax = expost.strip(self.one)
        self.render(ax)
        self.assertEqual(sum(len(c.get_offsets()) for c in ax.collections), 4 * 5)
        self.assertIn('Each dot is one run', expost.caption(ax))
        self.render(expost.box(self.err, orient='h'))

    def test_hist_and_ecdf(self):
        ax = expost.hist(self.many)
        self.render(ax)
        self.assertEqual(ax.get_ylabel(), 'Number of runs')
        self.assertEqual(ax.get_ylim()[0], 0.0)
        ticks = ax.get_yticks()
        self.assertTrue(np.allclose(ticks, np.round(ticks)))                  # counts are whole numbers
        self.assertEqual(expost.hist(self.many, density=True).get_ylabel(), 'Density')
        ax = expost.ecdf(self.many)
        self.render(ax)
        self.assertEqual(ax.get_ylim(), (0.0, 1.0))
        for line_ in ax.get_lines():
            y = line_.get_ydata()
            self.assertEqual((y[0], y[-1]), (0.0, 1.0))
            self.assertTrue(np.all(np.diff(y) >= 0))
        self.assertEqual(len(ax.get_lines()), 3)

    def test_one_plain_sample(self):
        ax = expost.hist([0.1, 0.4, 0.35, 0.8, 0.5, 0.45])
        self.render(ax)
        self.assertIsNone(ax.get_legend())
        self.render(expost.ecdf(np.array([3.0, 1.0, 2.0])))

    def test_groups_must_be_chosen(self):
        with self.assertRaises(ValueError):
            expost.hist(self.err)
        self.render(expost.hist(self.err, group='D2'))


class TestLines(PlotCase):
    def test_line_with_band(self):
        ax = expost.line(self.curves, group='T1')
        self.render(ax)
        self.assertEqual(len(ax.get_lines()), 2)
        self.assertEqual(len([c for c in ax.collections if isinstance(c, PolyCollection)]), 2)
        self.assertEqual(ax.get_xlabel(), 'step')
        self.assertEqual(ax.get_ylabel(), 'accuracy')
        ours = [l for l in ax.get_lines() if matplotlib.colors.to_hex(l.get_color()).upper() == '#B2182B'][0]
        np.testing.assert_allclose(ours.get_xdata(), np.arange(1, 13) * 1000.0)
        want = [float(np.mean(self.curves.values('Ours', 'T1', x=x))) for x in self.curves.xs]
        np.testing.assert_allclose(ours.get_ydata(), want)
        self.assertEqual(expost.caption(ax), 'Lines show the mean over 4 runs; shaded bands show ±1 standard deviation.')

    def test_options(self):
        ax = expost.line(self.curves, group='T1', band=False, runs=True, smooth=3, error='ci', end_labels=True)
        self.render(ax)
        self.assertIsNone(ax.get_legend())
        self.assertEqual(sorted(self.texts(ax)), ['Baseline', 'Ours'])
        cap = expost.caption(ax)
        self.assertIn('error bars show the 95% confidence interval', cap)
        self.assertIn('thin lines are the individual runs', cap)
        self.assertIn('moving average over 3 points', cap)
        self.assertEqual(len([l for l in ax.get_lines() if l.get_alpha() == 0.45]), 2 * 4)   # one thin line per run

    def test_end_labels_are_tied_to_their_lines(self):
        """Names at the line ends sit outside the frame, do not overlap, and each is joined to the end of
        its own line by a leader in that line's colour."""
        R = Results.from_records(helpers.curve_records(methods=('Baseline', 'Variant', 'Ours'), tasks=('T1',)), x='step')
        ax = expost.line(R, end_labels=True)
        fig = self.render(ax)
        r = fig.canvas.get_renderer()
        frame = ax.get_window_extent(r)
        notes = [t for t in ax.texts if t.get_text() in R.methods]
        self.assertEqual(len(notes), 3)
        def words(t):                                                         # the text alone, without its leader
            return matplotlib.text.Text.get_window_extent(t, r)
        boxes = [words(t) for t in notes]
        self.assertTrue(all(b.x0 >= frame.x1 for b in boxes))                 # beside the frame, not on the data
        self.assertTrue(all(b.x1 <= fig.bbox.x1 and b.y0 >= 0 and b.y1 <= fig.bbox.y1 for b in boxes))
        self.assertFalse(any(a.overlaps(b) for i, a in enumerate(boxes) for b in boxes[i + 1:]))
        colour_of = expost.colors_for(R.methods)
        for t in notes:
            m = t.get_text()
            self.assertEqual(matplotlib.colors.to_hex(t.arrow_patch.get_edgecolor()).upper(), colour_of[m])
            last = float(np.mean(R.values(m, x=R.xs[-1])))
            self.assertAlmostEqual(t.xy[1], last)                             # the leader starts where the line ends
            self.assertEqual(t.xy[0], float(R.xs[-1]))
        order = [t.get_text() for t in sorted(notes, key=lambda t: words(t).y0)]
        ends = sorted(R.methods, key=lambda m: float(np.mean(R.values(m, x=R.xs[-1]))))
        self.assertEqual(order, ends)                                         # same order as the lines
        self.assertEqual([t for t in notes if t.get_fontweight() == 'bold'][0].get_text(), 'Ours')
        self.render(expost.line(self.curves, group='T2', logx=True, logy=True, markers=False))

    def test_needs_x_and_one_group(self):
        with self.assertRaises(ValueError):
            expost.line(self.one)
        with self.assertRaises(ValueError):
            expost.line(self.curves)

    def test_ordered_text_x(self):
        rows = [{'method': m, 'budget': b, 'seed': s, 'acc': 0.5 + 0.1 * i + 0.05 * j + 0.01 * s}
                for j, m in enumerate(('A', 'B')) for i, b in enumerate(('small', 'medium', 'large')) for s in (1, 2, 3)]
        R = Results.from_records(rows)
        ax = expost.line(R)
        self.render(ax)
        self.assertEqual([t.get_text() for t in ax.get_xticklabels()], ['small', 'medium', 'large'])
        self.assertIn('error bars', expost.caption(ax))

    def test_from_curves(self):
        rng = np.random.default_rng(0)
        R = Results.from_curves({'A': rng.normal(size=(3, 20)).cumsum(axis=1), 'Ours': rng.normal(size=(3, 20)).cumsum(axis=1)},
                                metric='return', x_name='episode')
        ax = expost.line(R)
        self.render(ax)
        self.assertEqual(ax.get_xlabel(), 'episode')


class TestTwoMetrics(PlotCase):
    def test_scatter_runs_with_correlation(self):
        ax = expost.scatter(self.main, x='accuracy', y='rare_error', corr='spearman', fit=True)
        self.render(ax)
        markers = [l for l in ax.get_lines() if l.get_linestyle() == 'None']
        self.assertEqual(len(markers), 4)                                     # one series per method
        self.assertEqual(sum(len(l.get_xdata()) for l in markers), 60)        # every run is a point
        note = [t for t in self.texts(ax) if 'ρ' in t]
        self.assertEqual(len(note), 1)
        a = np.concatenate([self.main.values(m, g, 'accuracy') for g in self.main.groups for m in self.main.methods])
        b = np.concatenate([self.main.values(m, g, 'rare_error') for g in self.main.groups for m in self.main.methods])
        rho = expost.spearmanr(a, b)
        self.assertIn('ρ = %.2f' % rho.r, note[0])
        self.assertIn('n = 60', note[0])
        self.assertIn('Spearman', expost.caption(ax))
        self.assertEqual((ax.get_xlabel(), ax.get_ylabel()), ('accuracy', 'rare_error'))

    def test_scatter_cells_and_plain_arrays(self):
        ax = expost.scatter(self.main, x='accuracy', y='rare_error', level='cell', hue='group', corr='pearson')
        self.render(ax)
        self.assertEqual([t.get_text() for t in ax.get_legend().get_texts()], ['D1', 'D2', 'D3'])
        x = np.linspace(0, 1, 30)
        ax = expost.scatter(x=x, y=2 * x + 0.1, corr='pearson', identity=True, xlabel='predicted', ylabel='measured')
        self.render(ax)
        self.assertTrue(any('r = 1.00' in t for t in self.texts(ax)))
        self.assertEqual(ax.get_xlabel(), 'predicted')
        with self.assertRaises(ValueError):
            expost.scatter(self.main, x='accuracy', y='rare_error', corr='magic')
        with self.assertRaises(ValueError):
            expost.scatter(x=[1, 2, 3], y=[1, 2])

    def test_tradeoff_marks_the_pareto_front(self):
        R = Results.from_records(helpers.tradeoff_records())
        ax = expost.tradeoff(R, x='latency_ms', y='accuracy')
        self.render(ax)
        names = [t for t in self.texts(ax) if t in R.methods]
        self.assertEqual(sorted(names), sorted(R.methods))                    # every method is named on the plot
        self.assertIn('better', self.texts(ax))
        front = [l for l in ax.get_lines() if l.get_drawstyle().startswith('steps')]
        self.assertEqual(len(front), 1)
        cost = dict((m, float(np.mean(R.values(m, metric='latency_ms')))) for m in R.methods)
        np.testing.assert_allclose(front[0].get_xdata(), [cost['Small'], cost['Ours']])   # the others are dominated
        self.assertIn('Pareto front', expost.caption(ax))
        ax = expost.tradeoff(R, x='latency_ms', y='accuracy', annotate=False, pareto=False, hint=False, logx=True)
        self.render(ax)
        self.assertEqual(len(ax.get_legend().get_texts()), 5)

    def test_tradeoff_needs_directions(self):
        R = Results.from_dict({'A': [1.0, 2.0], 'B': [2.0, 3.0]}, metric='value')
        with self.assertRaises((ValueError, KeyError)):
            expost.tradeoff(R, x='value', y='other')


class TestMatrixAndPairs(PlotCase):
    def test_heatmap_of_results(self):
        ax = expost.heatmap(self.err)
        fig = self.render(ax)
        mat, methods, groups = self.err.matrix()
        self.assertEqual([t.get_text() for t in ax.get_yticklabels()], methods)
        self.assertEqual([t.get_text() for t in ax.get_xticklabels()], groups)
        cells = [t for t in self.texts(ax)]
        self.assertEqual(len(cells), mat.size)
        np.testing.assert_allclose(sorted(float(c) for c in cells), sorted(mat.ravel()), atol=0.0051)   # 2 decimals
        self.assertEqual(len(fig.axes), 2)                                    # the plot and its colour bar
        self.assertIn('rare_error', expost.caption(ax))

    def test_heatmap_numbers_fit_the_cells(self):
        """Twelve columns do not fit one column of the page with numbers in them: the figure takes the
        text width; told to stay narrow, the digits shrink, and are left out rather than overlap."""
        R = Results.from_records(helpers.many_dataset_records())

        def cells(ax):
            r = ax.figure.canvas.get_renderer()
            texts = [t for t in ax.texts if t.get_text()]
            return texts, [t.get_window_extent(r) for t in texts]

        wide = expost.heatmap(R)
        self.render(wide)
        self.assertAlmostEqual(wide.figure.get_size_inches()[0], 7.0)
        texts, bb = cells(wide)
        self.assertEqual(len(texts), len(R.methods) * 12)
        self.assertFalse(any(a.overlaps(b) for i, a in enumerate(bb) for b in bb[i + 1:]))
        self.assertTrue(expost.caption(wide).startswith('Cell colour and number:'))

        narrow = expost.heatmap(R, width='single')
        self.render(narrow)
        self.assertAlmostEqual(narrow.figure.get_size_inches()[0], 3.3125)
        texts, bb = cells(narrow)
        if texts:                                                             # smaller digits that fit ...
            self.assertLess(texts[0].get_fontsize(), 6.5)
            self.assertGreaterEqual(texts[0].get_fontsize(), 4.5)
            self.assertFalse(any(a.overlaps(b) for i, a in enumerate(bb) for b in bb[i + 1:]))
        else:                                                                 # ... or none, and the caption says so
            self.assertTrue(expost.caption(narrow).startswith('Cell colour:'))

        tiny = expost.heatmap(np.arange(60.0).reshape(2, 30) / 7.0, width='single', fmt='%.3f')
        self.assertEqual(len(tiny.texts), 0)                                  # thirty columns: colour alone
        self.assertTrue(expost.caption(tiny).startswith('Cell colour:'))
        forced = expost.heatmap(np.arange(60.0).reshape(2, 30) / 7.0, width='single', fmt='%.3f', annotate=True)
        self.assertEqual(len(forced.texts), 60)                               # asked for: printed regardless
        self.assertEqual(expost.heatmap(self.err).figure.get_size_inches()[0], 3.3125)   # a small table stays narrow
        self.assertEqual(expost.heatmap(self.err).texts[0].get_fontsize(), 6.5)
        with self.assertRaises(ValueError):
            expost.heatmap(self.err, annotate='yes')

    def test_heatmap_relative_is_diverging_around_zero(self):
        ax = expost.heatmap(self.err, relative_to='Baseline')
        self.render(ax)
        im = ax.images[0] if ax.images else ax.collections[0]
        lo, hi = im.get_clim()
        self.assertAlmostEqual(lo, -hi)
        self.assertIn('Baseline', expost.caption(ax))

    def test_heatmap_of_an_array(self):
        m = np.array([[0.9, 0.1, 0.0], [0.2, 0.7, 0.1], [0.0, 0.3, 0.7]])
        ax = expost.heatmap(m, row_labels=['cat', 'dog', 'bird'], col_labels=['cat', 'dog', 'bird'], fmt='%.2f', cbar=False)
        fig = self.render(ax)
        self.assertEqual(len(fig.axes), 1)
        self.assertEqual(self.texts(ax)[0], '0.90')
        self.assertEqual([t.get_text() for t in ax.get_yticklabels()], ['cat', 'dog', 'bird'])
        self.render(expost.heatmap(self.curves.filter(group='T1'), cols='x', annotate=False))

    def test_paired(self):
        ax = expost.paired(self.one, methods=['Baseline', 'Ours'])
        self.render(ax)
        seed_lines = [l for l in ax.get_lines() if len(l.get_xdata()) == 2 and list(l.get_xdata()) == [0.0, 1.0]]
        self.assertEqual(len(seed_lines), 5)
        a, b = self.one.values('Baseline'), self.one.values('Ours')
        got = sorted((float(l.get_ydata()[0]), float(l.get_ydata()[1])) for l in seed_lines)
        self.assertEqual(got, sorted(zip(a.tolist(), b.tolist())))
        self.assertIn('p ', ax.get_title())
        self.render(expost.paired(self.one))                                  # all four methods
        with self.assertRaises(ValueError):
            expost.paired(Results.from_dict({'A': [1, 2, 3], 'B': [2, 3, 4]}, paired=False))

    def test_forest(self):
        ax = expost.forest(self.err, reference='Baseline')
        self.render(ax)
        cmp_ = expost.compare(self.err, reference='Baseline')
        labels = [t.get_text() for t in ax.get_yticklabels()]
        self.assertEqual(len(labels), len(cmp_) + 3)                          # one header row per data set
        self.assertIn('Baseline', ax.get_xlabel())
        self.assertIn('95% confidence interval', expost.caption(ax))
        ax = expost.forest(self.one, target='Ours', sort=True, marks=False)
        self.render(ax)
        self.assertEqual(len(ax.get_yticklabels()), 3)

    def test_cd_diagram(self):
        R = Results.from_records(helpers.many_dataset_records())
        ax = expost.cd_diagram(R)
        self.render(ax)
        txt = ' '.join(self.texts(ax))
        for m in R.methods:
            self.assertIn(m, txt)
        self.assertIn('CD = %.2f' % expost.rank_summary(R).cd, txt)
        self.assertIn('Friedman test: chi-square', expost.caption(ax))
        self.render(expost.cd_diagram(expost.rank_summary(R), best='left', show_ranks=False))
        with self.assertRaises(ValueError):
            expost.cd_diagram(R, best='up')
        with self.assertRaises(ValueError):
            expost.cd_diagram(self.one)                                       # one data set cannot be ranked


class TestFacetAndDraw(PlotCase):
    def test_facet_by_group(self):
        fig = expost.facet(self.curves, 'line', letters=True)
        self.render(fig)
        visible = [a for a in fig.axes if a.get_visible()]
        self.assertEqual(len(visible), 2)
        self.assertEqual([a.get_title() for a in visible], ['T1', 'T2'])
        self.assertEqual(len(fig.legends), 1)
        self.assertEqual([t.get_text() for t in fig.legends[0].get_texts()], ['Baseline', 'Ours'])
        self.assertTrue(all(a.get_legend() is None for a in visible))
        self.assertEqual(visible[1].get_ylabel(), '')
        self.assertTrue(expost.caption(fig).endswith('One panel per task.'))
        self.assertAlmostEqual(fig.get_size_inches()[0], 7.0)

    def test_facet_by_metric_frees_the_axes(self):
        fig = expost.facet(self.main, 'dot', by='metric')
        self.render(fig)
        a, b = [x for x in fig.axes if x.get_visible()]
        self.assertEqual((a.get_ylabel(), b.get_ylabel()), ('rare_error', 'accuracy'))
        self.assertNotEqual(a.get_ylim(), b.get_ylim())                       # two metrics never share a scale
        self.assertTrue(expost.caption(fig).endswith('One panel per metric.'))

    def test_facet_grid_shape(self):
        R = Results.from_records(helpers.main_records(n_datasets=6), value='rare_error')
        fig = expost.facet(R, 'bar')
        self.render(fig)
        self.assertEqual(len([a for a in fig.axes if a.get_visible()]), 6)
        self.assertEqual(fig.axes[0].get_subplotspec().get_gridspec().get_geometry(), (2, 3))
        fig = expost.facet(R, 'bar', ncols=4, legend=False)
        self.assertEqual(len(fig.legends), 0)
        self.assertEqual(len([a for a in fig.axes if not a.get_visible()]), 2)
        with self.assertRaises(ValueError):
            expost.facet(R, 'pie')
        with self.assertRaises(ValueError):
            expost.facet(R, 'bar', by='seed')

    def test_shared_legend_for_hand_made_grids(self):
        fig, axes = expost.subplots(1, 2)
        expost.bar(self.err, ax=axes[0])
        expost.dot(self.main.filter(metric='accuracy'), ax=axes[1])
        self.assertTrue(all(a.get_legend() is not None for a in axes))        # one legend per panel to begin with
        leg = expost.shared_legend(fig)
        self.render(fig)
        self.assertTrue(all(a.get_legend() is None for a in axes))
        self.assertEqual(len(fig.legends), 1)
        self.assertEqual([t.get_text() for t in leg.get_texts()], self.main.methods)   # each method once
        r = fig.canvas.get_renderer()
        top_of_panels = max(a.get_window_extent(r).y1 for a in axes)
        self.assertGreater(leg.get_window_extent(r).y0, top_of_panels)        # above the panels, not over them
        self.assertEqual([t.get_ha() for t in expost.panel_labels(axes)], ['left', 'left'])

    def test_shared_legend_leaves_other_legends_alone(self):
        fig, axes = expost.subplots(1, 2)
        self.assertIsNone(expost.shared_legend(axes))                         # nothing drawn by this package yet
        axes[0].plot([0, 1], [0, 1], label='mine')
        mine = axes[0].legend()
        expost.bar(self.err, ax=axes[1])
        leg = expost.shared_legend(axes[1], where='bottom')                   # an Axes names its figure
        self.assertIs(axes[0].get_legend(), mine)
        self.assertIsNone(axes[1].get_legend())
        self.assertEqual(len(leg.get_texts()), len(self.err.methods))
        self.render(fig)
        r = fig.canvas.get_renderer()
        self.assertLess(leg.get_window_extent(r).y1, min(a.get_window_extent(r).y0 for a in axes))

    def test_panel_letters_keep_clear_of_a_legend_above(self):
        fig, axes = expost.subplots(1, 2)
        expost.bar(self.err, ax=axes[0], legend=False)
        expost.bar(self.err, ax=axes[1])                                      # its legend sits above the axes
        letters = expost.panel_labels(axes)
        self.assertEqual([t.get_ha() for t in letters], ['right', 'right'])
        self.render(fig)
        r = fig.canvas.get_renderer()
        self.assertFalse(axes[1].get_legend().get_window_extent(r).overlaps(letters[1].get_window_extent(r)))

    def test_crowded_category_labels_are_slanted(self):
        """Three panels side by side leave a third of the width to each: names that fit one wide panel
        run into each other there, and are slanted instead."""
        long_names = {'Baseline': 'Baseline (ERM)', 'Mixup': 'Mixup + CutMix', 'R-Drop': 'R-Drop (2 passes)', 'Ours': 'Ours (full)'}
        R = self.err.rename(methods=long_names)
        fig = expost.facet(R, 'bar')
        self.render(fig)
        r = fig.canvas.get_renderer()
        for ax in [a for a in fig.axes if a.get_visible()]:
            labels = ax.get_xticklabels()
            self.assertEqual({l.get_rotation() for l in labels}, {30.0})
            self.assertEqual({l.get_ha() for l in labels}, {'right'})        # each label ends under its own bar
            # slanted lines of text clear each other when their baselines are a line height apart
            step = abs(ax.transData.transform((1, 0))[0] - ax.transData.transform((0, 0))[0])
            line_height = labels[0].get_fontsize() * fig.dpi / 72.0
            self.assertGreater(step * math.sin(math.radians(30)), 1.2 * line_height)
            below = min(l.get_window_extent(r).y0 for l in labels)
            self.assertGreaterEqual(below, 0)                                 # and the layout made room for them
        wide = expost.bar(R.filter(group='D1'), width='double')
        self.assertEqual({l.get_rotation() for l in wide.get_xticklabels()}, {0.0})
        self.render(wide)
        boxes = [l.get_window_extent(wide.figure.canvas.get_renderer()) for l in wide.get_xticklabels()]
        self.assertFalse(any(a.overlaps(b) for a, b in zip(boxes, boxes[1:])))
        flat = expost.dot(R.filter(group='D1'))                               # long names: the dot plot lies down
        self.assertEqual([l.get_text() for l in flat.get_yticklabels()], list(long_names.values()))

    def test_draw_by_name(self):
        self.assertEqual(plots.draw('bar', self.one)._expost_kind, 'bar')
        self.assertTrue(hasattr(plots.draw('facet:line', self.curves), 'savefig'))
        with self.assertRaises(ValueError):
            plots.draw('pie', self.one)
        self.assertEqual(sorted(set(plots.KINDS) - {'cd_diagram'}),
                         sorted(['bar', 'dot', 'box', 'violin', 'strip', 'line', 'scatter', 'tradeoff', 'heatmap', 'paired',
                                 'forest', 'cd', 'hist', 'ecdf']))

    def test_every_plot_records_a_caption(self):
        R = Results.from_records(helpers.tradeoff_records())
        made = [expost.bar(self.one), expost.dot(self.one), expost.box(self.many), expost.violin(self.many),
                expost.strip(self.one), expost.line(self.curves, group='T1'), expost.hist(self.many), expost.ecdf(self.many),
                expost.scatter(self.main, x='accuracy', y='rare_error'), expost.tradeoff(R, x='latency_ms', y='accuracy'),
                expost.heatmap(self.err), expost.paired(self.one), expost.forest(self.one, target='Ours'),
                expost.cd_diagram(Results.from_records(helpers.many_dataset_records()))]
        for ax in made:
            cap = expost.caption(ax)
            self.assertTrue(cap and cap.endswith('.'), ax._expost_kind)
            self.assertEqual(expost.caption(ax.figure), cap)

    def test_chinese_labels_draw(self):
        cjk = set(style._CJK_SERIF + style._CJK_SANS) & style._installed_fonts()
        if not cjk:
            self.skipTest('no Chinese/Japanese/Korean font installed')
        R = Results.from_dict({'基线': {'数据集甲': [41.0, 42.0, 41.5], '数据集乙': [36.0, 35.5, 36.2]},
                               '本文方法': {'数据集甲': [36.5, 37.0, 36.8], '数据集乙': [31.0, 30.6, 31.2]}}, metric='稀有场景误差')
        R.set_direction(False)
        ax = expost.bar(R, sig=True)
        self.render(ax)
        self.assertEqual(style.style_for(['本文方法'])['本文方法']['color'], '#B2182B')

    def test_venue_and_palette_change_the_figure(self):
        ax = expost.bar(self.one)
        w0 = ax.figure.get_size_inches()[0]
        with expost.context(venue='neurips', palette='okabe-ito'):
            ax2 = expost.bar(self.one)
            self.assertAlmostEqual(ax2.figure.get_size_inches()[0], 5.5)
            c2 = {matplotlib.colors.to_hex(p.get_facecolor()).upper() for p in ax2.patches}
            self.assertTrue(c2 <= set(expost.get_palette('okabe-ito').colors))
            self.assertEqual(ax2.xaxis.get_label().get_fontsize(), 8.0)
        self.assertAlmostEqual(w0, 3.3125)
        self.assertEqual(expost.bar(self.one).xaxis.get_label().get_fontsize(), 7.0)


if __name__ == '__main__':
    unittest.main()
