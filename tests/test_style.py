# -*- coding: utf-8 -*-
"""The look: use() and context(), figure sizes, stable series colours, saving."""
import os
import tempfile
import unittest
import warnings

import helpers                      # noqa: F401  (first: it puts the source of this checkout on the import path)

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                              # noqa: E402

import expost                                                                # noqa: E402
from expost import style                                                     # noqa: E402

RC = matplotlib.rcParams
RED, BLUE, ORANGE, TEAL = '#B2182B', '#2166AC', '#DD7733', '#1F9EB7'


class StyleCase(unittest.TestCase):
    """Every test starts from the default look with no colours handed out."""

    def setUp(self):
        style.reset_colors()
        style.use(venue='paper', palette='paper', style='paper', font='auto', fontsize='auto', ours='auto', grid='auto',
                  tex=False, cjk='auto', scale=1.0)

    def tearDown(self):
        plt.close('all')
        style.reset_colors()
        style.use(venue='paper', palette='paper', style='paper', font='auto', fontsize='auto', ours='auto', grid='auto',
                  tex=False, cjk='auto', scale=1.0)


class TestUse(StyleCase):
    def test_default_look_is_the_reference_paper(self):
        t = style.theme()
        self.assertEqual((t.venue.name, t.palette.name, t.style), ('paper', 'paper', 'paper'))
        self.assertEqual(RC['font.size'], 7.0)
        self.assertEqual(RC['axes.titlesize'], 8.0)
        self.assertEqual(RC['axes.linewidth'], 0.4)
        self.assertEqual(RC['xtick.direction'], 'out')
        self.assertTrue(RC['axes.spines.top'])
        self.assertTrue(RC['axes.grid'])
        self.assertFalse(RC['legend.frameon'])
        self.assertEqual(RC['font.family'][0], 'serif')
        self.assertEqual(RC['font.serif'][0], 'Times New Roman')
        self.assertEqual(RC['mathtext.fontset'], 'stix')
        self.assertEqual(RC['pdf.fonttype'], 42)                             # TrueType, never Type 3
        self.assertEqual(RC['ps.fonttype'], 42)
        self.assertEqual(RC['savefig.dpi'], 600)
        self.assertFalse(RC['text.usetex'])
        self.assertAlmostEqual(RC['figure.figsize'][0], 3.3125)
        self.assertIn('paper', repr(t))

    def test_venue_sets_width_and_lettering(self):
        style.use(venue='neurips')
        self.assertEqual(RC['font.size'], 8.0)
        self.assertEqual(style.figsize('single')[0], 5.5)
        style.use(venue='nature')
        self.assertEqual(RC['font.family'][0], 'sans-serif')
        self.assertEqual(RC['mathtext.fontset'], 'stixsans')
        self.assertAlmostEqual(style.figsize('double')[0], 183 / 25.4)
        style.use(venue='TPAMI')
        self.assertEqual(style.figsize()[0], 3.5)
        with self.assertRaises(KeyError):
            style.use(venue='no-such-venue')

    def test_styles(self):
        style.use(style='open')
        self.assertFalse(RC['axes.spines.top'])
        self.assertFalse(RC['axes.spines.right'])
        self.assertEqual(RC['axes.grid.axis'], 'y')
        style.use(style='clean')
        self.assertTrue(RC['axes.spines.top'])
        self.assertFalse(RC['axes.grid'])
        style.use(style='minimal')
        self.assertFalse(RC['axes.spines.top'] or RC['axes.grid'])
        with self.assertRaises(ValueError):
            style.use(style='fancy')

    def test_overrides_and_back_to_auto(self):
        style.use(fontsize=9, font='sans', grid=False)
        self.assertEqual(RC['font.size'], 9.0)
        self.assertEqual(RC['axes.titlesize'], 10.0)
        self.assertEqual(RC['font.family'][0], 'sans-serif')
        self.assertFalse(RC['axes.grid'])
        style.use(fontsize='auto', font='auto', grid='auto')
        self.assertEqual(RC['font.size'], 7.0)
        self.assertEqual(RC['font.family'][0], 'serif')
        self.assertTrue(RC['axes.grid'])
        style.use(grid='x')
        self.assertEqual(RC['axes.grid.axis'], 'x')
        with self.assertRaises(ValueError):
            style.use(grid='diagonal')

    def test_scale_for_slides(self):
        style.use(scale=2.0)
        self.assertEqual(RC['font.size'], 14.0)
        self.assertAlmostEqual(RC['lines.linewidth'], 1.8)
        self.assertAlmostEqual(RC['axes.linewidth'], 0.8)

    def test_missing_font_warns_and_falls_back(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            style.use(font='No Such Font 12345')
        self.assertTrue(any('not installed' in str(x.message) for x in w))
        self.assertEqual(RC['font.family'][0], 'serif')

    def test_palette_sets_the_colour_cycle(self):
        style.use(palette='okabe-ito')
        cycle = [d['color'] for d in RC['axes.prop_cycle']]
        self.assertEqual(cycle, expost.get_palette('okabe-ito').colors)
        style.use(palette=['#111111', '#999999'])
        self.assertEqual(style.theme().palette.name, 'custom')
        with self.assertRaises(KeyError):
            style.use(palette='no-such-palette')

    def test_context_restores_everything(self):
        style.style_for(['Baseline', 'Ours'])
        before = dict(RC)
        with style.context(venue='neurips', palette='npg', style='open'):
            self.assertEqual(RC['font.size'], 8.0)
            self.assertEqual(style.theme().palette.name, 'npg')
            style.style_for(['Extra'])
        self.assertEqual(RC['font.size'], 7.0)
        self.assertEqual(style.theme().palette.name, 'paper')
        self.assertEqual(style.theme().venue.name, 'paper')
        self.assertNotIn('Extra', style.theme()._slots)
        changed = [k for k in before if k != 'backend' and RC[k] != before[k]]
        self.assertEqual(changed, [])

    def test_context_restores_after_an_error(self):
        with self.assertRaises(RuntimeError):
            with style.context(venue='neurips'):
                raise RuntimeError('boom')
        self.assertEqual(RC['font.size'], 7.0)

    def test_cjk_fallback(self):
        cjk = set(style._CJK_SERIF + style._CJK_SANS) & style._installed_fonts()
        if not cjk:
            self.skipTest('no Chinese/Japanese/Korean font installed')
        self.assertIn(RC['font.family'][1], cjk)
        fig, ax = style.subplots()
        ax.set_title('稀有场景误差')
        ax.set_xlabel('训练步数')
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            fig.canvas.draw()
        self.assertFalse([x for x in w if 'Glyph' in str(x.message)], 'Chinese text has missing glyphs')
        style.use(cjk=False)
        self.assertEqual(len(RC['font.family']), 1)


class TestSizes(StyleCase):
    def test_figsize(self):
        w, h = style.figsize('single')
        self.assertAlmostEqual(w, 3.3125)
        self.assertAlmostEqual(h, 3.3125 * 0.62)
        self.assertAlmostEqual(style.figsize('double')[0], 7.0)
        self.assertAlmostEqual(style.figsize('50%')[0], 3.5)
        self.assertAlmostEqual(style.figsize('88mm')[0], 88 / 25.4)
        self.assertEqual(style.figsize(4.0, aspect=0.5), (4.0, 2.0))
        self.assertEqual(style.figsize('double', height='2in'), (7.0, 2.0))
        w, h = style.figsize('double', nrows=2, ncols=3)
        self.assertAlmostEqual(h, 7.0 * 0.8 * 2 / 3)
        self.assertEqual(style.figsize('single', venue='icml')[0], 3.25)

    def test_subplots_and_figure(self):
        fig, ax = style.subplots()
        self.assertAlmostEqual(fig.get_size_inches()[0], 3.3125)
        fig, axes = style.subplots(1, 3)
        self.assertAlmostEqual(fig.get_size_inches()[0], 7.0)
        self.assertEqual(len(axes), 3)
        fig = style.figure(width='88mm', aspect=1.0)
        self.assertAlmostEqual(fig.get_size_inches()[0], 88 / 25.4)
        self.assertAlmostEqual(fig.get_size_inches()[1], 88 / 25.4)


class TestSeriesStyles(StyleCase):
    def test_own_method_gets_the_accent(self):
        st = style.style_for(['Baseline', 'Mixup', 'Ours'])
        self.assertEqual(st['Ours']['color'], RED)
        self.assertEqual(st['Ours']['marker'], 'o')
        self.assertGreater(st['Ours']['ms'], st['Baseline']['ms'])
        self.assertGreater(st['Ours']['lw'], st['Baseline']['lw'])
        self.assertGreater(st['Ours']['zorder'], st['Baseline']['zorder'])
        self.assertEqual((st['Baseline']['color'], st['Baseline']['marker']), (BLUE, 's'))
        self.assertEqual((st['Mixup']['color'], st['Mixup']['marker']), (ORANGE, '^'))

    def test_names_that_count_as_ours(self):
        for name in ('Ours', 'ours (full)', 'Our method', 'Proposed', '本文方法', 'MyNet (ours)'):
            self.assertTrue(style._is_ours(name), name)
        for name in ('Baseline', 'Tours', 'Course', 'Hours-long'):
            self.assertFalse(style._is_ours(name), name)

    def test_a_label_keeps_its_colour_across_figures(self):
        first = style.style_for(['Baseline', 'Mixup', 'Ours'])
        second = style.style_for(['Ours', 'New', 'Mixup'])                    # another subset, another order
        for name in ('Mixup', 'Ours'):
            self.assertEqual(second[name]['color'], first[name]['color'])
            self.assertEqual(second[name]['marker'], first[name]['marker'])
        self.assertEqual(second['New']['color'], TEAL)                        # the next unused colour, not Baseline's
        third = style.colors_for(['Baseline', 'New'])
        self.assertEqual(third, {'Baseline': BLUE, 'New': TEAL})

    def test_colours_are_distinct_while_the_palette_lasts(self):
        names = ['M%d' % i for i in range(7)] + ['Ours']
        st = style.style_for(names)
        self.assertEqual(len({s['color'] for s in st.values()}), 8)
        self.assertEqual(len({s['marker'] for s in st.values()}), 8)
        self.assertEqual({s['linestyle'] for s in st.values()}, {'-'})

    def test_overflow_repeats_hues_with_another_line_style(self):
        names = ['M%d' % i for i in range(10)]
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            st = style.style_for(names)
        self.assertTrue(any('hues repeat' in str(x.message) for x in w))
        self.assertEqual(st['M8']['color'], st['M0']['color'])
        self.assertNotEqual(st['M8']['linestyle'], st['M0']['linestyle'])
        self.assertNotEqual(st['M8']['marker'], st['M0']['marker'])
        allowed = set(style.theme().palette.colors)
        self.assertTrue(all(s['color'] in allowed for s in st.values()))     # never an invented colour

    def test_highlight(self):
        st = style.style_for(['A', 'B', 'C'], highlight='B')
        self.assertFalse(st['B']['muted'])
        self.assertTrue(st['A']['muted'] and st['C']['muted'])
        self.assertNotEqual(st['A']['color'], st['C']['color'])
        self.assertGreater(st['B']['zorder'], st['A']['zorder'])
        uni = style.style_for(['A', 'B', 'C'], highlight='B', uniform=True)
        self.assertEqual(uni['A']['color'], uni['C']['color'])
        many = style.style_for(['G%d' % i for i in range(6)] + ['B'], highlight=['B'])
        greys = [many['G%d' % i]['color'] for i in range(6)]
        self.assertEqual(len(set(greys)), 6)
        with self.assertRaises(KeyError):
            style.style_for(['A', 'B'], highlight='Z')

    def test_highlight_auto_picks_own_method(self):
        st = style.style_for(['Baseline', 'Ours'], highlight='auto')
        self.assertEqual(st['Ours']['color'], RED)
        self.assertTrue(st['Baseline']['muted'])

    def test_pinned_and_per_call_colours(self):
        style.set_colors({'Baseline': '#808D99'}, Mixup='black')
        st = style.style_for(['Baseline', 'Mixup', 'Ours'])
        self.assertEqual(st['Baseline']['color'], '#808D99')
        self.assertEqual(st['Mixup']['color'], '#000000')
        once = style.style_for(['Baseline', 'Ours'], colors={'Ours': '#123456'})
        self.assertEqual(once['Ours']['color'], '#123456')
        self.assertEqual(style.style_for(['Ours'])['Ours']['color'], RED)
        style.reset_colors()
        self.assertEqual(style.style_for(['Baseline'])['Baseline']['color'], BLUE)  # the accent waits for your method

    def test_naming_own_method(self):
        style.use(ours='MyNet')
        st = style.style_for(['Ours', 'MyNet'])
        self.assertEqual(st['MyNet']['color'], RED)
        self.assertNotEqual(st['Ours']['color'], RED)
        style.use(ours=False)
        st = style.style_for(['Baseline', 'Ours'])
        self.assertEqual(st['Baseline']['color'], RED)                        # no method is special any more
        self.assertEqual(st['Ours']['ms'], 1.0)

    def test_own_method_gets_the_accent_whatever_came_before(self):
        style.style_for(['D1', 'D2', 'D3'])                                   # say, a figure coloured by data set
        style.style_for(['Baseline', 'Mixup'])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            st = style.style_for(['Baseline', 'Ours'])
        self.assertEqual([str(x.message) for x in w], [])
        self.assertEqual((st['Ours']['color'], st['Ours']['marker']), (RED, 'o'))
        everyone = style.style_for(['D1', 'D2', 'D3', 'Baseline', 'Mixup'])
        self.assertNotIn(RED, [s['color'] for s in everyone.values()])        # nobody else was given the accent
        self.assertEqual(len({s['color'] for s in everyone.values()}), 5)

    def test_one_accent_per_session(self):
        first = style.style_for(['Ours', 'Ours (no gate)', 'Baseline'])
        self.assertEqual(first['Ours']['color'], RED)
        self.assertNotEqual(first['Ours (no gate)']['color'], RED)
        later = style.style_for(['Baseline', 'Ours (no gate)'])               # the variant alone keeps its own colour
        self.assertEqual(later['Ours (no gate)']['color'], first['Ours (no gate)']['color'])
        again = style.style_for(['Ours (no gate)', 'Ours'])
        self.assertEqual(again['Ours']['color'], RED)

    def test_your_method_has_the_accent_in_every_figure(self):
        """Renaming your method between figures ("Ours (full)" in the ablation, "Ours" elsewhere) must not
        cost it the accent; only where the two names meet can a single one have it."""
        first = style.style_for(['Baseline', 'Ours (full)'])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            second = style.style_for(['Baseline', 'Mixup', 'Ours'])
        self.assertEqual([str(x.message) for x in w], [])
        self.assertEqual((first['Ours (full)']['color'], second['Ours']['color']), (RED, RED))
        self.assertEqual(second['Baseline']['color'], first['Baseline']['color'])
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            both = style.style_for(['Ours', 'Ours (full)', 'Baseline'])
        self.assertEqual(both['Ours']['color'], RED)
        self.assertNotEqual(both['Ours (full)']['color'], RED)
        self.assertEqual(len({s['color'] for s in both.values()}), 3)
        self.assertTrue(any('same colour in earlier figures' in str(x.message) for x in w))
        self.assertEqual(style.style_for(['Ours (full)', 'Mixup'])['Ours (full)']['color'], RED)   # alone again: its own

    def test_accent_is_lent_only_as_a_last_resort(self):
        names = ['M%d' % i for i in range(8)]
        st = style.style_for(names)                                           # eight series, none of them yours
        self.assertEqual(len({s['color'] for s in st.values()}), 8)
        self.assertEqual(st['M7']['color'], RED)
        self.assertEqual({s['linestyle'] for s in st.values()}, {'-'})
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            both = style.style_for(['M7', 'Ours'])                            # now your method claims it back
        self.assertEqual(both['Ours']['color'], RED)
        self.assertNotEqual(both['M7']['color'], RED)
        self.assertTrue(any('same colour in earlier figures' in str(x.message) for x in w))

    def test_palette_change_keeps_the_slots(self):
        style.style_for(['Baseline', 'Mixup', 'Ours'])
        style.use(palette='okabe-ito')
        pal = expost.get_palette('okabe-ito')
        st = style.style_for(['Baseline', 'Mixup', 'Ours'])
        self.assertEqual(st['Ours']['color'], pal.colors[pal.accent])
        others = [c for i, c in enumerate(pal.colors) if i != pal.accent]
        self.assertEqual([st['Baseline']['color'], st['Mixup']['color']], others[:2])

    def test_shared_colour_clash_is_reported(self):
        style.use(palette=['#111111', '#777777', '#BBBBBB'], ours=False)
        style.style_for(['A', 'B', 'C'])
        style.style_for(['D'])                                                # shares a colour with one of A, B, C
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            st = style.style_for(['A', 'B', 'C', 'D'])
        self.assertTrue(any('same colour in earlier figures' in str(x.message) for x in w))
        keys = {(s['color'], s['linestyle']) for s in st.values()}
        self.assertEqual(len(keys), 4)                                        # still told apart in this figure


class TestSaving(StyleCase):
    def figure(self):
        fig, ax = style.subplots()
        ax.plot([0, 1, 2], [0, 1, 4], marker='o', label='Ours')
        ax.set_xlabel('Step')
        ax.set_ylabel(r'Error $\Delta^\star$ (%)')
        ax.set_title('A title')
        return fig, ax

    def test_pdf_has_truetype_fonts_and_is_reproducible(self):
        fig, _ = self.figure()
        with tempfile.TemporaryDirectory() as d:
            a = style.save(fig, os.path.join(d, 'a.pdf'))
            b = style.save(fig, os.path.join(d, 'b.pdf'))
            self.assertEqual(a, [os.path.join(d, 'a.pdf')])
            with open(a[0], 'rb') as f:
                data_a = f.read()
            with open(b[0], 'rb') as f:
                data_b = f.read()
        self.assertTrue(data_a.startswith(b'%PDF'))
        self.assertNotIn(b'/Type3', data_a)                                  # the font type many submission systems reject
        self.assertIn(b'/FontFile2', data_a)                                 # embedded TrueType
        self.assertNotIn(b'/CreationDate', data_a)
        self.assertEqual(data_a, data_b)                                     # same figure, same bytes

    def test_formats_folders_and_axes(self):
        fig, ax = self.figure()
        with tempfile.TemporaryDirectory() as d:
            out = style.save(ax, os.path.join(d, 'new', 'folder', 'fig'), formats=('pdf', 'png', 'svg'))
            self.assertEqual([os.path.basename(p) for p in out], ['fig.pdf', 'fig.png', 'fig.svg'])
            self.assertTrue(all(os.path.getsize(p) > 500 for p in out))
            with open(out[2], encoding='utf-8') as f:
                svg = f.read()
            self.assertIn('A title', svg)                                     # text stays text in SVG
            default = style.save(fig, os.path.join(d, 'noext'))
            self.assertEqual(os.path.basename(default[0]), 'noext.pdf')
            both = style.save(fig, os.path.join(d, 'x.pdf'), formats='png')
            self.assertEqual([os.path.basename(p) for p in both], ['x.pdf', 'x.png'])

    def test_exact_size_dpi_and_close(self):
        from PIL import Image
        fig, _ = self.figure()
        with tempfile.TemporaryDirectory() as d:
            path = style.save(fig, os.path.join(d, 'a.png'), dpi=200)[0]
            with Image.open(path) as im:
                size = im.size
            self.assertAlmostEqual(size[0], 3.3125 * 200, delta=1.5)          # the figure keeps its width
            tight = style.save(fig, os.path.join(d, 'b.png'), dpi=200, tight=True)[0]
            with Image.open(tight) as im:
                self.assertLessEqual(im.size[0], size[0] + 6)
            n = len(plt.get_fignums())
            style.save(fig, os.path.join(d, 'c.png'), dpi=50, close=True)
            self.assertEqual(len(plt.get_fignums()), n - 1)


class TestHelpers(StyleCase):
    def test_panel_labels(self):
        fig, axes = style.subplots(1, 3)
        texts = [t.get_text() for t in style.panel_labels(axes)]
        self.assertEqual(texts, ['(a)', '(b)', '(c)'])
        self.assertEqual([t.get_text() for t in style.panel_labels(axes, fmt='A')], ['A', 'B', 'C'])
        self.assertEqual([t.get_text() for t in style.panel_labels(axes, labels=['i', 'ii', 'iii'])], ['i', 'ii', 'iii'])
        self.assertEqual(style.panel_labels(axes[0], loc='inside')[0].get_va(), 'top')
        self.assertEqual([t.get_ha() for t in style.panel_labels(axes)], ['left'] * 3)
        self.assertEqual(style.panel_labels(axes[0], loc='left')[0].get_ha(), 'right')
        with self.assertRaises(ValueError):
            style.panel_labels(axes, loc='below')
        style.use(venue='nature')
        fig, axes = style.subplots(1, 2)
        self.assertEqual([t.get_text() for t in style.panel_labels(axes)], ['a', 'b'])

    def test_caption_of_foreign_axes_is_empty(self):
        fig, ax = style.subplots()
        self.assertEqual(style.caption(ax), '')
        self.assertEqual(style.caption(fig), '')

    def test_lazy_names(self):
        self.assertIs(expost.use, style.use)
        self.assertIs(expost.save, style.save)
        self.assertIs(expost.style, style)
        with self.assertRaises(AttributeError):
            expost.no_such_function


if __name__ == '__main__':
    unittest.main()
