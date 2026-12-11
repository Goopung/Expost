# -*- coding: utf-8 -*-
"""Palettes (values, registry, the colour-blind check, colour maps) and venues (widths, aliases, lengths)."""
import re
import unittest

import helpers                      # noqa: F401  (first: it puts the source of this checkout on the import path)

import numpy as np

import expost
from expost import (Palette, check_palette, diverging_cmap, get_palette, get_venue, list_palettes, list_venues,
                    palette_table, parse_length, register_palette, register_venue, sequential_cmap, venue_table)
from expost import palettes as P

HEX = re.compile(r'^#[0-9A-F]{6}$')


class TestPaletteValues(unittest.TestCase):
    def test_every_builtin_is_well_formed(self):
        names = list_palettes()
        self.assertGreaterEqual(len(names), 20)
        for n in names:
            p = get_palette(n)
            self.assertGreaterEqual(len(p), 3, n)
            self.assertTrue(all(HEX.match(c) for c in p.colors), n)
            self.assertEqual(len(set(p.colors)), len(p.colors), n)            # no colour twice
            self.assertTrue(0 <= p.accent < len(p), n)
            self.assertTrue(p.source, n)                                      # every palette says where it is from

    def test_canonical_values(self):
        self.assertEqual(set(get_palette('okabe-ito').colors),
                         {'#E69F00', '#56B4E9', '#009E73', '#F0E442', '#0072B2', '#D55E00', '#CC79A7', '#000000'})
        self.assertEqual(get_palette('tab10').colors[:3], ['#1F77B4', '#FF7F0E', '#2CA02C'])
        self.assertEqual(get_palette('npg').colors[:4], ['#E64B35', '#4DBBD5', '#00A087', '#3C5488'])
        self.assertEqual(get_palette('aaas').colors[:3], ['#3B4992', '#EE0000', '#008B45'])
        self.assertEqual(set(get_palette('tol-bright').colors),
                         {'#4477AA', '#EE6677', '#228833', '#CCBB44', '#66CCEE', '#AA3377', '#BBBBBB'})
        self.assertEqual(get_palette('set1').colors[:3], ['#E41A1C', '#377EB8', '#4DAF4A'])
        self.assertEqual(set(get_palette('ibm').colors), {'#648FFF', '#785EF0', '#DC267F', '#FE6100', '#FFB000'})

    def test_paper_palette_is_the_default(self):
        p = get_palette()
        self.assertEqual(p.name, 'paper')
        self.assertEqual(p.colors[p.accent], '#B2182B')                       # the red of the default look
        for c in ('#2166AC', '#DD7733', '#762A83', '#1B7837'):
            self.assertIn(c, p.colors)
        self.assertEqual(p.safe_n(), 4)

    def test_agrees_with_matplotlib(self):
        try:
            from matplotlib import color_sequences
        except Exception:
            self.skipTest('this matplotlib has no color_sequences')
        from matplotlib.colors import to_hex
        for ours, theirs in (('tab10', 'tab10'), ('set1', 'Set1'), ('set2', 'Set2'), ('dark2', 'Dark2'), ('paired', 'Paired')):
            self.assertEqual(get_palette(ours).colors, [to_hex(c).upper() for c in color_sequences[theirs]], ours)
        for name in ('petroff10', 'petroff8', 'petroff6'):
            if name in color_sequences:
                self.assertEqual(get_palette(name).colors, [to_hex(c).upper() for c in color_sequences[name]], name)


class TestPaletteRegistry(unittest.TestCase):
    def test_lookup_ignores_case_and_punctuation(self):
        want = get_palette('okabe-ito')
        for name in ('Okabe Ito', 'okabe_ito', 'OKABEITO'):
            self.assertIs(get_palette(name), want)
        self.assertIs(get_palette(want), want)

    def test_unknown_name_suggests(self):
        with self.assertRaises(KeyError) as cm:
            get_palette('okabe-itto')
        self.assertIn('okabeito', str(cm.exception))

    def test_list_of_colours(self):
        p = get_palette(['red', '#00f', (0, 128, 0)])
        self.assertEqual(p.colors, ['#FF0000', '#0000FF', '#008000'])
        self.assertEqual(p.name, 'custom')

    def test_register(self):
        p = register_palette('test-lab', ['#0B3954', '#FF6663', '#BFD7EA'], accent=1, aliases=('mylab',), overwrite=True)
        self.assertIs(get_palette('Test Lab'), p)
        self.assertIs(get_palette('mylab'), p)
        self.assertEqual(p.colors[p.accent], '#FF6663')
        with self.assertRaises(ValueError):
            register_palette('test-lab', ['#000000', '#FFFFFF'])
        with self.assertRaises(ValueError):
            Palette('empty', [])

    def test_take_refuses_to_recycle(self):
        p = get_palette('tol-high-contrast')
        self.assertEqual(len(p.take(3)), 3)
        with self.assertRaises(ValueError):
            p.take(4)

    def test_table(self):
        t = palette_table()
        self.assertEqual(t['palette'], list_palettes())
        row = t.where(palette='okabe-ito')[0]
        self.assertEqual(row['n'], 8)
        self.assertGreaterEqual(row['safe_n'], 5)
        self.assertLessEqual(row['cvd_all'], row['cvd_adjacent'])


class TestColourMaths(unittest.TestCase):
    def test_conversions(self):
        self.assertEqual(P.to_hex('#abc'), '#AABBCC')
        self.assertEqual(P.to_hex((1.0, 0.5, 0.0)), '#FF8000')
        self.assertEqual(P.to_hex((255, 128, 0)), '#FF8000')
        self.assertEqual(P.to_rgb('#FF0000'), (1.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            P.to_rgb((1, 2))

    def test_mix(self):
        self.assertEqual(P.mix('#FF0000', '#FFFFFF', 1.0), '#FF0000')
        self.assertEqual(P.mix('#FF0000', '#FFFFFF', 0.0), '#FFFFFF')
        self.assertEqual(P.mix('#000000', '#FFFFFF', 0.5), '#808080')

    def test_contrast(self):
        self.assertAlmostEqual(P.contrast_ratio('#000000', '#FFFFFF'), 21.0)
        self.assertAlmostEqual(P.contrast_ratio('#777777', '#777777'), 1.0)
        self.assertEqual(P.text_color_on('#08306B'), '#FFFFFF')
        self.assertEqual(P.text_color_on('#F7FBFF'), '#000000')

    def test_oklab_round_trip_and_reference_values(self):
        for c in ('#B2182B', '#2166AC', '#FFFFFF', '#000000', '#808D99'):
            self.assertEqual(P._from_oklab(P._oklab(c)), c)
        L, a, b = P._oklab('#FFFFFF')
        self.assertAlmostEqual(float(L), 1.0, places=3)
        self.assertAlmostEqual(float(a), 0.0, places=3)
        self.assertAlmostEqual(float(b), 0.0, places=3)
        L, a, b = P._oklab('#FF0000')                                         # Ottosson's published sRGB red
        self.assertAlmostEqual(float(L), 0.628, places=3)
        self.assertAlmostEqual(float(a), 0.225, places=3)
        self.assertAlmostEqual(float(b), 0.126, places=3)

    def test_simulation(self):
        self.assertAlmostEqual(P._delta_e('#808080', '#808080', 'protan'), 0.0)
        for vision in ('protan', 'deutan', 'tritan'):                         # greys stay (nearly) grey
            seen = np.clip(P._gamma(P._CVD[vision] @ P._linear(P.to_rgb('#808080'))), 0, 1)
            self.assertLess(P._delta_e('#808080', P.to_hex(seen)), 1.5)
        red, green = '#D62728', '#2CA02C'                                     # the classic confusable pair
        self.assertLess(P._delta_e(red, green, 'deutan'), 0.5 * P._delta_e(red, green))


class TestPaletteCheck(unittest.TestCase):
    def test_identical_colours_fail(self):
        rep = check_palette(['#B2182B', '#B2182B', '#2166AC'])
        self.assertEqual(rep.verdict, 'fail')
        self.assertFalse(rep.ok)
        self.assertIn('too close', rep.messages[0])

    def test_red_green_fails_for_colour_blind_readers_only(self):
        rep = check_palette(['#D62728', '#2CA02C'])
        row = rep.pairs[0]
        self.assertGreater(row['normal'], 15)
        self.assertLess(row['cvd'], 8)
        self.assertNotEqual(rep.verdict, 'pass')

    def test_good_palette_passes_on_separation(self):
        rep = check_palette('okabe-ito', pairs='adjacent')
        self.assertTrue(rep.ok)
        self.assertTrue(all(r['verdict'] == 'pass' for r in rep.pairs))
        self.assertEqual(len(rep.pairs), 7)
        self.assertEqual(len(check_palette('okabe-ito', pairs='all').pairs), 28)
        self.assertEqual(len(rep.swatches), 8)

    def test_all_pairs_is_stricter(self):
        self.assertEqual(check_palette('tab10', pairs='all').verdict, 'fail')
        adj, allp = check_palette('npg'), check_palette('npg', pairs='all')
        self.assertLessEqual(allp.worst['cvd'][0], adj.worst['cvd'][0])

    def test_low_contrast_warns(self):
        rep = check_palette(['#0072B2', '#F0E442'])                           # yellow on white
        self.assertEqual(rep.verdict, 'warn')
        self.assertTrue(any('low contrast' in m for m in rep.messages))
        dark = check_palette(['#0072B2', '#F0E442'], background='#111111')
        self.assertFalse(any('#F0E442' in m for m in dark.messages if 'low contrast' in m))

    def test_thresholds_are_arguments(self):
        strict = check_palette('okabe-ito', cvd_target=40.0, cvd_floor=30.0)
        self.assertEqual(strict.verdict, 'fail')
        with self.assertRaises(ValueError):
            check_palette('okabe-ito', pairs='some')
        self.assertIn('palette check', str(strict))

    def test_safe_n(self):
        for name in list_palettes():
            p = get_palette(name)
            n = p.safe_n()
            self.assertTrue(1 <= n <= len(p), name)
            if n >= 2:
                self.assertGreaterEqual(check_palette(p.colors[:n], pairs='all').worst['cvd'][0], 8.0, name)
            if n < len(p):
                self.assertLess(check_palette(p.colors[:n + 1], pairs='all').worst['cvd'][0], 8.0, name)
        self.assertGreaterEqual(get_palette('okabe-ito').safe_n(), 5)
        self.assertEqual(get_palette('petroff8').safe_n(), 8)


class TestColourMaps(unittest.TestCase):
    def test_sequential_is_one_hue_light_to_dark(self):
        cmap = sequential_cmap('blue')
        samples = [P.to_hex(cmap(x)[:3]) for x in np.linspace(0, 1, 9)]
        light = [P._lch(c)[0] for c in samples]
        self.assertTrue(all(a > b for a, b in zip(light, light[1:])))        # monotone lightness
        self.assertGreater(light[0], 0.93)
        hues = [P._lch(c)[2] for c in samples[2:]]
        self.assertLess(max(hues) - min(hues), 25)                            # one hue throughout
        rev = sequential_cmap('blue', reverse=True)
        self.assertEqual(P.to_hex(rev(0.0)[:3]), P.to_hex(cmap(1.0)[:3]))

    def test_sequential_accepts_colours_and_matplotlib_names(self):
        self.assertEqual(sequential_cmap('viridis').name, 'viridis')
        cmap = sequential_cmap('#1B7837')
        self.assertGreater(P._lch(P.to_hex(cmap(0.0)[:3]))[0], P._lch(P.to_hex(cmap(1.0)[:3]))[0])

    def test_diverging_has_a_neutral_middle(self):
        cmap = diverging_cmap()
        mid = P.to_hex(cmap(0.5)[:3])
        self.assertLess(P._lch(mid)[1], 0.02)                                 # grey: no hue at the midpoint
        lo, hi = P.to_hex(cmap(0.0)[:3]), P.to_hex(cmap(1.0)[:3])
        self.assertGreater(P._delta_e(lo, hi), 15)                            # dark ends, told apart by hue
        self.assertGreater(P._oklab(hi)[1], 0.05)                             # red end: positive a
        self.assertLess(P._oklab(lo)[2], -0.05)                               # blue end: negative b
        self.assertAlmostEqual(P._lch(lo)[0], P._lch(hi)[0], delta=0.12)      # the two arms weigh about the same


class TestSwatches(unittest.TestCase):
    def test_everything_stays_on_the_page(self):
        """The swatch sheet places its texts by hand: none may be cut off, whatever the number of rows, and
        drawing it must not warn - also after the look of the figures has been set."""
        import warnings
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        expost.use()
        try:
            for names, size in ((None, 8.0), (['paper'], 8.0), (['paper', 'okabe-ito', 'npg'], 8.0), (['tol-high-contrast'], 11.0)):
                fig = expost.show_palettes(names, fontsize=size)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    fig.canvas.draw()
                self.assertEqual([str(w.message) for w in caught], [])
                r = fig.canvas.get_renderer()
                page = fig.bbox
                texts = fig.axes[0].texts
                self.assertEqual(len(texts), 2 * len(names or list_palettes()) + 1)
                for t in texts:
                    box = t.get_window_extent(r)
                    self.assertTrue(box.x0 >= page.x0 and box.x1 <= page.x1 and box.y0 >= page.y0 and box.y1 <= page.y1,
                                    (names, t.get_text()))
                plt.close(fig)
        finally:
            plt.close('all')


class TestVenues(unittest.TestCase):
    def test_widths(self):
        self.assertEqual((get_venue('icml').single, get_venue('icml').double), (3.25, 6.75))
        self.assertEqual(get_venue('neurips').single, 5.5)
        self.assertEqual(get_venue('neurips').columns, 1)
        self.assertEqual((get_venue('ieee').single, get_venue('ieee').double), (3.5, 7.16))
        self.assertEqual(get_venue('cvpr').columns, 2)
        self.assertAlmostEqual(get_venue('nature').single, 89 / 25.4)
        self.assertEqual(get_venue('nature').font, 'sans')
        self.assertEqual(get_venue().name, 'paper')
        self.assertAlmostEqual(get_venue('paper').double, 7.0)
        self.assertAlmostEqual(2 * get_venue('paper').single + 0.375, 7.0)

    def test_aliases_and_years(self):
        self.assertIs(get_venue('TPAMI'), get_venue('ieee'))
        self.assertIs(get_venue('CVPR 2026'), get_venue('cvpr'))
        self.assertIs(get_venue('iccv2025'), get_venue('cvpr'))
        self.assertIs(get_venue('NeurIPS'), get_venue('neurips'))
        self.assertIs(get_venue('nips'), get_venue('neurips'))
        self.assertIs(get_venue('Nature Communications'), get_venue('nature'))
        self.assertIs(get_venue(get_venue('icml')), get_venue('icml'))
        with self.assertRaises(KeyError) as cm:
            get_venue('neuripss')
        self.assertIn('neurips', str(cm.exception))

    def test_width_selectors(self):
        v = get_venue('icml')
        self.assertEqual(v.width('single'), 3.25)
        self.assertEqual(v.width('double'), 6.75)
        self.assertAlmostEqual(v.width('60%'), 0.6 * 6.75)
        self.assertEqual(v.width(4.2), 4.2)
        self.assertAlmostEqual(v.width('88mm'), 88 / 25.4)
        self.assertAlmostEqual(v.width('onehalf'), 5.0)
        self.assertAlmostEqual(get_venue('nature').width('onehalf'), 120 / 25.4)

    def test_parse_length(self):
        self.assertAlmostEqual(parse_length('72.27pt'), 1.0)
        self.assertAlmostEqual(parse_length('72bp'), 1.0)
        self.assertAlmostEqual(parse_length('2.54 cm'), 1.0)
        self.assertAlmostEqual(parse_length('25.4mm'), 1.0)
        self.assertAlmostEqual(parse_length('6pc'), 72.0 / 72.27)
        self.assertEqual(parse_length(3), 3.0)
        self.assertAlmostEqual(parse_length('3.5in'), 3.5)
        for bad in ('wide', '10 furlongs', ''):
            with self.assertRaises(ValueError):
                parse_length(bad)

    def test_register(self):
        v = register_venue('test-thesis', single='418.25pt', fontsize=9, aliases=('testdiss',))
        self.assertAlmostEqual(v.single, 418.25 / 72.27)
        self.assertEqual(v.columns, 1)
        self.assertIs(get_venue('testdiss'), v)
        self.assertIn('test-thesis', list_venues())
        with self.assertRaises(ValueError):
            register_venue('icml', 3.0, overwrite=False)
        with self.assertRaises(ValueError):
            register_venue('test-bad', 3.0, font='comic')

    def test_table_flags_unverified_widths(self):
        t = venue_table()
        self.assertEqual(t.where(venue='icml')[0]['verified'], 'yes')
        self.assertEqual(t.where(venue='nature')[0]['verified'], 'NO - check')
        self.assertIn('tpami', t.where(venue='ieee')[0]['aliases'])
        self.assertFalse(get_venue('science').verified)
        self.assertIn('not verified', repr(get_venue('science')))

    def test_public_listing(self):
        for name in ('icml', 'neurips', 'iclr', 'cvpr', 'eccv', 'aaai', 'acl', 'ieee', 'nature', 'science', 'pnas', 'jmlr'):
            self.assertIn(name, list_venues())
        self.assertEqual(expost.get_venue('icml').fontsize, 7.0)


if __name__ == '__main__':
    unittest.main()
