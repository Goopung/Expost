# -*- coding: utf-8 -*-
"""Result tables: cell formats, highlights, significance marks, and the LaTeX / Markdown / CSV renderers."""
import os
import re
import tempfile
import unittest
import warnings

import helpers                      # noqa: F401  (first: it puts the source of this checkout on the import path)

from expost import Results, compare, latex_escape, latex_table, make_table, markdown_table


def simple():
    """Three methods, two data sets, three seeds, round numbers (lower is better)."""
    return Results.from_dict({'A': {'X': [10.0, 11.0, 12.0], 'Y': [20.0, 21.0, 22.0]},
                              'B': {'X': [8.0, 9.0, 10.0], 'Y': [20.5, 21.5, 22.5]},
                              'C': {'X': [9.0, 9.5, 10.0], 'Y': [18.0, 19.0, 20.0]}}, metric='error')


class TestCells(unittest.TestCase):
    def test_mean_std_and_highlights(self):
        t = make_table(simple())
        self.assertEqual(t.rows, ['A', 'B', 'C'])
        text = t.to_text().splitlines()
        self.assertEqual(len(text), 2 + 3)
        self.assertEqual(text[0].split(), ['Method', 'X', 'Y'])
        self.assertIn('11.00 ± 1.00', text[2])
        self.assertIn('[9.00 ± 1.00]', text[3])                            # B is the best on X (lowest error)
        self.assertIn('_9.50 ± 0.50_', text[4])                            # C the runner-up
        self.assertIn('[19.00 ± 1.00]', text[4])
        self.assertIn('_21.00 ± 1.00_', text[2])
        self.assertIn('lower is better', t.caption_hint)
        self.assertIn('over 3 runs', t.caption_hint)
        self.assertIn('Best result per column in bold, second best underlined.', t.caption_hint)

    def test_direction_flips_the_highlight(self):
        t = make_table(simple(), higher_is_better=True)
        self.assertIn('[11.00 ± 1.00]', t.to_text().splitlines()[2])
        self.assertIn('higher is better', t.caption_hint)

    def test_ties_after_rounding_share_the_bold(self):
        R = Results.from_dict({'A': [1.004, 1.004], 'B': [1.001, 1.001], 'C': [2.0, 2.0]}, metric='error')
        lines = make_table(R, fmt='mean').to_text().splitlines()
        self.assertIn('[1.00]', lines[2])
        self.assertIn('[1.00]', lines[3])
        self.assertIn('_2.00_', lines[4])

    def test_formats(self):
        R = simple()
        self.assertIn('11.00', make_table(R, fmt='mean').to_csv().splitlines()[1])
        self.assertNotIn('±', make_table(R, fmt='mean').to_csv())
        self.assertIn('11.00 ± 0.58', make_table(R, fmt='mean±sem').to_csv())             # 1 / sqrt(3)
        self.assertIn('11.00 ± 2.48', make_table(R, fmt='mean±ci').to_csv())              # 4.3027 * 0.5774
        self.assertIn('11.00 (1.00)', make_table(R, fmt='mean(std)').to_csv())
        self.assertIn('11.00 [10.50, 11.50]', make_table(R, fmt='median[iqr]').to_csv())
        self.assertEqual(make_table(R, fmt='mean+-std').to_csv(), make_table(R).to_csv())
        self.assertIn('11.0 ± 1.0', make_table(R, digits=1).to_csv())
        with self.assertRaises(ValueError):
            make_table(R, fmt='mode')

    def test_digits_per_metric(self):
        R = Results.from_records(helpers.main_records())
        row = make_table(R, digits={'rare_error': 1, 'accuracy': 3}, fmt='mean').to_csv().splitlines()[1].split(',')
        self.assertRegex(row[1], r'^\d+\.\d$')
        self.assertRegex(row[2], r'^\d+\.\d{3}$')

    def test_switching_highlights_off(self):
        text = make_table(simple(), bold=None, underline=None).to_text()
        self.assertNotIn('[', text)
        self.assertNotIn('_', text)

    def test_unknown_direction_warns_and_skips(self):
        R = Results.from_dict({'A': [1.0, 2.0], 'B': [2.0, 3.0]}, metric='value')
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            t = make_table(R)
        self.assertTrue(any('higher or lower is better' in str(x.message) for x in w))
        self.assertNotIn('[', t.to_text())
        self.assertTrue(t.notes)

    def test_marks_from_assumed_pairs_say_so(self):
        """Lists in a dict carry no seeds: when the marks of a table rest on pairs taken from the position in
        the lists, the notes of the table say it (the command line prints them)."""
        lists = {'Baseline': [30.0, 30.4, 30.9, 31.1], 'Ours': [28.1, 28.3, 28.9, 29.4]}
        t = make_table(Results.from_dict(lists, metric='error'), reference='Baseline')
        self.assertIn('paired t-test', t.caption_hint)
        self.assertTrue(any('paired by their position in the lists' in n for n in t.notes), t.notes)
        apart = make_table(Results.from_dict(lists, metric='error', paired=False), reference='Baseline')
        self.assertIn("Welch's t-test", apart.caption_hint)
        self.assertFalse(any('position' in n for n in apart.notes), apart.notes)
        self.assertFalse(any('position' in n for n in make_table(Results.from_dict(lists, metric='error')).notes))   # no marks

    def test_missing_cell(self):
        R = Results.from_dict({'A': {'X': [1.0, 2.0], 'Y': [1.0, 2.0]}, 'B': {'X': [2.0, 3.0]}}, metric='error')
        self.assertEqual(make_table(R).to_csv().splitlines()[2].split(',')[2], '--')

    def test_summary_only_and_curves(self):
        R = Results.from_summary({'A': (71.2, 0.4, 5), 'B': (72.9, 0.5, 5)}, metric='accuracy')
        self.assertIn('[72.90 ± 0.50]', make_table(R).to_text())
        C = Results.from_records(helpers.curve_records(), value='accuracy')
        t = make_table(C, digits=3)
        self.assertIn('Values at x = 12000.', t.caption_hint)
        self.assertEqual(len(t.col_keys), 2)

    def test_tied_bold(self):
        R = Results.from_records(helpers.main_records(), value='rare_error')
        strict = make_table(R, bold='best').to_csv()
        tied = make_table(R, bold='tied')
        self.assertIn('not significantly worse', tied.caption_hint)
        self.assertEqual(strict, tied.to_csv())                            # the CSV carries no decoration
        with self.assertRaises(ValueError):
            make_table(R, bold='everything')


class TestMarks(unittest.TestCase):
    def setUp(self):
        self.R = Results.from_records(helpers.main_records(), value='rare_error')

    def test_target_marks(self):
        t = make_table(self.R, target='Ours')
        c = compare(self.R, target='Ours', against='best')
        ours = t.to_text().splitlines()[2 + 3]
        for g, cell in zip(self.R.groups, re.split(r'\s{2,}', ours)[1:]):
            stars = c.lookup('Ours', 'R-Drop', group=g)['sig']
            self.assertTrue(cell.rstrip(']').endswith(stars) and stars, (g, cell, stars))
        self.assertIn('Ours better than the strongest other method of the column', t.caption_hint)
        self.assertIn('paired t-test (two-sided), one comparison per group, p-values not corrected', t.caption_hint)
        self.assertNotIn('Holm', t.caption_hint)                              # one test per column: nothing was corrected

    def test_marks_corrected_over_the_whole_table(self):
        strict = make_table(self.R, target='Ours', family='all')
        self.assertIn('p-values Holm-corrected over all 3 comparisons', strict.caption_hint)
        c = compare(self.R, target='Ours', against='best', family='all')
        ours = strict.to_text().splitlines()[2 + 3]
        for g, cell in zip(self.R.groups, re.split(r'\s{2,}', ours)[1:]):
            self.assertTrue(cell.rstrip(']').endswith(c.lookup('Ours', 'R-Drop', group=g)['sig']), (g, cell))

    def test_marks_against_every_other_method(self):
        """The mark of a cell is the weakest of its comparisons: better than each of the others at that level."""
        t = make_table(self.R, target='Ours', against='all')
        self.assertIn('Ours better than every other method of the column', t.caption_hint)
        self.assertIn('p-values Holm-corrected within each group', t.caption_hint)
        c = compare(self.R, target='Ours')
        ours = t.to_text().splitlines()[2 + 3]
        for g, cell in zip(self.R.groups, re.split(r'\s{2,}', ours)[1:]):
            weakest = min(len(r['sig']) for r in c.where(group=g))
            self.assertEqual(len(cell) - len(cell.rstrip(']').rstrip('*')) - 1, weakest, (g, cell))
        named = make_table(self.R, target='Ours', against=['Baseline', 'Mixup'])
        self.assertIn('Ours better than each of Baseline, Mixup', named.caption_hint)
        self.assertIn('Ours better than Mixup at', make_table(self.R, target='Ours', against='Mixup').caption_hint)
        worse = make_table(self.R, target='Baseline', against='all')          # Baseline beats nobody: no mark at all
        self.assertNotIn('*', worse.to_text())

    def test_all_pairs_cannot_be_turned_into_marks(self):
        with self.assertRaises(ValueError):
            make_table(self.R, sig=compare(self.R))

    def test_reference_marks_and_ready_comparison(self):
        t = make_table(self.R, reference='Baseline')
        lines = t.to_text().splitlines()
        self.assertNotIn('*', lines[2])                                     # the reference row carries no mark
        self.assertIn('*', lines[5])
        self.assertIn('better than Baseline', t.caption_hint)
        same = make_table(self.R, sig=compare(self.R, reference='Baseline'))
        self.assertEqual(same.to_text(), t.to_text())
        with self.assertRaises(TypeError):
            make_table(self.R, sig='yes please')

    def test_marks_only_where_the_row_is_better(self):
        t = make_table(self.R, reference='Ours')                            # nobody beats Ours
        self.assertNotIn('*', t.to_text())

    def test_dagger_marks(self):
        tex = make_table(self.R, target='Ours', marks='dagger').to_latex()
        self.assertTrue(r'$^{\dagger}$' in tex or r'$^{\ddagger}$' in tex or r'$^{\star}$' in tex)
        self.assertNotIn('*', tex.split(r'\caption')[0])
        self.assertIn(r'$\dagger$', tex.split(r'\caption')[1])


class TestLatex(unittest.TestCase):
    def test_structure(self):
        tex = make_table(simple()).to_latex(label='tab:main')
        lines = tex.splitlines()
        self.assertEqual(lines[0], r'\begin{table}[t]')
        self.assertEqual(lines[1], r'\centering\small')
        self.assertEqual(lines[2], r'\begin{tabular}{@{}l c c@{}}')
        for rule in (r'\toprule', r'\midrule', r'\bottomrule'):
            self.assertEqual(tex.count(rule), 1)
        self.assertNotIn(r'\hline', tex)
        self.assertIn(r'A & 11.00{\scriptsize$\,\pm\,$1.00} & \underline{21.00{\scriptsize$\,\pm\,$1.00}}\\', tex)
        self.assertIn(r'B & \textbf{9.00{\scriptsize$\,\pm\,$1.00}}', tex)
        self.assertIn(r'\label{tab:main}', tex)
        self.assertEqual(lines[-1], r'\end{table}')
        for body in lines[6:9]:
            self.assertEqual(body.count('&'), 2)
        self.assertEqual(tex.count('{'), tex.count('}'))

    def test_two_level_header(self):
        tex = make_table(Results.from_records(helpers.main_records())).to_latex()
        self.assertIn(r' & \multicolumn{2}{c}{D1} & \multicolumn{2}{c}{D2} & \multicolumn{2}{c}{D3}\\', tex)
        self.assertIn(r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}', tex)
        self.assertIn(r'Method & rare\_error & accuracy & rare\_error & accuracy & rare\_error & accuracy\\', tex)
        self.assertIn(r'\begin{tabular}{@{}l cc cc cc@{}}', tex)

    def test_environment_options(self):
        t = make_table(simple())
        bare = t.to_latex(env=None)
        self.assertTrue(bare.startswith(r'\begin{tabular}'))
        self.assertNotIn(r'\caption', bare)
        self.assertIn(r'\begin{table*}[!ht]', t.to_latex(env='table*', position='!ht'))
        self.assertNotIn(r'\caption', t.to_latex(caption=None))
        self.assertIn(r'\caption{Mine.}', t.to_latex(caption='Mine.'))
        self.assertIn(r'\caption{Mean $\pm$ standard deviation over 3 runs; lower is better.', t.to_latex())
        self.assertIn(r'\hline', t.to_latex(booktabs=False))
        self.assertIn(r'\setlength{\tabcolsep}{4pt}', t.to_latex(tabcolsep='4pt'))
        self.assertIn(r'11.00\,$\pm$\,1.00', t.to_latex(pm='plain'))
        self.assertIn(r'11.00$_{\pm 1.00}$', t.to_latex(pm='sub'))
        self.assertIn(r'11.00 (1.00)', t.to_latex(pm='paren'))
        with self.assertRaises(ValueError):
            t.to_latex(pm='huge')

    def test_escaping_and_labels(self):
        self.assertEqual(latex_escape('a_b & 50% #1 {x} $y$'), r'a\_b \& 50\% \#1 \{x\} \$y\$')
        R = Results.from_dict({'A_b & c': [1.0, 2.0], 'B': [2.0, 3.0]}, metric='err_rate')
        tex = make_table(R).to_latex()
        self.assertIn(r'A\_b \& c & ', tex)
        self.assertIn(r'Method & err\_rate\\', tex)
        tex = make_table(R, labels={'A_b & c': r'$\alpha$-net', 'err_rate': r'Error (\%)'}).to_latex()
        self.assertIn(r'$\alpha$-net & ', tex)
        self.assertIn(r'Method & Error (\%)\\', tex)

    def test_negative_numbers_and_sections(self):
        R = Results.from_dict({'A': [-1.5, -2.5], 'B': [0.5, 1.5], 'C': [1.0, 3.0]}, metric='reward')
        t = make_table(R, row_groups={'Baselines': ['A', 'B'], 'Proposed': ['C']})
        tex = t.to_latex()
        self.assertIn(r'A & $-$2.00', tex)
        self.assertIn(r'\multicolumn{2}{@{}l}{\emph{Baselines}}\\', tex)
        self.assertEqual(tex.count(r'\midrule'), 2)
        self.assertEqual(t.to_text().splitlines()[2].strip(), 'Baselines')
        with self.assertRaises(KeyError):
            make_table(R, row_groups={'x': ['Nobody']})

    def test_one_call_helpers(self):
        R = simple()
        self.assertEqual(latex_table(R, label='t'), make_table(R).to_latex(label='t'))
        self.assertEqual(markdown_table(R, fmt='mean'), make_table(R, fmt='mean').to_markdown())


class TestOtherRenderers(unittest.TestCase):
    def test_markdown(self):
        md = make_table(simple()).to_markdown().splitlines()
        self.assertEqual(md[0], '| Method | X | Y |')
        self.assertEqual(md[1], '| --- | --- | --- |')
        self.assertIn('**9.00 ± 1.00**', md[3])
        self.assertIn('<u>9.50 ± 0.50</u>', md[4])

    def test_markdown_keeps_stars_and_bars_literal(self):
        """A significance star right after bold text must not be read as more emphasis, and a bar in a
        label must not open a new column."""
        R = Results.from_records(helpers.main_records(), value='rare_error')
        t = make_table(R, target='Ours')
        row = [l for l in t.to_markdown().splitlines() if l.startswith('| Ours')][0]
        self.assertRegex(row, r'\*\*\d+\.\d+ ± \d+\.\d+\*\*(\\\*){1,3} \|')
        self.assertNotIn('***', row)
        self.assertIn('\\*, \\*\\*, \\*\\*\\*:', t._repr_markdown_())
        self.assertIn('*, **, ***:', str(t))                                  # the terminal shows them as they are
        odd = Results.from_dict({'A|B': [1.0, 2.0, 3.0], 'C*': [2.0, 3.0, 4.0]}, higher_is_better=True)
        md = make_table(odd).to_markdown().splitlines()
        self.assertTrue(md[2].startswith('| A\\|B | ') and md[3].startswith('| C\\* | '), md)
        self.assertEqual([l.count(' | ') for l in md[2:]], [1, 1])
        self.assertTrue(make_table(odd).to_text().splitlines()[2].startswith('A|B '))

    def test_csv_is_undecorated(self):
        csv_text = make_table(simple()).to_csv()
        self.assertEqual(csv_text.splitlines()[0], 'Method,X,Y')
        self.assertNotIn('*', csv_text)
        self.assertNotIn('[', csv_text)

    def test_save_picks_the_format(self):
        t = make_table(simple())
        with tempfile.TemporaryDirectory() as d:
            for ext, start in (('tex', r'\begin{table}'), ('md', '| Method'), ('csv', 'Method,X,Y'), ('txt', 'Method')):
                path = t.save(os.path.join(d, 'table.' + ext))
                with open(path, encoding='utf-8') as f:
                    self.assertTrue(f.read().startswith(start), ext)
            with self.assertRaises(ValueError):
                t.save(os.path.join(d, 'table.docx'))

    def test_save_creates_the_folder(self):
        """Like expost.save for figures: writing into out/ must not depend on out/ being there already."""
        t = make_table(simple())
        with tempfile.TemporaryDirectory() as d:
            for name in ('table.tex', 'table.md', 'table.csv', 'table.txt'):
                path = t.save(os.path.join(d, 'new', 'folder', name))
                self.assertTrue(os.path.getsize(path) > 0, name)
                with open(path, 'rb') as f:
                    self.assertNotIn(b'\r', f.read(), name)                # Unix line ends on every system
            t.to_csv(os.path.join(d, 'other', 'table.csv'))
            self.assertTrue(os.path.exists(os.path.join(d, 'other', 'table.csv')))

    def test_str_and_notebook(self):
        t = make_table(simple())
        self.assertIn(t.caption_hint, str(t))
        self.assertIn('| Method |', t._repr_markdown_())


if __name__ == '__main__':
    unittest.main()
