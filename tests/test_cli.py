# -*- coding: utf-8 -*-
"""The command line: every sub-command on real files, what it prints, what it writes, and its exit codes."""
import contextlib
import csv
import io
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import warnings

import helpers                      # noqa: F401  (first: it puts the source of this checkout on the import path)

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                              # noqa: E402
import numpy as np                                                           # noqa: E402

import expost                                                                # noqa: E402
from expost import cli, style                                                # noqa: E402


class CliCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='expost_cli_')
        cls.main_csv = helpers.write_csv(os.path.join(cls.tmp, 'main.csv'), helpers.main_records())
        cls.curves_csv = helpers.write_csv(os.path.join(cls.tmp, 'curves.csv'), helpers.curve_records())
        cls.runs_csv = helpers.write_csv(os.path.join(cls.tmp, 'runs.csv'), helpers.many_run_records())
        cls.many_csv = helpers.write_csv(os.path.join(cls.tmp, 'many.csv'), helpers.many_dataset_records())
        cls.cost_csv = helpers.write_csv(os.path.join(cls.tmp, 'cost.csv'), helpers.tradeoff_records())

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        self._reset()

    def tearDown(self):
        plt.close('all')
        self._reset()

    @staticmethod
    def _reset():
        style.reset_colors()
        style.use(venue='paper', palette='paper', style='paper', font='auto', fontsize='auto', ours='auto', grid='auto',
                  tex=False, cjk='auto', scale=1.0)

    def path(self, name):
        return os.path.join(self.tmp, name)

    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main([str(a) for a in argv])
        return code, out.getvalue(), err.getvalue()


class TestBasics(CliCase):
    def test_no_command_prints_help(self):
        code, out, _ = self.run_cli()
        self.assertEqual(code, 2)
        self.assertIn('usage: expost', out)
        for command in ('summary', 'compare', 'table', 'recommend', 'plot', 'palettes', 'venues'):
            self.assertIn(command, out)

    def test_version(self):
        out = io.StringIO()
        with self.assertRaises(SystemExit) as ctx, contextlib.redirect_stdout(out):
            cli.main(['--version'])
        self.assertEqual(ctx.exception.code, 0)
        self.assertEqual(out.getvalue().strip(), 'expost ' + expost.__version__)

    def test_guessed_columns_are_reported(self):
        code, out, err = self.run_cli('summary', self.main_csv)
        self.assertEqual(code, 0)
        self.assertIn("method taken from column 'method'", err)
        self.assertIn("group taken from column 'dataset'", err)
        self.assertIn("seed taken from column 'seed'", err)
        self.assertNotIn('note:', out)                                        # notes never mix into the result
        code, out, err = self.run_cli('summary', self.main_csv, '--value', 'rare_error', '--method', 'method', '--group',
                                      'dataset', '--seed', 'seed')
        self.assertEqual((code, err), (0, ''))

    def test_errors_are_one_line_and_exit_1(self):
        cases = [(('summary', self.main_csv, '--method', 'nope'), "no column named 'nope'"),
                 (('summary', self.path('missing.csv')), 'missing.csv'),
                 (('summary', self.main_csv, '--where', 'dataset'), '--where expects COLUMN=VALUE'),
                 (('summary', self.main_csv, '--where', 'dataset=Mars'),
                  "no rows match where dataset=Mars (column 'dataset' has 'D1', 'D2', 'D3')"),
                 (('summary', self.main_csv, '--where', 'backbone=ResNet'), "there is no column 'backbone'"),
                 (('compare', self.main_csv), 'compare needs --reference NAME'),
                 (('compare', self.main_csv, '--target', 'Nobody'), 'Nobody'),
                 (('compare', self.main_csv, '--target', 'Ours', '--test', 'magic'), 'magic'),
                 (('recommend', self.main_csv, '--goal', 'beauty'), "unknown goal 'beauty'"),
                 (('plot', self.main_csv, '-o', self.path('x.pdf'), '--kind', 'pie'), 'pie'),
                 (('plot', self.main_csv, '-o', self.path('x.pdf'), '--palette', 'nope'), 'nope'),
                 (('plot', self.main_csv, '-o', self.path('x.pdf'), '--venue', 'nowhere'), 'nowhere')]
        for argv, text in cases:
            code, out, err = self.run_cli(*argv)
            self.assertEqual(code, 1, argv)
            last = err.strip().splitlines()[-1]
            self.assertTrue(last.startswith('expost: error: '), last)
            self.assertIn(text, last, argv)
            self.assertNotIn('Traceback', err)
        self.assertFalse(os.path.exists(self.path('x.pdf')))

    def test_unfinished_runs(self):
        rows = [{'method': m, 'seed': s, 'accuracy': ''} for m in ('A', 'B') for s in (1, 2, 3)]
        path = helpers.write_csv(self.path('empty.csv'), rows)
        code, _, err = self.run_cli('summary', path, '--value', 'accuracy')
        self.assertEqual(code, 1)
        self.assertIn('are the runs finished?', err)

    def test_bad_usage_exits_2(self):
        err = io.StringIO()
        with self.assertRaises(SystemExit) as ctx, contextlib.redirect_stderr(err):
            cli.main(['plot', self.main_csv])                                # -o is required
        self.assertEqual(ctx.exception.code, 2)
        with self.assertRaises(SystemExit) as ctx, contextlib.redirect_stderr(err):
            cli.main(['summary', self.main_csv, '--higher-is-better', '--lower-is-better'])
        self.assertEqual(ctx.exception.code, 2)


class TestSummary(CliCase):
    def test_text(self):
        code, out, _ = self.run_cli('summary', self.main_csv, '--metric', 'rare_error', '--where', 'dataset=D1')
        self.assertEqual(code, 0)
        lines = out.splitlines()
        self.assertTrue(lines[0].startswith('Results(40 values | 4 methods | 1 group | 2 metrics'), lines[0])
        self.assertEqual(lines[2].split(), ['metric', 'group', 'method', 'n', 'mean', 'std', 'sem', 'ci_low', 'ci_high',
                                            'median', 'min', 'max'])
        self.assertEqual([l.split()[2] for l in lines[4:8]], ['Baseline', 'Mixup', 'R-Drop', 'Ours'])

    def test_csv_matches_numpy(self):
        code, out, _ = self.run_cli('summary', self.main_csv, '--format', 'csv', '--metric', 'accuracy', '--where',
                                    'dataset=D1,D2')
        self.assertEqual(code, 0)
        rows = list(csv.DictReader(io.StringIO(out)))
        self.assertEqual(len(rows), 8)
        self.assertEqual({r['group'] for r in rows}, {'D1', 'D2'})
        want = [r['accuracy'] for r in helpers.main_records() if r['method'] == 'Ours' and r['dataset'] == 'D2']
        got = [r for r in rows if r['method'] == 'Ours' and r['group'] == 'D2'][0]
        self.assertEqual(int(got['n']), 5)
        self.assertAlmostEqual(float(got['mean']), float(np.mean(want)), places=9)
        self.assertAlmostEqual(float(got['std']), float(np.std(want, ddof=1)), places=9)   # the sample standard deviation
        self.assertAlmostEqual(float(got['sem']), float(np.std(want, ddof=1) / np.sqrt(5)), places=9)

    def test_markdown_and_file(self):
        target = self.path('summary.md')
        code, out, err = self.run_cli('summary', self.runs_csv, '--value', 'return', '--format', 'markdown', '-o', target)
        self.assertEqual((code, out), (0, ''))
        self.assertIn('wrote ' + target, err)
        with open(target, encoding='utf-8') as f:
            text = f.read()
        self.assertTrue(text.startswith('| method | n | mean |'))
        self.assertEqual(len(text.strip().splitlines()), 2 + 3)

    def test_scale_and_direction(self):
        code, out, _ = self.run_cli('summary', self.runs_csv, '--value', 'return', '--scale', '100', '--format', 'csv')
        rows = list(csv.DictReader(io.StringIO(out)))
        want = np.mean([r['return'] for r in helpers.many_run_records() if r['method'] == 'Ours']) * 100
        self.assertAlmostEqual(float([r for r in rows if r['method'] == 'Ours'][0]['mean']), float(want), places=8)
        code, out, _ = self.run_cli('table', self.runs_csv, '--value', 'return', '--lower-is-better', '--format', 'text')
        self.assertEqual(code, 0)
        self.assertIn('[0.62', out)                                           # the lowest mean is the best one now

    def test_role_switched_off(self):
        code, out, err = self.run_cli('summary', self.curves_csv, '--value', 'accuracy', '--x', 'none', '--seed', 'none',
                                      '--format', 'csv')
        self.assertEqual(code, 0)
        rows = list(csv.DictReader(io.StringIO(out)))
        self.assertEqual({int(r['n']) for r in rows}, {48})                   # 4 seeds x 12 steps pooled in each cell
        self.assertNotIn('step', out.splitlines()[0])

    def test_joined_columns(self):
        rows = [{'method': m, 'setting': s, 'seed': sd, 'err': 10.0 * len(s) + sd}
                for m, s in (('DropConnect', 'keep=0.1'), ('DropConnect', 'keep=0.25'), ('Ours', '')) for sd in (1, 2, 3)]
        path = helpers.write_csv(self.path('sweep.csv'), rows)
        code, out, _ = self.run_cli('summary', path, '--value', 'err', '--method', 'method,setting', '--format', 'csv')
        self.assertEqual(code, 0)
        got = list(csv.DictReader(io.StringIO(out)))
        self.assertEqual([(r['method'], r['n']) for r in got], [('DropConnect / keep=0.1', '3'), ('DropConnect / keep=0.25', '3'),
                                                                ('Ours', '3')])
        code, _, err = self.run_cli('summary', path, '--value', 'err', '--seed', 'seed,setting')
        self.assertEqual(code, 1)
        self.assertIn('--seed takes one column', err)

    def test_pooled_settings_are_reported_in_the_words_of_the_shell(self):
        rows = [{'method': m, 'setting': s, 'seed': sd, 'err': 10.0 * len(s) + sd}
                for m, s in (('DropConnect', 'keep=0.1'), ('DropConnect', 'keep=0.25'), ('Ours', '')) for sd in (1, 2, 3)]
        path = helpers.write_csv(self.path('sweep_pooled.csv'), rows)
        with warnings.catch_warnings():
            warnings.simplefilter('error')                                    # one line on stderr, no Python warning
            code, out, err = self.run_cli('summary', path, '--value', 'err', '--format', 'csv')
        self.assertEqual(code, 0)
        self.assertEqual([(r['method'], r['n']) for r in csv.DictReader(io.StringIO(out))], [('DropConnect', '6'), ('Ours', '3')])
        self.assertEqual(err.count('the same seed occurs more than once in 1 cell'), 1)
        said = [l for l in err.splitlines() if l.startswith('warning: ')]
        self.assertEqual(len(said), 1)
        self.assertIn("rows that differ in column 'setting' were pooled", said[0])
        self.assertIn('(--method method,setting)', said[0])
        self.assertIn('name it as --x', said[0])
        self.assertIn('--where setting=VALUE', said[0])
        self.assertNotIn('method=[', err)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            code, _, err = self.run_cli('summary', path, '--value', 'err', '--method', 'method,setting')
        self.assertEqual((code, 'warning' in err), (0, False))

    def test_last_x_by_default(self):
        code, out, _ = self.run_cli('summary', self.curves_csv, '--value', 'accuracy', '--format', 'csv')
        rows = list(csv.DictReader(io.StringIO(out)))
        self.assertEqual({r['x'] for r in rows}, {'12000'})
        self.assertEqual({int(r['n']) for r in rows}, {4})


class TestCompareAndTable(CliCase):
    def test_compare_text(self):
        code, out, _ = self.run_cli('compare', self.main_csv, '--reference', 'Baseline', '--metric', 'rare_error', '--where',
                                    'dataset=D1')
        self.assertEqual(code, 0)
        self.assertEqual(out.count('paired t-test'), 3 + 1)
        self.assertIn('p-values Holm-corrected over all 3 comparisons', out)
        self.assertEqual(out.count('***'), 3)
        code, out, _ = self.run_cli('compare', self.main_csv, '--target', 'Ours', '--against', 'best', '--metric', 'rare_error')
        self.assertIn('one comparison per group, p-values not corrected for multiple comparisons', out)
        code, out, _ = self.run_cli('compare', self.main_csv, '--target', 'Ours', '--against', 'best', '--metric', 'rare_error',
                                    '--family', 'all')
        self.assertIn('p-values Holm-corrected over all 3 comparisons', out)
        code, out, _ = self.run_cli('table', self.main_csv, '--target', 'Ours', '--metric', 'rare_error', '--family', 'all',
                                    '--format', 'latex')
        self.assertIn('Holm-corrected over all 3 comparisons', out)

    def test_compare_csv_matches_the_library(self):
        code, out, _ = self.run_cli('compare', self.main_csv, '--target', 'Ours', '--metric', 'rare_error', '--against',
                                    'best', '--format', 'csv')
        self.assertEqual(code, 0)
        rows = list(csv.DictReader(io.StringIO(out)))
        self.assertEqual([(r['group'], r['a'], r['b']) for r in rows], [('D1', 'Ours', 'R-Drop'), ('D2', 'Ours', 'R-Drop'),
                                                                        ('D3', 'Ours', 'R-Drop')])
        R = expost.load(helpers.main_records())
        a, b = R.values('Ours', 'D1', 'rare_error'), R.values('R-Drop', 'D1', 'rare_error')
        ref = expost.stats.ttest_paired(a, b)
        self.assertAlmostEqual(float(rows[0]['p']), ref.pvalue, places=12)
        self.assertAlmostEqual(float(rows[0]['statistic']), ref.statistic, places=9)
        self.assertEqual(rows[0]['better'], 'Ours')

    def test_compare_options(self):
        code, out, _ = self.run_cli('compare', self.main_csv, '--target', 'Ours', '--metric', 'rare_error', '--test',
                                    'wilcoxon', '--correction', 'none', '--alternative', 'less', '--format', 'csv')
        self.assertEqual(code, 0)
        rows = list(csv.DictReader(io.StringIO(out)))
        self.assertEqual(len(rows), 9)
        self.assertEqual({r['test'] for r in rows}, {'Wilcoxon signed-rank test'})
        self.assertEqual({r['p'] for r in rows}, {'0.03125'})                 # 1/32: the floor of five pairs, one-sided
        self.assertEqual([r['p'] for r in rows], [r['p_adj'] for r in rows])

    def test_table_text_and_marks(self):
        code, out, err = self.run_cli('table', self.main_csv, '--target', 'Ours', '--metric', 'rare_error')
        self.assertEqual(code, 0)
        lines = out.splitlines()
        self.assertEqual(lines[0].split(), ['Method', 'D1', 'D2', 'D3'])
        self.assertEqual(lines[-1].count('***'), 3)
        self.assertEqual(lines[-1].count('['), 3)                             # best
        self.assertEqual(lines[-2].count('_') // 2, 3)                        # second best
        self.assertIn('note:', err)

    def test_table_formats(self):
        code, out, _ = self.run_cli('table', self.main_csv, '--format', 'markdown', '--digits', '1')
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith('| Method | D1 / rare_error | D1 / accuracy |'))
        self.assertIn('**36.8 ± 0.3**', out)
        code, out, _ = self.run_cli('table', self.main_csv, '--format', 'latex', '--fmt', 'mean', '--marks', 'dagger',
                                    '--target', 'Ours', '--metric', 'rare_error')
        self.assertEqual(code, 0)
        for piece in ('\\begin{table}', '\\toprule', '\\midrule', '\\bottomrule', '\\textbf{', '\\underline{', '\\ddagger'):
            self.assertIn(piece, out)
        self.assertNotIn('\\pm', out)

    def test_table_format_follows_the_extension(self):
        for name, start in (('t.tex', '\\begin{table}'), ('t.md', '| Method |'), ('t.csv', 'Method,'), ('t.txt', 'Method ')):
            target = self.path(name)
            code, out, _ = self.run_cli('table', self.main_csv, '--metric', 'accuracy', '-o', target)
            self.assertEqual((code, out), (0, ''))
            with open(target, encoding='utf-8') as f:
                self.assertTrue(f.read().lstrip('% \n').startswith(start) or name == 't.tex', name)
        with open(self.path('t.tex'), encoding='utf-8') as f:
            self.assertIn('\\begin{table}', f.read())

    def test_output_goes_into_a_folder_that_is_not_there_yet(self):
        """`expost table ... -o out/table.tex` as the first command of a session: the folder is made."""
        for command, name in (('table', 't.tex'), ('compare', 'c.csv'), ('summary', 's.md')):
            target = os.path.join(self.tmp, 'fresh_' + command, 'sub', name)
            extra = ('--target', 'Ours') if command != 'summary' else ()
            code, out, err = self.run_cli(command, self.main_csv, '--metric', 'accuracy', '-o', target, *extra)
            self.assertEqual((code, out), (0, ''), err)
            self.assertIn('wrote ', err)
            self.assertTrue(os.path.getsize(target) > 0, command)


class TestRecommendAndPlot(CliCase):
    def test_recommend(self):
        code, out, _ = self.run_cli('recommend', self.main_csv)
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith('Data: 4 methods x 3 datasets'))
        self.assertIn(' 1. Grouped dot plot    <- recommended', out)
        self.assertEqual(sum(1 for l in out.splitlines() if l[:2] == ' ' + l[1:2] and l[2:4] == '. '), 4)
        code, out, _ = self.run_cli('recommend', self.curves_csv, '--value', 'accuracy', '--lang', 'zh', '--top', '2')
        self.assertEqual(code, 0)
        self.assertIn(' 1. 分面折线图    ← 推荐', out)
        self.assertNotIn(' 3. ', out)
        code, out, _ = self.run_cli('recommend', self.main_csv, '--goal', 'difference', '--metric', 'accuracy')
        self.assertIn(' 1. Forest plot of the differences', out)

    def test_plot_auto(self):
        target = self.path('auto.pdf')
        code, out, err = self.run_cli('plot', self.main_csv, '-o', target)
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith('Chosen: Grouped dot plot\n    expost.dot(results, metric="rare_error", sig=True)'))
        self.assertIn('Caption: ', out)
        self.assertIn('wrote ' + target, err)
        with open(target, 'rb') as f:
            data = f.read()
        self.assertTrue(data.startswith(b'%PDF'))
        self.assertIn(b'/FontFile2', data)                                    # embedded TrueType
        self.assertNotIn(b'/Type3', data)

    def test_plot_for_each_shape(self):
        for name, extra, title in ((self.curves_csv, ('--value', 'accuracy'), 'Line plots, one panel each'),
                                   (self.many_csv, (), 'Critical-difference diagram'),
                                   (self.cost_csv, (), 'Trade-off plot with the Pareto front'),
                                   (self.runs_csv, ('--value', 'return'), 'Box plot')):
            target = self.path('shape.png')
            code, out, _ = self.run_cli('plot', name, '-o', target, '--dpi', '100', *extra)
            self.assertEqual(code, 0, name)
            self.assertTrue(out.startswith('Chosen: ' + title), out.splitlines()[0])
            self.assertGreater(os.path.getsize(target), 3000)
            os.remove(target)
            plt.close('all')
            self._reset()

    def test_plot_look_options(self):
        target = self.path('look.png')
        code, out, err = self.run_cli('plot', self.main_csv, '-o', target, '--kind', 'bar', '--metric', 'accuracy', '--venue',
                                      'icml', '--palette', 'okabe-ito', '--style', 'open', '--font', 'sans', '--fontsize', '9',
                                      '--width', 'double', '--ours', 'R-Drop', '--highlight', 'R-Drop', '--sig', '--dpi', '100',
                                      '--formats', 'png', 'svg')
        self.assertEqual(code, 0, err)
        self.assertNotIn('Chosen:', out)                                      # the kind was named
        self.assertIn('Caption: ', out)
        self.assertIn('Brackets: paired t-test', out)
        self.assertEqual(style.theme().ours, ('R-Drop',))
        self.assertTrue(os.path.exists(target))
        self.assertTrue(os.path.exists(self.path('look.svg')))
        from PIL import Image
        with Image.open(target) as im:
            self.assertEqual(im.size[0], 675)                                 # 6.75 in (ICML text width) at 100 dpi
        t = style.theme()
        self.assertEqual((t.venue.name, t.palette.name, t.style), ('icml', 'okabe-ito', 'open'))
        self.assertEqual(matplotlib.rcParams['font.size'], 9.0)
        self.assertEqual(matplotlib.rcParams['font.family'][0], 'sans-serif')

    def test_plot_facet_and_goal(self):
        target = self.path('facet.pdf')
        code, out, _ = self.run_cli('plot', self.main_csv, '-o', target, '--kind', 'facet:box', '--metric', 'rare_error')
        self.assertEqual(code, 0)
        self.assertIn('One panel per dataset', out)
        code, out, _ = self.run_cli('plot', self.main_csv, '-o', target, '--goal', 'difference', '--lang', 'zh')
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith('自动选择：森林图'))


class TestListings(CliCase):
    def test_palettes(self):
        code, out, _ = self.run_cli('palettes')
        self.assertEqual(code, 0)
        names = [l.split()[0] for l in out.splitlines()[2:]]
        self.assertEqual(names, expost.list_palettes())
        self.assertIn('okabe-ito', names)
        target = self.path('palettes.png')
        code, _, err = self.run_cli('palettes', '-o', target)
        self.assertEqual(code, 0)
        self.assertGreater(os.path.getsize(target), 5000)

    def test_venues(self):
        code, out, _ = self.run_cli('venues')
        self.assertEqual(code, 0)
        names = [l.split()[0] for l in out.splitlines()[2:]]
        self.assertEqual(names, expost.list_venues())
        self.assertIn('NO - check', out)                                      # the unverified ones say so


class TestAsAProgram(CliCase):
    def test_python_dash_m(self):
        env = helpers.child_env()
        res = subprocess.run([sys.executable, '-m', 'expost', '--version'], env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, timeout=120)
        self.assertEqual(res.returncode, 0)
        self.assertEqual(res.stdout.decode('utf-8').strip(), 'expost ' + expost.__version__)
        res = subprocess.run([sys.executable, '-m', 'expost', 'compare', self.main_csv, '--target', 'Ours', '--metric',
                              'rare_error', '--against', 'best'], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             timeout=120)
        self.assertEqual(res.returncode, 0, res.stderr.decode('utf-8', 'replace'))
        self.assertEqual(res.stdout.decode('utf-8').count('paired t-test'), 3 + 1)
        res = subprocess.run([sys.executable, '-m', 'expost', 'summary', self.path('missing.csv')], env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
        self.assertEqual(res.returncode, 1)
        self.assertIn('expost: error:', res.stderr.decode('utf-8', 'replace'))

    def test_console_that_cannot_show_the_characters(self):
        """A table with ± printed to an ASCII console must not crash."""
        env = helpers.child_env(PYTHONIOENCODING='ascii')
        res = subprocess.run([sys.executable, '-m', 'expost', 'table', self.main_csv, '--metric', 'accuracy'], env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
        self.assertEqual(res.returncode, 0, res.stderr.decode('ascii', 'replace'))
        self.assertIn(b'Baseline', res.stdout)


if __name__ == '__main__':
    unittest.main()
