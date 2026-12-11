# -*- coding: utf-8 -*-
"""The Results container and the loaders: roles, guessing, reshaping, pairing, files."""
import json
import math
import os
import tempfile
import unittest
import warnings

import helpers                      # noqa: F401  (first: it puts the source of this checkout on the import path)

import numpy as np

import expost
from expost import Frame, Results, format_p, infer_direction, load


class TestFrame(unittest.TestCase):
    def setUp(self):
        self.f = Frame([{'method': 'A', 'p': 0.00001234, 'n': 5, 'mean': 1.23456},
                        {'method': 'B', 'p': 0.25, 'n': 5, 'mean': 2.0}])

    def test_container(self):
        self.assertEqual(len(self.f), 2)
        self.assertEqual(self.f.columns, ['method', 'p', 'n', 'mean'])
        self.assertEqual(self.f['method'], ['A', 'B'])
        self.assertEqual(self.f[1]['mean'], 2.0)
        self.assertEqual([r['method'] for r in self.f], ['A', 'B'])

    def test_where_and_sort(self):
        self.assertEqual(len(self.f.where(method='A')), 1)
        self.assertEqual(len(self.f.where(method=['A', 'B'])), 2)
        self.assertEqual(self.f.where(p=lambda p: p < 0.05)['method'], ['A'])
        self.assertEqual(self.f.sort('mean', reverse=True)['method'], ['B', 'A'])
        self.assertEqual(len(self.f), 2)                    # the original is untouched

    def test_text_markdown_csv(self):
        text = self.f.to_text()
        self.assertIn('1.2e-05', text)                      # p-values in scientific notation when tiny
        self.assertIn('0.2500', text)
        self.assertIn('1.235', text)
        md = self.f.to_markdown()
        self.assertTrue(md.startswith('| method | p | n | mean |'))
        stars = Frame([{'a': 'x|y', 'sig': '***'}]).to_markdown().splitlines()[-1]
        self.assertEqual(stars, '| x\\|y | \\*\\*\\* |')                    # literal bar and stars, not markup
        self.assertEqual(self.f.to_csv().splitlines()[0], 'method,p,n,mean')

    def test_format_p(self):
        self.assertEqual(format_p(0.04999), '0.0500')
        self.assertEqual(format_p(0.00003), '3.0e-05')
        self.assertEqual(format_p(float('nan')), 'nan')
        self.assertEqual(format_p(None), 'nan')


class TestDirection(unittest.TestCase):
    def test_names(self):
        for name in ('accuracy', 'Top-1 acc', 'F1', 'mAP', 'AUROC', 'BLEU', 'reward', 'throughput', 'top5'):
            self.assertIs(infer_direction(name), True, name)
        for name in ('rare_error', 'err_rare', 'loss', 'FID', 'RMSE', 'latency_ms', 'time (s)', 'perplexity', 'ECE'):
            self.assertIs(infer_direction(name), False, name)
        for name in ('value', 'temperature', 'x', 'accuracy_gap'):          # the last one says both: no guess
            self.assertIsNone(infer_direction(name), name)

    def test_override(self):
        R = Results.from_dict({'A': [1, 2], 'B': [2, 3]}, metric='value')
        self.assertIsNone(R.direction())
        self.assertIs(R.set_direction(False).direction(), False)
        R2 = Results.from_dict({'A': [1, 2], 'B': [2, 3]}, metric='accuracy', higher_is_better=False)
        self.assertIs(R2.direction(), False)


class TestConstruction(unittest.TestCase):
    def test_from_dict_flat(self):
        R = Results.from_dict({'A': [1.0, 2.0, 3.0], 'B': [2.0, 3.0, 5.0]}, metric='accuracy')
        self.assertEqual(R.methods, ['A', 'B'])
        self.assertFalse(R.has_group)
        self.assertEqual(R.metrics, ['accuracy'])
        self.assertEqual(len(R), 6)
        self.assertTrue(R.is_paired())
        np.testing.assert_allclose(R.values('B'), [2, 3, 5])
        self.assertEqual(R.reps(), (3, 3.0, 3))

    def test_from_dict_nested_and_outer(self):
        data = {'A': {'CIFAR': [1, 2], 'SVHN': [3, 4]}, 'B': {'CIFAR': [5, 6], 'SVHN': [7, 8]}}
        R = Results.from_dict(data)
        self.assertEqual((R.methods, R.groups), (['A', 'B'], ['CIFAR', 'SVHN']))
        np.testing.assert_allclose(R.values('B', 'SVHN'), [7, 8])
        Rg = Results.from_dict({'CIFAR': {'A': [1, 2], 'B': [5, 6]}}, outer='group')
        self.assertEqual((Rg.methods, Rg.groups), (['A', 'B'], ['CIFAR']))

    def test_unpaired(self):
        R = Results.from_dict({'A': [1, 2, 3], 'B': [2, 3, 4]}, paired=False)
        self.assertFalse(R.has_seed)
        self.assertFalse(R.is_paired())
        self.assertIsNone(R.paired('A', 'B'))

    def test_pairing_of_runs_without_seeds(self):
        """A dict names no seeds. The position counts as the seed only when the methods have equally many runs,
        and the results say what was assumed, because it decides between a paired and an unpaired test."""
        same = Results.from_dict({'A': [1.0, 2.0, 3.0], 'B': [2.0, 3.1, 4.3]})
        self.assertEqual((same.pairing(), len(same.notes), same.seeds_assumed), ('full', 1, True))
        self.assertIn('paired by position: value i of every method', same.notes[0])
        self.assertIn('paired=False', same.notes[0])
        self.assertIn('3 runs per cell, paired by position', repr(same))           # not "by seed": there are none
        self.assertTrue(same.filter(method=['A', 'B']).rename(methods={'A': 'Base'}).seeds_assumed)   # it stays with the data
        self.assertEqual(expost.compare(same, reference='A').rows[0]['test'], 'paired t-test')
        ragged = Results.from_dict({'A': [1.0, 2.0, 3.0, 4.0], 'B': [2.0, 3.1, 4.3]})
        self.assertEqual((ragged.pairing(), ragged.has_seed, ragged.seeds_assumed), ('none', False, False))
        self.assertIn('different numbers of runs', ragged.notes[0])
        self.assertEqual(expost.compare(ragged, reference='A').rows[0]['test'], "Welch's t-test")
        forced = Results.from_dict({'A': [1.0, 2.0, 3.0, 4.0], 'B': [2.0, 3.1, 4.3]}, paired=True)
        self.assertEqual((forced.pairing(), forced.notes), ('partial', []))             # asked for: no note needed
        self.assertFalse(forced.seeds_assumed)
        self.assertIn('partly paired by seed', repr(forced))
        self.assertEqual(Results.from_dict({'A': [1.0, 2.0, 3.0], 'B': [2.0, 3.1, 4.3]}, paired=False).notes, [])
        self.assertFalse(Results.from_records([{'method': m, 'seed': s, 'acc': float(s + (m == 'B'))}
                                               for m in 'AB' for s in (1, 2, 3)]).seeds_assumed)     # real seeds
        # with groups: equally many runs within each group is enough; one ragged group unpairs them all
        grid = Results.from_dict({'A': {'X': [1.0, 2.0], 'Y': [1.0, 2.0, 3.0]}, 'B': {'X': [2.0, 3.0], 'Y': [2.0, 3.0, 4.0]}})
        self.assertEqual(grid.pairing(), 'full')
        mixed = Results.from_dict({'A': {'X': [1.0, 2.0], 'Y': [1.0, 2.0, 3.0]}, 'B': {'X': [2.0, 3.0], 'Y': [2.0, 3.0]}})
        self.assertEqual(mixed.pairing(), 'none')
        # nothing to pair, nothing to say
        self.assertEqual(Results.from_dict({'A': [1.0, 2.0, 3.0]}).notes, [])
        self.assertEqual(Results.from_dict({'A': [1.0], 'B': [2.0]}).notes, [])
        with self.assertRaises(ValueError):
            Results.from_dict({'A': [1.0, 2.0], 'B': [2.0, 3.0]}, paired='yes')
        # the same through load(), and for curves; seed=False ("there are no seeds") also means unpaired
        self.assertIn('paired by position', load({'A': [1.0, 2.0], 'B': [2.0, 3.0]}).notes[0])
        self.assertEqual(load({'A': [1.0, 2.0], 'B': [2.0, 3.0]}, paired=False).pairing(), 'none')
        self.assertEqual(load({'A': [1.0, 2.0], 'B': [2.0, 3.0]}, seed=False).pairing(), 'none')
        curves = Results.from_curves({'A': np.ones((3, 4)), 'B': np.ones((3, 4))})
        self.assertIn('row i of every method', curves.notes[0])
        self.assertEqual(Results.from_curves({'A': np.ones((3, 4)), 'B': np.ones((2, 4))}).pairing(), 'none')

    def test_from_records_guesses_roles(self):
        R = Results.from_records(helpers.main_records())
        self.assertEqual(R.methods, helpers.METHODS)
        self.assertEqual(R.groups, ['D1', 'D2', 'D3'])
        self.assertEqual(R.metrics, ['rare_error', 'accuracy'])
        self.assertEqual(R.seeds, ['1', '2', '3', '4', '5'])
        self.assertEqual(R.names, {'x': 'x', 'group': 'dataset', 'method': 'method'})
        self.assertTrue(any('method taken from column' in n for n in R.notes))
        self.assertTrue(R.is_paired('rare_error'))
        self.assertIs(R.direction('rare_error'), False)
        self.assertIs(R.direction('accuracy'), True)

    def test_from_records_long_form(self):
        rows = [{'model': 'A', 'metric': 'acc', 'value': 1.0}, {'model': 'A', 'metric': 'loss', 'value': 0.5},
                {'model': 'B', 'metric': 'acc', 'value': 2.0}, {'model': 'B', 'metric': 'loss', 'value': 0.4}]
        R = Results.from_records(rows)
        self.assertEqual(R.methods, ['A', 'B'])
        self.assertEqual(R.metrics, ['acc', 'loss'])
        self.assertEqual(float(R.values('B', metric='loss')[0]), 0.4)

    def test_explicit_roles_and_errors(self):
        rows = helpers.main_records()
        R = Results.from_records(rows, value='rare_error', method='method', group='dataset', seed='seed')
        self.assertEqual(R.metrics, ['rare_error'])
        with self.assertRaises(KeyError):
            Results.from_records(rows, value='nope')
        with self.assertRaises(ValueError):
            Results.from_records([{'a': 1.0, 'b': 2.0}])              # no column names the method

    def test_role_switched_off(self):
        rows = [{'method': 'A', 'run': 17, 'step': 3, 'acc': 0.5}, {'method': 'A', 'run': 18, 'step': 3, 'acc': 0.6}]
        R = Results.from_records(rows, seed=False, x=False)
        self.assertFalse(R.has_seed)
        self.assertFalse(R.has_x)
        self.assertEqual(R.metrics, ['acc'])                          # 'run' and 'step' are not taken for metrics

    def test_where(self):
        rows = helpers.main_records()
        R = Results.from_records(rows, where={'dataset': 'D2', 'seed': [1, '2']})
        self.assertEqual(R.groups, ['D2'])
        self.assertEqual(R.seeds, ['1', '2'])
        R2 = Results.from_records(rows, where={'seed': lambda s: s >= 4})
        self.assertEqual(R2.seeds, ['4', '5'])

    def test_where_that_matches_nothing_says_what_the_column_has(self):
        rows = helpers.main_records()
        with self.assertRaises(ValueError) as ctx:
            Results.from_records(rows, where={'dataset': 'Mars'})
        self.assertEqual(str(ctx.exception), "no rows match where dataset=Mars (column 'dataset' has 'D1', 'D2', 'D3')")
        with self.assertRaises(ValueError) as ctx:
            Results.from_records(rows, where={'backbone': ['a', 'b'], 'seed': lambda s: False})
        self.assertEqual(str(ctx.exception), "no rows match where backbone=a|b, seed=<function> (there is no column 'backbone')")
        with self.assertRaises(ValueError) as ctx:
            Results.from_records([])
        self.assertEqual(str(ctx.exception), 'the data has no rows')

    def test_roles_joined_from_several_columns(self):
        """A sweep: the same method with several settings must not be pooled into one cell."""
        rows = [{'method': m, 'setting': s, 'bench': b, 'width': w, 'seed': sd, 'err': 10.0 * len(s) + w / 64.0 + sd}
                for m, s in (('DropConnect', 'keep=0.1'), ('DropConnect', 'keep=0.5'), ('Ours', ''))
                for b in ('B1', 'B2') for w in (64, 128) for sd in (1, 2, 3)]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            pooled = Results.from_records(rows, value='err', method='method', group='bench', seed='seed')
        self.assertEqual(pooled.stat('DropConnect', 'B1').n, 12)             # 2 settings x 2 widths x 3 seeds in one cell
        self.assertFalse(pooled.is_paired())
        self.assertEqual(len(caught), 1)                                      # ... and the loader says which columns
        self.assertIn("rows that differ in columns 'width', 'setting' were pooled", str(caught[0].message))
        self.assertIn("method=['method', 'width', 'setting']", str(caught[0].message))
        R = Results.from_records(rows, method=['method', 'setting'], group=('bench', 'width'), seed='seed')
        self.assertEqual(R.methods, ['DropConnect / keep=0.1', 'DropConnect / keep=0.5', 'Ours'])   # empty parts are skipped
        self.assertEqual(R.groups, ['B1 / 64', 'B1 / 128', 'B2 / 64', 'B2 / 128'])
        self.assertEqual(R.metrics, ['err'])                                  # 'width' is part of a label, not a metric
        self.assertEqual(R.stat('DropConnect / keep=0.5', 'B2 / 128').n, 3)
        self.assertTrue(R.is_paired())
        self.assertEqual(R.names['method'], 'method / setting')
        self.assertEqual(R.names['group'], 'bench / width')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')                                   # pooled on purpose, as above
            self.assertEqual(Results.from_records(rows, value='err', method=['method'], group='bench').methods,
                             ['DropConnect', 'Ours'])
        with self.assertRaises(KeyError):
            Results.from_records(rows, value='err', method=['method', 'nope'])

    def test_missing_values_are_dropped(self):
        rows = [{'method': 'A', 'acc': '0.9'}, {'method': 'A', 'acc': ''}, {'method': 'B', 'acc': 'nan'},
                {'method': 'B', 'acc': '93.5%'}]
        R = Results.from_records(rows, value='acc')
        self.assertEqual(len(R), 2)
        self.assertEqual(R.n_dropped, 2)
        self.assertEqual(float(R.values('B')[0]), 93.5)

    def test_infinity_is_refused(self):
        with self.assertRaises(ValueError):
            Results.from_dict({'A': [1.0, float('inf')]})

    def test_unfinished_runs_give_empty_results(self):
        """A run sheet whose value cells are still blank loads, says so, and refuses to be analysed."""
        rows = [{'method': 'A', 'seed': 1, 'err': ''}, {'method': 'B', 'seed': 1, 'err': ''}]
        R = Results.from_records(rows, value='err')
        self.assertEqual(len(R), 0)
        self.assertEqual(R.n_dropped, 2)
        self.assertTrue(R.empty)
        self.assertEqual(repr(R).splitlines()[0], 'Results(no values: all 2 value cells are empty or not numbers)')
        for use in (lambda: expost.compare(R), lambda: expost.table(R), lambda: expost.recommend(R),
                    lambda: expost.rank_summary(R), lambda: R.require_values('a test')):
            with self.assertRaises(ValueError) as cm:
                use()
            self.assertIn('there are no values for', str(cm.exception))
            self.assertIn('all 2 value cells are empty', str(cm.exception))
        import matplotlib
        matplotlib.use('Agg')
        with self.assertRaises(ValueError) as cm:
            expost.bar(R)
        self.assertIn('there are no values for a figure', str(cm.exception))
        full = Results.from_dict({'A': [1.0, 2.0], 'B': [2.0, 3.0]})
        self.assertFalse(full.empty)
        self.assertIs(full.require_values(), full)
        self.assertFalse(Results.from_summary({'A': (1.0, 0.1, 3)}).empty)     # summary statistics count as values

    def test_empty_cells_do_not_hide_a_value_column(self):
        """Blank cells and the usual spellings of "missing" must not stop a column from being taken as numbers."""
        rows = [{'method': 'A', 'seed': 0, 'acc': 1.0, 'note': 'ok'}, {'method': 'A', 'seed': 1, 'acc': '', 'note': ''},
                {'method': 'A', 'seed': 2, 'acc': None, 'note': 'x'}, {'method': 'B', 'seed': 0, 'acc': 'NaN', 'note': 'y'},
                {'method': 'B', 'seed': 1, 'acc': 'N/A', 'note': ''}, {'method': 'B', 'seed': 2, 'acc': float('nan'), 'note': ''},
                {'method': 'B', 'seed': 3, 'acc': '2.5', 'note': ''}, {'method': 'B', 'seed': 4, 'acc': '-', 'note': ''}]
        R = load(rows)
        self.assertEqual(R.metrics, ['acc'])                                   # 'note' holds text: not a metric
        self.assertEqual((len(R), R.n_dropped), (2, 6))
        self.assertIn('6 empty value cells skipped', repr(R))
        self.assertEqual(repr(load(rows[:2])).count('1 empty value cell skipped'), 1)
        self.assertEqual(R.filter(method='A').n_dropped, 0)                    # the count belongs to the loaded file
        with self.assertRaises(ValueError) as cm:
            load([{'method': 'A', 'acc': 'high'}, {'method': 'B', 'acc': 'low'}])
        self.assertIn('pass value="..." (columns: method, acc)', str(cm.exception))

    def test_pooled_settings_are_reported(self):
        """Two settings of one method on the same seeds, loaded without naming the column that tells them
        apart: the runs are pooled into one cell. The numbers look fine, so the loader has to say it."""
        rows = []
        for method, setting, level in (('Baseline', 'default', 8.0), ('Ours', 'default', 10.0), ('Ours', 'wide', 12.0)):
            for seed in (1, 2, 3):
                rows.append({'id': 'r%02d' % len(rows), 'method': method, 'setting': setting, 'seed': seed,
                             'host': 'node%d' % (len(rows) % 4), 'acc': level + 0.1 * seed})
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            R = Results.from_records(rows, value='acc')
        self.assertEqual([w.category for w in caught], [UserWarning])
        msg = str(caught[0].message)
        self.assertTrue(msg.startswith('expost.load: the same seed occurs more than once in 1 cell:'))
        self.assertIn("rows that differ in column 'setting'", msg)             # the column with the fewest values first
        self.assertIn("method=['method', 'setting']", msg)
        self.assertIn("where={'setting': ...}", msg)
        self.assertNotIn("'id'", msg)                                          # a row id tells nothing
        self.assertEqual(R.values('Ours').size, 6)                             # pooled
        self.assertEqual((R.repeated_seeds(), R.pairing(), R.is_paired()), (1, 'none', False))
        self.assertIn('rows that differ in column', repr(R))                   # and it stays with the results
        self.assertIsNone(R.paired('Ours', 'Baseline'))
        with warnings.catch_warnings():                                       # every way out is silent
            warnings.simplefilter('error')
            named = Results.from_records(rows, value='acc', method=['method', 'setting'])
            one = Results.from_records(rows, value='acc', where={'setting': 'default'})
            unseeded = Results.from_records(rows, value='acc', seed=False)
        self.assertEqual(named.methods, ['Baseline / default', 'Ours / default', 'Ours / wide'])
        self.assertEqual((named.repeated_seeds(), named.pairing()), (0, 'full'))
        self.assertEqual((one.methods, one.pairing()), (['Baseline', 'Ours'], 'full'))
        self.assertEqual((unseeded.repeated_seeds(), unseeded.pairing()), (0, 'none'))
        again = [{'method': 'A', 'seed': 1, 'acc': 1.0}, {'method': 'A', 'seed': 1, 'acc': 2.0},
                 {'method': 'B', 'seed': 1, 'acc': 2.0}, {'method': 'B', 'seed': 2, 'acc': 3.0}]
        with warnings.catch_warnings(record=True) as caught:                  # no column explains it
            warnings.simplefilter('always')
            Results.from_records(again)
        self.assertIn('repeated rows, or several runs per seed', str(caught[0].message))
        self.assertIn('seed=False', str(caught[0].message))
        noise = [{'method': m, 'seed': s, 'sigma': i, 'acc': float(i + s)} for m in 'AB' for s in (1, 2) for i in (10, 20)]
        with warnings.catch_warnings(record=True) as caught:                  # an axis whose name is not a usual one
            warnings.simplefilter('always')
            Results.from_records(noise, value='acc')
        self.assertIn("column 'sigma'", str(caught[0].message))
        self.assertIn('or name it as x', str(caught[0].message))
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            self.assertEqual(Results.from_records(noise, value='acc', x='sigma').pairing(), 'full')

    def test_partly_shared_seeds(self):
        """While runs are missing the methods share only some seeds: comparisons pair on the common ones,
        and the results say so."""
        def rows(seeds_of):
            return [{'method': m, 'seed': s, 'acc': 70.0 + 2.0 * (m == 'B') + 0.3 * s + 0.1 * (m == 'B') * (s % 2)}
                    for m, seeds in seeds_of.items() for s in seeds]
        part = Results.from_records(rows({'A': (1, 2, 3, 4, 5), 'B': (1, 2, 3)}))
        self.assertEqual((part.is_paired(), part.pairing(), part.repeated_seeds()), (False, 'partial', 0))
        self.assertIn('3-5 runs per cell, partly paired by seed', repr(part))
        row = expost.compare(part, reference='A').rows[0]
        self.assertEqual(row['test'], 'paired t-test')
        self.assertTrue(row['note'].startswith('paired on the 3 common seeds'), row['note'])
        full = Results.from_records(rows({'A': (1, 2, 3), 'B': (1, 2, 3)}))
        self.assertEqual(full.pairing(), 'full')
        self.assertIn('3 runs per cell, paired by seed', repr(full))
        for seeds_of in ({'A': (1, 2, 3), 'B': (4, 5, 6)}, {'A': (1, 2, 3), 'B': (3, 4, 5)}):   # none or one in common
            apart = Results.from_records(rows(seeds_of))
            self.assertEqual(apart.pairing(), 'none')
            self.assertNotIn('paired', repr(apart))
            self.assertEqual(expost.compare(apart, reference='A').rows[0]['test'], "Welch's t-test")
        self.assertEqual(Results.from_dict({'A': [1.0, 2.0], 'B': [2.0, 3.0]}, paired=False).pairing(), 'none')
        self.assertEqual(Results.from_summary({'A': (1.0, 0.1, 3), 'B': (2.0, 0.1, 3)}).pairing(), 'none')

    def test_from_curves(self):
        curves = {'A': np.arange(12.0).reshape(3, 4), 'B': np.arange(12.0).reshape(3, 4) + 1}
        R = Results.from_curves(curves, x=[10, 20, 30, 40], metric='accuracy', x_name='epoch')
        self.assertTrue(R.has_x and R.x_numeric)
        self.assertEqual(R.xs, [10.0, 20.0, 30.0, 40.0])
        self.assertEqual(R.names['x'], 'epoch')
        np.testing.assert_allclose(R.values('A', x=20), [1, 5, 9])
        np.testing.assert_allclose(R.values('A'), [3, 7, 11])        # default: the last x
        self.assertEqual(len(R.summary(x='last')), 2)
        self.assertEqual(len(R.summary()), 8)
        with self.assertRaises(ValueError):
            Results.from_curves(curves, x=[1, 2, 3])

    def test_from_summary(self):
        R = Results.from_summary({'A': (71.2, 0.4, 5), 'B': (72.9, 0.5, 5), 'C': (70.0, None, 1)}, metric='accuracy')
        self.assertEqual(len(R), 0)
        self.assertEqual(R.methods, ['A', 'B', 'C'])
        s = R.stat('A')
        self.assertEqual((s.n, s.mean, s.std), (5, 71.2, 0.4))
        self.assertAlmostEqual(s.sem, 0.4 / math.sqrt(5))
        self.assertAlmostEqual(s.ci_high - s.mean, 2.7764451052 * 0.4 / math.sqrt(5), places=6)
        self.assertTrue(math.isnan(R.stat('C').std))
        with self.assertRaises(ValueError):
            R.values('A')
        self.assertEqual(len(R.summary()), 3)
        self.assertFalse(R.is_paired())


class TestAccessAndReshape(unittest.TestCase):
    def setUp(self):
        self.R = Results.from_records(helpers.main_records())

    def test_summary_matches_numpy(self):
        v = self.R.values('Ours', 'D2', 'rare_error')
        row = self.R.summary('rare_error').where(method='Ours', group='D2')[0]
        self.assertEqual(row['n'], 5)
        self.assertAlmostEqual(row['mean'], float(np.mean(v)))
        self.assertAlmostEqual(row['std'], float(np.std(v, ddof=1)))          # the sample standard deviation
        self.assertAlmostEqual(row['sem'], float(np.std(v, ddof=1) / math.sqrt(5)))
        self.assertEqual(len(self.R.summary()), 2 * 3 * 4)

    def test_matrix(self):
        mat, methods, groups = self.R.matrix('accuracy')
        self.assertEqual(mat.shape, (4, 3))
        self.assertAlmostEqual(mat[3, 1], float(np.mean(self.R.values('Ours', 'D2', 'accuracy'))))
        sub = Results.from_records([r for r in helpers.main_records() if not (r['method'] == 'Mixup' and r['dataset'] == 'D3')])
        self.assertTrue(np.isnan(sub.matrix('accuracy')[0][1, 2]))

    def test_group_must_be_named_when_ambiguous(self):
        with self.assertRaises(ValueError):
            self.R.values('Ours')
        with self.assertRaises(KeyError):
            self.R.values('Nobody', 'D1')
        with self.assertRaises(KeyError):
            self.R.values('Ours', 'D9')

    def test_filter(self):
        sub = self.R.filter(method=['Baseline', 'Ours'], group='D1', metric='accuracy')
        self.assertEqual((sub.methods, sub.groups, sub.metrics), (['Baseline', 'Ours'], ['D1'], ['accuracy']))
        self.assertEqual(len(sub), 10)
        self.assertEqual(len(self.R), 120)                                    # the original is untouched
        self.assertEqual(self.R.filter(method=lambda m: m.startswith('M')).methods, ['Mixup'])
        self.assertEqual(self.R.filter(seed=[1, 2]).seeds, ['1', '2'])

    def test_order_rename_scale(self):
        o = self.R.order(methods=['Ours'], groups=['D3', 'D1'])
        self.assertEqual(o.methods, ['Ours', 'Baseline', 'Mixup', 'R-Drop'])
        self.assertEqual(o.groups, ['D3', 'D1', 'D2'])
        with self.assertRaises(KeyError):
            self.R.order(methods=['Nobody'])
        r = self.R.rename(methods={'Ours': 'MyNet'}, groups={'D1': 'Rare'}, metrics={'rare_error': 'err'})
        self.assertIn('MyNet', r.methods)
        self.assertEqual(r.groups[0], 'Rare')
        self.assertIs(r.direction('err'), False)
        np.testing.assert_allclose(r.values('MyNet', 'Rare', 'err'), self.R.values('Ours', 'D1', 'rare_error'))
        s = self.R.scale(0.01, metric='accuracy')
        np.testing.assert_allclose(s.values('Ours', 'D1', 'accuracy'), self.R.values('Ours', 'D1', 'accuracy') / 100)
        np.testing.assert_allclose(s.values('Ours', 'D1', 'rare_error'), self.R.values('Ours', 'D1', 'rare_error'))

    def test_pairing_on_common_seeds(self):
        rows = [r for r in helpers.main_records() if not (r['method'] == 'Ours' and r['seed'] == 3)]
        R = Results.from_records(rows, value='rare_error')
        va, vb, seeds = R.paired('Ours', 'Baseline', 'D1')
        self.assertEqual(seeds, ['1', '2', '4', '5'])
        self.assertEqual(len(va), 4)
        self.assertFalse(R.is_paired())                                       # not every method has every seed
        self.assertEqual(R.reps(), (4, 5.0, 5))

    def test_values_are_ordered_by_seed(self):
        rows = [{'method': 'A', 'seed': s, 'acc': float(s)} for s in (10, 2, 33, 1)]
        np.testing.assert_allclose(Results.from_records(rows).values('A'), [1, 2, 10, 33])

    def test_repr(self):
        text = repr(self.R)
        self.assertIn('120 values', text)
        self.assertIn('4 methods', text)
        self.assertIn('5 runs per cell, paired by seed', text)

    def test_shortcuts(self):
        R = Results.from_records(helpers.main_records(), value='rare_error')
        self.assertEqual(len(R.compare(target='Ours')), 9)
        self.assertEqual(R.table().rows, helpers.METHODS)
        self.assertTrue(len(R.recommend()) >= 1)


class TestFiles(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.rows = helpers.main_records()

    def tearDown(self):
        self.tmp.cleanup()

    def path(self, name):
        return os.path.join(self.tmp.name, name)

    def check(self, R):
        self.assertEqual(R.methods, helpers.METHODS)
        self.assertEqual(len(R), 120)
        want = np.mean([r['rare_error'] for r in self.rows if r['method'] == 'Ours' and r['dataset'] == 'D1'])
        self.assertAlmostEqual(float(np.mean(R.values('Ours', 'D1', 'rare_error'))), float(want))

    def test_csv_tsv_semicolon_bom(self):
        self.check(load(helpers.write_csv(self.path('a.csv'), self.rows)))
        self.check(load(helpers.write_csv(self.path('a.tsv'), self.rows, delimiter='\t')))
        self.check(load(helpers.write_csv(self.path('b.csv'), self.rows, delimiter=';')))
        self.check(load(helpers.write_csv(self.path('c.csv'), self.rows, encoding='utf-8-sig')))

    def test_json_and_jsonl(self):
        with open(self.path('a.json'), 'w', encoding='utf-8') as f:
            json.dump(self.rows, f)
        self.check(load(self.path('a.json')))
        with open(self.path('a.jsonl'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(json.dumps(r) for r in self.rows))
        self.check(load(self.path('a.jsonl')))
        with open(self.path('cols.json'), 'w', encoding='utf-8') as f:
            json.dump({k: [r[k] for r in self.rows] for k in self.rows[0]}, f)
        self.check(load(self.path('cols.json')))
        with open(self.path('dict.json'), 'w', encoding='utf-8') as f:
            json.dump({'A': [1, 2, 3], 'B': [2, 3, 4]}, f)
        R = load(self.path('dict.json'), metric='accuracy')
        self.assertEqual((R.methods, R.metrics), (['A', 'B'], ['accuracy']))
        self.assertEqual((R.pairing(), R.seeds_assumed), ('full', True))            # no seeds in such a file
        self.assertEqual(load(self.path('dict.json'), seed=False).pairing(), 'none')
        self.assertEqual(load(self.path('dict.json'), paired=False).pairing(), 'none')

    def test_other_sources(self):
        self.check(load(self.rows))
        R = load({'A': [1, 2, 3], 'B': [2, 3, 4]})
        self.assertIs(load(R), R)
        with self.assertRaises(TypeError):
            load(3.14)

    def test_dataframe(self):
        try:
            import pandas as pd
        except Exception:
            self.skipTest('pandas is not installed')
        self.check(load(pd.DataFrame(self.rows)))
        R = load(self.rows)
        df = R.to_dataframe()
        self.assertEqual(len(df), 120)
        self.assertEqual(len(R.summary().to_dataframe()), 24)

    def test_round_trip(self):
        R = Results.from_records(self.rows)
        R.to_csv(self.path('out.csv'))
        back = load(self.path('out.csv'))
        self.assertEqual((back.methods, back.groups, back.metrics), (R.methods, R.groups, R.metrics))
        np.testing.assert_allclose(back.values('Mixup', 'D3', 'accuracy'), R.values('Mixup', 'D3', 'accuracy'))
        self.assertTrue(back.is_paired('accuracy'))
        nested = os.path.join(self.path('new'), 'folder', 'summary.csv')       # the folder does not exist yet
        R.summary().to_csv(nested)
        with open(nested, 'rb') as f:
            raw = f.read()
        self.assertTrue(raw.startswith(b'metric,group,method,n,mean'))
        self.assertNotIn(b'\r', raw)

    def test_chinese_labels(self):
        rows = [{'方法': '基线', '数据集': '甲', 'seed': s, '准确率': 70.0 + s} for s in (1, 2, 3)]
        rows += [{'方法': '本文方法', '数据集': '甲', 'seed': s, '准确率': 72.0 + s} for s in (1, 2, 3)]
        helpers.write_csv(self.path('zh.csv'), rows, encoding='utf-8-sig')
        R = load(self.path('zh.csv'), method='方法', group='数据集', value='准确率', higher_is_better=True)
        self.assertEqual(R.methods, ['基线', '本文方法'])
        self.assertAlmostEqual(float(R.compare(target='本文方法')[0]['diff']), 2.0)


class TestPublicNames(unittest.TestCase):
    def test_all_resolves(self):
        for name in expost.__all__:
            self.assertTrue(hasattr(expost, name), name)


if __name__ == '__main__':
    unittest.main()
