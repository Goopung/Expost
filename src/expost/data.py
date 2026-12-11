# -*- coding: utf-8 -*-
"""The :class:`Results` container: one row per number, with the roles that experiment results usually have.

==========  ==========================================================================================
role        meaning
==========  ==========================================================================================
``value``   the number itself (an accuracy, an error, a loss ...)
``method``  what is being compared (model, algorithm, variant)
``group``   where it was measured (dataset, benchmark, task); optional
``x``       a numeric or ordered setting it was measured at (training step, budget, noise level); optional
``seed``    the replicate (random seed, fold, run); optional, and what makes two methods *paired*
``metric``  which quantity the value is, when one table holds several; optional
==========  ==========================================================================================
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import warnings

import numpy as np

from . import stats as _st
from ._frame import Frame

__all__ = ['Results', 'load', 'infer_direction']

_LOWER = {'err', 'error', 'errors', 'loss', 'nll', 'ppl', 'perplexity', 'fid', 'wer', 'cer', 'rmse', 'mae', 'mse', 'ece',
          'time', 'latency', 'regret', 'cost', 'distance', 'params', 'flops', 'memory', 'bpd', 'bpc', 'kl', 'epe', 'ter',
          'lpips', 'brier', 'runtime', 'seconds', 'mape', 'smape', 'fpr', 'fnr', 'eer', 'ade', 'fde', 'kid', 'gap'}
_HIGHER = {'acc', 'accuracy', 'f1', 'auc', 'auroc', 'auprc', 'map', 'ap', 'iou', 'miou', 'bleu', 'rouge', 'psnr', 'ssim',
           'recall', 'precision', 'score', 'reward', 'return', 'returns', 'r2', 'dice', 'success', 'em', 'meteor', 'cider',
           'spice', 'ndcg', 'mrr', 'hit', 'hits', 'pck', 'nds', 'throughput', 'fps', 'speedup', 'top1', 'top5', 'tpr',
           'sensitivity', 'specificity', 'pq', 'correlation', 'kappa', 'mcc', 'win', 'wins'}
_GUESS = {
    'method': ('method', 'model', 'algo', 'algorithm', 'approach', 'variant', 'name', 'config', 'system', 'agent'),
    'group': ('dataset', 'benchmark', 'task', 'env', 'environment', 'group', 'domain', 'split', 'data', 'suite'),
    'seed': ('seed', 'run', 'trial', 'rep', 'replicate', 'fold', 'run_id', 'repeat'),
    'x': ('step', 'steps', 'epoch', 'epochs', 'iteration', 'iter', 'x', 'budget', 'shots', 'n_shots', 'ratio', 'timestep',
          'frames', 'samples'),
    'value': ('value', 'score', 'result', 'metric_value', 'val'),
    'metric': ('metric', 'measure', 'metric_name'),
}


def infer_direction(name):
    """Guess from a metric's name whether higher is better: ``True``, ``False`` or ``None`` when unclear."""
    tokens = set(re.findall(r'[a-z]+\d*', re.sub(r'top[\s_-]?(\d)', r'top\1', str(name).lower())))
    tokens |= {re.sub(r'\d+$', '', t) for t in tokens}
    low = any(t in _LOWER or t.startswith('err') for t in tokens)
    high = any(t in _HIGHER or t.startswith('accura') for t in tokens)
    if low == high:
        return None
    return high


_MISSING = frozenset(['', 'nan', 'na', 'n/a', '#n/a', 'null', 'none', 'nat', '-', '--', '?'])   # an empty cell, lower case


def _is_missing(v):
    """True for an empty cell: None, NaN, or one of the usual spellings of "no value" in a table."""
    if v is None:
        return True
    if isinstance(v, (float, np.floating)):
        return bool(np.isnan(v))
    return str(v).strip().lower() in _MISSING


def _to_float(v):
    if v is None:
        return float('nan')
    if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
        return float(v)
    s = str(v).strip()
    if s.lower() in _MISSING:
        return float('nan')
    if s.endswith('%'):
        s = s[:-1]
    try:
        return float(s)
    except ValueError:
        return float('nan')


def _label(v):
    if v is None:
        return ''
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    if isinstance(v, (np.floating,)) and float(v).is_integer():
        return str(int(v))
    return str(v).strip()


def _tidy(x):
    """An x value as it is shown in tables: 12000 rather than 12000.0."""
    if isinstance(x, float) and x.is_integer() and abs(x) < 1e15:
        return int(x)
    return x


def _seed_key(s):
    try:
        return (0, float(s), '')
    except (TypeError, ValueError):
        return (1, 0.0, str(s))


def _unique(seq):
    seen, out = set(), []
    for v in seq:
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


def _assume_pairing(paired, sizes, unit):
    """Whether runs that come without seeds are paired by their position: ``(by_position, note)``.

    ``sizes`` holds, for each group, the number of runs of each method (a dict); ``unit`` is what one run is
    in the input ("value" of a list, "row" of an array). With ``paired="auto"`` the position counts as the
    seed only when the methods have equally many runs wherever they are compared, and the note says what was
    assumed, because the choice decides between a paired and an unpaired test.
    """
    if paired is True or paired is False:
        return paired, None
    if paired != 'auto':
        raise ValueError("paired must be True, False or 'auto', not %r" % (paired,))
    met = [list(s.values()) for s in sizes if len(s) >= 2]              # the groups in which methods meet
    if not met or max(max(s) for s in met) < 2:
        return True, None                                # one method, or one run each: nothing to pair
    if all(min(s) == max(s) for s in met):
        return True, ('runs paired by position: %s i of every method is taken as the same seed (paired=False if the runs '
                      'are independent)' % unit)
    return False, ('the methods have different numbers of runs, so the runs are not paired (paired=True pairs them by '
                   'position all the same)')


def pooled_message(cells, columns, method, shell=False):
    """What to say when ``cells`` cells hold the same seed more than once: which ``columns`` tell the pooled
    rows apart, and what to do about it. ``shell=True`` words the advice for the command line."""
    head = 'the same seed occurs more than once in %d cell%s' % (cells, '' if cells == 1 else 's')
    if not columns:
        return ('%s (repeated rows, or several runs per seed): these runs are not paired by seed; pass %s if that '
                'column does not identify a run' % (head, '--seed none' if shell else 'seed=False'))
    names = list(method) + list(columns)
    how = ('--method %s' % ','.join(names)) if shell else ('method=%r' % (names,))
    keep = ('--where %s=VALUE' % columns[0]) if shell else ('where={%r: ...}' % (columns[0],))
    axis = '--x' if shell else 'x'
    if len(columns) == 1:
        return ('%s: rows that differ in column %r were pooled. If that column tells settings apart, make it part of the '
                'method (%s) or of the group, or name it as %s; to keep one of its values use %s. Until then these runs '
                'are not paired by seed' % (head, columns[0], how, axis, keep))
    return ('%s: rows that differ in columns %s were pooled. If these columns tell settings apart, make them part of the '
            'method (%s) or of the group, or name one as %s; to keep one value of a column use %s. Until then these runs '
            'are not paired by seed' % (head, ', '.join(repr(c) for c in columns), how, axis, keep))


def _read_table(path, encoding='utf-8-sig'):
    """Rows of a CSV, TSV, JSON or JSON-lines file as dicts. Excel and Parquet go through pandas."""
    path = str(path)
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.xlsx', '.xls', '.parquet', '.feather'):
        try:
            import pandas as pd
        except Exception as exc:                        # pragma: no cover
            raise ImportError('reading %s files needs pandas' % ext) from exc
        df = pd.read_excel(path) if ext in ('.xlsx', '.xls') else (pd.read_parquet(path) if ext == '.parquet'
                                                                  else pd.read_feather(path))
        return df.to_dict('records')
    with io.open(path, 'r', encoding=encoding, newline='') as f:
        text = f.read()
    if ext in ('.jsonl', '.ndjson'):
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    if ext == '.json':
        obj = json.loads(text)
        if isinstance(obj, dict):
            if all(isinstance(v, list) for v in obj.values()) and len({len(v) for v in obj.values()}) == 1 and \
                    not all(isinstance(e, (int, float)) for v in obj.values() for e in v):
                keys = list(obj)
                return [dict(zip(keys, row)) for row in zip(*[obj[k] for k in keys])]
            return obj
        return obj
    delimiter = '\t' if ext in ('.tsv', '.tab') else None
    if delimiter is None:
        try:
            delimiter = csv.Sniffer().sniff(text[:4096], delimiters=',;\t|').delimiter
        except csv.Error:
            delimiter = ','
    return list(csv.DictReader(io.StringIO(text), delimiter=delimiter))


class Results(object):
    """Experiment results in tidy form. Build one with :func:`expost.load` or a ``from_*`` constructor.

    >>> R = Results.from_dict({'Baseline': [71.2, 70.8, 71.5], 'Ours': [72.9, 72.4, 73.1]}, metric='accuracy')
    >>> R.summary()                                   # mean, sample std, standard error, CI per method
    >>> R.values('Ours')                              # the raw numbers, ordered by seed
    """

    pooled = None       # set by the loader when a cell holds a seed twice: {'cells', 'columns', 'method'}
    seeds_assumed = False   # True when no seeds were given and the position of a value in its list stands in for one

    # ------------------------------------------------------------------------------------------ construction
    def __init__(self, value, method, group=None, x=None, seed=None, metric=None, higher_is_better=None,
                 metric_name='value'):
        v = np.array([_to_float(e) for e in value], dtype=float)
        n = v.size
        self._m = np.array([_label(e) for e in method], dtype=object)
        if self._m.size != n:
            raise ValueError('value and method must have the same length')

        def role(arr, default):
            if arr is None:
                return np.array([default] * n, dtype=object), False
            if len(arr) != n:
                raise ValueError('all columns must have the same length')
            return np.array([_label(e) for e in arr], dtype=object), True
        self._g, self.has_group = role(group, '')
        self._s, self.has_seed = role(seed, '')
        self._k, _ = role(metric, str(metric_name))
        self.has_x = x is not None
        if self.has_x:
            if len(x) != n:
                raise ValueError('all columns must have the same length')
            xf = np.array([_to_float(e) for e in x], dtype=float)
            self.x_numeric = bool(n == 0 or not np.isnan(xf).any())
            self._x = xf.astype(object) if self.x_numeric else np.array([_label(e) for e in x], dtype=object)
        else:
            self.x_numeric = False
            self._x = np.array([None] * n, dtype=object)
        keep = ~np.isnan(v)
        if np.isinf(v[keep]).any():
            raise ValueError('values contain infinity; replace diverged runs with NaN (dropped) or a finite penalty')
        self.n_dropped = int(n - keep.sum())
        self._v = v[keep]
        for name in ('_m', '_g', '_s', '_k', '_x'):
            setattr(self, name, getattr(self, name)[keep])
        self._order = {'method': _unique(self._m), 'group': _unique(self._g), 'metric': _unique(self._k)}
        xs = _unique(self._x)
        self._order['x'] = sorted(xs) if (self.has_x and self.x_numeric) else xs
        self._hib = {}
        self._set_direction(higher_is_better)
        self._summ = {}                                 # (metric, group, method, x) -> (mean, std, n), summary-only
        self.notes = []
        self.names = {'x': 'x', 'group': 'group', 'method': 'method'}     # column names, used as axis labels
        self._cells = None

    def _set_direction(self, hib):
        for k in self._order['metric']:
            if isinstance(hib, dict):
                self._hib[k] = hib.get(k, self._hib.get(k, infer_direction(k)))
            elif hib is not None:
                self._hib[k] = bool(hib)
            else:
                self._hib.setdefault(k, infer_direction(k))

    @classmethod
    def from_records(cls, records, value=None, method=None, group=None, x=None, seed=None, metric=None, where=None,
                     higher_is_better=None, metric_names=None):
        """Build from a list of dicts (one per run or per measurement).

        ``value`` is a column name, or a list of column names when each row holds several metrics. Roles that
        are not given are guessed from common column names (``method``/``model``, ``dataset``/``task``,
        ``seed``/``run``, ``step``/``epoch`` ...); what was guessed is listed in ``Results.notes``. Pass
        ``False`` for a role to say that the data has none (``x=False`` when a ``step`` column is not an axis;
        such a column is then left alone, not taken for a metric).
        ``method`` and ``group`` may each be a list of columns, whose labels are joined:
        ``method=["method", "setting"]`` keeps the settings of a hyper-parameter sweep apart
        (``"DropConnect / keep=0.1"``), ``group=["benchmark", "backbone"]`` makes one group per combination.
        ``where`` keeps only matching rows: ``{"backbone": "ResNet-50", "status": ["done", "ok"]}``.
        """
        records = [dict(r) for r in records]
        if where:
            def ok(r):
                for k, want in where.items():
                    have = r.get(k)
                    have_s = _label(have)
                    if callable(want):
                        if not want(have):
                            return False
                    elif isinstance(want, (list, tuple, set, frozenset)):
                        if have not in want and have_s not in [_label(w) for w in want]:
                            return False
                    elif have != want and have_s != _label(want):
                        return False
                return True
            kept = [r for r in records if ok(r)]
            if records and not kept:
                hints = []
                for k, want in where.items():
                    if not any(k in r for r in records):
                        hints.append('there is no column %r' % (k,))
                    elif not callable(want):
                        have = _unique(_label(r.get(k)) for r in records)
                        hints.append('column %r has %s%s' % (k, ', '.join(repr(h) for h in have[:8]),
                                                              ' ...' if len(have) > 8 else ''))
                asked = ', '.join('%s=%s' % (k, '<function>' if callable(w) else
                                             ('|'.join(_label(v) for v in w) if isinstance(w, (list, tuple, set, frozenset))
                                              else _label(w))) for k, w in where.items())
                raise ValueError('no rows match where %s%s' % (asked, (' (%s)' % '; '.join(hints)) if hints else ''))
            records = kept
        notes = []
        ignored = set()                                  # columns that must not be mistaken for a metric

        def joined(role):
            """A role given as several columns becomes one column whose labels are joined with " / "."""
            if not isinstance(role, (list, tuple)):
                return role
            cols = list(role)
            if len(cols) == 1:
                return cols[0]
            have = _unique(k for r in records for k in r)
            for c in cols:
                if c not in have and records:
                    raise KeyError('no column named %r (columns: %s)' % (c, ', '.join(map(str, have))))
            name = ' / '.join(str(c) for c in cols)
            for r in records:
                r[name] = ' / '.join(part for part in (_label(r.get(c)) for c in cols) if part)
            ignored.update(cols)
            return name
        method_cols = [str(c) for c in method] if isinstance(method, (list, tuple)) else None
        method, group = joined(method), joined(group)
        columns = _unique(k for r in records for k in r)
        lower = {str(c).lower(): c for c in columns}

        def guess(role_name, given):
            if given is False:                          # "this role does not exist here": do not guess,
                for cand in _GUESS[role_name]:          # and do not mistake its column for a metric either
                    if cand in lower:
                        ignored.add(lower[cand])
                return None
            if given is not None:
                return given
            for cand in _GUESS[role_name]:
                if cand in lower:
                    notes.append('%s taken from column %r' % (role_name, lower[cand]))
                    return lower[cand]
            return None
        method = guess('method', method)
        if method is None:
            if not records:
                raise ValueError('the data has no rows')
            raise ValueError('cannot tell which column names the method; pass method="..." (columns: %s)'
                             % ', '.join(map(str, columns)))
        method_cols = method_cols or [str(method)]
        group = guess('group', group)
        seed = guess('seed', seed)
        x = guess('x', x)
        if value is None:
            metric = guess('metric', metric)
            value = guess('value', None)
            if value is None:
                used = {method, group, seed, x, metric} | ignored
                value = [c for c in columns if c not in used and                  # numbers, with empty cells allowed
                         any(not math.isnan(_to_float(r.get(c))) for r in records) and
                         all(_is_missing(r.get(c)) or not math.isnan(_to_float(r.get(c))) for r in records)]
                if not value:
                    raise ValueError('cannot tell which column holds the values (no column of numbers is left); '
                                     'pass value="..." (columns: %s)' % ', '.join(map(str, columns)))
                notes.append('numeric column(s) %s taken as the value' % ', '.join(map(repr, value)))
        value_cols = [value] if isinstance(value, str) else list(value)
        for c in [method, group, seed, x, metric] + value_cols:
            if c is not None and c not in columns and records:
                raise KeyError('no column named %r (columns: %s)' % (c, ', '.join(map(str, columns))))
        names = dict(metric_names or {})
        vals, meths, groups, xs, seeds, mets = [], [], [], [], [], []
        for r in records:
            for vc in value_cols:
                vals.append(r.get(vc))
                meths.append(r.get(method))
                groups.append(r.get(group) if group else None)
                xs.append(r.get(x) if x else None)
                seeds.append(r.get(seed) if seed else None)
                mets.append(r.get(metric) if (metric and len(value_cols) == 1) else names.get(vc, vc))
        out = cls(vals, meths, groups if group else None, xs if x else None, seeds if seed else None, mets,
                  higher_is_better=higher_is_better)
        out.notes = notes
        out.names = {'x': str(x) if x else 'x', 'group': str(group) if group else 'group', 'method': str(method)}
        if seed and out.repeated_seeds():
            # The same seed twice in one cell: usually a column that tells the runs apart was not named, and
            # different settings were pooled as one method. Say which column, because the numbers look fine.
            clashes = {}
            for r in records:
                for vc in value_cols:
                    if math.isnan(_to_float(r.get(vc))):
                        continue
                    key = (_label(r.get(method)), _label(r.get(group)) if group else '', _label(r.get(x)) if x else '',
                           _label(r.get(metric)) if (metric and len(value_cols) == 1) else vc, _label(r.get(seed)))
                    clashes.setdefault(key, []).append(r)
            clashes = [rows for rows in clashes.values() if len(rows) > 1]
            used = {method, group, seed, x, metric} | set(value_cols) | ignored
            distinct = dict((c, len({_label(r.get(c)) for r in records})) for c in columns if c not in used)
            spare = sorted((c for c in distinct if distinct[c] < len(records)),              # not a row id;
                           key=lambda c: distinct[c])                                        # few values first
            alone = [c for c in spare if all(len({_label(r.get(c)) for r in rows}) == len(rows) for rows in clashes)]
            partly = [c for c in spare if any(len({_label(r.get(c)) for r in rows}) > 1 for rows in clashes)][:3]
            # one column that tells all the pooled rows apart, else the few that each tell some apart
            out.pooled = {'cells': out.repeated_seeds(), 'columns': alone[:1] or partly, 'method': method_cols}
            msg = pooled_message(**out.pooled)
            notes.append(msg)
            warnings.warn('expost.load: ' + msg, UserWarning, stacklevel=3)
        return out

    @classmethod
    def from_csv(cls, path, **roles):
        """Build from a CSV/TSV/JSON/JSON-lines file (Excel and Parquet with pandas). See :meth:`from_records`."""
        return cls.from_records(_read_table(path), **roles)

    @classmethod
    def from_dataframe(cls, df, **roles):
        """Build from a pandas DataFrame in long form. See :meth:`from_records`."""
        return cls.from_records(df.to_dict('records'), **roles)

    @classmethod
    def from_dict(cls, data, metric='value', outer='method', paired='auto', higher_is_better=None):
        """Build from nested dicts of raw values.

        ``{"A": [v1, v2, ...], "B": [...]}`` compares methods; ``{"A": {"CIFAR": [...], "SVHN": [...]}}`` adds
        groups (use ``outer="group"`` when the outer keys are the groups).

        A dict names no seeds, so whether two methods ran on the same seeds has to be assumed.
        ``paired="auto"`` (default) takes the position in each list as the seed when the methods have equally
        many values in every group - one value per seed, in the same order, which is the usual case - and
        leaves the runs unpaired when they do not; ``Results.notes`` says which. ``paired=True`` pairs by
        position whatever the lengths, ``paired=False`` never pairs.
        """
        vals, meths, groups, seeds = [], [], [], []
        sizes = {}
        nested = any(isinstance(v, dict) for v in data.values())
        for k1, inner in data.items():
            items = inner.items() if isinstance(inner, dict) else [(None, inner)]
            for k2, arr in items:
                arr = np.atleast_1d(np.asarray(arr, dtype=float)).ravel()
                m, g = (k1, k2) if outer == 'method' else (k2, k1)
                if not nested:
                    m, g = k1, None
                sizes.setdefault(g, {})[m] = int(arr.size)
                for i, v in enumerate(arr):
                    vals.append(v)
                    meths.append(m)
                    groups.append(g)
                    seeds.append(i)
        by_position, note = _assume_pairing(paired, sizes.values(), 'value')
        out = cls(vals, meths, groups if nested else None, None, seeds if by_position else None, None,
                  higher_is_better=higher_is_better, metric_name=metric)
        if note:
            out.notes.append(note)
            out.seeds_assumed = by_position
        return out

    @classmethod
    def from_curves(cls, curves, x=None, metric='value', group=None, paired='auto', higher_is_better=None, x_name='step'):
        """Build from learning curves: ``{"method": array of shape (n_seeds, n_steps)}``.

        ``x`` gives the step values (default ``0 .. n_steps - 1``) and ``x_name`` what they are (the axis
        label); a single curve may be one-dimensional. ``paired`` is as in :meth:`from_dict`: by default row
        ``i`` of every method is taken as the same seed when the methods have equally many rows.
        """
        vals, meths, xs, seeds = [], [], [], []
        sizes = {}
        for m, arr in curves.items():
            arr = np.atleast_2d(np.asarray(arr, dtype=float))
            steps = np.arange(arr.shape[1]) if x is None else np.asarray(x, dtype=float)
            if steps.size != arr.shape[1]:
                raise ValueError('x has %d values but the curves of %r have %d steps' % (steps.size, m, arr.shape[1]))
            sizes[m] = int(arr.shape[0])
            for i, row in enumerate(arr):
                for xv, v in zip(steps, row):
                    vals.append(v)
                    meths.append(m)
                    xs.append(xv)
                    seeds.append(i)
        by_position, note = _assume_pairing(paired, [sizes], 'row')
        out = cls(vals, meths, [group] * len(vals) if group is not None else None, xs, seeds if by_position else None, None,
                  higher_is_better=higher_is_better, metric_name=metric)
        out.names['x'] = str(x_name)
        if note:
            out.notes.append(note)
            out.seeds_assumed = by_position
        return out

    @classmethod
    def from_summary(cls, data, metric='value', higher_is_better=None):
        """Build from summary statistics only, e.g. numbers copied from another paper.

        ``{"A": (mean, std, n), ...}`` or ``{"A": {"CIFAR": (mean, std, n)}, ...}``; ``std`` is the sample
        standard deviation and may be ``None``. Such results can be tabulated, plotted (without seed points)
        and compared with Welch's t-test from the summary statistics; anything that needs the raw runs raises.
        """
        out = cls([], [], higher_is_better=higher_is_better, metric_name=metric)
        nested = any(isinstance(v, dict) for v in data.values())
        out.has_group = nested
        meths, groups = [], []
        for m, inner in data.items():
            for g, triple in (inner.items() if isinstance(inner, dict) else [('', inner)]):
                mean, std, n = (list(triple) + [None, None])[:3]
                out._summ[(str(metric), _label(g), _label(m), None)] = (
                    float(mean), float('nan') if std is None else float(std), int(n) if n is not None else 1)
                meths.append(_label(m))
                groups.append(_label(g))
        out._order = {'method': _unique(meths), 'group': _unique(groups), 'metric': [str(metric)], 'x': [None]}
        out._set_direction(higher_is_better)
        return out

    # ------------------------------------------------------------------------------------------ description
    @property
    def methods(self):
        return list(self._order['method'])

    @property
    def groups(self):
        return list(self._order['group'])

    @property
    def metrics(self):
        return list(self._order['metric'])

    @property
    def xs(self):
        return list(self._order['x']) if self.has_x else []

    @property
    def seeds(self):
        return sorted(_unique(self._s), key=_seed_key) if self.has_seed else []

    def __len__(self):
        return int(self._v.size)

    def direction(self, metric=None):
        """``True`` when higher is better for the metric, ``False`` when lower is, ``None`` when unknown."""
        return self._hib.get(self._metric(metric))

    def set_direction(self, higher_is_better):
        """Say which way is better: a bool for all metrics or a dict ``{metric: bool}``. Returns ``self``."""
        self._set_direction(higher_is_better)
        return self

    def _index(self):
        if self._cells is None:
            cells = {}
            for i in range(self._v.size):
                cells.setdefault((self._k[i], self._g[i], self._m[i], self._x[i]), []).append(i)
            self._cells = {k: np.array(v, dtype=int) for k, v in cells.items()}
        return self._cells

    def _metric(self, metric):
        if metric is None:
            return self._order['metric'][0] if self._order['metric'] else 'value'
        metric = _label(metric)
        if metric not in self._order['metric']:
            raise KeyError('no metric %r (have: %s)' % (metric, ', '.join(self._order['metric'])))
        return metric

    def _group(self, group):
        if group is None:
            if len(self._order['group']) > 1:
                raise ValueError('several groups (%s): say which with group=...' % ', '.join(self._order['group']))
            return self._order['group'][0] if self._order['group'] else ''
        group = _label(group)
        if group not in self._order['group']:
            raise KeyError('no group %r (have: %s)' % (group, ', '.join(self._order['group'])))
        return group

    def _xval(self, x):
        """Resolve an x selector: None -> None without x, else the last x; "last"/"first"; or a value."""
        if not self.has_x:
            return None
        xs = self._order['x']
        if x is None or x == 'last':
            return xs[-1]
        if x == 'first':
            return xs[0]
        if self.x_numeric:
            x = float(x)
        else:
            x = _label(x)
        if x not in xs:
            raise KeyError('no x value %r' % (x,))
        return x

    def _method(self, method):
        method = _label(method)
        if method not in self._order['method']:
            raise KeyError('no method %r (have: %s)' % (method, ', '.join(self._order['method'])))
        return method

    def cell(self, method, group=None, metric=None, x=None):
        """Raw values and their seeds for one method in one group: ``(values, seeds)``, ordered by seed."""
        key = (self._metric(metric), self._group(group), self._method(method), self._xval(x))
        idx = self._index().get(key)
        if idx is None:
            if key in self._summ:
                raise ValueError('only summary statistics are stored for %s; the raw runs are not available' % (key[2],))
            return np.empty(0), []
        seeds = [self._s[i] for i in idx]
        order = sorted(range(len(idx)), key=lambda j: _seed_key(seeds[j])) if self.has_seed else range(len(idx))
        order = list(order)
        return self._v[idx][order], [seeds[j] for j in order]

    def values(self, method, group=None, metric=None, x=None):
        """Raw values of one method (in one group, for one metric, at one x), ordered by seed."""
        return self.cell(method, group, metric, x)[0]

    def has_raw(self, method, group=None, metric=None, x=None):
        key = (self._metric(metric), self._group(group), self._method(method), self._xval(x))
        return key in self._index()

    def stat(self, method, group=None, metric=None, x=None, level=0.95):
        """Descriptive statistics of one cell as a :class:`expost.stats.Summary` (raw runs or stored summary)."""
        key = (self._metric(metric), self._group(group), self._method(method), self._xval(x))
        if key in self._index():
            return _st.describe(self._v[self._index()[key]], level=level)
        if key in self._summ:
            mean, std, n = self._summ[key]
            se = std / math.sqrt(n) if n > 1 and not math.isnan(std) else float('nan')
            if n > 1 and not math.isnan(se):
                from . import _dist
                h = _dist.t_ppf(0.5 + 0.5 * level, n - 1) * se
                lo, hi = mean - h, mean + h
            else:
                lo = hi = float('nan')
            nan = float('nan')
            return _st.Summary(n, mean, std, se, lo, hi, nan, nan, nan, nan, nan, level)
        return _st.describe([], level=level)

    def paired(self, a, b, group=None, metric=None, x=None):
        """Values of methods ``a`` and ``b`` aligned on their common seeds: ``(va, vb, seeds)``.

        Returns ``None`` when the results carry no seeds or a seed occurs twice in a cell.
        """
        if not self.has_seed:
            return None
        va, sa = self.cell(a, group, metric, x)
        vb, sb = self.cell(b, group, metric, x)
        if len(set(sa)) != len(sa) or len(set(sb)) != len(sb):
            return None
        common = [s for s in sa if s in set(sb)]
        ia = {s: i for i, s in enumerate(sa)}
        ib = {s: i for i, s in enumerate(sb)}
        return (np.array([va[ia[s]] for s in common], dtype=float), np.array([vb[ib[s]] for s in common], dtype=float),
                common)

    def reps(self, metric=None):
        """Number of runs per cell: ``(min, median, max)`` over all cells of the metric."""
        k = self._metric(metric)
        counts = [len(v) for key, v in self._index().items() if key[0] == k]
        counts += [n for key, (_, _, n) in self._summ.items() if key[0] == k]
        if not counts:
            return (0, 0, 0)
        return (int(min(counts)), float(np.median(counts)), int(max(counts)))

    def is_paired(self, metric=None):
        """True when, in every group (and at every x), all methods were run on the same two or more seeds."""
        if not self.has_seed or self._summ:
            return False
        k = self._metric(metric)
        by_block = {}
        for (kk, g, m, x), idx in self._index().items():
            if kk != k:
                continue
            seeds = [self._s[i] for i in idx]
            if len(set(seeds)) != len(seeds):
                return False
            by_block.setdefault((g, x), []).append(frozenset(seeds))
        if not by_block:
            return False
        return all(len(set(sets)) == 1 and len(sets[0]) >= 2 and len(sets) >= 2 for sets in by_block.values())

    def pairing(self, metric=None):
        """How far the runs can be paired by seed: ``"full"`` (see :meth:`is_paired`), ``"partial"`` (some
        methods share two or more seeds somewhere, e.g. while runs are still missing; comparisons are then
        paired on the common seeds) or ``"none"``."""
        if not self.has_seed or self._summ:
            return 'none'
        if self.is_paired(metric):
            return 'full'
        k = self._metric(metric)
        by_block = {}
        for (kk, g, m, x), idx in self._index().items():
            if kk != k:
                continue
            seeds = [self._s[i] for i in idx]
            if len(set(seeds)) == len(seeds):           # a cell that repeats a seed cannot be paired
                by_block.setdefault((g, x), []).append(frozenset(seeds))
        for sets in by_block.values():
            count = {}
            for s in sets:
                for seed in s:
                    count[seed] = count.get(seed, 0) + 1
            if sum(1 for c in count.values() if c >= 2) < 2:
                continue                                # no two seeds are shared by two methods here
            for i, a in enumerate(sets):
                for b in sets[i + 1:]:
                    if len(a & b) >= 2:
                        return 'partial'
        return 'none'

    def repeated_seeds(self, metric=None):
        """Number of cells in which a seed occurs more than once (such a cell cannot be paired by seed)."""
        if not self.has_seed:
            return 0
        k = None if metric is None else self._metric(metric)
        count = 0
        for (kk, g, m, x), idx in self._index().items():
            if k is not None and kk != k:
                continue
            seeds = [self._s[i] for i in idx]
            count += len(set(seeds)) != len(seeds)
        return count

    @property
    def empty(self):
        """True when there is nothing to work with: no run holds a number (and no summary statistics either)."""
        return not len(self) and not self._summ

    def require_values(self, what='this'):
        """Raise a clear error when the results are empty (a run sheet whose value cells are still blank)."""
        if self.empty:
            raise ValueError('there are no values for %s: %s' % (what, (
                'all %d value cells are empty or not numbers' % self.n_dropped) if self.n_dropped else 'the results are empty'))
        return self

    def __repr__(self):
        if self.empty:
            s = 'Results(no values' + ((': all %d value cells are empty or not numbers)' % self.n_dropped)
                                       if self.n_dropped else ')')
            for note in self.notes:
                s += '\n  ' + note
            return s
        parts = ['%d values' % len(self)] if len(self) else ['summary statistics only']
        parts.append('%d method%s' % (len(self.methods), '' if len(self.methods) == 1 else 's'))
        if self.has_group:
            parts.append('%d group%s' % (len(self.groups), '' if len(self.groups) == 1 else 's'))
        if len(self.metrics) > 1:
            parts.append('%d metrics (%s)' % (len(self.metrics), ', '.join(self.metrics)))
        else:
            parts.append('metric %r' % (self.metrics[0] if self.metrics else 'value'))
        if self.has_x:
            parts.append('%d x values' % len(self.xs))
        lo, med, hi = self.reps()
        if hi:
            runs = '%d' % lo if lo == hi else '%d-%d' % (lo, hi)
            how = self.pairing()
            by = 'position' if self.seeds_assumed else 'seed'
            parts.append('%s run%s per cell%s' % (runs, '' if hi == 1 else 's', (', paired by ' + by) if how == 'full' else
                                                  ((', partly paired by ' + by) if how == 'partial' else '')))
        s = 'Results(' + ' | '.join(parts) + ')'
        if self.n_dropped:
            s += '\n  %d empty value cell%s skipped' % (self.n_dropped, '' if self.n_dropped == 1 else 's')
        for note in self.notes:
            s += '\n  ' + note
        return s

    # ------------------------------------------------------------------------------------------ reshaping
    def _rebuild(self, keep=None, order=None):
        new = Results.__new__(Results)
        new.__dict__.update(self.__dict__)
        if keep is not None:
            for name in ('_v', '_m', '_g', '_s', '_k', '_x'):
                setattr(new, name, getattr(self, name)[keep])
            new.n_dropped = 0                            # the count belongs to the file as it was loaded
        new._order = {k: list(v) for k, v in self._order.items()}
        new._hib = dict(self._hib)
        new._summ = dict(self._summ)
        new.notes = list(self.notes)
        new._cells = None
        if keep is not None:
            present = {'method': set(new._m), 'group': set(new._g), 'metric': set(new._k), 'x': set(new._x)}
            for ki, gi, mi, xi in new._summ:
                present['metric'].add(ki)
                present['group'].add(gi)
                present['method'].add(mi)
                present['x'].add(xi)
            for role in new._order:
                new._order[role] = [v for v in new._order[role] if v in present[role]]
        if order:
            for role, wanted in order.items():
                if wanted is None:
                    continue
                wanted = [_label(w) if not (role == 'x' and self.x_numeric) else float(w) for w in wanted]
                missing = [w for w in wanted if w not in new._order[role]]
                if missing:
                    raise KeyError('unknown %s: %s' % (role, ', '.join(map(str, missing))))
                new._order[role] = wanted + [v for v in new._order[role] if v not in wanted]
        return new

    def filter(self, method=None, group=None, metric=None, x=None, seed=None):
        """A copy restricted to the given methods, groups, metrics, x values or seeds.

        Each argument is one label, a list of labels, or a predicate ``f(label) -> bool``.
        """
        keep = np.ones(self._v.size, dtype=bool)
        summ_keep = {k: True for k in self._summ}
        for pos, (arr, want, numeric) in enumerate(((self._k, metric, False), (self._g, group, False),
                                                    (self._m, method, False), (self._x, x, self.x_numeric),
                                                    (self._s, seed, False))):
            if want is None:
                continue
            if callable(want):
                fn = want
            else:
                allowed = want if isinstance(want, (list, tuple, set, frozenset)) else [want]
                allowed = set(float(w) if numeric else _label(w) for w in allowed)
                fn = allowed.__contains__
            keep &= np.array([bool(fn(e)) for e in arr], dtype=bool) if arr.size else keep
            if pos < 4:
                for k in summ_keep:
                    summ_keep[k] = summ_keep[k] and bool(fn(k[pos]))
        new = self._rebuild()
        new._summ = {k: v for k, v in self._summ.items() if summ_keep[k]}
        return new._rebuild(keep=keep)

    def order(self, methods=None, groups=None, metrics=None):
        """A copy with the methods, groups or metrics listed first in the given order (tables and plots follow it)."""
        return self._rebuild(order={'method': methods, 'group': groups, 'metric': metrics})

    def rename(self, methods=None, groups=None, metrics=None):
        """A copy with labels replaced: each argument is a dict ``{old: new}``."""
        new = self._rebuild()
        for role, arr_name, mapping, pos in (('method', '_m', methods, 2), ('group', '_g', groups, 1),
                                             ('metric', '_k', metrics, 0)):
            if not mapping:
                continue
            mapping = {_label(k): _label(v) for k, v in mapping.items()}
            setattr(new, arr_name, np.array([mapping.get(e, e) for e in getattr(new, arr_name)], dtype=object))
            new._order[role] = _unique(mapping.get(e, e) for e in new._order[role])
            new._summ = {tuple(mapping.get(e, e) if i == pos else e for i, e in enumerate(k)): v
                         for k, v in new._summ.items()}
            if role == 'metric':
                new._hib = {mapping.get(k, k): v for k, v in new._hib.items()}
        new._cells = None
        return new

    def scale(self, factor, metric=None):
        """A copy with the values multiplied by ``factor`` (for one metric or all), e.g. ``scale(100)`` for percent."""
        new = self._rebuild()
        new._v = self._v.copy()
        sel = np.ones(new._v.size, dtype=bool) if metric is None else (new._k == self._metric(metric))
        new._v[sel] *= factor
        new._summ = {k: ((m * factor, s * abs(factor), n) if (metric is None or k[0] == self._metric(metric)) else (m, s, n))
                     for k, (m, s, n) in new._summ.items()}
        return new

    # ------------------------------------------------------------------------------------------ outputs
    def summary(self, metric=None, level=0.95, x='all'):
        """Mean, sample standard deviation, standard error and confidence interval of every cell, as a table.

        ``metric=None`` covers all metrics. With an ``x`` role, ``x="all"`` lists every x value and
        ``x="last"`` only the final one.
        """
        metrics = self.metrics if metric is None else [self._metric(metric)]
        xs = [None] if not self.has_x else (self._order['x'] if x == 'all' else [self._xval(x)])
        rows = []
        for k in metrics:
            for g in self._order['group']:
                for xv in xs:
                    for m in self._order['method']:
                        key = (k, g, m, xv)
                        if key not in self._index() and key not in self._summ:
                            continue
                        s = self.stat(m, g, k, xv if self.has_x else None, level=level)
                        row = {}
                        if len(self.metrics) > 1:
                            row['metric'] = k
                        if self.has_group:
                            row['group'] = g
                        if self.has_x:
                            row['x'] = _tidy(xv)
                        row.update(method=m, n=s.n, mean=s.mean, std=s.std, sem=s.sem, ci_low=s.ci_low,
                                   ci_high=s.ci_high, median=s.median, min=s.min, max=s.max)
                        rows.append(row)
        return Frame(rows)

    def matrix(self, metric=None, x=None, stat='mean'):
        """Cell statistics as an array ``[methods x groups]``: ``(array, methods, groups)``; NaN where missing."""
        k = self._metric(metric)
        xv = self._xval(x)
        out = np.full((len(self._order['method']), len(self._order['group'])), np.nan)
        for i, m in enumerate(self._order['method']):
            for j, g in enumerate(self._order['group']):
                if (k, g, m, xv) in self._index() or (k, g, m, xv) in self._summ:
                    out[i, j] = getattr(self.stat(m, g, k, xv if self.has_x else None), stat)
        return out, self.methods, self.groups

    def to_records(self):
        """The raw rows as dicts (roles that are absent are left out)."""
        rows = []
        for i in range(self._v.size):
            r = {'method': self._m[i]}
            if self.has_group:
                r['group'] = self._g[i]
            if len(self.metrics) > 1:
                r['metric'] = self._k[i]
            if self.has_x:
                r['x'] = _tidy(self._x[i])
            if self.has_seed:
                r['seed'] = self._s[i]
            r['value'] = float(self._v[i])
            rows.append(r)
        return rows

    def to_dataframe(self):
        """The raw rows as a pandas DataFrame (needs pandas)."""
        import pandas as pd
        return pd.DataFrame(self.to_records())

    def to_csv(self, path):
        """Write the raw rows to a CSV file that :func:`expost.load` reads back."""
        Frame(self.to_records()).to_csv(path)

    # ------------------------------------------------------------------------------------------ shortcuts
    def compare(self, **kwargs):
        """Shortcut for :func:`expost.compare`."""
        from .compare import compare
        return compare(self, **kwargs)

    def table(self, **kwargs):
        """Shortcut for :func:`expost.make_table`."""
        from .tables import make_table
        return make_table(self, **kwargs)

    def plot(self, kind='auto', **kwargs):
        """Shortcut for :func:`expost.auto_plot` (``kind="auto"``) or the plot of that name."""
        from .recommend import auto_plot
        return auto_plot(self, kind=kind, **kwargs)

    def recommend(self, **kwargs):
        """Shortcut for :func:`expost.recommend`."""
        from .recommend import recommend
        return recommend(self, **kwargs)


def load(source, **roles):
    """Load results from almost anything.

    * a path to ``.csv`` / ``.tsv`` / ``.json`` / ``.jsonl`` (``.xlsx`` and ``.parquet`` with pandas)
    * a pandas DataFrame, or a list of dicts
    * a dict ``{method: values}`` or ``{method: {group: values}}``
    * an existing :class:`Results` (returned as is)

    Keyword arguments name the columns: ``value``, ``method``, ``group``, ``x``, ``seed``, ``metric``,
    plus ``where`` to filter rows and ``higher_is_better``. For example::

        R = load('runs.csv', value=['err_normal', 'err_rare'], method='method', group='benchmark', seed='seed')
    """
    if isinstance(source, Results):
        return source
    if isinstance(source, (str, os.PathLike)):
        data = _read_table(source)
        if isinstance(data, dict):
            kept = {k: v for k, v in roles.items() if k in ('metric', 'outer', 'paired', 'higher_is_better')}
            if roles.get('seed') is False:                # "there are no seeds": the runs are independent
                kept.setdefault('paired', False)
            return Results.from_dict(data, **kept)
        return Results.from_records(data, **roles)
    if hasattr(source, 'to_dict') and hasattr(source, 'columns'):
        return Results.from_dataframe(source, **roles)
    if isinstance(source, dict):
        if roles.get('seed') is False:                    # the same wording as for a file: seed=False, no pairing
            roles = dict(roles, paired=roles.get('paired', False))
            del roles['seed']
        return Results.from_dict(source, **roles)
    if isinstance(source, (list, tuple)):
        return Results.from_records(source, **roles)
    raise TypeError('cannot load results from %s' % type(source).__name__)
