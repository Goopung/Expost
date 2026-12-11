# -*- coding: utf-8 -*-
"""A small table type (rows of dicts with a column order) that prints well and converts to pandas on request."""
from __future__ import annotations

import csv
import io
import math
import os

_P_COLUMNS = ('p', 'p_adj', 'pvalue', 'p_value', 'f_pvalue')


def write_text(path, text):
    """Write ``text`` to ``path`` as UTF-8 with the line ends it has, creating the folder when it does not
    exist yet (as :func:`expost.save` does for figures). Returns the path."""
    path = str(path)
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with io.open(path, 'w', encoding='utf-8', newline='') as f:
        f.write(text)
    return path


def format_p(p):
    """A p-value for display: four decimals, scientific notation below 1e-4."""
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return 'nan'
    if p < 1e-4:
        return '%.1e' % p
    return '%.4f' % p


def format_value(v, digits=4, column=None):
    if v is None:
        return ''
    if isinstance(v, bool):
        return 'yes' if v else 'no'
    if isinstance(v, int):
        return str(v)
    try:
        import numbers
        if isinstance(v, numbers.Integral):
            return str(int(v))
        if isinstance(v, numbers.Real):
            v = float(v)
            if column in _P_COLUMNS:
                return format_p(v)
            if math.isnan(v):
                return 'nan'
            if math.isinf(v):
                return 'inf' if v > 0 else '-inf'
            return '%.*g' % (digits, v)
    except Exception:                                   # pragma: no cover
        pass
    if isinstance(v, (tuple, list)):
        return '(' + ', '.join(format_value(e, digits) for e in v) + ')'
    return str(v)


class Frame(object):
    """Rows of dicts with a fixed column order.

    ``frame[i]`` is a row, ``frame["column"]`` a list of values, ``frame.where(method="A")`` a filtered copy.
    ``print(frame)`` gives an aligned text table; ``to_markdown()``, ``to_csv()``, ``to_dataframe()`` and
    ``to_records()`` convert it.
    """

    def __init__(self, rows=None, columns=None, title=None):
        self.rows = [dict(r) for r in (rows or [])]
        if columns is None:
            columns = []
            for r in self.rows:
                for k in r:
                    if k not in columns:
                        columns.append(k)
        self.columns = list(columns)
        self.title = title

    # ---- container protocol
    def __len__(self):
        return len(self.rows)

    def __iter__(self):
        return iter(self.rows)

    def __getitem__(self, key):
        if isinstance(key, str):
            return [r.get(key) for r in self.rows]
        if isinstance(key, slice):
            return self._copy(self.rows[key])
        return self.rows[key]

    def _copy(self, rows):
        new = self.__class__.__new__(self.__class__)
        new.__dict__.update(self.__dict__)
        new.rows = [dict(r) for r in rows]
        return new

    def column(self, name):
        return [r.get(name) for r in self.rows]

    def where(self, **conditions):
        """Rows whose columns match: a value, a collection of allowed values, or a predicate."""
        def ok(row):
            for k, want in conditions.items():
                have = row.get(k)
                if callable(want):
                    if not want(have):
                        return False
                elif isinstance(want, (list, tuple, set, frozenset)):
                    if have not in want:
                        return False
                elif have != want:
                    return False
            return True
        return self._copy([r for r in self.rows if ok(r)])

    def sort(self, key, reverse=False):
        """A copy sorted by a column name or a key function of the row."""
        fn = key if callable(key) else (lambda r: r.get(key))
        return self._copy(sorted(self.rows, key=fn, reverse=reverse))

    # ---- conversion
    def to_records(self):
        return [dict(r) for r in self.rows]

    def to_dataframe(self):
        """A pandas DataFrame (needs pandas)."""
        import pandas as pd
        return pd.DataFrame(self.rows, columns=self.columns)

    def to_csv(self, path=None):
        """CSV text; written to ``path`` (UTF-8) when one is given."""
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator='\n')
        w.writerow(self.columns)
        for r in self.rows:
            w.writerow(['' if r.get(c) is None else r.get(c) for c in self.columns])
        text = buf.getvalue()
        if path is not None:
            write_text(path, text)
        return text

    def _cells(self, digits):
        head = [str(c) for c in self.columns]
        body = [[format_value(r.get(c), digits, c) for c in self.columns] for r in self.rows]
        return head, body

    def to_text(self, digits=4):
        head, body = self._cells(digits)
        widths = [max([len(head[j])] + [len(b[j]) for b in body]) for j in range(len(head))]
        numeric = [all(isinstance(r.get(c), (int, float)) and not isinstance(r.get(c), bool) or r.get(c) is None
                       for r in self.rows) and bool(self.rows) for c in self.columns]

        def line(cells):
            return '  '.join(c.rjust(w) if num else c.ljust(w) for c, w, num in zip(cells, widths, numeric)).rstrip()
        out = [self.title] if self.title else []
        out.append(line(head))
        out.append('  '.join('-' * w for w in widths))
        out.extend(line(b) for b in body)
        return '\n'.join(out)

    def to_markdown(self, digits=4):
        head, body = self._cells(digits)
        out = ['| ' + ' | '.join(head) + ' |', '|' + '|'.join(' --- ' for _ in head) + '|']
        out.extend('| ' + ' | '.join(c.replace('|', '\\|').replace('*', '\\*') for c in b) + ' |' for b in body)
        return '\n'.join(out)

    def _repr_html_(self):
        import html
        head, body = self._cells(4)
        rows = ['<tr>' + ''.join('<th>%s</th>' % html.escape(h) for h in head) + '</tr>']
        rows.extend('<tr>' + ''.join('<td>%s</td>' % html.escape(c) for c in b) + '</tr>' for b in body)
        cap = '<caption>%s</caption>' % html.escape(self.title) if self.title else ''
        return '<table>%s%s</table>' % (cap, ''.join(rows))

    def __str__(self):
        return self.to_text()

    __repr__ = __str__
