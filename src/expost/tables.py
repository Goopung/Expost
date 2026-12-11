# -*- coding: utf-8 -*-
"""Result tables: mean +- spread per cell, best in bold, second best underlined, significance marks.

The LaTeX output uses ``booktabs`` and nothing else; the same table renders to Markdown and CSV.
"""
from __future__ import annotations

import io
import math
import warnings

import numpy as np

from ._frame import write_text
from .compare import Comparison, compare
from .data import load

__all__ = ['make_table', 'latex_table', 'markdown_table', 'Table', 'latex_escape']

_FMT = {
    'mean': ('mean', None), 'mean±std': ('mean', 'std'), 'mean+-std': ('mean', 'std'), 'mean±sem': ('mean', 'sem'),
    'mean+-sem': ('mean', 'sem'), 'mean±ci': ('mean', 'ci'), 'mean+-ci': ('mean', 'ci'), 'mean(std)': ('mean', 'std()'),
    'median': ('median', None), 'median[iqr]': ('median', 'iqr'),
}
_FMT_TEXT = {'std': 'standard deviation', 'std()': 'standard deviation', 'sem': 'standard error of the mean',
             'ci': 'half-width of the {level:g}% confidence interval', 'iqr': 'interquartile range'}
_MARKS = {
    'stars': {'latex': ('*', '**', '***'), 'text': ('*', '**', '***')},
    'dagger': {'latex': (r'\dagger', r'\ddagger', r'\star'), 'text': ('†', '‡', '⋆')},
}
_LATEX_SPECIAL = {'&': r'\&', '%': r'\%', '$': r'\$', '#': r'\#', '_': r'\_', '{': r'\{', '}': r'\}',
                  '~': r'\textasciitilde{}', '^': r'\textasciicircum{}', '\\': r'\textbackslash{}'}


def latex_escape(text):
    """Escape the characters LaTeX treats specially."""
    return ''.join(_LATEX_SPECIAL.get(ch, ch) for ch in str(text))


def _num(v, digits, latex=False):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return '--'
    s = '%.*f' % (digits, v)
    if float(s) == 0:
        s = s.lstrip('-')
    if latex and s.startswith('-'):
        s = '$-$' + s[1:]
    return s


class Cell(object):
    """One table cell: the numbers and how to decorate them."""
    __slots__ = ('main', 'err', 'err2', 'n', 'bold', 'underline', 'mark', 'missing')

    def __init__(self, main=float('nan'), err=None, err2=None, n=0):
        self.main, self.err, self.err2, self.n = main, err, err2, n
        self.bold = self.underline = False
        self.mark = 0
        self.missing = isinstance(main, float) and math.isnan(main)


class Table(object):
    """A formatted result table. ``print(table)`` shows aligned text (a notebook shows Markdown); see
    :meth:`to_latex`, :meth:`to_markdown`, :meth:`to_csv`, :meth:`to_text` and :meth:`save`. ``caption_hint`` is a
    sentence that says exactly what the numbers are."""

    def __init__(self, rows, col_keys, cells, sections, digits, err_kind, marks, labels, corner, caption_hint, notes):
        self.rows = rows                                 # method labels
        self.col_keys = col_keys                         # (group, metric) per column; either may be None
        self.cells = cells                               # cells[i][j]
        self.sections = sections                         # [(title or None, [row indices])]
        self.digits = digits                             # per column
        self.err_kind = err_kind
        self.marks = marks
        self.labels = labels
        self.corner = corner
        self.caption_hint = caption_hint
        self.notes = notes

    # ---- cell text
    def _cell(self, cell, j, target, pm='small'):
        d = self.digits[j]
        latex = target == 'latex'
        if cell.missing:
            return '--'
        main = _num(cell.main, d, latex)
        err = ''
        if cell.err is not None and not (isinstance(cell.err, float) and math.isnan(cell.err)):
            if self.err_kind == 'iqr':
                lo, hi = _num(cell.err, d, latex), _num(cell.err2, d, latex)
                err = (r' {\scriptsize[%s, %s]}' % (lo, hi)) if (latex and pm == 'small') else ' [%s, %s]' % (lo, hi)
            elif self.err_kind == 'std()' or pm == 'paren':
                err = ' (%s)' % _num(cell.err, d)
            elif latex:
                e = _num(cell.err, d)
                err = {'small': r'{\scriptsize$\,\pm\,$%s}', 'plain': r'\,$\pm$\,%s', 'sub': r'$_{\pm %s}$'}[pm] % e
            else:
                err = ' ± %s' % _num(cell.err, d)
        body = main + err
        mark = ''
        if cell.mark:
            sym = self.marks['latex' if latex else 'text'][cell.mark - 1]
            mark = '$^{%s}$' % sym if latex else sym
        if latex:
            if cell.bold:
                body = r'\textbf{%s}' % body
            if cell.underline:
                body = r'\underline{%s}' % body
        elif target == 'markdown':
            if cell.bold:
                body = '**%s**' % body
            if cell.underline:
                body = '<u>%s</u>' % body
            mark = mark.replace('*', '\\*')              # a literal star, not the end of the bold text before it
        return body + mark

    def _lab(self, text, latex, markdown=False):
        if text in self.labels:
            return str(self.labels[text])
        if markdown:                                     # keep the table grid and the emphasis intact
            return str(text).replace('|', '\\|').replace('*', '\\*')
        return latex_escape(text) if latex else str(text)

    def _levels(self):
        groups = [g for g, _ in self.col_keys]
        metrics = [m for _, m in self.col_keys]
        show_g = any(g is not None for g in groups) and len(set(groups)) > 1
        show_m = any(m is not None for m in metrics) and (len(set(metrics)) > 1 or not show_g)
        return show_g, show_m

    # ---- renderers
    def to_latex(self, caption='auto', label=None, env='table', position='t', size='small', tabcolsep=None, pm='small',
                 booktabs=True, align='c'):
        r"""LaTeX source of the table (needs ``\usepackage{booktabs}``).

        ``caption="auto"`` writes the generated description of the numbers; pass your own text or ``None``.
        ``env`` is ``"table"``, ``"table*"`` (two-column spanning) or ``None`` for the bare ``tabular``.
        ``pm`` sets how the spread is printed: ``"small"`` (a smaller ``\pm 0.12``, the default),
        ``"plain"``, ``"sub"`` (subscript) or ``"paren"``.
        """
        if pm not in ('small', 'plain', 'sub', 'paren'):
            raise ValueError("pm must be 'small', 'plain', 'sub' or 'paren'")
        top, mid, bot = (r'\toprule', r'\midrule', r'\bottomrule') if booktabs else (r'\hline', r'\hline', r'\hline')
        ncol = len(self.col_keys)
        show_g, show_m = self._levels()
        out = []
        if env:
            out.append(r'\begin{%s}[%s]' % (env, position))
            out.append(r'\centering' + (('\\' + size) if size else '')
                       + ((r'\setlength{\tabcolsep}{%s}' % tabcolsep) if tabcolsep else ''))
        spec = '@{}l'
        prev = object()
        for g, _ in self.col_keys:
            spec += (' ' if (show_g and g != prev) else '') + align
            prev = g
        out.append(r'\begin{tabular}{%s@{}}' % spec)
        out.append(top)
        if show_g:
            spans, start = [], 0
            for j in range(1, ncol + 1):
                if j == ncol or self.col_keys[j][0] != self.col_keys[start][0]:
                    spans.append((start, j - 1))
                    start = j
            cells = [r'\multicolumn{%d}{c}{%s}' % (b - a + 1, self._lab(self.col_keys[a][0], True)) for a, b in spans]
            out.append(('' if show_m else self.corner) + ' & ' + ' & '.join(cells) + r'\\')
            if show_m and booktabs:
                rules = []
                for i, (a, b) in enumerate(spans):
                    trim = 'l' if i == len(spans) - 1 else 'lr'
                    rules.append(r'\cmidrule(%s){%d-%d}' % (trim, a + 2, b + 2))
                out.append(''.join(rules))
        if show_m:
            out.append(self.corner + ' & ' + ' & '.join(self._lab(m, True) for _, m in self.col_keys) + r'\\')
        out.append(mid)
        for s, (title, idx) in enumerate(self.sections):
            if s:
                out.append(mid)
            if title:
                out.append(r'\multicolumn{%d}{@{}l}{\emph{%s}}\\' % (ncol + 1, self._lab(title, True)))
            for i in idx:
                out.append(self._lab(self.rows[i], True) + ' & '
                           + ' & '.join(self._cell(c, j, 'latex', pm) for j, c in enumerate(self.cells[i])) + r'\\')
        out.append(bot)
        out.append(r'\end{tabular}')
        if env:
            if caption == 'auto':
                caption = latex_escape(self.caption_hint).replace('±', r'$\pm$')
                for sym_text, sym_tex in zip(self.marks['text'], self.marks['latex']):
                    if sym_text != sym_tex:
                        caption = caption.replace(sym_text, '$' + sym_tex + '$')
                caption = caption.replace('p<', '$p<$')
            if caption:
                out.append(r'\caption{%s}' % caption)
            if label:
                out.append(r'\label{%s}' % label)
            out.append(r'\end{%s}' % env)
        return '\n'.join(out) + '\n'

    def _grid(self, target):
        show_g, show_m = self._levels()
        md = target == 'markdown'

        def lab(text):
            return self._lab(text, False, md)
        head = []
        if show_g and show_m:
            head = [self.corner] + ['%s / %s' % (lab(g), lab(m)) for g, m in self.col_keys]
        elif show_g:
            head = [self.corner] + [lab(g) for g, _ in self.col_keys]
        else:
            head = [self.corner] + [lab(m) for _, m in self.col_keys]
        body = []
        for title, idx in self.sections:
            if title:
                body.append(['*%s*' % lab(title) if md else lab(title)] + [''] * len(self.col_keys))
            for i in idx:
                body.append([lab(self.rows[i])] + [self._cell(c, j, target) for j, c in enumerate(self.cells[i])])
        return head, body

    def to_markdown(self):
        """GitHub-flavoured Markdown (bold as ``**..**``, underline as ``<u>..</u>``)."""
        head, body = self._grid('markdown')
        lines = ['| ' + ' | '.join(head) + ' |', '|' + ' --- |' * len(head)]
        lines += ['| ' + ' | '.join(r) + ' |' for r in body]
        return '\n'.join(lines)

    def to_csv(self, path=None):
        """CSV with the undecorated cell text; written to ``path`` when one is given."""
        import csv
        head, body = self._grid('text')
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator='\n')
        w.writerow(head)
        w.writerows(body)
        if path is not None:
            write_text(path, buf.getvalue())
        return buf.getvalue()

    def to_text(self):
        """Aligned plain text for the terminal; the best is shown as ``[12.3]`` and the second best as ``_12.3_``."""
        head, body = self._grid('text')
        deco = []
        for title, idx in self.sections:
            if title:
                deco.append(None)
            for i in idx:
                deco.append(self.cells[i])
        for r, cells in zip(body, deco):
            if cells is None:
                continue
            for j, c in enumerate(cells):
                if c.bold:
                    r[j + 1] = '[' + r[j + 1] + ']'
                elif c.underline:
                    r[j + 1] = '_' + r[j + 1] + '_'
        widths = [max(len(head[j]), max([len(r[j]) for r in body] or [0])) for j in range(len(head))]
        lines = ['  '.join(h.ljust(w) for h, w in zip(head, widths)).rstrip(), '  '.join('-' * w for w in widths)]
        lines += ['  '.join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in body]
        return '\n'.join(lines)

    def save(self, path, **kwargs):
        """Write the table to ``path`` and return the path; the extension picks the format (``.tex``, ``.md``,
        ``.csv``, ``.txt``). Keyword arguments go to :meth:`to_latex`. A folder that does not exist yet is
        created."""
        path = str(path)
        ext = path.rsplit('.', 1)[-1].lower() if '.' in path else ''
        if ext == 'csv':
            self.to_csv(path)
            return path
        text = {'tex': lambda: self.to_latex(**kwargs), 'md': self.to_markdown, 'txt': self.to_text}.get(ext)
        if text is None:
            raise ValueError('cannot tell the format from %r; use .tex, .md, .csv or .txt' % path)
        return write_text(path, text())

    def __str__(self):
        return self.to_text() + '\n\n' + self.caption_hint

    __repr__ = __str__

    def _repr_markdown_(self):
        return self.to_markdown() + '\n\n' + self.caption_hint.replace('*', '\\*')


def make_table(results, metric=None, fmt='mean±std', digits=2, bold='best', underline='second', higher_is_better=None,
               target=None, against='best', reference=None, sig=None, test='auto', correction='holm', family='group',
               alpha=(0.05, 0.01, 0.001), marks='stars', row_groups=None, labels=None, x=None, level=0.95,
               corner='Method'):
    """Build a result table: methods in rows, groups (and metrics) in columns.

    Parameters
    ----------
    fmt : ``"mean±std"`` (default), ``"mean"``, ``"mean±sem"``, ``"mean±ci"``, ``"mean(std)"``, ``"median"`` or
        ``"median[iqr]"``. ``+-`` works in place of ``±``.
    digits : decimals, one number or a dict ``{metric: decimals}``.
    bold, underline : ``bold="best"`` marks the best value of each column, ``bold="tied"`` also every method that
        is not significantly worse than the best (the honest choice with few seeds); ``underline="second"``
        marks the runner-up. Values are ranked after rounding, so equal-looking numbers are marked together.
        Pass ``None`` to switch either off.
    higher_is_better : ``True``, ``False`` or ``{metric: bool}``; guessed from the metric name when omitted
        (``acc``, ``f1``, ``auc`` ... up; ``err``, ``loss``, ``fid`` ... down). Highlighting is skipped, with a
        warning, when the direction is unknown.
    target, against : add significance marks to ``target``'s cells where it is significantly better than
        ``against``: ``"best"`` (default) is the strongest other method of the column, ``"all"`` every other
        method of the column (the mark is then the weakest of those comparisons), a list names the methods.
    reference : instead, mark every method that is significantly better than ``reference``.
    correction, family : the multiple-comparison correction of the marks. ``family="group"`` corrects within
        each column; with ``against="best"`` a column holds one comparison, so nothing is corrected and the
        caption says so. ``family="all"`` corrects over every comparison in the table, which is stricter.
    sig : a ready :class:`expost.Comparison` (made with ``target=`` or ``reference=``) to take the marks from.
    marks : ``"stars"`` (``* ** ***``) or ``"dagger"`` (dagger, double dagger, star) for ``alpha``.
    row_groups : ``{"Section title": [methods...], ...}`` to split the rows into titled sections.
    labels : ``{label: text}`` replacements for method, group and metric names (LaTeX is passed through).
    """
    R = load(results).require_values('a table')
    fmt_key = str(fmt).replace(' ', '').lower()
    if fmt_key not in _FMT:
        raise ValueError('unknown fmt %r; choose from %s' % (fmt, ', '.join(sorted(set(_FMT)))))
    main_kind, err_kind = _FMT[fmt_key]
    if marks not in _MARKS and not (isinstance(marks, (tuple, list)) and len(marks) == len(alpha)):
        raise ValueError("marks must be 'stars', 'dagger' or one symbol per alpha level")
    mark_set = _MARKS[marks] if marks in _MARKS else {'latex': tuple(marks), 'text': tuple(marks)}
    metrics = R.metrics if metric is None else ([R._metric(m) for m in metric] if isinstance(metric, (list, tuple))
                                                else [R._metric(metric)])
    xv = R._xval(x)
    notes = []
    col_keys = [(g if R.has_group else None, k if (len(metrics) > 1 or not R.has_group) else None)
                for g in R.groups for k in metrics]
    col_cells = [(g, k) for g in R.groups for k in metrics]
    methods = R.methods
    digs = [digits.get(k, 2) if isinstance(digits, dict) else int(digits) for _, k in col_cells]

    def direction(k):
        if isinstance(higher_is_better, dict):
            return higher_is_better.get(k, R.direction(k))
        return higher_is_better if higher_is_better is not None else R.direction(k)

    cells = [[None] * len(col_cells) for _ in methods]
    n_runs = []
    for j, (g, k) in enumerate(col_cells):
        for i, m in enumerate(methods):
            if not ((k, g, m, xv) in R._index() or (k, g, m, xv) in R._summ):
                cells[i][j] = Cell()
                continue
            s = R.stat(m, g, k, xv, level=level)
            main = s.mean if main_kind == 'mean' else s.median
            err = err2 = None
            if err_kind in ('std', 'std()'):
                err = s.std
            elif err_kind == 'sem':
                err = s.sem
            elif err_kind == 'ci':
                err = (s.ci_high - s.ci_low) / 2.0
            elif err_kind == 'iqr':
                err, err2 = s.q1, s.q3
            cells[i][j] = Cell(main, err, err2, s.n)
            n_runs.append(s.n)
    # ---- highlights
    unknown = []
    best_of = {}
    for j, (g, k) in enumerate(col_cells):
        hib = direction(k)
        vals = [(round(c.main, digs[j]), i) for i, c in enumerate(c_[j] for c_ in cells) if not c.missing]
        if hib is None:
            if (bold or underline) and k not in unknown:
                unknown.append(k)
            continue
        if len(vals) < 2:
            continue
        distinct = sorted({v for v, _ in vals}, reverse=bool(hib))
        best_of[j] = [i for v, i in vals if v == distinct[0]]
        if bold in ('best', 'tied'):
            for i in best_of[j]:
                cells[i][j].bold = True
        elif bold not in (None, False):
            raise ValueError("bold must be 'best', 'tied' or None")
        if underline == 'second' and len(distinct) > 1:
            for v, i in vals:
                if v == distinct[1]:
                    cells[i][j].underline = True
        elif underline not in (None, False, 'second'):
            raise ValueError("underline must be 'second' or None")
        if bold == 'tied':
            top = methods[best_of[j][0]]
            others = [m for m in methods if m != top and not cells[methods.index(m)][j].missing]
            if others:
                cmp_ = compare(R, target=top, against=others, metric=k, group=g if R.has_group else None, x=x, test=test,
                               correction=correction, higher_is_better=hib)
                for r in cmp_:
                    if not (r['p_adj'] < alpha[0]):          # NaN (no test possible) counts as not shown worse
                        c = cells[methods.index(r['b'])][j]
                        c.bold, c.underline = True, False
    if unknown:
        warnings.warn('cannot tell whether higher or lower is better for %s, so nothing is highlighted; pass '
                      'higher_is_better=True/False' % ', '.join(map(repr, unknown)), stacklevel=2)
        notes.append('no highlighting for %s: direction unknown' % ', '.join(unknown))
    # ---- significance marks
    cmp_obj = sig
    if cmp_obj is None and (target is not None or reference is not None):
        kw = dict(metric=metric if not isinstance(metric, (list, tuple)) else None, x=x, test=test, correction=correction,
                  family=family, alpha=alpha, higher_is_better=higher_is_better)
        cmp_obj = compare(R, target=target, against=against, **kw) if target is not None else compare(R, reference=reference, **kw)
    marked = False
    if cmp_obj is not None:
        if not isinstance(cmp_obj, Comparison):
            raise TypeError('sig must be a Comparison from expost.compare()')
        if cmp_obj.target is None and cmp_obj.reference is None:
            raise ValueError('sig must come from compare(..., target=...) or compare(..., reference=...): with all pairs '
                             'compared, a mark on a cell would not say against whom')
        levels = {}                                          # (row, column) -> the mark levels of its comparisons
        for r in cmp_obj:
            g = r.get('group', R.groups[0] if R.groups else '')
            k = r.get('metric', metrics[0])
            if (g, k) not in col_cells or r['a'] not in methods:
                continue
            j = col_cells.index((g, k))
            level_idx = sum(1 for a in cmp_obj.alpha if r['p_adj'] < a)
            hib = direction(k)
            a_better = True if hib is None else ((r['diff'] > 0) == bool(hib))
            levels.setdefault((methods.index(r['a']), j), []).append(level_idx if a_better else 0)
        for (i, j), found in levels.items():                 # better than every method it was compared with
            if min(found):
                cells[i][j].mark = min(found)
                marked = True
    # ---- sections
    if row_groups:
        sections, used = [], set()
        for title, names in row_groups.items():
            idx = [methods.index(R._method(n)) for n in names]
            used.update(idx)
            sections.append((title, idx))
        rest = [i for i in range(len(methods)) if i not in used]
        if rest:
            sections.append((None, rest))
    else:
        sections = [(None, list(range(len(methods))))]
    # ---- caption
    parts = []
    what = {'mean': 'mean', 'median': 'median'}[main_kind]
    if err_kind:
        frame = ' (%s)' if err_kind == 'std()' else (' [%s]' if err_kind == 'iqr' else ' ± %s')
        what += frame % _FMT_TEXT[err_kind].format(level=100 * level)
    if n_runs:
        lo, hi = min(n_runs), max(n_runs)
        what += ' over %s run%s' % ('%d' % lo if lo == hi else '%d-%d' % (lo, hi), '' if hi == 1 else 's')
    dirs = {direction(k) for _, k in col_cells}
    if dirs == {True}:
        what += '; higher is better'
    elif dirs == {False}:
        what += '; lower is better'
    parts.append(what[0].upper() + what[1:] + '.')
    if R.has_x:
        parts.append('Values at x = %s.' % ('%g' % xv if R.x_numeric else xv))
    if best_of:
        if bold == 'best':
            parts.append('Best result per column in bold%s.' % (', second best underlined' if underline == 'second' else ''))
        elif bold == 'tied':
            parts.append('Bold: the best result per column and every result not significantly worse than it (p<%g).'
                         % alpha[0])
    if cmp_obj is not None and len(cmp_obj):
        if cmp_obj.target is not None:
            versus = cmp_obj.against
            if versus == 'best':
                other = 'the strongest other method of the column'
            elif versus == 'all' or versus is None:
                other = 'every other method of the column'
            else:
                names = [versus] if isinstance(versus, str) else list(versus)
                other = names[0] if len(names) == 1 else 'each of ' + ', '.join(names)
            who = '%s better than %s' % (cmp_obj.target, other)
        else:
            who = 'better than %s' % cmp_obj.reference
        syms = ', '.join(mark_set['text'][:len(cmp_obj.alpha)])
        parts.append('%s: %s at p<%s (%s).' % (syms, who, ', '.join('%g' % a for a in cmp_obj.alpha), cmp_obj.describe()))
        if not marked:
            notes.append('no comparison reached p<%g' % cmp_obj.alpha[0])
        notes.extend(cmp_obj.notes)                          # what holds for all marks, e.g. that the pairs were assumed
    return Table(methods, col_keys, cells, sections, digs, err_kind, mark_set, dict(labels or {}), corner, ' '.join(parts),
                 notes)


def latex_table(results, caption='auto', label=None, env='table', position='t', size='small', tabcolsep=None,
                pm='small', booktabs=True, align='c', **kwargs):
    """LaTeX source of a result table in one call: :func:`make_table` followed by :meth:`Table.to_latex`."""
    return make_table(results, **kwargs).to_latex(caption=caption, label=label, env=env, position=position, size=size,
                                                  tabcolsep=tabcolsep, pm=pm, booktabs=booktabs, align=align)


def markdown_table(results, **kwargs):
    """Markdown source of a result table in one call."""
    return make_table(results, **kwargs).to_markdown()
