# -*- coding: utf-8 -*-
"""Which figure suits these results?

:func:`recommend` looks at the shape of the data - how many methods, data sets, metrics and runs there are,
whether the runs share seeds, whether there is an ordered setting such as the training step, how far the
values sit from zero - and ranks the forms that suit it, each with its reason and the line of code that
draws it. Sometimes the best form is not a figure: many exact numbers belong in a table, and one number
belongs in a sentence. :func:`auto_plot` draws the first figure on the list.

The rules are written out in this file. Nothing is learned and nothing is random, so the same data always
gets the same advice, and every piece of advice says why.

Reasons come in English and Chinese: ``recommend(results, lang="zh")``, or set the environment variable
``EXPOST_LANG=zh``.
"""
from __future__ import annotations

import math
import os
import re

import numpy as np

from .data import Results, load

__all__ = ['recommend', 'auto_plot', 'profile', 'Profile', 'Suggestion', 'Recommendation', 'GOALS']

#: What a figure can be for, and the forms that serve each purpose (``recommend(..., goal=...)``).
GOALS = {
    'compare': ('bar', 'dot', 'facet:bar', 'facet:dot', 'table', 'heatmap', 'paired'),
    'trend': ('line', 'facet:line'),
    'distribution': ('box', 'violin', 'strip', 'hist', 'ecdf', 'facet:box', 'facet:strip'),
    'difference': ('forest', 'paired'),
    'ranking': ('cd', 'heatmap', 'table'),
    'tradeoff': ('tradeoff', 'facet:tradeoff'),
    'relation': ('scatter',),
    'table': ('table', 'number'),
}

_NAMES = {
    'bar': ('Bar chart', '柱状图'), 'bar+': ('Grouped bar chart', '分组柱状图'),
    'dot': ('Dot plot (mean, spread and the runs)', '点图（均值、离散程度和每次运行）'),
    'dot+': ('Grouped dot plot', '分组点图'),
    'line': ('Line plot', '折线图'), 'facet:line': ('Line plots, one panel each', '分面折线图'),
    'facet:dot': ('Dot plots, one panel each', '分面点图'), 'facet:bar': ('Bar charts, one panel each', '分面柱状图'),
    'facet:box': ('Box plots, one panel each', '分面箱线图'), 'facet:strip': ('Strip plots, one panel each', '分面条带散点图'),
    'facet:tradeoff': ('Trade-off plots, one panel each', '分面权衡图'),
    'box': ('Box plot', '箱线图'), 'violin': ('Violin plot', '小提琴图'), 'strip': ('Strip plot (every run)', '条带散点图（每次运行）'),
    'hist': ('Histogram', '直方图'), 'ecdf': ('Empirical cumulative distribution', '经验累积分布图'),
    'scatter': ('Scatter plot', '散点图'), 'tradeoff': ('Trade-off plot with the Pareto front', '权衡图（含帕累托前沿）'),
    'heatmap': ('Heat map', '热图'), 'paired': ('Paired plot (one line per seed)', '配对连线图（每个种子一条线）'),
    'forest': ('Forest plot of the differences', '森林图（差值及置信区间）'),
    'cd': ('Critical-difference diagram', '临界差异图（CD 图）'),
    'table': ('Table', '表格'), 'number': ('A number in the text', '在正文中直接报告数字'),
}

_COST = re.compile(r'(?i)(param|flop|latenc|runtime|time|second|memory|\bmem\b|size|cost|energy|gpu|hour|macs?\b|\bms\b)')
_RATE = re.compile(r'(?i)(acc|err|rate|precision|recall|f1|\bmap\b|\bap\d*\b|iou|auc|dice|top-?\d)')


def _lang(lang):
    lang = (lang or os.environ.get('EXPOST_LANG') or 'en').strip().lower()
    return 'zh' if lang.startswith(('zh', 'cn', 'chinese', '中')) else 'en'


def _as_results(obj):
    if isinstance(obj, Results):
        return obj.require_values('a recommendation')
    if isinstance(obj, np.ndarray) and obj.ndim == 1:
        return Results.from_dict({'values': obj.tolist()}, paired=False)
    if isinstance(obj, (list, tuple)) and len(obj) and all(isinstance(v, (int, float, np.integer, np.floating))
                                                         for v in obj):
        return Results.from_dict({'values': list(obj)}, paired=False)
    return load(obj).require_values('a recommendation')


def _fmt(v):
    if isinstance(v, str):
        return '"%s"' % v.replace('\\', '\\\\').replace('"', '\\"')
    if isinstance(v, dict):
        return '{' + ', '.join('%s: %s' % (_fmt(a), _fmt(b)) for a, b in v.items()) + '}'
    if isinstance(v, (list, tuple)):
        return '[' + ', '.join(_fmt(a) for a in v) + ']'
    return repr(v)


def _plural(name):
    name = str(name)
    return name if name.endswith('s') else name + 's'


def _num(v):
    return '%d' % v if float(v).is_integer() else '%g' % v


# ====================================================================================== the data profile
class Profile(object):
    """What the recommender measured on the data. Every attribute is a plain value:

    ``methods``, ``groups``, ``metrics``; ``n_methods``, ``n_groups``, ``n_cells``; ``n`` (median number of
    runs per cell) and ``reps`` (min, median, max); ``raw`` (individual runs are available), ``paired`` (all
    methods share their seeds), ``pairing`` (``"full"``, ``"partial"`` when only some seeds are shared, or
    ``"none"``), ``seeds_assumed`` (no seeds were given: the pairs come from the position in the lists),
    ``repeated`` (cells that hold a seed twice), ``complete`` (every method has every group);
    ``has_x``, ``x_numeric``,
    ``n_x``; ``direction`` (True when higher is better, False when lower, None when unknown); ``level``
    (largest absolute mean), ``visible`` (typical difference between methods as a share of ``level`` - what
    a bar chart starting at zero would show), ``signed`` (means on both sides of zero) and ``scale_ratio``
    (how far apart the levels of the groups are).
    """

    def __init__(self, R, metric=None):
        k = R._metric(metric)
        self.metric = k
        self.metric_given = metric is not None
        self.metrics = list(R.metrics)
        self.has_x = bool(R.has_x and len(R.xs) >= 2)
        self.x_numeric = bool(self.has_x and R.x_numeric)
        self.n_x = len(R.xs) if self.has_x else 0
        self.x_name = str(R.names.get('x', 'x'))
        self.group_name = str(R.names.get('group', 'group'))
        mat, methods, groups = R.matrix(k)
        keep = ~np.all(np.isnan(mat), axis=1) if mat.size else np.zeros(len(methods), dtype=bool)
        self.methods = [m for m, kp in zip(methods, keep) if kp]
        mat = mat[keep]
        self.groups = list(groups) if R.has_group else []
        self.n_methods = len(self.methods)
        self.n_groups = max(1, len(self.groups))
        self.n_cells = int(np.sum(np.isfinite(mat)))
        self.complete = bool(mat.size and np.isfinite(mat).all())
        self.reps = R.reps(k)
        self.n = int(round(self.reps[1]))
        self.raw = bool(len(R)) and not any(key[0] == k for key in R._summ)
        self.has_seed = bool(R.has_seed)
        self.paired = bool(R.is_paired(k))
        self.pairing = R.pairing(k)                      # 'full', 'partial' (some seeds are shared) or 'none'
        self.seeds_assumed = bool(R.seeds_assumed)       # no seeds were given: the position in the lists stands in
        self.repeated = int(R.repeated_seeds(k))         # cells that hold the same seed twice
        self.direction = R.direction(k)
        self.directions = dict((m, R.direction(m)) for m in self.metrics)
        finite = mat[np.isfinite(mat)]
        self.level = float(np.max(np.abs(finite))) if finite.size else float('nan')
        self.signed = bool(finite.size and finite.min() < 0 < finite.max())
        self.unit_interval = bool(finite.size and finite.min() >= 0 and finite.max() <= 1.0)
        if self.n_methods == 1:
            ranges = [float(finite.max() - finite.min())] if finite.size >= 2 else []
        else:
            ranges = [float(np.nanmax(c) - np.nanmin(c)) for c in mat.T if np.sum(np.isfinite(c)) >= 2]
        self.within = float(np.median(ranges)) if ranges else 0.0
        self.visible = self.within / self.level if finite.size and self.level > 0 else 0.0
        levels = [float(np.nanmedian(np.abs(c))) for c in mat.T if np.isfinite(c).any()]
        if len(levels) < 2 or max(levels) == 0:
            self.scale_ratio = 1.0
        else:
            self.scale_ratio = max(levels) / min(levels) if min(levels) > 0 else float('inf')
        self.total_runs = int(np.sum(R._k == k)) if len(R) else 0

    def describe(self, lang='en'):
        """One sentence on what the data are."""
        zh = _lang(lang) == 'zh'
        M, G = self.n_methods, self.n_groups
        lo, _, hi = self.reps
        runs = _num(lo) if lo == hi else '%s-%s' % (_num(lo), _num(hi))
        way = {True: ('higher is better', '越高越好'), False: ('lower is better', '越低越好'),
               None: ('direction unknown', '优劣方向未知')}[self.direction][1 if zh else 0]
        if zh:
            s = '%d 个方法' % M
            if self.groups:
                s += ' × %d 个 %s' % (G, self.group_name)
            s += '，指标“%s”（%s）' % (self.metric, way)
            if self.has_x:
                s += '，%s 有 %d 个取值' % (self.x_name, self.n_x)
            if hi:
                s += '，每格 %s 次运行' % runs
                shared = '（按位置配对）' if self.seeds_assumed else '（各方法共用种子）'
                s += shared if self.paired else ('（各方法部分共用种子）' if self.pairing == 'partial' else
                                                 ('' if self.raw else '（只有汇总统计量）'))
            others = [m for m in self.metrics if m != self.metric]
            if others:
                s += '。其他指标：%s' % '、'.join(others)
            return s + '。'
        s = '%d method%s' % (M, '' if M == 1 else 's')
        if self.groups:
            s += ' x %d %s' % (G, _plural(self.group_name))
        s += ', metric "%s" (%s)' % (self.metric, way)
        if self.has_x:
            s += ', %d values of %s' % (self.n_x, self.x_name)
        if hi:
            s += ', %s run%s per cell' % (runs, '' if hi == 1 else 's')
            shared = ' paired by position' if self.seeds_assumed else ' on shared seeds'
            s += shared if self.paired else (' on partly shared seeds' if self.pairing == 'partial' else
                                             ('' if self.raw else ' (summary statistics only)'))
        others = [m for m in self.metrics if m != self.metric]
        if others:
            s += '. Other metrics: %s' % ', '.join(others)
        return s + '.'

    def __repr__(self):
        return 'Profile(%s)' % self.describe()


def profile(results, metric=None):
    """Measure the data the way :func:`recommend` does; returns a :class:`Profile`."""
    return Profile(_as_results(results), metric)


# ====================================================================================== suggestions
class Suggestion(object):
    """One recommended form: ``kind`` (a plot name, ``"facet:<plot>"``, ``"table"`` or ``"number"``), the
    keyword arguments that draw it, a score between 0 and 1, and the reason."""

    def __init__(self, kind, score, why, kwargs=None, name=None):
        self.kind = kind
        self.score = float(score)
        self._why = why
        self.kwargs = dict(kwargs or {})
        self._name = name or kind
        self.lang = 'en'

    @property
    def is_figure(self):
        return self.kind not in ('table', 'number')

    @property
    def title(self):
        return _NAMES.get(self._name, _NAMES.get(self.kind, (self.kind, self.kind)))[1 if self.lang == 'zh' else 0]

    @property
    def why(self):
        return self._why[self.lang]

    def code(self, name='results'):
        """The line of Python that produces this form."""
        args = ''.join(', %s=%s' % (k, _fmt(v)) for k, v in self.kwargs.items())
        if self.kind == 'table':
            return 'print(expost.make_table(%s%s).to_latex())' % (name, args)
        if self.kind == 'number':
            return 'print(%s.summary())' % name
        if self.kind.startswith('facet:'):
            return 'expost.facet(%s, "%s"%s)' % (name, self.kind[6:], args)
        return 'expost.%s(%s%s)' % ({'cd': 'cd_diagram'}.get(self.kind, self.kind), name, args)

    def draw(self, results, **kwargs):
        """Produce it: an Axes or Figure for plots, a :class:`expost.Table` for tables, the summary for a number."""
        kw = dict(self.kwargs)
        kw.update(kwargs)
        R = _as_results(results)
        if self.kind == 'table':
            from .tables import make_table
            return make_table(R, **kw)
        if self.kind == 'number':
            return R.summary()
        from .plots import draw
        return draw(self.kind, R, **kw)

    def __repr__(self):
        return 'Suggestion(%s, score %.2f)' % (self.code(), self.score)


def _width(text):
    return sum(2 if ord(c) >= 0x2E80 else 1 for c in text)


_CLOSING = '，。；：、）”’》」！？,.;:)]'
_OPENING = '（“‘《「(['


def _wrap(text, width=96, indent='    '):
    """Wrap text that may mix Latin words and CJK characters (which have no spaces to break at).

    No line is wider than ``width`` columns (a CJK character counts as two), no line starts with closing
    punctuation and none ends with an opening bracket or quote.
    """
    units = []                                           # [space before it, unbreakable piece]
    space = False
    for tok in re.findall(r'[⺀-￿]|[^\s⺀-￿]+|\s+', text):
        if tok.isspace():
            space = True
            continue
        if units and not space and (tok[0] in _CLOSING or units[-1][1][-1] in _OPENING):
            units[-1][1] += tok
        else:
            units.append([space, tok])
        space = False
    limit = max(8, width - _width(indent))
    lines, cur = [], ''
    for gap, unit in units:
        piece = (' ' if gap and cur else '') + unit
        if cur and _width(cur) + _width(piece) > limit:
            lines.append(cur)
            cur = unit
        else:
            cur += piece
    if cur:
        lines.append(cur)
    return '\n'.join(indent + l for l in lines)


class Recommendation(object):
    """The answer of :func:`recommend`: ranked :class:`Suggestion` objects (``rec[0]`` is the best), ``notes``
    on the statistics and the presentation, and the :class:`Profile` they are based on. ``print(rec)`` shows
    everything; ``rec.plot()`` draws the best figure; ``rec.best.code()`` is the line to paste."""

    def __init__(self, results, prof, suggestions, notes, lang, goal=None):
        self._results = results
        self.profile = prof
        self.suggestions = list(suggestions)
        self.lang = lang
        self.goal = goal
        self.notes = [n[lang] for n in notes]
        for s in self.suggestions:
            s.lang = lang

    @property
    def best(self):
        return self.suggestions[0] if self.suggestions else None

    @property
    def best_figure(self):
        for s in self.suggestions:
            if s.is_figure:
                return s
        return None

    def __iter__(self):
        return iter(self.suggestions)

    def __len__(self):
        return len(self.suggestions)

    def __getitem__(self, i):
        return self.suggestions[i]

    def plot(self, which=None, **kwargs):
        """Draw suggestion number ``which`` (0 is the first; default: the first that is a figure)."""
        s = self.best_figure if which is None else self.suggestions[which]
        if s is None:
            raise ValueError('none of the suggestions is a figure; see print(recommendation)')
        return s.draw(self._results, **kwargs)

    def to_text(self, width=96):
        zh = self.lang == 'zh'
        head = _wrap(self.profile.describe(self.lang), width, ' ' * 6)       # both labels are six columns wide
        out = [('数据：' if zh else 'Data: ') + head[6:], '']
        for i, s in enumerate(self.suggestions):
            head = ' %d. %s' % (i + 1, s.title)
            if i == 0:
                head += '    ← 推荐' if zh else '    <- recommended'
            out.append(head)
            out.append('    ' + s.code())
            out.append(_wrap(s.why, width))
            out.append('')
        if self.notes:
            out.append('备注' if zh else 'Notes')
            for n in self.notes:
                body = _wrap(n, width, '    ')
                out.append('  - ' + body[4:])
        return '\n'.join(out).rstrip() + '\n'

    __str__ = to_text

    def __repr__(self):
        return self.to_text()


# ====================================================================================== the rules
def _ours(methods):
    from ._theme import _is_ours
    for m in methods:
        if _is_ours(m):
            return m
    return None


def _suggest(P, goal):
    """The rules. Returns ``(suggestions, notes)``; texts are ``{"en": ..., "zh": ...}``."""
    out, notes = [], []
    M, G, K, n = P.n_methods, P.n_groups, len(P.metrics), P.n
    k = P.metric
    cells = M * G
    grp = P.group_name
    grps = _plural(grp)
    pct = '%.0f' % (100 * P.visible) if P.visible >= 0.095 else '%.1f' % (100 * P.visible)
    shown = P.raw and n >= 2
    ours = _ours(P.methods)
    ref = {'target': ours} if ours else ({'reference': P.methods[0]} if P.methods else {})
    ref_name = ours or (P.methods[0] if P.methods else '')
    vs_en = ('of %s to each other method' % ours) if ours else ('of each method to %s' % ref_name)
    vs_zh = ('%s 与其他各方法' % ours) if ours else ('各方法与 %s' % ref_name)
    flat = P.visible < 0.2 and not P.signed
    base = {'metric': k}

    def add(kind, score, en, zh, kwargs=None, name=None):
        out.append(Suggestion(kind, score, {'en': en, 'zh': zh}, kwargs, name))

    def note(en, zh):
        notes.append({'en': en, 'zh': zh})

    even = P.reps[0] == P.reps[2]                        # every cell has the same number of runs
    nr = '%d' % n if even else '%d-%d' % (P.reps[0], P.reps[2])
    runs_en = ((', and the %d runs beside them' % n) if even else ', and the individual runs beside them') if shown else ''
    runs_zh = (('，旁边画出 %d 次运行的原始值' % n) if even else '，旁边画出每次运行的原始值') if shown else ''
    spread_en = ' with ±1 standard deviation' if n >= 2 else ''
    spread_zh = '，误差棒为 ±1 个标准差' if n >= 2 else ''
    want_sig = bool(ours) and shown and n >= 3 and 2 <= M <= 6 and G <= 3

    # ------------------------------------------------------------------ a metric against an ordered setting
    if P.has_x:
        X = P.n_x
        strong = 0.95 if (P.x_numeric and X >= 4) else 0.85
        band_en = 'The shaded band shows' if X > 8 else 'The error bars show'
        band_zh = '阴影带' if X > 8 else '误差棒'
        sp_en = (' %s the spread over %s runs.' % (band_en, nr)) if n >= 2 else ''
        sp_zh = ('%s表示 %s 次运行的离散程度。' % (band_zh, nr)) if n >= 2 else ''
        if G == 1:
            add('line', strong,
                '%s against %s (%d settings) is a trend, and a line shows its shape: where the methods part, cross and '
                'level off.%s' % (k, P.x_name, X, sp_en),
                '“%s”随 %s 变化（%d 个取值）是趋势，折线最能看出形状：各方法在哪里拉开、交叉、趋于平稳。%s' % (k, P.x_name, X, sp_zh), base)
        else:
            add('facet:line', strong,
                'One panel per %s (%d panels, %d lines each) under a shared legend: each trend stays readable and no '
                'panel is squeezed by the scale of another.%s' % (grp, G, M, sp_en),
                '每个 %s 一幅小图（共 %d 幅，每幅 %d 条线），共用一个图例：每条趋势都看得清，量级不同的 %s 也不会互相挤压。%s'
                % (grp, G, M, grp, sp_zh), base)
        if M >= 6 and G == 1:
            add('heatmap', 0.6,
                '%d methods at %d settings as a coloured table: the pattern over many methods at once, with the numbers '
                'in the cells.' % (M, X),
                '%d 个方法 × %d 个取值画成带数字的色块表：一眼看出多方法的整体格局。' % (M, X), dict(base, cols='x'))
        add('table', 0.5,
            'If only the final values matter, a table of the last %s gives them exactly.' % P.x_name,
            '如果只关心最终数值，用表格列出最后一个 %s 的结果最准确。' % P.x_name, base)
        if M > 8:
            note('%d lines in one panel are hard to tell apart: emphasise yours with highlight="auto", or show fewer methods.' % M,
                 '一幅图里有 %d 条线，很难分辨：用 highlight="auto" 突出自己的方法，或者减少同图的方法数。' % M)
    # ------------------------------------------------------------------ one quantity
    elif M <= 1 and G <= 1:
        if P.raw and n >= 20:
            add('hist', 0.85, 'One sample of %d values: a histogram shows where they fall.' % n,
                '只有一组 %d 个数值：直方图显示它们的分布位置。' % n, base)
            add('ecdf', 0.7, 'The empirical cumulative distribution shows the same sample without choosing bins.',
                '经验累积分布图显示同一组数据，不需要选择分箱。', base)
        else:
            add('number', 0.9,
                'There is one quantity here (%d run%s). Report it in a sentence as mean ± standard deviation with the '
                'number of runs; a figure would add nothing.' % (n, '' if n == 1 else 's'),
                '这里只有一个量（%d 次运行）。在正文里写成“均值 ± 标准差（n 次运行）”即可，画图不会增加信息。' % n)
            if shown:
                add('strip', 0.3, 'If a figure is required: every run as a dot.', '如果一定要图：把每次运行画成一个点。', base)
    # ------------------------------------------------------------------ enough runs to show distributions
    elif P.raw and n >= 20:
        side = {True: ('; a curve further to the right is better', '；曲线越靠右越好'),
                False: ('; a curve further to the left is better', '；曲线越靠左越好'), None: ('', '')}[P.direction]
        if G == 1:
            add('box', 0.88,
                '%s runs per method are enough for quartiles: boxes compare medians and spreads at a glance, and '
                'unusual runs stay visible.' % nr,
                '每个方法有 %s 次运行，足以估计四分位数：箱线图一眼比较中位数和离散程度，异常的运行也看得见。' % nr, base)
            add('violin', 0.84 if n >= 50 else 0.62,
                'With %s runs a density estimate is %s: violins also show skew and several modes, which a box hides.'
                % (nr, 'trustworthy' if n >= 50 else 'usable but rough'),
                '有 %s 次运行时，密度估计%s：小提琴图还能显示偏态和多峰，这些箱线图看不出来。' % (nr, '比较可靠' if n >= 50 else '可用但偏粗糙'),
                base)
            if M <= 5:
                add('ecdf', 0.72,
                    'Cumulative distributions compare the whole samples without bins or smoothing%s.' % side[0],
                    '累积分布图直接比较整个样本，不需要分箱或平滑%s。' % side[1], base)
            if M <= 3:
                add('hist', 0.55, 'Histograms on common bins; with more than three methods they overlap too much.',
                    '共用分箱的直方图；方法超过三个时重叠太多。', base)
        else:
            add('facet:box', 0.86,
                'One panel of box plots per %s: %s runs per cell are enough for quartiles.' % (grp, nr),
                '每个 %s 一幅箱线图：每格 %s 次运行，足以估计四分位数。' % (grp, nr), base)
            add('table', 0.6, 'A table of mean ± standard deviation gives the exact values.',
                '“均值 ± 标准差”表格给出精确数值。', base)
    # ------------------------------------------------------------------ a few runs per cell: the usual case
    elif G == 1 or M == 1:
        what_en = ('%d methods' % M) if M > 1 else ('one method on %d %s' % (G, grps))
        what_zh = ('%d 个方法' % M) if M > 1 else ('一个方法在 %d 个 %s 上' % (G, grp))
        many = max(M, G) >= 9
        extra = {'orient': 'h', 'sort': True} if (many and M > 1) else ({'orient': 'h'} if many else {})
        many_en = ' With %d entries, a sorted horizontal layout keeps the names readable.' % max(M, G) if many else ''
        many_zh = '共 %d 项，横向并按数值排序更便于阅读名称。' % max(M, G) if many else ''
        sig = {'sig': True} if (want_sig and not many) else {}
        if n <= 1 or not P.raw:
            one_en = 'One value per method' if n <= 1 else 'Only summary statistics are available'
            one_zh = '每个方法只有一个数值' if n <= 1 else '只有汇总统计量'
            if flat:
                add('dot', 0.88,
                    '%s (%s); they differ by %s%% of their level, which bars starting at zero would flatten. A dot plot '
                    'may zoom in.%s' % (one_en, what_en, pct, many_en),
                    '%s（%s）；它们之间只相差数值水平的 %s%%，从零开始的柱子会把差异压平。点图可以放大坐标范围。%s' % (one_zh, what_zh, pct, many_zh),
                    dict(base, **extra))
            else:
                add('bar', 0.88,
                    '%s (%s): bars from zero compare them directly, and the differences (%s%% of the level) stay visible.%s'
                    % (one_en, what_en, pct, many_en),
                    '%s（%s）：从零开始的柱子可以直接比较，差异（占数值水平的 %s%%）也看得出来。%s' % (one_zh, what_zh, pct, many_zh),
                    dict(base, **extra))
                add('dot', 0.8, 'The same values as markers, on an axis that need not start at zero.',
                    '同样的数值画成点，坐标轴不必从零开始。', dict(base, **extra))
        elif flat:
            add('dot', 0.92,
                'The means of the %s differ by %s%% of their level, which a bar chart starting at zero would flatten. A dot '
                'plot may zoom in: markers at the mean%s%s.%s' % (what_en, pct, spread_en, runs_en, many_en),
                '%s的均值只相差数值水平的 %s%%，从零开始的柱状图会把差异压平。点图可以放大坐标范围：标记画在均值处%s%s。%s'
                % (what_zh, pct, spread_zh, runs_zh, many_zh), dict(base, **dict(extra, **sig)))
        else:
            add('dot', 0.86,
                'Markers at the mean%s%s: with %s runs per method, showing each run is more honest than a bar that hides '
                'them.%s' % (spread_en, runs_en, nr, many_en),
                '标记画在均值处%s%s：每个方法只有 %s 次运行时，把每次运行画出来比用柱子遮住更诚实。%s' % (spread_zh, runs_zh, nr, many_zh),
                dict(base, **dict(extra, **sig)))
            add('bar', 0.84,
                'Bars from zero show the values as lengths; the differences are %s%% of the level, so they stay visible.%s'
                % (pct, many_en),
                '从零开始的柱子用长度表示数值；差异占数值水平的 %s%%，所以仍然看得出来。%s' % (pct, many_zh),
                dict(base, **dict(extra, **sig)))
        if P.paired and M == 2:
            add('paired', 0.9,
                'Both methods ran on the same %d seeds. Joining the two results of each seed shows whether the gain holds '
                'seed by seed, which is exactly what the paired t-test measures.' % n,
                '两个方法用的是相同的 %d 个种子。把每个种子的两个结果连起来，就能看出提升是否在每个种子上都成立，这正是配对 t 检验衡量的内容。' % n,
                base)
        elif P.paired and 3 <= M <= 6:
            add('paired', 0.6,
                'The methods share %d seeds: one line per seed across the methods shows whether the ordering is the same '
                'for every seed.' % n,
                '各方法共用 %d 个种子：每个种子一条线贯穿各方法，可以看出排序是否在每个种子上一致。' % n, base)
        if M >= 3 and n >= 2:
            add('forest', 0.72,
                'Differences %s with 95%% confidence intervals: how large each gain is and how well it is known, which a '
                'p-value alone does not say.' % vs_en,
                '%s的差值及 95%% 置信区间：既能看出提升有多大，也能看出估计有多可靠，单看 p 值看不出这些。' % vs_zh, dict(base, **ref))
        if M <= 3 and G == 1 and K == 1:
            add('table', 0.55, 'Only %d numbers: a sentence or a small table may be all that is needed.' % M,
                '只有 %d 个数：一句话或一张小表可能就够了。' % M, base)
        else:
            add('table', 0.5,
                'A table gives the exact values, with the best in bold, the second best underlined and significance marks.',
                '表格给出精确数值：最优加粗、次优下划线，并带显著性标记。', base)
    # ------------------------------------------------------------------ methods on several groups
    else:
        small = cells <= 18 and M <= 6
        apart = P.scale_ratio > 2.5
        ratio = '%.1f' % P.scale_ratio if math.isfinite(P.scale_ratio) else 'many'
        sig = {'sig': True} if want_sig else {}
        if small and apart:
            add('facet:dot', 0.9,
                'The %s sit at different levels (up to %s times apart): on one shared axis the lower ones would be '
                'squashed. One panel per %s, each with its own axis.' % (grps, ratio, grp),
                '各 %s 的数值量级相差较大（最多 %s 倍）：共用一个纵轴会把数值小的压扁。每个 %s 一幅小图，各用各的纵轴。' % (grp, ratio, grp),
                dict(base, sharey=False))
            add('table', 0.7, 'A table gives the exact values of all %d cells.' % cells,
                '表格给出全部 %d 格的精确数值。' % cells, base)
        elif small and flat:
            add('dot', 0.9,
                'Within a %s the means differ by only %s%% of their level, which bars starting at zero would flatten. Grouped '
                'dot plot: one cluster per %s, markers at the mean%s%s.' % (grp, pct, grp, spread_en, runs_en),
                '同一个 %s 内各方法的均值只相差数值水平的 %s%%，从零开始的柱子会把差异压平。分组点图：每个 %s 一簇，标记画在均值处%s%s。'
                % (grp, pct, grp, spread_zh, runs_zh), dict(base, **sig), 'dot+')
            add('facet:dot', 0.7, 'The same, with one panel per %s and room for longer names.' % grp,
                '同样的内容，每个 %s 一幅小图，名称较长时更合适。' % grp, base)
            add('table', 0.66, 'A table gives the exact values of all %d cells.' % cells,
                '表格给出全部 %d 格的精确数值。' % cells, base)
        elif small:
            add('bar', 0.88,
                '%d methods on %d %s: one cluster of bars per %s and one colour per method, the usual form of a results '
                'figure. Bars start at zero and the differences (%s%% of the level) remain visible%s.'
                % (M, G, grps, grp, pct, '; small dots are the individual runs' if shown else ''),
                '%d 个方法 × %d 个 %s：每个 %s 一簇柱子，每个方法一种颜色，是结果图最常见的形式。柱子从零开始，差异（占数值水平的 %s%%）仍然看得出来%s。'
                % (M, G, grp, grp, pct, '；小圆点是每次运行的原始值' if shown else ''), dict(base, **sig), 'bar+')
            add('dot', 0.84, 'The same comparison as markers with error bars, on an axis that need not start at zero.',
                '同样的比较画成带误差棒的点，坐标轴不必从零开始。', dict(base, **sig), 'dot+')
            add('table', 0.66, 'A table gives the exact values of all %d cells.' % cells,
                '表格给出全部 %d 格的精确数值。' % cells, base)
        else:
            add('table', 0.9,
                '%d means with their spreads are numbers that readers look up: a table gives them exactly, with the best in '
                'bold and the second best underlined.' % cells,
                '%d 个均值及其离散程度是读者要查的数字：表格能精确给出，最优加粗、次优下划线。' % cells, base)
            if apart:
                add('heatmap', 0.78,
                    'For the pattern rather than the digits: differences to %s as a coloured table, so that %s at different '
                    'levels can be compared.' % (P.methods[0], grps),
                    '想看整体格局而不是具体数字：把与 %s 的差值画成色块表，这样量级不同的 %s 也能比较。' % (P.methods[0], grp),
                    dict(base, relative_to=P.methods[0]))
            else:
                add('heatmap', 0.78,
                    'For the pattern rather than the digits: %d methods by %d %s as a coloured table with the numbers in the '
                    'cells.' % (M, G, grps),
                    '想看整体格局而不是具体数字：%d 个方法 × %d 个 %s 画成带数字的色块表。' % (M, G, grp), base)
            if G <= 8 and M <= 10:
                add('facet:dot', 0.62, 'One panel of markers with error bars per %s.' % grp,
                    '每个 %s 一幅带误差棒的点图。' % grp, dict(base, sharey=not apart))
        if G >= 5 and M >= 3 and P.complete and P.direction is not None:
            power_en = '' if G >= 10 else (' With only %d %s the test has little power: a missing bar is strong evidence of a '
                                           'difference, a bar is weak evidence of none.' % (G, grps))
            power_zh = '' if G >= 10 else '只有 %d 个 %s 时检验功效偏低：没有横杠相连是较强的证据，有横杠相连则说明不了太多。' % (G, grp)
            add('cd', 0.8 + (0.08 if G >= 10 else 0.0) + (0.04 if not small else 0.0),
                'Across %d %s, average ranks with the Nemenyi critical difference answer "which methods are reliably better '
                'overall" (Demsar, 2006). Methods joined by a bar do not differ significantly.%s' % (G, grps, power_en),
                '在 %d 个 %s 上，用平均排名加 Nemenyi 临界差回答“哪些方法总体上确实更好”（Demšar, 2006）。被横杠连在一起的方法之间没有显著差异。%s'
                % (G, grp, power_zh), base)
        if n >= 2 and cells <= 40 and M >= 2:
            add('forest', 0.66,
                'Differences %s in every %s, with 95%% confidence intervals: effect sizes and their uncertainty in one view.'
                % (vs_en, grp),
                '每个 %s 上，%s的差值及 95%% 置信区间：效应大小和不确定性一目了然。' % (grp, vs_zh), dict(base, **ref))
    # ------------------------------------------------------------------ more than one metric
    if K >= 2 and not P.metric_given:
        names = ', '.join(P.metrics)
        for s in out:
            if s.kind == 'table':
                s.kwargs.pop('metric', None)
                s.score = max(s.score, 0.87)
                s._why = {'en': '%d metrics side by side (%s) belong in one table, one block of columns per metric: exact '
                                'values, best in bold, second best underlined.' % (K, names),
                          'zh': '%d 个指标（%s）并列，最适合放进一张表，每个指标一组列：数值精确，最优加粗、次优下划线。' % (K, '、'.join(P.metrics))}
        known = [m for m in P.metrics if P.directions.get(m) is not None]
        if len(known) >= 2 and M >= 3 and not P.has_x:
            cost = [m for m in known if _COST.search(m)]
            qual = [m for m in known if not _COST.search(m)]
            if cost and qual:
                tx, ty, score = cost[0], qual[0], 0.94
            else:
                tx, ty, score = known[1], known[0], 0.6
            kw = {'x': tx, 'y': ty}
            add('tradeoff' if G == 1 else 'facet:tradeoff', score,
                '%s against %s: one marker per method, and the Pareto front marks the methods that no other beats on both at '
                'once.' % (ty, tx),
                '“%s”对“%s”：每个方法一个标记，帕累托前沿标出在两个指标上都不被其他方法同时超过的方法。' % (ty, tx), kw)
        if not P.has_x:
            add('facet:dot', 0.7,
                'One panel per metric, each with its own axis. Two metrics never share one plot with two y axes: the crossing '
                'points of such a plot depend on the axis ranges, not on the data.',
                '每个指标一幅小图，各用各的纵轴。不要把两个指标画在双纵轴的同一幅图里：那样的交叉点取决于坐标范围，而不是数据。',
                {'by': 'metric'}, 'facet:dot')
            if P.raw and P.total_runs >= 15:
                add('scatter', 0.5,
                    'Whether %s and %s move together from run to run: a scatter plot with a rank correlation.'
                    % (P.metrics[0], P.metrics[1]),
                    '“%s”和“%s”在各次运行之间是否同向变化：散点图加秩相关系数。' % (P.metrics[0], P.metrics[1]),
                    {'x': P.metrics[1], 'y': P.metrics[0], 'corr': 'spearman'})
        note('Several metrics: use panels (expost.facet(..., by="metric")) or a table, never two y axes.',
             '多个指标时用分面（expost.facet(..., by="metric")）或表格，不要用双纵轴。')
    # ------------------------------------------------------------------ what the purpose adds
    if goal == 'distribution' and P.raw and 2 <= n < 20 and not P.has_x:
        add('strip' if G == 1 else 'facet:strip', 0.6,
            'With %s runs per method the honest picture of a distribution is the runs themselves; a box would invent '
            'quartiles from %s points.' % (nr, nr),
            '每个方法只有 %s 次运行时，最诚实的“分布图”就是把每次运行画出来；用箱线图等于拿 %s 个点硬算四分位数。' % (nr, nr), base)
    if goal == 'ranking' and G >= 3 and M >= 3 and P.complete and P.direction is not None and \
            not any(s.kind == 'cd' for s in out):
        add('cd', 0.55,
            'Average ranks over %d %s with the Nemenyi critical difference. With so few %s the test has very little power.'
            % (G, grps, grps),
            '在 %d 个 %s 上的平均排名加 Nemenyi 临界差。%s 这么少时检验功效很低。' % (G, grp, grp), base)
    if goal == 'difference' and n >= 2 and M >= 2 and not any(s.kind == 'forest' for s in out) and not P.has_x:
        add('forest', 0.6, 'Differences %s with 95%% confidence intervals.' % vs_en, '%s的差值及 95%% 置信区间。' % vs_zh,
            dict(base, **ref))
    if goal == 'relation' and K >= 2 and P.raw and not any(s.kind == 'scatter' for s in out):
        add('scatter', 0.6, 'One marker per run on the two metrics, with a rank correlation.',
            '每次运行一个标记，横纵轴各一个指标，并给出秩相关系数。', {'x': P.metrics[1], 'y': P.metrics[0], 'corr': 'spearman'})
    if goal == 'trend' and not P.has_x:
        note('No ordered setting was loaded, so there is no trend to draw: name the column with load(..., x="step").',
             '数据里没有指定有序的自变量，所以画不了趋势：用 load(..., x="step") 指明那一列。')
    # ------------------------------------------------------------------ notes on the statistics
    if n <= 1 and P.reps[2] <= 1:
        note('One run per cell: there is no spread to show and no significance test to run. Say "single run" in the caption; '
             'three or more seeds are the usual minimum.',
             '每格只有一次运行：没有离散程度可画，也无法做显著性检验。请在图注里写明“单次运行”；通常至少需要三个种子。')
    elif n == 2:
        note('Two runs per cell: a standard deviation from two values is very rough. The plots show both runs.',
             '每格只有两次运行：由两个值算出的标准差非常粗糙。图中会把两次运行都画出来。')
    if P.paired:
        en = ('All methods share their seeds, so comparisons use paired tests (expost.compare does this by itself), which '
              'are more sensitive than unpaired ones.')
        zh = '各方法共用种子，因此比较时使用配对检验（expost.compare 会自动这样做），它比非配对检验更灵敏。'
        if P.seeds_assumed:
            en = ('No seeds were given, so the runs are paired by their position in the lists (value i of every method is '
                  'taken as the same seed) and comparisons use paired tests, which are more sensitive than unpaired ones. '
                  'If the runs are independent, load them with paired=False.')
            zh = ('数据里没有种子信息，因此按各列表中的位置配对（把每个方法的第 i 个值当作同一个种子），比较时使用配对检验，它比非配对检验更灵敏。'
                  '如果各次运行相互独立，加载时请加上 paired=False。')
        if 2 <= n <= 5:
            floor = 2.0 / 2 ** n                         # the smallest two-sided p of a signed-rank test with n pairs
            en += (' With %d pairs a Wilcoxon signed-rank test cannot go below p = %.4g; the paired t-test (the default) '
                   'can.' % (n, floor))
            zh += '只有 %d 对数据时，Wilcoxon 符号秩检验的 p 值最小只能到 %.4g；默认的配对 t 检验没有这个限制。' % (n, floor)
        note(en, zh)
    elif P.pairing == 'partial':
        note('The methods share only some of their seeds (%s runs per cell, as when runs are still missing). expost.compare '
             'pairs two methods on the seeds they have in common and says how many in its note column; where fewer than two '
             'are shared it falls back to Welch\'s unpaired t-test.' % nr,
             '各方法只共用一部分种子（每格 %s 次运行，例如还有实验没跑完）。expost.compare 会在两个方法共有的种子上做配对检验，并在 note '
             '列里注明用了几个；共有种子不足两个时改用 Welch 非配对 t 检验。' % nr)
    elif P.raw and n >= 2 and M >= 2:
        if P.repeated:
            note('%d cell%s hold the same seed more than once, so those runs cannot be paired and comparisons use Welch\'s '
                 'unpaired t-test. Usually a column that tells settings apart was not named when loading: see the note that '
                 'expost.load printed.' % (P.repeated, '' if P.repeated == 1 else 's'),
                 '有 %d 格里同一个种子出现了不止一次，这些运行无法配对，比较时使用 Welch 非配对 t 检验。通常是加载时漏指定了区分不同设置的列：请看 '
                 'expost.load 给出的提示。' % P.repeated)
        else:
            note('The methods do not share seeds (or carry none), so comparisons use Welch\'s unpaired t-test. If the runs do '
                 'share seeds, load them with seed=... to get the more sensitive paired test.',
                 '各方法没有共用种子（或没有种子信息），因此比较时使用 Welch 非配对 t 检验。如果实际上共用种子，加载时用 seed=... 指明，就能用更灵敏的配对检验。')
    tests = (M - 1) * G
    if tests >= 3 and n >= 2:
        note('%d comparisons against one method: p-values are Holm-corrected%s by default, so that a few lucky ones do not '
             'pass as findings.' % (tests, (' within each %s' % grp) if P.groups else ''),
             '与同一个方法做 %d 次比较：p 值默认%s做 Holm 校正，避免把偶然显著的结果当成发现。'
             % (tests, ('在每个 %s 内' % grp) if P.groups else ''))
    if P.direction is None:
        note('I cannot tell from the name "%s" whether higher is better. Say so with load(..., higher_is_better=True/False); '
             'otherwise "best" cannot be marked.' % k,
             '无法从名称“%s”判断是越高越好还是越低越好。请用 load(..., higher_is_better=True/False) 指明，否则无法标出“最优”。' % k)
    if P.groups and not P.complete:
        note('%d of %d method-by-%s cells are missing: rank-based comparisons (cd_diagram) need all of them.'
             % (cells - P.n_cells, cells, grp),
             '方法 × %s 的 %d 格中缺了 %d 格：基于排名的比较（cd_diagram）需要全部都有。' % (grp, cells, cells - P.n_cells))
    if P.unit_interval and _RATE.search(k):
        note('The values are fractions between 0 and 1. results.scale(100) turns them into percent, which most tables use.',
             '数值是 0 到 1 之间的小数。results.scale(100) 可以换算成百分数，大多数表格用百分数。')
    if M >= 2 and not ours and _detects_ours():
        note('No method is marked as yours. expost.use(ours="<its name>") gives it the accent colour and a bold label in '
             'every figure, and makes it the method that significance marks and difference plots are about.',
             '还没有指明哪个是你自己的方法。用 expost.use(ours="方法名") 指明后，它在每张图里都用强调色和加粗标签，显著性标记和差值图也会以它为对象。')
    return out, notes


def _detects_ours():
    """True unless the user switched the special treatment of their own method off (``use(ours=False)``)."""
    from ._theme import theme
    return theme().ours != ()


def _palette_note(P):
    from ._theme import theme
    t = theme()
    safe = t.palette.safe_n()
    series = P.n_methods
    if series > safe and series > 1:
        return {'en': '%d methods: for colour-blind readers only the first %d colours of palette "%s" are distinct in every '
                      'pairing; marker shapes, line styles and the order in the legend carry the rest. highlight=... or '
                      'expost.use(palette="okabe-ito") relies less on colour.' % (series, safe, t.palette.name),
                'zh': '有 %d 个方法：对色觉障碍读者来说，调色板“%s”只有前 %d 种颜色在任意两两组合下都能分辨，其余要靠标记形状、线型和图例顺序。'
                      '用 highlight=... 或 expost.use(palette="okabe-ito") 可以减少对颜色的依赖。' % (series, t.palette.name, safe)}
    return None


def recommend(results, metric=None, goal=None, group=None, top=4, lang=None):
    """Recommend how to present these results.

    Parameters
    ----------
    results : anything :func:`expost.load` accepts.
    metric : the metric to plot (default: the first; with several metrics and none named, forms that show
        them together are considered too).
    goal : what the figure is for, when you know: one of ``"compare"``, ``"trend"``, ``"distribution"``,
        ``"difference"``, ``"ranking"``, ``"tradeoff"``, ``"relation"``, ``"table"`` (see :data:`GOALS`).
        Forms that serve the goal move to the top.
    group : look at one group only.
    top : how many suggestions to keep.
    lang : ``"en"`` or ``"zh"`` (default: the environment variable ``EXPOST_LANG``, else English).

    Returns a :class:`Recommendation`: ``print(rec)`` for the advice, ``rec.plot()`` to draw the best figure,
    ``rec.best.code()`` for the line of code.

    >>> import expost
    >>> rec = expost.recommend({'Baseline': [71.2, 70.8, 71.5], 'Ours': [72.9, 72.4, 73.1]})
    >>> rec.best.kind
    'dot'
    """
    R = _as_results(results)
    if group is not None:
        R = R.filter(group=group)
    if goal is not None and goal not in GOALS:
        raise ValueError('unknown goal %r; choose from %s' % (goal, ', '.join(sorted(GOALS))))
    P = Profile(R, metric)
    if P.n_methods == 0:
        raise ValueError('no values for metric %r' % P.metric)
    suggestions, notes = _suggest(P, goal)
    extra = _palette_note(P)
    if extra:
        notes.append(extra)
    best = {}
    for s in suggestions:                                 # one entry per form: the highest score wins
        if s.kind not in best or s.score > best[s.kind].score:
            best[s.kind] = s
    suggestions = list(best.values())
    if goal is not None:
        wanted = GOALS[goal]
        hit = [s for s in suggestions if s.kind in wanted]
        for s in suggestions:
            s.score += 0.5 if s.kind in wanted else -0.3
        if not hit:
            notes.insert(0, {'en': ('None of the forms for the goal "%s" fits this data; the list below is the general '
                                    'advice.' % goal),
                             'zh': '没有适合目标“%s”的图形；下面给出的是一般性建议。' % goal})
    order = sorted(range(len(suggestions)), key=lambda i: (-suggestions[i].score, i))
    suggestions = [suggestions[i] for i in order][:max(1, int(top))]
    return Recommendation(R, P, suggestions, notes, _lang(lang), goal)


def auto_plot(results, kind='auto', metric=None, goal=None, explain=False, lang=None, **kwargs):
    """Draw the figure that :func:`recommend` ranks first for these results.

    ``kind="auto"`` asks the recommender; any plot name (``"bar"``, ``"line"``, ``"facet:line"`` ...) draws
    that plot instead. ``explain=True`` prints which form was chosen and why. Extra keyword arguments go to
    the plot function and override the recommended ones. Returns the Axes (or the Figure for small
    multiples); the recommendation is attached to it as ``._expost_recommendation``.
    """
    R = _as_results(results)
    if kind != 'auto':
        from .plots import draw
        if metric is not None:
            kwargs['metric'] = metric
        return draw(kind, R, **kwargs)
    rec = recommend(R, metric=metric, goal=goal, lang=lang, top=12)
    choice = rec.best_figure
    if choice is None:
        P = rec.profile
        choice = Suggestion('strip' if (P.raw and P.n >= 2) else 'bar', 0.0,
                            {'en': 'Nothing else fits; the plainest form.', 'zh': '没有更合适的形式；用最朴素的画法。'},
                            {'metric': P.metric})
        choice.lang = rec.lang
    if explain:
        zh = rec.lang == 'zh'
        print(('自动选择：%s\n    %s\n%s' if zh else 'Chosen: %s\n    %s\n%s') % (choice.title, choice.code(), _wrap(choice.why)))
        if rec.best is not choice:
            print(('（排在最前的建议不是图：%s）' if zh else '(The first suggestion is not a figure: %s)') % rec.best.title)
    out = choice.draw(R, **kwargs)
    try:
        out._expost_recommendation = rec
    except AttributeError:
        pass
    return out
