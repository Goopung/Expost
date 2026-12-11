# -*- coding: utf-8 -*-
"""Drawing helpers shared by the plots (internal)."""
from __future__ import annotations

import math

import matplotlib as mpl
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator

from .data import Results, load
from .palettes import NEUTRALS
from .style import _ensure, subplots

INK = NEUTRALS['ink']
ERROR_TEXT = {'std': '±1 standard deviation', 'sem': '±1 standard error of the mean',
              'ci': 'the {level:g}% confidence interval of the mean', 'minmax': 'the range from minimum to maximum',
              'iqr': 'the interquartile range'}
ERRORS = (None, False, 'std', 'sem', 'ci', 'minmax', 'iqr')


def as_results(obj, metric='value'):
    """Results from anything load() takes, plus a bare sequence of numbers (one unnamed sample)."""
    if isinstance(obj, Results):
        return obj.require_values('a figure')
    if isinstance(obj, np.ndarray) and obj.ndim == 1:
        return Results.from_dict({'values': obj.tolist()}, metric=metric, paired=False)
    if isinstance(obj, (list, tuple)) and len(obj) and all(isinstance(v, (int, float, np.integer, np.floating))
                                                         for v in obj):
        return Results.from_dict({'values': list(obj)}, metric=metric, paired=False)
    return load(obj).require_values('a figure')


def has(R, k, g, m, xv):
    key = (k, g, m, xv)
    return key in R._index() or key in R._summ


def check_error(error):
    if error not in ERRORS:
        raise ValueError("error must be 'std', 'sem', 'ci', 'minmax', 'iqr' or None, not %r" % (error,))


def cell_stats(R, m, g, k, xv, error, level=0.95, center='mean'):
    """(centre, low, high, n, raw values or None) of one cell; low/high are NaN without an error measure."""
    s = R.stat(m, g, k, xv, level=level)
    raw = R.values(m, g, k, xv) if R.has_raw(m, g, k, xv) else None
    c = s.median if (center == 'median' and not math.isnan(s.median)) else s.mean
    nan = float('nan')
    lo = hi = nan
    if error and s.n >= 2:
        if error == 'std':
            lo, hi = c - s.std, c + s.std
        elif error == 'sem':
            lo, hi = c - s.sem, c + s.sem
        elif error == 'ci':
            lo, hi = s.ci_low, s.ci_high
        elif error == 'minmax':
            lo, hi = s.min, s.max
        elif error == 'iqr':
            lo, hi = s.q1, s.q3
    return c, lo, hi, s.n, raw


def lw(mult=1.0):
    return mpl.rcParams['lines.linewidth'] * mult


def ms(mult=1.0):
    return mpl.rcParams['lines.markersize'] * mult


def thin(mult=1.0):
    """The hairline weight used for frames, error bars and marker edges."""
    return mpl.rcParams['axes.linewidth'] * mult


def fs(delta=0.0):
    return float(mpl.rcParams['font.size']) + delta


def get_ax(ax, width=None, aspect=None, height=None):
    _ensure()
    if ax is not None:
        return ax
    return subplots(width=width or 'single', aspect=aspect, height=height)[1]


def txt(labels, key):
    """Display text for a label: the user's replacement if there is one."""
    if labels and key in labels:
        return str(labels[key])
    return str(key)


def line_handle(style, marker=True, band=False):
    return Line2D([0], [0], color=style['color'], linestyle=style['linestyle'], linewidth=lw(style['lw']),
                  marker=style['marker'] if marker else None, markersize=ms(style['ms']), markeredgecolor='black',
                  markeredgewidth=thin(0.75))


def marker_handle(style):
    return Line2D([0], [0], color=style['color'], linestyle='none', marker=style['marker'], markersize=ms(style['ms'] * 1.1),
                  markeredgecolor='black', markeredgewidth=thin(0.75))


def patch_handle(style):
    return Patch(facecolor=style['color'], edgecolor='none')


def axes_width_pt(ax):
    """Roughly how wide the axes is, in points. The layout engine settles the exact width only when the
    figure is drawn, so this goes by the figure width and the grid the axes sits in (on the safe side)."""
    fig_w = ax.figure.get_size_inches()[0] * 72.0
    spec = ax.get_subplotspec() if hasattr(ax, 'get_subplotspec') else None
    if spec is None:
        return fig_w * ax.get_position().width
    try:
        ncols = spec.get_gridspec().ncols
        span = len(spec.colspan)
    except Exception:                                    # an unusual grid: assume the axes fills the figure
        return fig_w * 0.8
    if ncols <= 1:
        return fig_w * 0.8
    return fig_w * 0.86 * span / float(ncols)


def legend_columns(texts, width_pt):
    """How many legend entries fit side by side in ``width_pt`` points (estimated from the label lengths)."""
    item = (0.5 * max(text_units(t) for t in texts) + 3.4) * fs()
    return max(1, min(len(texts), int(width_pt // item)))


def text_units(text):
    """Length of a label in Latin letters; a Chinese, Japanese or Korean character counts as two."""
    return sum(2 if ord(ch) >= 0x2E80 else 1 for ch in str(text))


def by_rows(items, ncol):
    """Reorder legend entries so that they read along the rows, like text. matplotlib fills a legend column
    by column, which scatters the order of the plot over a legend that has several rows."""
    items = list(items)
    n = len(items)
    if ncol <= 1 or n <= ncol:
        return items
    rows, extra = -(-n // ncol), n % ncol
    out = []
    for c in range(ncol):                                # the first n % ncol columns hold one entry more
        out.extend(items[r * ncol + c] for r in range(rows if (extra == 0 or c < extra) else rows - 1))
    return out


def legend(ax, handles, texts, where='best', ncol=None, title=None):
    """Draw a legend: 'best' (inside), 'top' (one or more rows above the axes), 'right' (outside), or a
    matplotlib location string. Nothing for where in (None, False). Entries read along the rows."""
    if not handles or where in (None, False, 'none'):
        return None
    if where is True:
        where = 'best'
    if where == 'top':
        if ncol is None:
            ncol = legend_columns(texts, axes_width_pt(ax) * 1.05)
        leg = ax.legend(by_rows(handles, ncol), by_rows(texts, ncol), loc='lower center', bbox_to_anchor=(0.5, 1.0),
                        ncol=ncol, borderaxespad=0.25, title=title)
        leg._expost_top = True
    elif where == 'right':
        leg = ax.legend(handles, texts, loc='center left', bbox_to_anchor=(1.0, 0.5), borderaxespad=0.6, title=title)
    else:
        leg = ax.legend(by_rows(handles, ncol or 1), by_rows(texts, ncol or 1), loc=where, ncol=ncol or 1, title=title)
    leg._expost = True                                   # drawn by this package: shared_legend may replace it
    return leg


def figure_legend(fig, handles, texts, where='top', ncol=None):
    """One legend for the whole figure, outside the panels: 'top', 'bottom' or 'right' (or a matplotlib
    location string). With a matplotlib too old for outside placement the legend goes into the first panel."""
    if not handles or where in (None, False, 'none'):
        return None
    loc = {'top': 'outside upper center', 'bottom': 'outside lower center', 'right': 'outside right upper',
           True: 'outside upper center'}.get(where, where)
    if ncol is None:
        ncol = 1 if where == 'right' else legend_columns(texts, fig.get_size_inches()[0] * 72.0 * 0.94)
    try:
        return fig.legend(by_rows(handles, ncol), by_rows(texts, ncol), loc=loc, ncol=ncol)
    except ValueError:                                   # matplotlib < 3.7 has no 'outside' locations
        visible = [a for a in fig.axes if a.get_visible()]
        return visible[0].legend(handles, texts, loc='best') if visible else None


def spread(n, width):
    """Evenly spaced offsets for n points across ``width`` (same seed, same offset, in every category)."""
    if n <= 1:
        return np.zeros(max(n, 0))
    return np.linspace(-0.5, 0.5, n) * width


def swarm(values, width, bins=28):
    """Offsets that pile points with similar values side by side (a simple bee swarm), without randomness."""
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return v
    lo, hi = float(v.min()), float(v.max())
    idx = np.zeros(v.size, dtype=int) if hi == lo else np.minimum(((v - lo) / (hi - lo) * bins).astype(int), bins - 1)
    counts = np.bincount(idx, minlength=bins)
    step = min(width / max(int(counts.max()), 1), width / 7.0)
    off = np.zeros(v.size)
    for b in np.unique(idx):
        members = np.nonzero(idx == b)[0]
        members = members[np.argsort(v[members], kind='mergesort')]
        k = np.arange(members.size)
        off[members] = np.where(k % 2 == 1, (k + 1) // 2, -(k // 2)) * step
    return off


def kde(values, grid):
    """Gaussian kernel density estimate with Scott's bandwidth; None when the sample has no spread."""
    v = np.asarray(values, dtype=float)
    if v.size < 2:
        return None
    sd = float(v.std(ddof=1))
    if sd == 0:
        return None
    bw = sd * v.size ** (-0.2)
    z = (np.asarray(grid, dtype=float)[:, None] - v[None, :]) / bw
    return np.exp(-0.5 * z * z).sum(axis=1) / (v.size * bw * math.sqrt(2.0 * math.pi))


def cat_axis(ax, orient, positions, ticklabels, lim):
    """Set up the category axis: ticks at the categories, no tick marks, no grid lines across the categories."""
    if orient == 'v':
        ax.set_xticks(list(positions))
        ax.set_xticklabels(list(ticklabels))
        ax.set_xlim(*lim)
        ax.tick_params(axis='x', length=0)
        ax.grid(False, axis='x')
        need = sum(0.5 * text_units(t) + 1.2 for t in ticklabels) * fs()
        if need > axes_width_pt(ax):                     # the labels would run into each other: slant them
            for lab in ax.get_xticklabels():
                lab.set_rotation(30)
                lab.set_ha('right')
                lab.set_rotation_mode('anchor')
    else:
        ax.set_yticks(list(positions))
        ax.set_yticklabels(list(ticklabels))
        ax.set_ylim(lim[1], lim[0])                       # first category on top
        ax.tick_params(axis='y', length=0)
        ax.grid(False, axis='y')


def log_axis(ax, which):
    """Logarithmic axis with plain tick labels (1, 10, 100; 2 and 5 in between on short axes) instead of
    the default ``3 x 10^0``; powers of ten far from one are written as powers."""
    axis = ax.xaxis if which == 'x' else ax.yaxis
    (ax.set_xscale if which == 'x' else ax.set_yscale)('log')

    def text(v):
        if v <= 0:
            return ''
        k = math.log10(v)
        if abs(k - round(k)) < 1e-9 and not -3.5 < k < 4.5:
            return '$10^{%d}$' % int(round(k))
        return '%g' % v

    def major(v, pos=None):
        return text(v)

    def minor(v, pos=None):
        lo, hi = axis.get_view_interval()
        if v <= 0 or lo <= 0 or hi <= 0:
            return ''
        decades = abs(math.log10(hi) - math.log10(lo))
        if decades > 1.6:
            return ''
        lead = int(round(v / 10.0 ** math.floor(math.log10(v) + 1e-9)))
        return text(v) if lead in ((2, 5) if decades > 0.7 else (2, 3, 4, 5, 6, 8)) else ''

    axis.set_major_formatter(FuncFormatter(major))
    axis.set_minor_formatter(FuncFormatter(minor))


def value_axis(ax, orient, label, zero=False, lo=None, hi=None, log=False):
    """Label the value axis; anchor it at zero for bars."""
    if orient == 'v':
        ax.set_ylabel(label)
        if log:
            log_axis(ax, 'y')
        get, set_ = ax.get_ylim, ax.set_ylim
    else:
        ax.set_xlabel(label)
        if log:
            log_axis(ax, 'x')
        get, set_ = ax.get_xlim, ax.set_xlim
    if zero and lo is not None and hi is not None and not log:
        if lo >= 0:
            set_(0, max(get()[1], hi * 1.04 if hi > 0 else 1.0))
        elif hi <= 0:
            set_(min(get()[0], lo * 1.04), 0)
        else:
            (ax.axhline if orient == 'v' else ax.axvline)(0, color='black', linewidth=thin(), zorder=1.5)


def count_axis(ax, which='y'):
    """Whole-number ticks for an axis that counts things."""
    (ax.yaxis if which == 'y' else ax.xaxis).set_major_locator(MaxNLocator(integer=True, nbins='auto', steps=[1, 2, 5, 10]))


def brackets(ax, pairs, tops, unit, fontsize=None):
    """Significance brackets above vertical marks.

    pairs: [(position a, position b, text)]; tops: {position: highest drawn value there}; unit: the bracket
    step in data units. Returns the highest value used, or None when nothing was drawn.
    """
    placed = []
    highest = None
    for x0, x1, text in sorted(pairs, key=lambda p: (abs(p[1] - p[0]), min(p[0], p[1]))):
        lo, hi = min(x0, x1), max(x0, x1)
        base = max(v for p, v in tops.items() if lo - 1e-9 <= p <= hi + 1e-9)
        for a0, a1, top in placed:
            if not (a1 < lo - 1e-9 or a0 > hi + 1e-9):
                base = max(base, top)
        y = base + 0.9 * unit
        ax.plot([lo, lo, hi, hi], [y, y + 0.45 * unit, y + 0.45 * unit, y], color=INK, linewidth=thin(), zorder=4,
                solid_capstyle='butt', solid_joinstyle='miter')
        star = set(text) <= set('*')
        ax.text((lo + hi) / 2.0, y + (0.05 if star else 0.6) * unit, text, ha='center', va='bottom',
                fontsize=fontsize or fs(), color='black', zorder=4)
        top = y + 2.3 * unit
        placed.append((lo, hi, top))
        highest = top if highest is None else max(highest, top)
    return highest


def text_size(text, fontsize=None, bold=False):
    """Rough width and height of a text in points, without a renderer: half an em per Latin character and a
    whole em per CJK character. Good enough to keep labels out of each other's way."""
    em = fontsize or fs()
    width = 0.0
    for ch in str(text):
        width += 1.0 if ord(ch) >= 0x2E80 else (0.56 if bold else 0.5)
    return width * em, em


def axes_points(ax):
    """Approximate width and height of the axes in points (the layout engine settles the exact size later)."""
    w, h = ax.figure.get_size_inches()
    box = ax.get_position()
    return w * 72.0 * box.width, h * 72.0 * box.height


_SPOTS = ((1, 1), (1, -1), (-1, 1), (-1, -1), (0, 1), (0, -1), (1, 0), (-1, 0))


def place_labels(ax, points, texts, bold=None, obstacles=(), avoid=(), fontsize=None, logx=False, logy=False, gap=4.5):
    """Choose a side for each label so that it avoids the other markers, the labels placed before it, the
    frame and, where possible, ``obstacles`` (points on lines).

    ``points`` are marker positions in data units; ``avoid`` are boxes ``(left, bottom, right, top)`` in axes
    fractions that are already occupied. Returns ``[(dx, dy, ha, va)]``, offsets in points for ``annotate``.
    Greedy and deterministic: each label tries eight positions around its marker and keeps the cheapest.
    """
    em = fontsize or fs()
    W, H = axes_points(ax)
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()

    def to_pt(x, y):
        a = (math.log10(x) - math.log10(x0)) / (math.log10(x1) - math.log10(x0)) if logx else (x - x0) / (x1 - x0)
        b = (math.log10(y) - math.log10(y0)) / (math.log10(y1) - math.log10(y0)) if logy else (y - y0) / (y1 - y0)
        return a * W, b * H

    pts = [to_pt(x, y) for x, y in points]
    obs = [to_pt(x, y) for x, y in obstacles]
    placed = [(l * W, b * H, r * W, t * H) for l, b, r, t in avoid]
    out = []
    for i, text in enumerate(texts):
        w, h = text_size(text, em, bool(bold and bold[i]))
        px, py = pts[i]
        best = None
        for rank, (sx, sy) in enumerate(_SPOTS):
            dx = sx * (gap if sy else gap + 1.5)
            dy = sy * (0.78 * gap if sx else gap + 1.0)
            left = px + dx - (w if sx < 0 else (w / 2.0 if sx == 0 else 0.0))
            bottom = py + dy - (h if sy < 0 else (h / 2.0 if sy == 0 else 0.0))
            right, top = left + w, bottom + h
            cost = 0.12 * rank
            if left < 1 or bottom < 1 or right > W - 1 or top > H - 1:
                cost += 30.0
            for j, (qx, qy) in enumerate(pts):
                if j != i and left - 3 <= qx <= right + 3 and bottom - 3 <= qy <= top + 3:
                    cost += 10.0
            for l2, b2, r2, t2 in placed:
                if left < r2 and l2 < right and bottom < t2 and b2 < top:
                    cost += 10.0
            for ox, oy in obs:
                if left <= ox <= right and bottom <= oy <= top:
                    cost += 1.5
            if best is None or cost < best[0]:
                best = (cost, dx, dy, sx, sy, (left, bottom, right, top))
        _, dx, dy, sx, sy, box = best
        placed.append(box)
        out.append((dx, dy, 'left' if sx > 0 else ('right' if sx < 0 else 'center'),
                    'bottom' if sy > 0 else ('top' if sy < 0 else 'center')))
    return out


def runs_text(ns):
    ns = [int(n) for n in ns if n]
    if not ns:
        return 'the runs'
    lo, hi = min(ns), max(ns)
    return ('%d run%s' % (hi, '' if hi == 1 else 's')) if lo == hi else '%d-%d runs' % (lo, hi)


def error_text(error, level):
    return ERROR_TEXT[error].format(level=100.0 * level)


def value_format(values):
    """A printf format with a sensible number of decimals for the values."""
    v = [abs(float(x)) for x in np.ravel(values) if x is not None and not math.isnan(float(x))]
    top = max(v) if v else 1.0
    if top >= 1000:
        return '%.0f'
    if top >= 100:
        return '%.1f'
    if top >= 1:
        return '%.2f'
    return '%.3f'


def store(ax, kind, caption, handles=None, texts=None):
    """Remember what was drawn: the caption sentence and the legend entries (for shared legends)."""
    ax._expost_kind = kind
    ax._expost_caption = caption
    ax._expost_legend = (list(handles or []), list(texts or []))
    return ax
