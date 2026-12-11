# -*- coding: utf-8 -*-
"""Plots for experiment results, drawn in the current look (see :func:`expost.use`).

==============  =======================================================================================
``bar``         means as zero-anchored bars, with error bars and the individual runs
``dot``         means as markers with error bars; the axis may zoom in (no zero needed)
``box``         quartiles; ``violin`` density; ``strip`` every run as a dot
``line``        a metric against a numeric setting (steps, budget ...) with an error band
``scatter``     one metric against another, with a correlation coefficient if asked
``tradeoff``    one marker per method on two metrics, with the Pareto front
``heatmap``     methods by data sets (or by settings) as a coloured table
``paired``      the same seeds under two or more methods, joined by lines
``forest``      differences to a baseline with confidence intervals
``cd_diagram``  average ranks over many data sets with the critical difference (Demsar, 2006)
``hist`` / ``ecdf``  the distribution of one quantity
``facet``       any of the above repeated over groups or metrics (small multiples)
==============  =======================================================================================

Every function takes anything :func:`expost.load` accepts, an optional ``ax`` to draw into, returns the Axes
(``facet`` returns the Figure) and records a sentence for the caption: ``expost.caption(ax)``.

Conventions that hold everywhere: bars start at zero; there is never a second y axis; a method keeps its
colour and marker across figures; when colours run out, line styles and markers take over instead of
invented hues; a legend appears only when there is more than one series.
"""
from __future__ import annotations

import inspect
import math
import warnings

import matplotlib as mpl
import numpy as np

from . import _dist
from . import _draw as D
from . import stats as _st
from ._frame import format_p
from .compare import Comparison, RankSummary, compare, rank_summary
from .palettes import NEUTRALS, diverging_cmap, mix, sequential_cmap, text_color_on
from .style import _is_ours, panel_labels, style_for, subplots, theme

__all__ = ['bar', 'dot', 'box', 'violin', 'strip', 'line', 'scatter', 'tradeoff', 'heatmap', 'paired', 'forest',
           'cd_diagram', 'hist', 'ecdf', 'facet', 'shared_legend', 'draw', 'KINDS']

_DASH = (0, (3.0, 1.6))


# ====================================================================================== categorical plots
def _resolve_sig(sig, R, k, groups, x, methods):
    if isinstance(sig, Comparison):
        return sig
    kw = dict(sig) if isinstance(sig, dict) else {}
    if 'reference' not in kw and 'target' not in kw:
        ours = [m for m in methods if _is_ours(m)]
        if ours:
            kw['target'] = ours[0]
        else:
            kw['reference'] = methods[0]
    return compare(R, metric=k, group=list(groups) if R.has_group else None, x=x, **kw)


def _catplot(kind, results, metric=None, group=None, x=None, error='std', points='auto', values=False, sig=None,
             highlight=None, colors=None, labels=None, hue='method', orient='v', sort=False, ax=None, legend='auto',
             width=None, aspect=None, level=0.95, fmt=None, ylabel=None, center='mean', connect=False, log=False):
    D.check_error(error)
    R = D.as_results(results)
    k = R._metric(metric)
    groups = R.groups if group is None else [R._group(g) for g in ([group] if isinstance(group, str) else list(group))]
    xv = R._xval(x)
    methods = [m for m in R.methods if any(D.has(R, k, g, m, xv) for g in groups)]
    if not methods:
        raise ValueError('nothing to plot for metric %r' % k)
    if hue not in ('method', 'group'):
        raise ValueError("hue must be 'method' or 'group'")
    single = len(groups) <= 1
    if single:
        g0 = groups[0] if groups else ''
        if sort:
            hib = R.direction(k)
            methods = sorted(methods, key=lambda m: D.cell_stats(R, m, g0, k, xv, None, level, center)[0], reverse=bool(hib))
        cats, series = methods, [None]
        st = style_for(methods, highlight, colors, uniform=True)

        def cell(ci, si):
            return cats[ci], g0

        def style_of(ci, si):
            return st[cats[ci]]
    elif hue == 'method':
        cats, series = groups, methods
        st = style_for(methods, highlight, colors)

        def cell(ci, si):
            return series[si], cats[ci]

        def style_of(ci, si):
            return st[series[si]]
    else:
        cats, series = methods, groups
        st = style_for(groups, highlight, colors)

        def cell(ci, si):
            return cats[ci], series[si]

        def style_of(ci, si):
            return st[series[si]]
    S = len(series)
    if orient == 'auto':
        orient = 'h' if single and (max(D.text_units(D.txt(labels, c)) for c in cats) > 12 or len(cats) > 8) else 'v'
    if orient not in ('v', 'h'):
        raise ValueError("orient must be 'v', 'h' or 'auto'")
    V = orient == 'v'
    if aspect is None and not V:
        aspect = min(1.6, 0.2 + 0.085 * len(cats) * max(1.0, 0.6 * S))
    ax = D.get_ax(ax, width, aspect)
    slot = 0.8 / S
    mark_w = slot * 0.9
    cap = mpl.rcParams['errorbar.capsize']

    def XY(p, v):
        return (p, v) if V else (v, p)

    def seg(p0, p1, v0, v1, **kw):
        if V:
            ax.plot([p0, p1], [v0, v1], **kw)
        else:
            ax.plot([v0, v1], [p0, p1], **kw)

    def errbar(p, c, lo, hi):
        if math.isnan(lo):
            return
        kw = dict(fmt='none', ecolor=D.INK, elinewidth=D.thin(1.25), capsize=cap, capthick=D.thin(1.25), zorder=3.5)
        if V:
            ax.errorbar([p], [c], yerr=[[c - lo], [hi - c]], **kw)
        else:
            ax.errorbar([c], [p], xerr=[[c - lo], [hi - c]], **kw)

    def dots(p, v, **kw):
        a, b = XY(np.asarray(p, dtype=float), np.asarray(v, dtype=float))
        ax.scatter(a, b, **kw)

    tops, lows, ns, pos_of = {}, [], [], {}
    value_labels = []                                    # (position, value where the mark ends, text)
    centres = dict((si, []) for si in range(S))
    any_points = any_error = False
    for ci in range(len(cats)):
        for si in range(S):
            m, g = cell(ci, si)
            if not D.has(R, k, g, m, xv):
                continue
            c, lo, hi, n, raw = D.cell_stats(R, m, g, k, xv, error if kind in ('bar', 'dot') else None, level, center)
            sty = style_of(ci, si)
            p = ci + (si - (S - 1) / 2.0) * slot
            pos_of[(ci, si)] = p
            ns.append(n)
            show = raw is not None and n >= 2 and (points is True or (points == 'auto' and n <= 12))
            top, low = c, c
            if not math.isnan(lo):
                top, low = max(top, hi), min(low, lo)
                any_error = True
            if raw is not None and kind != 'bar' or (raw is not None and show):
                top, low = max(top, float(raw.max())), min(low, float(raw.min()))
            if kind in ('box', 'violin', 'strip') and raw is None:
                raise ValueError('%s() needs the individual runs; %r has summary statistics only' % (kind, m))
            if kind == 'bar':
                if V:
                    ax.bar(p, c, width=mark_w, color=sty['color'], edgecolor='none', linewidth=0, zorder=2)
                else:
                    ax.barh(p, c, height=mark_w, color=sty['color'], edgecolor='none', linewidth=0, zorder=2)
                errbar(p, c, lo, hi)
                if show:
                    dots(p + D.spread(n, mark_w * 0.55), raw, s=D.ms(0.62) ** 2, facecolor='white', edgecolor=D.INK,
                         linewidth=D.thin(0.75), zorder=3.6)
                    any_points = True
                top, low = max(top, 0.0), min(low, 0.0)
            elif kind == 'dot':
                pm = p + (0.16 * slot if show else 0.0)
                if show:
                    dots(p - 0.2 * slot + D.spread(n, slot * 0.2), raw, s=D.ms(0.62) ** 2,
                         facecolor=mix(sty['color'], '#FFFFFF', 0.5), edgecolor='none', zorder=2.6)
                    any_points = True
                errbar(pm, c, lo, hi)
                a, b = XY([pm], [c])
                ax.plot(a, b, marker=sty['marker'], color=sty['color'], markersize=D.ms(sty['ms'] * 1.15), linestyle='none',
                        markeredgecolor='black', markeredgewidth=D.thin(0.75), zorder=4)
                centres[si].append((pm, c))
                pos_of[(ci, si)] = pm if not show else p
            elif kind == 'box':
                q1, med, q3 = (float(q) for q in np.percentile(raw, [25, 50, 75]))
                iqr = q3 - q1
                wlo = float(raw[raw >= q1 - 1.5 * iqr].min())
                whi = float(raw[raw <= q3 + 1.5 * iqr].max())
                face = mix(sty['color'], '#FFFFFF', 0.5)
                bw = mark_w * 0.78
                if V:
                    ax.bar(p, q3 - q1, bottom=q1, width=bw, color=face, edgecolor='black', linewidth=D.thin(), zorder=2.5)
                else:
                    ax.barh(p, q3 - q1, left=q1, height=bw, color=face, edgecolor='black', linewidth=D.thin(), zorder=2.5)
                seg(p - bw / 2, p + bw / 2, med, med, color='black', linewidth=D.lw(1.1), zorder=3.2, solid_capstyle='butt')
                for a0, a1 in ((q3, whi), (q1, wlo)):
                    seg(p, p, a0, a1, color='black', linewidth=D.thin(), zorder=2.4)
                    seg(p - bw * 0.22, p + bw * 0.22, a1, a1, color='black', linewidth=D.thin(), zorder=2.4)
                if show:
                    dots(p + D.spread(n, bw * 0.6), raw, s=D.ms(0.6) ** 2, facecolor='white', edgecolor=D.INK,
                         linewidth=D.thin(0.75), zorder=3.4)
                    any_points = True
                else:
                    out = raw[(raw < wlo) | (raw > whi)]
                    if out.size:
                        dots(np.full(out.size, p), out, s=D.ms(0.6) ** 2, facecolor='none', edgecolor=D.INK,
                             linewidth=D.thin(0.75), zorder=3)
            elif kind == 'violin':
                grid = np.linspace(float(raw.min()), float(raw.max()), 120)
                dens = D.kde(raw, grid) if n >= 4 else None
                if dens is None:
                    dots(p + D.swarm(raw, mark_w * 0.6), raw, s=D.ms(0.7) ** 2, facecolor=sty['color'], edgecolor='white',
                         linewidth=D.thin(0.5), zorder=2.8)
                else:
                    half = dens / dens.max() * (mark_w * 0.5)
                    kw = dict(facecolor=mix(sty['color'], '#FFFFFF', 0.5), edgecolor=sty['color'], linewidth=D.thin(1.5),
                              zorder=2.4)
                    if V:
                        ax.fill_betweenx(grid, p - half, p + half, **kw)
                    else:
                        ax.fill_between(grid, p - half, p + half, **kw)
                    q1, med, q3 = (float(q) for q in np.percentile(raw, [25, 50, 75]))
                    seg(p, p, q1, q3, color='black', linewidth=D.lw(1.7), zorder=3, solid_capstyle='butt')
                    dots([p], [med], s=D.ms(0.85) ** 2, facecolor='white', edgecolor='black', linewidth=D.thin(), zorder=3.3)
            else:                                            # strip
                dots(p + D.swarm(raw, mark_w * 0.8), raw, s=D.ms(0.72) ** 2, facecolor=sty['color'], edgecolor='white',
                     linewidth=D.thin(0.5), zorder=2.8)
                seg(p - mark_w * 0.36, p + mark_w * 0.36, c, c, color='black', linewidth=D.lw(1.2), zorder=3.4,
                    solid_capstyle='butt')
            tops[pos_of[(ci, si)]] = top
            lows.append(low)
            if values and kind in ('bar', 'dot'):
                value_labels.append((pos_of[(ci, si)], top, (fmt or D.value_format([c])) % c))
    if connect and kind == 'dot':
        for si in range(S):
            if len(centres[si]) > 1:
                sty = st[series[si]] if series[si] is not None else None
                ps, cs = zip(*sorted(centres[si]))
                a, b = XY(list(ps), list(cs))
                ax.plot(a, b, color=sty['color'] if sty else NEUTRALS['slate'], linewidth=D.lw(sty['lw'] if sty else 1.0),
                        linestyle=sty['linestyle'] if sty else '-', zorder=3)
    D.cat_axis(ax, orient, range(len(cats)), [D.txt(labels, c) for c in cats], (-0.6, len(cats) - 0.4))
    D.value_axis(ax, orient, ylabel if ylabel is not None else D.txt(labels, k), zero=(kind == 'bar'),
                 lo=min(lows), hi=max(tops.values()), log=log)
    # ---- the numbers at the marks
    label_share = 0.0                                    # share of the value axis that one label takes up
    if value_labels:
        size = D.fs(-1.5)
        longest = max(D.text_size(t, size)[0] for _, _, t in value_labels)
        across, along = D.axes_width_pt(ax), D.axes_points(ax)[1]
        if V:
            turned = longest > 0.95 * across * slot / (len(cats) + 0.2)      # wider than its mark: write it upwards
            label_share = ((longest if turned else size) + 3.5) / along
        else:
            turned = False
            label_share = (longest + 5.0) / across
        for p, top, text in value_labels:
            a, b = XY(p, top)
            ax.annotate(text, xy=(a, b), xytext=(0, 1.6) if V else (2.2, 0), textcoords='offset points',
                        ha='center' if V else 'left', va='bottom' if V else 'center', rotation=90 if turned else 0,
                        fontsize=size, zorder=4)
        if not log and label_share < 0.8:                # make room: the labels must end inside the frame
            get, set_ = (ax.get_ylim, ax.set_ylim) if V else (ax.get_xlim, ax.set_xlim)
            lo_ax, hi_ax = get()
            need = (max(top for _, top, _ in value_labels) - label_share * lo_ax) / (1.0 - label_share)
            if need > hi_ax:
                set_(lo_ax, need)
    # ---- significance brackets
    cmp_ = None
    drew_brackets = False
    if sig not in (None, False):
        if not V:
            warnings.warn('significance brackets are drawn for vertical plots only', stacklevel=3)
        else:
            cmp_ = _resolve_sig(sig, R, k, groups, x, methods)
            lo_ax, hi_ax = ax.get_ylim()
            unit = 0.036 * (hi_ax - lo_ax)
            pairs = []
            for r in cmp_:
                if not r['sig'] or ('metric' in r and r['metric'] != k):
                    continue
                g = r.get('group', groups[0] if groups else '')
                if single:
                    if r['a'] not in cats or r['b'] not in cats:
                        continue
                    pa, pb = pos_of.get((cats.index(r['a']), 0)), pos_of.get((cats.index(r['b']), 0))
                elif hue == 'method' and g in cats and r['a'] in series and r['b'] in series:
                    ci = cats.index(g)
                    pa, pb = pos_of.get((ci, series.index(r['a']))), pos_of.get((ci, series.index(r['b'])))
                else:
                    continue
                if pa is not None and pb is not None:
                    pairs.append((pa, pb, r['sig']))
            allowance = 1.15 * label_share * (hi_ax - lo_ax)             # the brackets start above the numbers
            top = D.brackets(ax, pairs, dict((p, t + allowance) for p, t in tops.items()), unit)
            if top is not None:
                ax.set_ylim(lo_ax, max(hi_ax, top + 0.4 * unit))
                drew_brackets = True
    # ---- legend
    handles, texts = [], []
    if not single and S > 1:
        for sname in series:
            handles.append(D.patch_handle(st[sname]) if kind in ('bar', 'box', 'violin') else D.marker_handle(st[sname]))
            texts.append(D.txt(labels, sname))
        D.legend(ax, handles, texts, 'top' if legend == 'auto' else legend)
    # ---- caption
    runs = D.runs_text(ns)
    if kind in ('bar', 'dot'):
        cap_text = '%s show the %s over %s' % ('Bars' if kind == 'bar' else 'Markers', center, runs)
        if any_error:
            cap_text += '; error bars show ' + D.error_text(error, level)
        if any_points:
            cap_text += '; small dots are the individual runs'
    elif kind == 'box':
        cap_text = ('Boxes span the quartiles of %s with the median as a line; whiskers reach the furthest run within 1.5 '
                    'interquartile ranges' % runs)
        cap_text += '; dots are the individual runs' if any_points else '; open dots are runs beyond the whiskers'
    elif kind == 'violin':
        cap_text = ('Violins show a Gaussian kernel density estimate (Scott bandwidth) of %s, cut at the extreme runs; '
                    'the thick bar is the interquartile range and the white dot the median' % runs)
    else:
        cap_text = 'Each dot is one run (%s per category); the black line marks the %s' % (runs, center)
    cap_text += '.'
    if drew_brackets:
        marks = ', '.join('%s p<%g' % (s, a) for s, a in zip(('*', '**', '***'), cmp_.alpha))
        cap_text += ' Brackets: %s (%s).' % (cmp_.describe(), marks)
    return D.store(ax, kind, cap_text, handles, texts)


def bar(results, metric=None, group=None, x=None, error='std', points='auto', values=False, sig=None, highlight=None,
        colors=None, labels=None, hue='method', orient='v', sort=False, ax=None, legend='auto', width=None, aspect=None,
        level=0.95, fmt=None, ylabel=None, center='mean'):
    """Bar chart of the mean of each method (per group), anchored at zero.

    Use bars for quantities where zero is meaningful and the differences are a visible share of the values;
    when all values sit far from zero (accuracies of 71-73 %), :func:`dot` shows the differences honestly
    with a zoomed axis.

    Parameters
    ----------
    results : anything :func:`expost.load` accepts.
    metric, group, x : which metric (default the first), which group(s) (default all) and, for results with
        an x role, at which x (default the last).
    error : ``"std"``, ``"sem"``, ``"ci"`` (t interval at ``level``), ``"minmax"`` or ``None``.
    points : overlay the individual runs: ``"auto"`` (when there are 2-12 per bar), ``True`` or ``False``.
    values : print the mean above each bar (``fmt`` is a printf format such as ``"%.1f"``).
    sig : significance brackets: ``True`` (your method against each other one, else the first method as the
        reference), a dict of :func:`expost.compare` arguments (``{"reference": "Baseline"}``) or a ready
        ``Comparison``. Only pairs that are significant after correction get a bracket.
    highlight : label(s) to emphasise; the others turn grey. ``"auto"`` picks your own method.
    colors, labels : ``{label: colour}`` overrides and ``{label: display text}`` replacements.
    hue : with several groups, ``"method"`` clusters the methods within each group (default) and ``"group"``
        the groups within each method.
    orient : ``"v"``, ``"h"`` or ``"auto"`` (horizontal for long or many labels).
    sort : order the methods from best to worst (single group only).
    legend : ``"auto"``, ``"top"``, ``"best"``, ``"right"``, a matplotlib location or ``False``.
    width, aspect : figure width (``"single"``, ``"double"``, ``"88mm"`` ...) and height/width when a new
        figure is made.
    center : ``"mean"`` or ``"median"``.
    """
    return _catplot('bar', results, metric, group, x, error, points, values, sig, highlight, colors, labels, hue, orient,
                    sort, ax, legend, width, aspect, level, fmt, ylabel, center)


def dot(results, metric=None, group=None, x=None, error='std', points='auto', values=False, sig=None, highlight=None,
        colors=None, labels=None, hue='method', orient='auto', sort=False, connect=False, ax=None, legend='auto', width=None,
        aspect=None, level=0.95, fmt=None, ylabel=None, center='mean', log=False):
    """Dot plot: a marker at the mean with an error bar, and the individual runs beside it.

    The right choice for a handful of seeds, and whenever the values are far from zero: position, unlike bar
    length, stays truthful on a zoomed axis. ``connect=True`` joins the means of each series across the
    categories (for ordered categories). Other arguments as in :func:`bar`.
    """
    return _catplot('dot', results, metric, group, x, error, points, values, sig, highlight, colors, labels, hue, orient,
                    sort, ax, legend, width, aspect, level, fmt, ylabel, center, connect, log)


def box(results, metric=None, group=None, x=None, points='auto', sig=None, highlight=None, colors=None, labels=None,
        hue='method', orient='v', sort=False, ax=None, legend='auto', width=None, aspect=None, ylabel=None, log=False):
    """Box plot: quartiles, median and whiskers (1.5 interquartile ranges). Meant for about ten runs or more per
    box; with fewer, :func:`dot` or :func:`strip` shows what there is without inventing quartiles."""
    return _catplot('box', results, metric, group, x, None, points, False, sig, highlight, colors, labels, hue, orient, sort,
                    ax, legend, width, aspect, 0.95, None, ylabel, 'median', False, log)


def violin(results, metric=None, group=None, x=None, sig=None, highlight=None, colors=None, labels=None, hue='method',
           orient='v', sort=False, ax=None, legend='auto', width=None, aspect=None, ylabel=None, log=False):
    """Violin plot: a kernel density estimate per category with the median and quartiles inside. Needs a few
    dozen runs per violin to mean anything; cells with fewer than four runs are drawn as dots."""
    return _catplot('violin', results, metric, group, x, None, False, False, sig, highlight, colors, labels, hue, orient,
                    sort, ax, legend, width, aspect, 0.95, None, ylabel, 'median', False, log)


def strip(results, metric=None, group=None, x=None, sig=None, highlight=None, colors=None, labels=None, hue='method',
          orient='v', sort=False, ax=None, legend='auto', width=None, aspect=None, ylabel=None, center='mean', log=False):
    """Strip plot: every run as a dot (similar values side by side), with a line at the mean."""
    return _catplot('strip', results, metric, group, x, None, False, False, sig, highlight, colors, labels, hue, orient, sort,
                    ax, legend, width, aspect, 0.95, None, ylabel, center, False, log)


# ====================================================================================== lines
def _run_matrix(R, m, g, k, xs):
    """Runs x settings matrix of one method (NaN where a run is missing), and whether rows are real runs."""
    cells = []
    for xv in xs:
        if not R.has_raw(m, g, k, xv):
            return None, False
        cells.append(R.cell(m, g, k, xv))
    if R.has_seed and all(len(set(s)) == len(s) for _, s in cells):
        seeds = []
        for _, s in cells:
            for e in s:
                if e not in seeds:
                    seeds.append(e)
        mat = np.full((len(seeds), len(xs)), np.nan)
        for j, (v, s) in enumerate(cells):
            for val, e in zip(v, s):
                mat[seeds.index(e), j] = val
        return mat, True
    mat = np.full((max(len(v) for v, _ in cells), len(xs)), np.nan)
    for j, (v, _) in enumerate(cells):
        mat[:len(v), j] = v
    return mat, False


def _column_stats(mat, error, level, center):
    n = (~np.isnan(mat)).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        c = np.nanmedian(mat, axis=0) if center == 'median' else np.nanmean(mat, axis=0)
        sd = np.nanstd(mat, axis=0, ddof=1)
        lo = np.full(mat.shape[1], np.nan)
        hi = np.full(mat.shape[1], np.nan)
        if error == 'std':
            lo, hi = c - sd, c + sd
        elif error == 'sem':
            lo, hi = c - sd / np.sqrt(n), c + sd / np.sqrt(n)
        elif error == 'ci':
            h = np.array([_dist.t_ppf(0.5 + 0.5 * level, k - 1) if k >= 2 else np.nan for k in n]) * sd / np.sqrt(n)
            lo, hi = c - h, c + h
        elif error == 'minmax':
            lo, hi = np.nanmin(mat, axis=0), np.nanmax(mat, axis=0)
        elif error == 'iqr':
            lo, hi = np.nanpercentile(mat, 25, axis=0), np.nanpercentile(mat, 75, axis=0)
    lo = np.where(n >= 2, lo, np.nan)
    hi = np.where(n >= 2, hi, np.nan)
    return c, lo, hi, n


def _smooth(mat, window):
    left, right = (window - 1) // 2, window // 2
    out = np.empty_like(mat)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        for j in range(mat.shape[1]):
            out[:, j] = np.nanmean(mat[:, max(0, j - left):j + right + 1], axis=1)
    return out


def _end_labels(ax, ends, labels, logy, styles):
    """Write each name outside the right edge of the frame at the height where its line ends, joined to that
    end by a thin leader in the colour of the line. Names that would collide are moved apart, keeping their
    order, and the block stays within the height of the frame where it fits."""
    from matplotlib.transforms import offset_copy
    f = (lambda v: math.log10(v)) if logy else (lambda v: v)
    lo, hi = sorted(f(v) for v in ax.get_ylim())
    gap = 1.12 * D.fs() / D.axes_points(ax)[1] * (hi - lo)
    items = sorted(((f(y), x, y, m) for x, y, m in ends if np.isfinite(y) and (y > 0 or not logy)), key=lambda t: t[0])
    if not items:
        return
    ys = [t[0] for t in items]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    shift = (sum(ys) - sum(t[0] for t in items)) / len(ys)
    ys = [y - shift for y in ys]
    if ys[-1] - ys[0] + gap <= hi - lo:                  # the block fits: keep it beside the frame
        move = min(0.0, hi - 0.5 * gap - ys[-1]) + max(0.0, lo + 0.5 * gap - ys[0])
        ys = [y + move for y in ys]
    beside = offset_copy(ax.get_yaxis_transform(), fig=ax.figure, x=9.0, y=0.0, units='points')
    for y, (_, x_end, y_end, m) in zip(ys, items):
        ax.annotate(D.txt(labels, m), xy=(x_end, y_end), xycoords='data', xytext=(1.0, 10 ** y if logy else y),
                    textcoords=beside, ha='left', va='center', annotation_clip=False,
                    fontweight='bold' if _is_ours(m) else 'normal',
                    arrowprops=dict(arrowstyle='-', color=styles[m]['color'], linewidth=D.thin(1.5), shrinkA=1.5,
                                    shrinkB=0.5, relpos=(0.0, 0.5)))


def line(results, metric=None, group=None, error='std', band='auto', markers='auto', runs=False, smooth=None,
         highlight=None, colors=None, labels=None, ax=None, legend='auto', end_labels=False, logx=False, logy=False,
         width=None, aspect=None, level=0.95, xlabel=None, ylabel=None, center='mean'):
    """Line plot of a metric against the x role (training step, budget, noise level ...), one line per method.

    The spread over runs is a shaded band (many x values) or error bars (few); choose with ``band``.
    ``runs=True`` adds each run as a thin line. ``smooth=w`` applies a moving average over ``w`` points to
    every run before averaging (say so in the caption; the recorded caption does). ``end_labels=True`` writes
    the names beside the right ends of the lines, each joined to its line by a leader in the line's colour,
    instead of a legend. Results with several groups need
    ``group=...`` or :func:`facet`. Other arguments as in :func:`bar`.
    """
    D.check_error(error)
    R = D.as_results(results)
    if not R.has_x:
        raise ValueError('line() needs an x role: load(..., x="step"), or Results.from_curves(...)')
    k = R._metric(metric)
    if group is None and len(R.groups) > 1:
        raise ValueError('several groups (%s): pass group=..., or use facet(results, "line") for one panel per group'
                         % ', '.join(R.groups))
    g = R._group(group)
    xs_all = R.xs
    methods = [m for m in R.methods if any(D.has(R, k, g, m, xv) for xv in xs_all)]
    if not methods:
        raise ValueError('nothing to plot for metric %r' % k)
    st = style_for(methods, highlight, colors)
    ax = D.get_ax(ax, width, aspect)
    xpos = dict((xv, float(xv) if R.x_numeric else float(i)) for i, xv in enumerate(xs_all))
    use_band = (len(xs_all) > 8) if band == 'auto' else bool(band)
    use_markers = (len(xs_all) <= 15) if markers == 'auto' else bool(markers)
    cap = mpl.rcParams['errorbar.capsize']
    ns, ends, handles, texts = [], [], [], []
    drew_runs = drew_error = False
    for m in methods:
        xs = [xv for xv in xs_all if D.has(R, k, g, m, xv)]
        px = np.array([xpos[xv] for xv in xs])
        mat, real_runs = _run_matrix(R, m, g, k, xs)
        if mat is not None:
            if smooth and smooth > 1 and real_runs:
                mat = _smooth(mat, int(smooth))
            c, lo, hi, n = _column_stats(mat, error, level, center)
            if smooth and smooth > 1 and not real_runs:
                c = _smooth(c[None, :], int(smooth))[0]
        else:
            cs = [D.cell_stats(R, m, g, k, xv, error, level, center) for xv in xs]
            c, lo, hi, n = (np.array([s[i] for s in cs], dtype=float) for i in range(4))
        ns.extend(int(v) for v in n)
        sty = st[m]
        z = sty['zorder']
        if runs and mat is not None and real_runs:
            for row in mat:
                ax.plot(px, row, color=sty['color'], linewidth=D.thin(), alpha=0.45, zorder=z - 0.6)
            drew_runs = True
        ok = ~np.isnan(lo)
        if error and ok.any():
            drew_error = True
            if use_band:
                ax.fill_between(px[ok], lo[ok], hi[ok], color=sty['color'], alpha=0.18, linewidth=0, zorder=z - 0.8)
            else:
                ax.errorbar(px[ok], c[ok], yerr=[c[ok] - lo[ok], hi[ok] - c[ok]], fmt='none', ecolor=sty['color'],
                            elinewidth=D.thin(1.25), capsize=cap, capthick=D.thin(1.25), zorder=z - 0.2)
        ax.plot(px, c, color=sty['color'], linestyle=sty['linestyle'], linewidth=D.lw(sty['lw']),
                marker=sty['marker'] if use_markers else None, markersize=D.ms(sty['ms']), markeredgecolor='black',
                markeredgewidth=D.thin(0.75), zorder=z)
        handles.append(D.line_handle(sty, use_markers))
        texts.append(D.txt(labels, m))
        ends.append((px[-1], c[-1], m))
    if not R.x_numeric:
        ax.set_xticks(list(range(len(xs_all))))
        ax.set_xticklabels([D.txt(labels, xv) for xv in xs_all])
    if logx:
        D.log_axis(ax, 'x')
    if logy:
        D.log_axis(ax, 'y')
    ax.set_xlabel(xlabel if xlabel is not None else D.txt(labels, R.names.get('x', 'x')))
    ax.set_ylabel(ylabel if ylabel is not None else D.txt(labels, k))
    if end_labels:
        _end_labels(ax, ends, labels, logy, st)
    elif len(methods) > 1:
        D.legend(ax, handles, texts, 'best' if legend == 'auto' else legend)
    cap_text = 'Lines show the %s over %s' % (center, D.runs_text(ns))
    if drew_error:
        cap_text += '; %s show %s' % ('shaded bands' if use_band else 'error bars', D.error_text(error, level))
    if drew_runs:
        cap_text += '; thin lines are the individual runs'
    cap_text += '.'
    if smooth and smooth > 1:
        cap_text += ' Curves are smoothed with a moving average over %d points.' % int(smooth)
    return D.store(ax, 'line', cap_text, handles, texts)


# ====================================================================================== distributions
def _samples(results, metric, group, x):
    R = D.as_results(results)
    k = R._metric(metric)
    if group is None and len(R.groups) > 1:
        raise ValueError('several groups (%s): pass group=..., or use facet()' % ', '.join(R.groups))
    g = R._group(group)
    xv = R._xval(x)
    methods = [m for m in R.methods if R.has_raw(m, g, k, xv)]
    if not methods:
        raise ValueError('no individual runs to plot for metric %r' % k)
    return R, k, methods, dict((m, R.values(m, g, k, xv)) for m in methods)


def hist(results, metric=None, group=None, x=None, bins='auto', density=False, highlight=None, colors=None, labels=None,
         ax=None, legend='auto', width=None, aspect=None, xlabel=None):
    """Histogram of the runs of each method, on common bins. With more than two or three methods the
    overlapping bars become hard to read; :func:`ecdf` stays legible."""
    R, k, methods, data = _samples(results, metric, group, x)
    st = style_for(methods, highlight, colors)
    ax = D.get_ax(ax, width, aspect)
    edges = np.histogram_bin_edges(np.concatenate(list(data.values())), bins=bins)
    handles, texts = [], []
    for m in methods:
        counts, _ = np.histogram(data[m], bins=edges, density=density)
        sty = st[m]
        ax.stairs(counts, edges, fill=True, color=sty['color'], alpha=0.22, linewidth=0, zorder=sty['zorder'] - 0.5)
        ax.stairs(counts, edges, color=sty['color'], linewidth=D.lw(sty['lw']), zorder=sty['zorder'])
        handles.append(D.patch_handle(sty))
        texts.append(D.txt(labels, m))
    ax.set_ylim(bottom=0)
    if not density:
        D.count_axis(ax, 'y')
    ax.set_xlabel(xlabel if xlabel is not None else D.txt(labels, k))
    ax.set_ylabel('Density' if density else 'Number of runs')
    if len(methods) > 1:
        D.legend(ax, handles, texts, 'best' if legend == 'auto' else legend)
    cap_text = 'Histogram of %s per method on %d common bins.' % (D.runs_text([len(v) for v in data.values()]), len(edges) - 1)
    return D.store(ax, 'hist', cap_text, handles, texts)


def ecdf(results, metric=None, group=None, x=None, highlight=None, colors=None, labels=None, ax=None, legend='auto',
         width=None, aspect=None, xlabel=None):
    """Empirical cumulative distribution of the runs of each method: no bins, no smoothing, every run visible
    as a step. A curve further to the left has smaller values."""
    R, k, methods, data = _samples(results, metric, group, x)
    st = style_for(methods, highlight, colors)
    ax = D.get_ax(ax, width, aspect)
    handles, texts = [], []
    for m in methods:
        v = np.sort(data[m])
        sty = st[m]
        ax.step(np.concatenate([[v[0]], v]), np.concatenate([[0.0], np.arange(1, v.size + 1) / float(v.size)]),
                where='post', color=sty['color'], linestyle=sty['linestyle'], linewidth=D.lw(sty['lw']), zorder=sty['zorder'])
        handles.append(D.line_handle(sty, marker=False))
        texts.append(D.txt(labels, m))
    ax.set_ylim(0, 1)
    ax.set_xlabel(xlabel if xlabel is not None else D.txt(labels, k))
    ax.set_ylabel('Cumulative share of runs')
    if len(methods) > 1:
        D.legend(ax, handles, texts, 'best' if legend == 'auto' else legend)
    cap_text = 'Empirical cumulative distribution of %s per method.' % D.runs_text([len(v) for v in data.values()])
    return D.store(ax, 'ecdf', cap_text, handles, texts)


# ====================================================================================== two metrics
def _emptiest_corner(ax, xs, ys, logx, logy):
    fx = np.log10(xs) if logx else np.asarray(xs, dtype=float)
    fy = np.log10(ys) if logy else np.asarray(ys, dtype=float)
    x0, x1 = (np.log10(ax.get_xlim()) if logx else ax.get_xlim())
    y0, y1 = (np.log10(ax.get_ylim()) if logy else ax.get_ylim())
    u = (fx - x0) / (x1 - x0) if x1 != x0 else np.zeros_like(fx)
    v = (fy - y0) / (y1 - y0) if y1 != y0 else np.zeros_like(fy)
    best, where = None, None
    for name, (cx, cy) in (('upper left', (0, 1)), ('lower right', (1, 0)), ('upper right', (1, 1)), ('lower left', (0, 0))):
        count = int(np.sum((np.abs(u - cx) < 0.45) & (np.abs(v - cy) < 0.2)))
        if best is None or count < best:
            best, where = count, (cx, cy)
    return where


def scatter(results=None, x=None, y=None, group=None, level='run', hue='method', corr=None, fit=False, identity=False,
            error='std', highlight=None, colors=None, labels=None, ax=None, legend='auto', logx=False, logy=False,
            width=None, aspect=None, xlabel=None, ylabel=None, alpha=None):
    """Scatter plot of one metric against another.

    With results: ``x`` and ``y`` name two metrics; ``level="run"`` plots every run (paired by seed) and
    ``level="cell"`` one marker per method and group with error bars. Without results, ``x`` and ``y`` are
    two sequences of numbers.

    ``corr`` (``"pearson"``, ``"spearman"`` or ``"kendall"``) writes the coefficient, its confidence interval
    and p-value in the emptiest corner; it is computed over all plotted points, so mixing groups with
    different levels can create a correlation that no single group has. ``fit=True`` adds a least-squares
    line, ``identity=True`` the line y = x. ``hue`` colours by ``"method"``, ``"group"`` or nothing (``None``).
    """
    series = {}
    order = []

    def add(key, px, py, ex=None, ey=None):
        if key not in series:
            series[key] = {'x': [], 'y': [], 'ex': [], 'ey': []}
            order.append(key)
        s = series[key]
        s['x'].extend(np.atleast_1d(px).tolist())
        s['y'].extend(np.atleast_1d(py).tolist())
        if ex is not None:
            s['ex'].append(ex)
            s['ey'].append(ey)

    ns = []
    if results is None:
        ax_, ay_ = np.asarray(x, dtype=float).ravel(), np.asarray(y, dtype=float).ravel()
        if ax_.size != ay_.size:
            raise ValueError('x and y must have the same length')
        keep = ~(np.isnan(ax_) | np.isnan(ay_))
        add('', ax_[keep], ay_[keep])
        hue = None
        xname, yname = '', ''
    else:
        D.check_error(error)
        R = D.as_results(results)
        if x is None or y is None:
            raise ValueError('scatter() needs two metrics: x="..." and y="..." (available: %s)' % ', '.join(R.metrics))
        kx, ky = R._metric(x), R._metric(y)
        xname, yname = D.txt(labels, kx), D.txt(labels, ky)
        groups = R.groups if group is None else [R._group(g) for g in ([group] if isinstance(group, str) else list(group))]
        xv = R._xval(None)
        if level not in ('run', 'cell'):
            raise ValueError("level must be 'run' or 'cell'")
        for g in groups:
            for m in R.methods:
                key = m if hue == 'method' else (g if hue == 'group' else '')
                if level == 'cell':
                    if not (D.has(R, kx, g, m, xv) and D.has(R, ky, g, m, xv)):
                        continue
                    cx, lox, hix, n1, _ = D.cell_stats(R, m, g, kx, xv, error)
                    cy, loy, hiy, n2, _ = D.cell_stats(R, m, g, ky, xv, error)
                    add(key, [cx], [cy], (cx - lox, hix - cx), (cy - loy, hiy - cy))
                    ns.append(min(n1, n2))
                else:
                    if not (R.has_raw(m, g, kx, xv) and R.has_raw(m, g, ky, xv)):
                        continue
                    (vx, sx), (vy, sy) = R.cell(m, g, kx, xv), R.cell(m, g, ky, xv)
                    if R.has_seed and len(set(sx)) == len(sx) and len(set(sy)) == len(sy):
                        common = [s for s in sx if s in set(sy)]
                        vx = np.array([vx[sx.index(s)] for s in common])
                        vy = np.array([vy[sy.index(s)] for s in common])
                    elif len(vx) != len(vy):
                        warnings.warn('cannot pair the runs of %r in %r (no seeds, different counts); skipped' % (m, g),
                                      stacklevel=2)
                        continue
                    add(key, vx, vy)
                    ns.append(len(vx))
        if not order:
            raise ValueError('no points to plot: the two metrics share no cells')
    ax = D.get_ax(ax, width, aspect if aspect is not None else 0.78)
    keys = [k_ for k_ in order if k_ != '']
    st = style_for(keys, highlight, colors) if keys else {}
    total = sum(len(s['x']) for s in series.values())
    if alpha is None:
        alpha = 1.0 if total <= 80 else 0.7
    handles, texts = [], []
    for key in order:
        s = series[key]
        sty = st.get(key, {'color': NEUTRALS['slate'], 'marker': 'o', 'ms': 1.0, 'zorder': 2.5, 'lw': 1.0, 'linestyle': '-'})
        if s['ex']:
            ex, ey = np.array(s['ex']).T, np.array(s['ey']).T
            if not np.isnan(ex).all():
                ax.errorbar(s['x'], s['y'], xerr=np.nan_to_num(ex), yerr=np.nan_to_num(ey), fmt='none', ecolor=D.INK,
                            elinewidth=D.thin(), capsize=0, zorder=sty['zorder'] - 0.3)
        ax.plot(s['x'], s['y'], linestyle='none', marker=sty['marker'], color=sty['color'], markersize=D.ms(sty['ms']),
                markeredgecolor='black', markeredgewidth=D.thin(0.6), alpha=alpha, zorder=sty['zorder'])
        if key != '':
            handles.append(D.marker_handle(sty))
            texts.append(D.txt(labels, key))
    X = np.concatenate([np.asarray(series[k_]['x'], dtype=float) for k_ in order])
    Y = np.concatenate([np.asarray(series[k_]['y'], dtype=float) for k_ in order])
    if logx:
        D.log_axis(ax, 'x')
    if logy:
        D.log_axis(ax, 'y')
    cap_text = ('Each marker is one %s' % ('run' if level == 'run' or results is None else 'method and group (mean over %s; '
                                           'error bars: %s)' % (D.runs_text(ns), D.error_text(error, 0.95) if error else 'none')))
    if identity:
        lo = min(ax.get_xlim()[0], ax.get_ylim()[0])
        hi = max(ax.get_xlim()[1], ax.get_ylim()[1])
        ax.plot([lo, hi], [lo, hi], color=NEUTRALS['slate'], linewidth=D.thin(1.5), linestyle=_DASH, zorder=1.6)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        cap_text += '; the dashed line is y = x'
    if fit and X.size >= 3 and not (logx or logy):
        slope, icpt = np.polyfit(X, Y, 1)
        xs_ = np.array([X.min(), X.max()])
        ax.plot(xs_, slope * xs_ + icpt, color=D.INK, linewidth=D.lw(0.9), zorder=2.2)
        cap_text += '; the line is a least-squares fit (slope %.3g)' % slope
    elif fit:
        warnings.warn('fit=True needs at least three points and linear axes; no line drawn', stacklevel=2)
    cap_text += '.'
    if corr:
        res = _st.corr(X, Y, method=corr)
        sym = {'pearson': 'r', 'spearman': 'ρ', 'kendall': 'τ'}[corr]
        text = '%s = %.2f' % (sym, res.r)
        if not math.isnan(res.ci[0]):
            text += ' [%.2f, %.2f]' % (res.ci[0], res.ci[1])
        text += '\np = %s, n = %d' % (format_p(res.pvalue), res.n)
        cx, cy = _emptiest_corner(ax, X, Y, logx, logy)
        ax.annotate(text, xy=(cx, cy), xycoords='axes fraction', xytext=(5 if cx == 0 else -5, -5 if cy == 1 else 5),
                    textcoords='offset points', ha='left' if cx == 0 else 'right', va='top' if cy == 1 else 'bottom',
                    linespacing=1.25)
        name = {'pearson': 'Pearson', 'spearman': 'Spearman', 'kendall': 'Kendall'}[corr]
        cap_text += ' %s correlation %s over the %d plotted points.' % (name, text.split('\n')[0], res.n)
    ax.set_xlabel(xlabel if xlabel is not None else xname)
    ax.set_ylabel(ylabel if ylabel is not None else yname)
    if len(handles) > 1:
        D.legend(ax, handles, texts, 'best' if legend == 'auto' else legend)
    return D.store(ax, 'scatter', cap_text, handles, texts)


def tradeoff(results, x, y, group=None, error='std', pareto=True, annotate=True, hint=True, highlight=None, colors=None,
             labels=None, ax=None, legend='auto', logx=False, logy=False, width=None, aspect=None, level=0.95, xlabel=None,
             ylabel=None):
    """Trade-off plot: one marker per method on two metrics (accuracy against cost, rare against normal error).

    The dashed staircase is the Pareto front: the methods that no other method beats on both axes at once.
    It needs to know which way is better for both metrics (``load(..., higher_is_better={...})``).
    ``annotate`` writes the method names next to the markers, on the side where they cover the least (with
    ``annotate=False`` a legend names them instead); ``hint`` adds a small "better" arrow pointing to the
    ideal corner.
    """
    D.check_error(error)
    R = D.as_results(results)
    kx, ky = R._metric(x), R._metric(y)
    if group is None and len(R.groups) > 1:
        raise ValueError('several groups (%s): pass group=..., or use facet(results, "tradeoff", x=..., y=...)'
                         % ', '.join(R.groups))
    g = R._group(group)
    xv = R._xval(None)
    methods = [m for m in R.methods if D.has(R, kx, g, m, xv) and D.has(R, ky, g, m, xv)]
    if not methods:
        raise ValueError('no method has both %r and %r' % (kx, ky))
    st = style_for(methods, highlight, colors)
    ax = D.get_ax(ax, width, aspect if aspect is not None else 0.78)
    pts, ns = {}, []
    for m in methods:
        cx, lox, hix, n1, _ = D.cell_stats(R, m, g, kx, xv, error, level)
        cy, loy, hiy, n2, _ = D.cell_stats(R, m, g, ky, xv, error, level)
        pts[m] = (cx, cy)
        ns.append(min(n1, n2))
        sty = st[m]
        ex = None if math.isnan(lox) else [[cx - lox], [hix - cx]]
        ey = None if math.isnan(loy) else [[cy - loy], [hiy - cy]]
        if ex is not None or ey is not None:
            ax.errorbar([cx], [cy], xerr=ex, yerr=ey, fmt='none', ecolor=D.INK, elinewidth=D.thin(), capsize=0,
                        zorder=sty['zorder'] - 0.3)
        ax.plot([cx], [cy], linestyle='none', marker=sty['marker'], color=sty['color'], markersize=D.ms(sty['ms'] * 1.25),
                markeredgecolor='black', markeredgewidth=D.thin(0.75), zorder=sty['zorder'])
    if logx:
        D.log_axis(ax, 'x')
    if logy:
        D.log_axis(ax, 'y')
    ax.margins(0.14)
    hx, hy = R.direction(kx), R.direction(ky)
    front = []
    if pareto:
        if hx is None or hy is None:
            warnings.warn('no Pareto front: say which way is better for %s with higher_is_better={...}'
                          % ' and '.join(repr(k_) for k_, h in ((kx, hx), (ky, hy)) if h is None), stacklevel=2)
        else:
            sx, sy = (1.0 if hx else -1.0), (1.0 if hy else -1.0)
            val = dict((m, (sx * pts[m][0], sy * pts[m][1])) for m in methods)
            for m in methods:
                if not any(o != m and val[o][0] >= val[m][0] and val[o][1] >= val[m][1] and val[o] != val[m]
                           for o in methods):
                    front.append(m)
            front.sort(key=lambda m: pts[m][0])
            if len(front) > 1:
                ax.plot([pts[m][0] for m in front], [pts[m][1] for m in front], color=NEUTRALS['slate'],
                        linewidth=D.thin(1.75), linestyle=_DASH, drawstyle='steps-pre' if hx else 'steps-post', zorder=1.8)
    show_hint = bool(hint) and hx is not None and hy is not None
    handles = [D.marker_handle(st[m]) for m in methods]
    texts = [D.txt(labels, m) for m in methods]
    if annotate:
        stairs = []
        for a, b in zip(front[:-1], front[1:]):
            corner = (pts[b][0], pts[a][1]) if not hx else (pts[a][0], pts[b][1])
            for p, q in ((pts[a], corner), (corner, pts[b])):
                stairs.extend((p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f) for f in np.linspace(0.0, 1.0, 9))
        if logx or logy:
            stairs = []                                   # straight in data units only on linear axes
        corner_box = []
        if show_hint:
            corner_box = [(0.0 if not hx else 0.78, 0.0 if not hy else 0.78, 0.22 if not hx else 1.0, 0.22 if not hy else 1.0)]
        order = sorted(range(len(methods)), key=lambda i: (not _is_ours(methods[i]), i))
        spots = D.place_labels(ax, [pts[methods[i]] for i in order], [texts[i] for i in order],
                               bold=[_is_ours(methods[i]) for i in order], obstacles=stairs, avoid=corner_box, logx=logx,
                               logy=logy)
        for i, (dx, dy, ha, va) in zip(order, spots):
            ax.annotate(texts[i], xy=pts[methods[i]], xytext=(dx, dy), textcoords='offset points', ha=ha, va=va,
                        fontweight='bold' if _is_ours(methods[i]) else 'normal', zorder=4)
    elif legend not in (None, False) and len(methods) > 1:
        D.legend(ax, handles, texts, 'best' if legend == 'auto' else legend)
    if show_hint:
        tip = (0.955 if hx else 0.045, 0.955 if hy else 0.045)
        tail = (0.84 if hx else 0.16, 0.84 if hy else 0.16)
        ax.annotate('better', xy=tip, xytext=tail, xycoords='axes fraction', textcoords='axes fraction', ha='center',
                    va='center', fontsize=D.fs(-1), color='#555555',
                    arrowprops=dict(arrowstyle='->', color='#555555', linewidth=D.thin(1.5), shrinkA=5, shrinkB=0,
                                    mutation_scale=5))
    ax.set_xlabel(xlabel if xlabel is not None else D.txt(labels, kx))
    ax.set_ylabel(ylabel if ylabel is not None else D.txt(labels, ky))
    cap_text = 'Each marker is one method (mean over %s' % D.runs_text(ns)
    cap_text += '; error bars: %s in both directions).' % D.error_text(error, level) if error else ').'
    if len(front) > 1:
        cap_text += ' The dashed line is the Pareto front: no method on it is beaten on both axes at once.'
    return D.store(ax, 'tradeoff', cap_text, handles, texts)


# ====================================================================================== matrices
def _is_matrix(obj):
    if isinstance(obj, np.ndarray):
        return obj.ndim == 2
    return (isinstance(obj, (list, tuple)) and len(obj) > 0 and
            all(isinstance(r, (list, tuple, np.ndarray)) and len(r) and not isinstance(r[0], dict) for r in obj))


def heatmap(results, metric=None, cols='auto', x=None, stat='mean', relative_to=None, annotate='auto', fmt=None,
            cmap=None, center=None, vmin=None, vmax=None, cbar=True, cbar_label=None, labels=None, row_labels=None,
            col_labels=None, ax=None, width=None, height=None):
    """Heat map: a table whose cells are coloured by value.

    With results, rows are methods and columns are groups (``cols="group"``) or x values (``cols="x"``);
    ``relative_to="Baseline"`` shows differences to that method on a diverging scale centred at zero. A plain
    two-dimensional array also works (give ``row_labels`` and ``col_labels``).

    Magnitudes use one hue from light to dark (``cmap`` is a hue name such as ``"blue"``, a colour, or a
    matplotlib colour map name); signed values use two hues around a neutral grey (``center=0``). The
    numbers are printed in the cells because colour alone is read to one significant digit at best. To make
    them fit, the figure takes the full text width when one column is too narrow (unless ``width`` is given)
    and the digits shrink, down to 4.5 pt; if they still do not fit, ``annotate="auto"`` leaves them out
    (the caption then says "cell colour" only) while ``annotate=True`` prints them regardless.
    """
    if _is_matrix(results):
        mat = np.asarray(results, dtype=float)
        rows = list(row_labels) if row_labels is not None else [str(i + 1) for i in range(mat.shape[0])]
        colnames = list(col_labels) if col_labels is not None else [str(j + 1) for j in range(mat.shape[1])]
        what = cbar_label or ''
        cap_text = 'Cell colour and number: %s.' % (what or 'the value')
    else:
        R = D.as_results(results)
        k = R._metric(metric)
        if cols == 'auto':
            cols = 'group' if (len(R.groups) > 1 or not R.has_x) else 'x'
        if cols == 'group':
            mat, rows, colnames = R.matrix(k, x, stat)
        elif cols == 'x':
            if not R.has_x:
                raise ValueError('cols="x" needs results with an x role')
            g = R._group(None)
            rows, colnames = R.methods, R.xs
            mat = np.full((len(rows), len(colnames)), np.nan)
            for i, m in enumerate(rows):
                for j, xv in enumerate(colnames):
                    if D.has(R, k, g, m, xv):
                        mat[i, j] = getattr(R.stat(m, g, k, xv), stat)
            colnames = ['%g' % c if R.x_numeric else c for c in colnames]
        else:
            raise ValueError("cols must be 'group', 'x' or 'auto'")
        what = D.txt(labels, k)
        ns = R.reps(k)
        cap_text = 'Cell colour and number: %s of %s over %s.' % (stat, what, D.runs_text([ns[0], ns[2]]))
        if relative_to is not None:
            ref = R._method(relative_to)
            i = rows.index(ref)
            mat = mat - mat[i:i + 1, :]
            mat = np.delete(mat, i, axis=0)
            rows = [r for r in rows if r != ref]
            center = 0.0 if center is None else center
            what = 'Δ %s vs %s' % (what, D.txt(labels, ref))
            cap_text = 'Cell colour and number: difference in %s %s from %s (same data set).' % (stat, D.txt(labels, k),
                                                                                             D.txt(labels, ref))
        rows = [D.txt(labels, r) for r in rows]
        colnames = [D.txt(labels, c) for c in colnames]
    finite = mat[np.isfinite(mat)]
    if finite.size == 0:
        raise ValueError('the matrix has no finite values')
    diverging = center is not None
    if cmap is None:
        cmap_obj = diverging_cmap() if diverging else sequential_cmap('blue')
    elif isinstance(cmap, str):
        cmap_obj = sequential_cmap(cmap)
    else:
        cmap_obj = cmap
    if diverging:
        dev = float(np.max(np.abs(finite - center))) or 1.0
        vmin = center - dev if vmin is None else vmin
        vmax = center + dev if vmax is None else vmax
    else:
        vmin = float(finite.min()) if vmin is None else vmin
        vmax = float(finite.max()) if vmax is None else vmax
        if vmin == vmax:
            vmax = vmin + 1.0
    nr, nc = mat.shape
    if annotate not in (True, False, 'auto'):
        raise ValueError("annotate must be True, False or 'auto'")
    f = fmt or D.value_format(finite)
    cell_text = [[(f % v).replace('-', '−') if np.isfinite(v) else '–' for v in row] for row in mat]
    size = D.fs(-0.5)
    longest = max(D.text_size(s, 1.0)[0] for row in cell_text for s in row)        # in ems
    if ax is None:
        t = theme()
        label_in = 0.075 * max(D.text_units(r) for r in rows) * D.fs() / 7.0 + 0.1

        def cell_inches(name):
            return (t.venue.width(name) - label_in - (0.5 if cbar else 0.08)) / nc
        if width is None:                                # one column, unless the numbers need wider cells
            width = 'single'
            if annotate and longest * size + 2.0 > cell_inches('single') * 72.0 and t.venue.double > t.venue.single:
                width = 'double'
        cell_w = max(0.18, cell_inches(width))
        cell_h = min(max(0.17, 0.6 * cell_w), 0.3)
        ax = D.get_ax(None, width, height=height or (cell_h * nr + 0.5))
        cell_pt = cell_inches(width) * 72.0
    else:
        cell_pt = D.axes_width_pt(ax) / nc
    if annotate and longest * size + 2.0 > cell_pt:      # still too wide: smaller digits, down to 4.5 pt
        size = max(4.5, (cell_pt - 2.0) / longest)
        if annotate == 'auto' and longest * size + 1.0 > cell_pt:
            annotate = False                             # they would run into each other: colour alone, and say so
            cap_text = cap_text.replace('Cell colour and number:', 'Cell colour:')
    mesh = ax.pcolormesh(np.arange(nc + 1), np.arange(nr + 1), np.ma.masked_invalid(mat), cmap=cmap_obj, vmin=vmin, vmax=vmax,
                         edgecolors='white', linewidth=D.thin(2.0))
    ax.set_xlim(0, nc)
    ax.set_ylim(nr, 0)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    D.cat_axis(ax, 'v', np.arange(nc) + 0.5, colnames, (0, nc))
    ax.set_yticks(list(np.arange(nr) + 0.5))
    ax.set_yticklabels(rows)
    ax.tick_params(axis='y', length=0)
    if annotate:
        for i in range(nr):
            for j in range(nc):
                v = mat[i, j]
                if not np.isfinite(v):
                    ax.text(j + 0.5, i + 0.5, '–', ha='center', va='center', color=NEUTRALS['slate'], fontsize=size)
                    continue
                rgba = cmap_obj(mesh.norm(v))
                ax.text(j + 0.5, i + 0.5, cell_text[i][j], ha='center', va='center', color=text_color_on(rgba[:3]),
                        fontsize=size)
    if cbar:
        cb = ax.figure.colorbar(mesh, ax=ax, fraction=0.05, pad=0.02, aspect=16)
        cb.outline.set_linewidth(D.thin())
        cb.ax.tick_params(length=mpl.rcParams['ytick.major.size'], width=D.thin())
        cb.set_label(cbar_label if cbar_label is not None else what)
    return D.store(ax, 'heatmap', cap_text)


# ====================================================================================== paired designs
def paired(results, methods=None, group=None, metric=None, x=None, annotate=True, highlight=None, colors=None, labels=None,
           ax=None, width=None, aspect=None, ylabel=None, level=0.95):
    """Paired plot: every seed is a line across the methods, so the reader sees whether the improvement holds
    seed by seed - which is what a paired test measures. Short black bars mark the means.

    With exactly two methods the title states the mean paired difference (second minus first), its confidence
    interval and the paired t-test. Needs runs that share seeds.
    """
    R = D.as_results(results)
    if not R.has_seed:
        raise ValueError('paired() needs runs that share seeds (load the results with a seed column)')
    k = R._metric(metric)
    if group is None and len(R.groups) > 1:
        raise ValueError('several groups (%s): pass group=..., or use facet(results, "paired")' % ', '.join(R.groups))
    g = R._group(group)
    xv = R._xval(x)
    names = [R._method(m) for m in methods] if methods else [m for m in R.methods if R.has_raw(m, g, k, xv)]
    if len(names) < 2:
        raise ValueError('paired() needs at least two methods')
    cells = dict((m, R.cell(m, g, k, xv)) for m in names)
    common = [s for s in cells[names[0]][1] if all(s in cells[m][1] for m in names)]
    if not common:
        raise ValueError('the methods share no seeds')
    mat = np.array([[cells[m][0][cells[m][1].index(s)] for m in names] for s in common], dtype=float)
    st = style_for(names, highlight, colors)
    ax = D.get_ax(ax, width, aspect if aspect is not None else 0.74)
    pos = np.arange(len(names), dtype=float)
    for row in mat:
        ax.plot(pos, row, color=NEUTRALS['slate'], linewidth=D.thin(1.25), alpha=0.9, zorder=2)
    for j, m in enumerate(names):
        sty = st[m]
        ax.plot(np.full(len(common), pos[j]), mat[:, j], linestyle='none', marker=sty['marker'], color=sty['color'],
                markersize=D.ms(sty['ms']), markeredgecolor='black', markeredgewidth=D.thin(0.75), zorder=3)
        mean = float(mat[:, j].mean())
        ax.plot([pos[j] - 0.17, pos[j] + 0.17], [mean, mean], color='black', linewidth=D.lw(1.6), solid_capstyle='butt',
                zorder=3.5)
    D.cat_axis(ax, 'v', pos, [D.txt(labels, m) for m in names], (-0.5, len(names) - 0.5))
    ax.set_ylabel(ylabel if ylabel is not None else D.txt(labels, k))
    cap_text = ('Each grey line is one seed measured under every method (%d seeds); black bars mark the means.' % len(common))
    if annotate and len(names) == 2 and len(common) >= 2:
        res = _st.ttest_paired(mat[:, 1], mat[:, 0], level=level)
        f = D.value_format([res.estimate, res.ci[0], res.ci[1]])
        text = ('Δ = ' + f + ' [' + f + ', ' + f + '],  p = %s') % (res.estimate, res.ci[0], res.ci[1],
                                                                        format_p(res.pvalue))
        ax.set_title(text.replace('-', '−'), fontsize=D.fs())
        cap_text += (' Δ is the mean paired difference (%s minus %s) with its %g%% confidence interval; p from a two-sided '
                     'paired t-test.' % (D.txt(labels, names[1]), D.txt(labels, names[0]), 100 * level))
    return D.store(ax, 'paired', cap_text)


def forest(results, reference=None, target=None, against='all', metric=None, group=None, x=None, test='auto',
           correction='holm', level=0.95, alpha=0.05, sort=False, marks=True, highlight=None, colors=None, labels=None,
           ax=None, width=None, height=None, xlabel=None):
    """Forest plot: the difference of each method to a reference, with its confidence interval.

    Shows what a table of p-values hides: how large each difference is and how well it is known. An interval
    that excludes zero is a difference the data support. Filled markers are significant at ``alpha`` after
    the multiple-comparison correction. Pass ``reference="Baseline"`` (every method minus the baseline) or
    ``target="Ours"`` (your method minus each other one), or a ready ``Comparison``.
    """
    if isinstance(results, Comparison):
        cmp_ = results
    else:
        if reference is None and target is None:
            raise ValueError('forest() needs reference=... (every method against a baseline) or target=... (your method '
                             'against the others)')
        cmp_ = compare(results, reference=reference, target=target, against=against, metric=metric, group=group, x=x,
                       test=test, correction=correction, level=level)
    rows = [r for r in cmp_ if not math.isnan(r['diff'])]
    metrics = []
    for r in rows:
        if r.get('metric') not in metrics:
            metrics.append(r.get('metric'))
    if len(metrics) > 1:
        raise ValueError('the comparison covers several metrics (%s): pass metric=...' % ', '.join(map(str, metrics)))
    if not rows:
        raise ValueError('no differences to plot')
    by_b = cmp_.target is not None                      # "Ours - b": the row is named after b
    name_of = (lambda r: r['b']) if by_b else (lambda r: r['a'])
    names = []
    for r in rows:
        if name_of(r) not in names:
            names.append(name_of(r))
    st = style_for(names, highlight, colors)
    groups = []
    for r in rows:
        if r.get('group') not in groups:
            groups.append(r.get('group'))
    n_lines = len(rows) + (len(groups) if len(groups) > 1 else 0)
    ax = D.get_ax(ax, width, height=height or (0.165 * n_lines + 0.48))
    yticks, ylabels, header_idx = [], [], []
    y = 0
    for g in groups:
        if len(groups) > 1:
            header_idx.append(len(yticks))
            yticks.append(y)
            ylabels.append(D.txt(labels, g))
            y += 1
        block = [r for r in rows if r.get('group') == g]
        if sort:
            block.sort(key=lambda r: r['diff'])
        for r in block:
            sty = st[name_of(r)]
            if not math.isnan(r['ci_low']):
                ax.plot([r['ci_low'], r['ci_high']], [y, y], color=sty['color'], linewidth=D.lw(1.15), solid_capstyle='butt',
                        zorder=2.5)
            significant = bool(r['p_adj'] < alpha)
            ax.plot([r['diff']], [y], linestyle='none', marker=sty['marker'], markersize=D.ms(sty['ms'] * 1.15),
                    color=sty['color'] if significant else 'white', markeredgecolor='black' if significant else sty['color'],
                    markeredgewidth=D.thin(0.75 if significant else 1.75), zorder=3)
            if marks and r['sig']:
                drop = -2.2 if set(r['sig']) <= set('*') else 0      # asterisks sit high in their line: lower them
                ax.annotate(r['sig'], xy=(1.0, y), xycoords=('axes fraction', 'data'), xytext=(3, drop),
                            textcoords='offset points', ha='left', va='center', annotation_clip=False)
            yticks.append(y)
            ylabels.append(D.txt(labels, name_of(r)))
            y += 1
    ax.axvline(0, color='black', linewidth=D.thin(), zorder=1.5)
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels)
    ticklabels = ax.get_yticklabels()
    for i in header_idx:
        ticklabels[i].set_fontstyle('italic')
    ax.set_ylim(y - 0.4, -0.6)
    ax.tick_params(axis='y', length=0)
    ax.grid(False, axis='y')
    mname = D.txt(labels, metrics[0]) if metrics[0] is not None else 'value'
    other = cmp_.target if by_b else cmp_.reference
    better = [r['better'] for r in rows if r['better']]
    direction = ''
    if better:
        r0 = [r for r in rows if r['better']][0]
        lower = (r0['better'] == r0['a']) == (r0['diff'] < 0)
        direction = ' (negative = %s better)' % (D.txt(labels, cmp_.target) if by_b else 'method') if lower else \
                    ' (positive = %s better)' % (D.txt(labels, cmp_.target) if by_b else 'method')
    if xlabel is None:
        if by_b:
            xlabel = 'Δ %s: %s − method%s' % (mname, D.txt(labels, other), direction)
        elif other is not None:
            xlabel = 'Δ %s: method − %s%s' % (mname, D.txt(labels, other), direction)
        else:
            xlabel = 'Δ %s' % mname
    ax.set_xlabel(xlabel)
    cap_text = ('Markers show the mean difference with its %g%% confidence interval; filled markers are significant at '
                'p<%g (%s).' % (100 * level, alpha, cmp_.describe()))
    return D.store(ax, 'forest', cap_text)


def cd_diagram(results, metric=None, alpha=0.05, higher_is_better=None, best='right', x=None, show_ranks=True,
               highlight=None, colors=None, labels=None, ax=None, width=None):
    """Critical-difference diagram (Demsar, 2006) for comparing methods over many data sets.

    Each method sits at its average rank over the groups (rank 1 is the best). Methods joined by a thick bar
    are *not* significantly different under the Nemenyi test at ``alpha``; the ``CD`` segment shows the
    critical difference. Demsar draws the best rank on the right (``best="right"``); ``best="left"`` flips
    the axis. Needs every method on every group, and about five groups or more to have any power.
    ``results`` may also be a ``RankSummary`` from :func:`expost.rank_summary`.
    """
    rs = results if isinstance(results, RankSummary) else rank_summary(results, metric, alpha, higher_is_better, x)
    if best not in ('left', 'right'):
        raise ValueError("best must be 'left' or 'right'")
    names, ranks = rs.methods, rs.mean_ranks
    k = len(names)
    lo, hi = 1.0, float(k)
    st = style_for(names, highlight, colors)
    order = [int(i) for i in np.argsort(ranks, kind='mergesort')]
    seq = order if best == 'left' else order[::-1]                    # as displayed, left to right
    n_left = int(math.ceil(k / 2.0))
    left, right = seq[:n_left], seq[n_left:][::-1]
    spans = sorted((float(min(ranks[i] for i in c)), float(max(ranks[i] for i in c)))
                   for c in _st.cd_cliques(ranks, rs.cd))
    levels = []
    for s in spans:
        for lev in levels:
            if all(s[0] > o[1] + 0.12 or s[1] < o[0] - 0.12 for o in lev):
                lev.append(s)
                break
        else:
            levels.append([s])
    y_clique, dy = -0.5, 0.36
    y_lab = y_clique - dy * len(levels) - 0.45 if levels else -0.95
    n_rows = max(len(left), len(right))
    ax = D.get_ax(ax, width or 'single', height=0.15 * (n_rows + 0.36 * len(levels)) + 0.7)
    pad = 0.25
    ax.set_xlim((lo - pad, hi + pad) if best == 'left' else (hi + pad, lo - pad))
    ax.set_ylim(y_lab - (n_rows - 1) - 0.6, 2.35)
    ax.axis('off')
    ax.plot([lo, hi], [0, 0], color='black', linewidth=D.thin(1.5), solid_capstyle='butt', zorder=2)
    for r in range(int(lo), int(hi) + 1):
        ax.plot([r, r], [0, 0.26], color='black', linewidth=D.thin(1.5), zorder=2)
        ax.text(r, 0.4, str(r), ha='center', va='bottom')
        if r < hi:
            ax.plot([r + 0.5, r + 0.5], [0, 0.14], color='black', linewidth=D.thin(), zorder=2)
    x_left, x_right = ax.get_xlim()
    sign = 1.0 if best == 'left' else -1.0
    length = min(rs.cd, hi - lo)
    c0 = lo if best == 'left' else hi
    ax.plot([c0, c0 + sign * length], [1.55, 1.55], color='black', linewidth=D.lw(1.4), solid_capstyle='butt', zorder=2)
    for e in (c0, c0 + sign * length):
        ax.plot([e, e], [1.4, 1.7], color='black', linewidth=D.thin(1.5), zorder=2)
    ax.text(c0 + sign * length / 2.0, 1.78, 'CD = %.2f' % rs.cd + ('' if rs.cd <= hi - lo else ' (longer than the axis)'),
            ha='center', va='bottom')
    for li, lev in enumerate(levels):
        for a, b in lev:
            ax.plot([a - 0.05, b + 0.05], [y_clique - li * dy] * 2, color='black', linewidth=D.lw(2.6), solid_capstyle='butt',
                    zorder=2.6)

    def side(items, is_left):
        for row, i in enumerate(items):
            yy = y_lab - row
            end = x_left if is_left else x_right
            ax.plot([ranks[i], ranks[i], end], [0, yy, yy], color='black', linewidth=D.thin(), solid_joinstyle='miter', zorder=1.8)
            sty = st[names[i]]
            ax.plot([ranks[i]], [0], linestyle='none', marker=sty['marker'], color=sty['color'], markersize=D.ms(sty['ms']),
                    markeredgecolor='black', markeredgewidth=D.thin(0.75), zorder=3, clip_on=False)
            text = D.txt(labels, names[i])
            if show_ranks:
                text = ('%s  %.2f' % (text, ranks[i])) if is_left else ('%.2f  %s' % (ranks[i], text))
            ax.annotate(text, xy=(end, yy), xytext=(-3 if is_left else 3, 0), textcoords='offset points',
                        ha='right' if is_left else 'left', va='center', annotation_clip=False,
                        fontweight='bold' if _is_ours(names[i]) else 'normal')

    side(left, True)
    side(right, False)
    fr = rs.friedman
    cap_text = ('Critical-difference diagram: average rank of each method over %d data sets (rank 1 is the best). Methods '
                'joined by a bar do not differ significantly (Nemenyi test, alpha = %g, CD = %.2f). Friedman test: '
                'chi-square = %.2f, df = %d, p = %s.' % (rs.n, rs.alpha, rs.cd, fr.statistic, fr.df, format_p(fr.pvalue)))
    return D.store(ax, 'cd', cap_text)


# ====================================================================================== small multiples
def shared_legend(fig, where='top', ncol=None):
    """One legend for the whole figure in place of one per panel.

    For figures you assemble yourself: draw each plot into its own axes (``ax=...``), then call this. It
    gathers the entries the plots recorded (each label once, in the order of the panels), removes the
    legends the plots drew in their panels and puts a single legend above the figure (``where="top"``),
    below it (``"bottom"``) or beside it (``"right"``). ``fig`` may be the Figure, one of its Axes or the
    array of Axes. Returns the legend, or ``None`` when no plot recorded an entry.
    """
    if not hasattr(fig, 'savefig'):
        fig = fig.figure if hasattr(fig, 'figure') else np.ravel(np.asarray(fig, dtype=object))[0].figure
    handles, texts = [], []
    for ax in fig.axes:
        for h, t in zip(*getattr(ax, '_expost_legend', ([], []))):
            if t not in texts:
                handles.append(h)
                texts.append(t)
    if not handles:
        return None
    for ax in fig.axes:
        old = ax.get_legend()
        if old is not None and getattr(old, '_expost', False):
            old.remove()
    return D.figure_legend(fig, handles, texts, where, ncol)


KINDS = {'bar': bar, 'dot': dot, 'box': box, 'violin': violin, 'strip': strip, 'line': line, 'scatter': scatter,
         'tradeoff': tradeoff, 'heatmap': heatmap, 'paired': paired, 'forest': forest, 'cd': cd_diagram,
         'cd_diagram': cd_diagram, 'hist': hist, 'ecdf': ecdf}


def draw(kind, results, **kwargs):
    """Draw the plot called ``kind`` (``"bar"``, ``"dot"``, ``"line"`` ..., or ``"facet:line"`` for small
    multiples) - the string form of calling the function of that name."""
    if kind.startswith('facet:'):
        return facet(results, kind.split(':', 1)[1], **kwargs)
    if kind not in KINDS:
        raise ValueError('unknown plot %r; choose from %s' % (kind, ', '.join(sorted(set(KINDS)))))
    return KINDS[kind](results, **kwargs)


def _similar_scale(R, panels, by):
    levels = []
    for p in panels:
        sub = R.filter(group=p) if by == 'group' else R.filter(metric=p)
        means = [abs(r['mean']) for r in sub.summary(metric=sub.metrics[0]) if not math.isnan(r['mean'])]
        if means:
            levels.append(float(np.median(means)))
    positive = [v for v in levels if v > 0]
    return bool(positive) and len(positive) == len(levels) and max(positive) / min(positive) <= 2.5


def facet(results, kind='line', by='group', ncols=None, sharex='auto', sharey='auto', width=None, aspect=None,
          legend='top', letters=False, titles='auto', labels=None, **kwargs):
    """Small multiples: the plot ``kind`` once per group (``by="group"``) or per metric (``by="metric"``).

    This is the answer to "too many lines in one plot" and to "two metrics with different units" - never a
    second y axis. Panels share one legend above the grid. ``sharey="auto"`` shares the y axis when the
    panels show the same metric at a similar level and frees it otherwise. ``letters=True`` adds (a), (b) ...
    Extra keyword arguments go to the plot function. Returns the Figure.
    """
    R = D.as_results(results)
    if kind not in KINDS:
        raise ValueError('unknown plot %r; choose from %s' % (kind, ', '.join(sorted(set(KINDS)))))
    fn = KINDS[kind]
    if by == 'group':
        panels = R.groups
    elif by == 'metric':
        panels = R.metrics
    else:
        raise ValueError("by must be 'group' or 'metric'")
    n = len(panels)
    if ncols is None:
        ncols = n if n <= 4 else int(math.ceil(n / math.ceil(n / 4.0)))
    nrows = int(math.ceil(n / float(ncols)))
    if sharey == 'auto':
        sharey = by == 'group' and kind not in ('heatmap', 'forest', 'cd', 'cd_diagram') and _similar_scale(R, panels, by)
    if sharex == 'auto':
        sharex = kind in ('line', 'ecdf') and by == 'group' and nrows > 1
    fig, axes = subplots(nrows, ncols, width=width or ('single' if ncols == 1 else 'double'), aspect=aspect, sharex=sharex,
                         sharey=sharey, squeeze=False)
    flat = list(axes.ravel())
    accepted = inspect.signature(fn).parameters
    handles, texts = [], []
    captions = []
    for i, p in enumerate(panels):
        ax = flat[i]
        sub = R.filter(group=p) if by == 'group' else R.filter(metric=p)
        kw = dict(kwargs)
        for name, value in (('legend', False), ('labels', labels)):
            if name in accepted:
                kw[name] = value
        fn(sub, ax=ax, **kw)
        show_title = (by == 'group') if titles == 'auto' else bool(titles)
        if show_title:
            ax.set_title(D.txt(labels, p))
        h, t = getattr(ax, '_expost_legend', ([], []))
        for hh, tt in zip(h, t):
            if tt not in texts:
                handles.append(hh)
                texts.append(tt)
        c = getattr(ax, '_expost_caption', '')
        if c and c not in captions:
            captions.append(c)
        if by == 'group' and i % ncols > 0 and kind not in ('heatmap', 'forest', 'cd', 'cd_diagram'):
            ax.set_ylabel('')
        if sharex and i + ncols < n:
            ax.set_xlabel('')
    for ax in flat[n:]:
        ax.set_visible(False)
    if sharex:
        for i in range(n):
            if i + ncols >= n:
                flat[i].tick_params(labelbottom=True)
    if len(handles) > 1:
        D.figure_legend(fig, handles, texts, legend)
    if letters:
        panel_labels(flat[:n])
    fig._expost_caption = ' '.join(captions) + (' One panel per %s.' % (R.names.get('group', 'group') if by == 'group'
                                                                         else 'metric'))
    return fig
