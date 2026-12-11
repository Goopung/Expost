# -*- coding: utf-8 -*-
"""The look of the figures: one call sets lettering, line weights, colours and the figure width.

>>> import expost as ep
>>> ep.use(venue='icml', palette='tol-bright')       # everything drawn afterwards follows
>>> fig, ax = ep.subplots()                          # exactly one ICML column wide
>>> ep.save(fig, 'figures/main')                     # main.pdf with embedded TrueType fonts

The default look (``"paper"``) is that of a two-column paper set in Times: lettering at 7 pt (titles 8 pt), a
full 0.4 pt frame, short outward ticks, a solid hairline grid, 0.9 pt lines and small markers with a thin
black edge. A method keeps its colour and marker in every figure of a session (see :func:`style_for`).
"""
from __future__ import annotations

import contextlib
import logging
import os
import warnings

import matplotlib as mpl
from cycler import cycler

from ._theme import _AUTO, _OURS, _THEME, Theme, _is_ours, theme         # noqa: F401  (part of this module's names)
from .palettes import NEUTRALS, get_palette, mix, to_hex
from .venues import get_venue, parse_length

__all__ = ['use', 'context', 'theme', 'figsize', 'figure', 'subplots', 'save', 'style_for', 'colors_for', 'set_colors',
           'reset_colors', 'panel_labels', 'caption', 'STYLES', 'MARKERS', 'LINESTYLES']

#: Marker shapes in the order they are handed out (the accent takes the circle).
MARKERS = ('o', 's', '^', 'D', 'v', 'P', 'X', '*', 'h', '<', '>', 'p')
#: Line styles used when there are more series than colours: solid, dashed, dotted, dash-dotted.
LINESTYLES = ('-', (0, (4.0, 1.6)), (0, (1.0, 1.4)), (0, (4.0, 1.4, 1.0, 1.4)))
MUTED = (NEUTRALS['slate'], NEUTRALS['light'], NEUTRALS['mid'])
STYLES = {
    'paper': {'frame': True, 'grid': 'both', 'doc': 'full frame, outward ticks, hairline grid (the default)'},
    'open': {'frame': False, 'grid': 'y', 'doc': 'no top and right frame lines, horizontal hairlines only'},
    'clean': {'frame': True, 'grid': False, 'doc': 'full frame, no grid'},
    'minimal': {'frame': False, 'grid': False, 'doc': 'no top and right frame lines, no grid'},
}
_SERIF = ['Times New Roman', 'Times', 'Nimbus Roman', 'Nimbus Roman No9 L', 'TeX Gyre Termes', 'Liberation Serif',
          'STIXGeneral', 'STIX Two Text', 'DejaVu Serif']
_SANS = ['Arial', 'Helvetica', 'Helvetica Neue', 'Nimbus Sans', 'Nimbus Sans L', 'TeX Gyre Heros', 'Liberation Sans',
         'DejaVu Sans']
_CJK_SERIF = ['SimSun', 'Songti SC', 'STSong', 'Noto Serif CJK SC', 'Source Han Serif SC', 'Source Han Serif CN',
              'Noto Serif SC', 'Batang', 'Yu Mincho', 'MS Mincho', 'Noto Serif CJK KR', 'Noto Serif CJK JP']
_CJK_SANS = ['Microsoft YaHei', 'PingFang SC', 'Hiragino Sans GB', 'Noto Sans CJK SC', 'Source Han Sans SC',
             'Source Han Sans CN', 'Noto Sans SC', 'SimHei', 'WenQuanYi Micro Hei', 'Malgun Gothic', 'Yu Gothic', 'Meiryo',
             'Noto Sans CJK KR', 'Noto Sans CJK JP']


_FONT_CACHE = {}


def _installed_fonts():
    if 'names' not in _FONT_CACHE:
        from matplotlib import font_manager
        _FONT_CACHE['names'] = {f.name for f in font_manager.fontManager.ttflist}
    return _FONT_CACHE['names']


def _warn_once(key, message):
    if key not in _THEME._warned:
        _THEME._warned.add(key)
        warnings.warn(message, stacklevel=4)


class _FallbackFilter(logging.Filter):
    """Drop one harmless matplotlib log line: the fallback font for Chinese/Japanese/Korean text often has no
    bold face, and matplotlib says so each time bold Latin text is laid out."""

    def filter(self, record):
        try:
            msg = record.getMessage()
        except Exception:
            return True
        return not (msg.startswith('findfont: Failed to find font weight') and any(f in msg for f in _CJK_SERIF + _CJK_SANS))


def _quiet_fallback_log():
    if not _FONT_CACHE.get('filter'):
        logging.getLogger('matplotlib.font_manager').addFilter(_FallbackFilter())
        _FONT_CACHE['filter'] = True


def _font_rc(t):
    kind = t.venue.font
    named = []
    if t.font in ('serif', 'sans', 'sans-serif'):
        kind = 'serif' if t.font == 'serif' else 'sans'
    elif t.font is not None:
        wanted = [t.font] if isinstance(t.font, str) else list(t.font)
        have = _installed_fonts()
        named = [f for f in wanted if f in have]
        missing = [f for f in wanted if f not in have]
        if missing:
            _warn_once(('font',) + tuple(missing), 'font(s) not installed: %s; falling back to the %s default'
                       % (', '.join(missing), kind))
    family = named + ['serif' if kind == 'serif' else 'sans-serif']
    if t.cjk:
        have = _installed_fonts()
        if isinstance(t.cjk, str) and t.cjk != _AUTO:
            pool = [t.cjk]
        else:
            pool = (_CJK_SERIF + _CJK_SANS) if kind == 'serif' else (_CJK_SANS + _CJK_SERIF)
        found = [f for f in pool if f in have and f not in family]
        if found:
            family.append(found[0])
            _quiet_fallback_log()
        elif t.cjk != _AUTO:
            _warn_once(('cjk',), 'no Chinese/Japanese/Korean font was found; such text will show as empty boxes')
    rc = {'font.family': family, 'font.serif': _SERIF, 'font.sans-serif': _SANS,
          'mathtext.fontset': 'stix' if kind == 'serif' else 'stixsans'}
    if t.tex:
        rc['text.usetex'] = True
        rc['font.family'] = ['serif' if kind == 'serif' else 'sans-serif']
        rc['text.latex.preamble'] = t.tex if isinstance(t.tex, str) else (
            r'\usepackage{mathptmx}' if kind == 'serif' else r'\usepackage{helvet}\renewcommand{\familydefault}{\sfdefault}')
    else:
        rc['text.usetex'] = False
    return rc


def _rc(t):
    s = t.scale
    fs = t.size
    st = STYLES[t.style]
    grid = st['grid'] if t.grid is None else t.grid
    if grid is True:
        grid = 'both'
    rc = {
        # lettering
        'font.size': fs, 'axes.labelsize': fs, 'xtick.labelsize': fs, 'ytick.labelsize': fs, 'legend.fontsize': fs,
        'legend.title_fontsize': fs, 'axes.titlesize': fs + s, 'figure.titlesize': fs + s, 'figure.labelsize': fs,
        'axes.titleweight': 'normal', 'axes.titlepad': 3.0 * s, 'axes.labelpad': 2.0 * s, 'axes.titlelocation': 'center',
        'text.color': 'black', 'axes.labelcolor': 'black', 'xtick.color': 'black', 'ytick.color': 'black',
        'axes.unicode_minus': True, 'axes.formatter.use_mathtext': True, 'axes.formatter.useoffset': False,
        # frame, ticks, grid
        'axes.linewidth': 0.4 * s, 'axes.edgecolor': 'black', 'axes.facecolor': 'white', 'axes.axisbelow': True,
        'axes.spines.top': st['frame'], 'axes.spines.right': st['frame'], 'axes.spines.left': True,
        'axes.spines.bottom': True,
        'xtick.direction': 'out', 'ytick.direction': 'out', 'xtick.top': False, 'ytick.right': False,
        'xtick.bottom': True, 'ytick.left': True,
        'xtick.major.size': 1.7 * s, 'ytick.major.size': 1.7 * s, 'xtick.minor.size': 1.0 * s, 'ytick.minor.size': 1.0 * s,
        'xtick.major.width': 0.4 * s, 'ytick.major.width': 0.4 * s, 'xtick.minor.width': 0.3 * s,
        'ytick.minor.width': 0.3 * s, 'xtick.major.pad': 2.0 * s, 'ytick.major.pad': 2.0 * s,
        'axes.grid': bool(grid), 'axes.grid.axis': grid if grid in ('x', 'y', 'both') else 'both',
        'axes.grid.which': 'major', 'grid.color': NEUTRALS['grid'], 'grid.linewidth': 0.2 * s, 'grid.linestyle': '-',
        'grid.alpha': 1.0,
        # marks
        'lines.linewidth': 0.9 * s, 'lines.markersize': 3.1 * s, 'lines.markeredgewidth': 0.3 * s,
        'patch.linewidth': 0.4 * s, 'hatch.linewidth': 0.4 * s, 'errorbar.capsize': 1.2 * s,
        'scatter.marker': 'o', 'boxplot.flierprops.markersize': 2.0 * s,
        'axes.prop_cycle': cycler(color=list(t.palette.colors)),
        # legend
        'legend.frameon': False, 'legend.fancybox': False, 'legend.edgecolor': 'black', 'legend.framealpha': 1.0,
        'legend.handlelength': 1.7, 'legend.handletextpad': 0.5, 'legend.columnspacing': 1.1, 'legend.borderaxespad': 0.4,
        'legend.borderpad': 0.25, 'legend.labelspacing': 0.3, 'legend.numpoints': 1, 'legend.scatterpoints': 1,
        # figure and files
        'figure.figsize': list(figsize('single', venue=t.venue)), 'figure.dpi': 150, 'figure.facecolor': 'white',
        'figure.constrained_layout.use': True, 'figure.constrained_layout.h_pad': 0.02,
        'figure.constrained_layout.w_pad': 0.02, 'figure.constrained_layout.hspace': 0.03,
        'figure.constrained_layout.wspace': 0.03, 'figure.autolayout': False,
        'savefig.dpi': 600, 'savefig.facecolor': 'white', 'savefig.bbox': 'standard', 'savefig.pad_inches': 0.01,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none', 'svg.hashsalt': 'expost',
    }
    rc.update(_font_rc(t))
    return rc


def use(venue=None, palette=None, style=None, font=None, fontsize=None, ours=None, grid=None, tex=None, cjk=None,
        scale=None):
    """Set the look for everything drawn afterwards. Arguments left out keep their current value.

    Parameters
    ----------
    venue : where the figure will be printed; fixes the column width, the text width and the lettering family
        and size. ``"icml"``, ``"neurips"``, ``"cvpr"``, ``"ieee"``, ``"nature"`` ... (see ``list_venues()``;
        ``"tpami"`` and other aliases work). Default: ``"paper"``, a two-column paper on US letter (3.31 in
        columns, 7 in text width, Times at 7 pt).
    palette : a name from ``list_palettes()`` (``"paper"``, ``"okabe-ito"``, ``"tol-bright"``, ``"npg"``,
        ``"aaas"``, ``"petroff10"`` ...), a :class:`~expost.palettes.Palette` or a list of colours.
    style : ``"paper"`` (full frame and hairline grid), ``"open"`` (no top and right frame lines), ``"clean"``
        (frame, no grid) or ``"minimal"``.
    font : ``"serif"``, ``"sans"``, a font name or a list of names; ``"auto"`` goes back to the venue's family.
    fontsize : lettering size in points; ``"auto"`` goes back to the venue's size. Titles are 1 pt larger.
    ours : the label(s) of your own method. It gets the palette's accent colour, the circle marker and a
        slightly heavier mark in every figure; the accent is kept for it, so no other method is drawn in that
        colour unless a figure without your method runs out of the others. Left out, a method whose name
        contains "ours" or "proposed" (or 本文 / 本方法 / 我们) is recognised; when one figure shows several
        such names (``Ours`` and ``Ours w/o gate``), the first takes the accent. ``ours=False`` treats all
        methods alike and uses the palette in its own order.
    grid : ``"both"``, ``"x"``, ``"y"`` or ``False``; ``"auto"`` goes back to the style's grid.
    tex : ``True`` to typeset all text with LaTeX (needs a LaTeX installation that matplotlib can call); a
        string is used as the LaTeX preamble. The default draws text itself with Times-like fonts and STIX
        mathematics, which needs nothing installed.
    cjk : ``"auto"`` (default) adds an installed Chinese/Japanese/Korean font as a fallback so that such labels
        do not show as boxes; a font name picks one; ``False`` switches the fallback off.
    scale : multiplies lettering, line weights and mark sizes, for slides and posters (for example ``1.6``).

    Returns the :class:`Theme`.
    """
    t = _THEME
    if venue is not None:
        t.venue = get_venue(venue)
    if palette is not None:
        t.palette = get_palette(palette)
    if style is not None:
        if style not in STYLES:
            raise ValueError('unknown style %r; choose from %s' % (style, ', '.join(STYLES)))
        t.style = style
    if font is not None:
        t.font = None if font == _AUTO else font
    if fontsize is not None:
        t.fontsize = None if fontsize == _AUTO else float(fontsize)
    if grid is not None:
        if grid not in (_AUTO, 'both', 'x', 'y', True, False):
            raise ValueError("grid must be 'both', 'x', 'y', False or 'auto'")
        t.grid = None if grid == _AUTO else grid
    if tex is not None:
        t.tex = tex
    if cjk is not None:
        t.cjk = cjk
    if scale is not None:
        t.scale = float(scale)
    if ours is not None:
        new = None if ours == _AUTO else (() if ours is False else ((ours,) if isinstance(ours, str) else tuple(ours)))
        if new != t.ours:
            t.ours = new
            reset_colors(keep_pinned=True)
    rc = _rc(t)
    known = mpl.rcParams
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        mpl.rcParams.update({k: v for k, v in rc.items() if k in known})
    t.active = True
    return t


def _ensure():
    """Apply the default look once, if :func:`use` has not been called yet."""
    if not _THEME.active:
        use()
    return _THEME


@contextlib.contextmanager
def context(**kwargs):
    """Temporarily change the look: ``with expost.context(venue='nature', palette='npg'): ...``.

    Takes the arguments of :func:`use`; the previous look, colours included, comes back afterwards.
    """
    saved_rc = dict(mpl.rcParams.copy())
    saved_rc.pop('backend', None)
    saved = _THEME._snapshot()
    try:
        yield use(**kwargs)
    finally:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            dict.update(mpl.rcParams, saved_rc)
        _THEME.__dict__.update(saved)


# ---------------------------------------------------------------------------------------------- sizes and files
def figsize(width='single', aspect=None, height=None, nrows=1, ncols=1, venue=None):
    """Figure size ``(width, height)`` in inches for the current venue.

    ``width`` is ``"single"`` (one column), ``"double"`` (text width), ``"onehalf"``, a share of the text
    width (``"60%"``), a length with a unit (``"88mm"``, ``"241.15pt"``) or a number of inches. ``aspect`` is
    the height of one panel divided by its width (default 0.62, a little taller when panels sit side by
    side); ``height`` fixes the total height instead.
    """
    v = _THEME.venue if venue is None else get_venue(venue)
    w = v.width(width)
    if height is not None:
        return (w, parse_length(height))
    if aspect is None:
        aspect = min(0.9, 0.62 + 0.09 * (ncols - 1))
    return (w, w * float(aspect) * nrows / float(ncols))


def figure(width='single', aspect=None, height=None, venue=None, **kwargs):
    """A new figure at the venue's width. Extra arguments go to ``matplotlib.pyplot.figure``."""
    _ensure()
    import matplotlib.pyplot as plt
    return plt.figure(figsize=figsize(width, aspect, height, venue=venue), **kwargs)


def subplots(nrows=1, ncols=1, width=None, aspect=None, height=None, venue=None, **kwargs):
    """Like ``matplotlib.pyplot.subplots``, sized for the venue: one column wide for a single column of
    panels, the full text width otherwise (override with ``width``). Returns ``(fig, axes)``."""
    _ensure()
    import matplotlib.pyplot as plt
    if width is None:
        width = 'single' if ncols == 1 else 'double'
    return plt.subplots(nrows, ncols, figsize=figsize(width, aspect, height, nrows, ncols, venue), **kwargs)


_META = {'pdf': {'Creator': 'expost', 'Producer': None, 'CreationDate': None}, 'svg': {'Creator': 'expost', 'Date': None},
         'png': {'Software': 'expost'}, 'eps': {'Creator': 'expost'}, 'ps': {'Creator': 'expost'}}


def save(fig, path, formats=None, dpi=None, transparent=False, tight=False, close=False):
    """Write a figure to disk and return the list of files written.

    The extension of ``path`` picks the format; ``formats=("pdf", "png")`` writes several next to each other
    (``path`` may then have no extension). Vector formats embed TrueType fonts (no Type 3 fonts, which many
    submission systems reject); PDF and SVG files carry no time stamp, so an unchanged figure gives an
    unchanged file. The figure keeps its exact size unless ``tight=True`` crops it to the ink.
    ``dpi`` applies to raster formats (default 600).
    """
    if hasattr(fig, 'figure') and not hasattr(fig, 'savefig'):          # an Axes was passed
        fig = fig.figure
    root, ext = os.path.splitext(str(path))
    fmts = [ext[1:].lower()] if ext else []
    for f in ([formats] if isinstance(formats, str) else (formats or ())):
        f = f.lower().lstrip('.')
        if f not in fmts:
            fmts.append(f)
    if not fmts:
        fmts = ['pdf']
    folder = os.path.dirname(os.path.abspath(root))
    if not os.path.isdir(folder):
        os.makedirs(folder)
    written = []
    for f in fmts:
        target = root + '.' + f
        kw = {'format': f, 'transparent': transparent}
        if dpi is not None:
            kw['dpi'] = dpi
        if tight:
            kw.update(bbox_inches='tight', pad_inches=0.01)
        try:
            fig.savefig(target, metadata=_META.get(f), **kw)
        except (TypeError, ValueError):
            fig.savefig(target, **kw)
        written.append(target)
    if close:
        import matplotlib.pyplot as plt
        plt.close(fig)
    return written


# ---------------------------------------------------------------------------------------------- series styles
def _layout():
    """``(reserved, order)``: whether the accent is kept for your own method, and the palette indices behind
    the regular slots - the other colours in palette order and then, as a last resort, the accent itself."""
    pal = _THEME.palette
    if _THEME.ours == () or len(pal) < 2:
        return False, list(range(len(pal)))
    return True, [i for i in range(len(pal)) if i != pal.accent] + [pal.accent]


def _assign(labels):
    """The colour slot of each label in one figure: ``{label: slot}``.

    Your own method holds the accent, in every figure and whatever was drawn before; when a figure shows
    several labels that count as yours (``Ours`` and ``Ours w/o gate``), the first one takes it. Every label
    keeps the slot it got in an earlier figure; a new label takes the slot that the fewest earlier labels
    hold, so different things stay different for as long as the palette lasts, and after that colours are
    shared between labels that have not met in a figure. The accent is lent to another label only when a
    figure without your method has used up every other colour. Two labels that share a colour and then do
    meet cannot both keep it: the later one is redrawn for that figure, with a warning.

    A slot is ``"A"`` (the accent, for your method) or a number ``k``: colour ``order[k % R]``, drawn in the
    ``k // R``-th line style, where ``order`` comes from :func:`_layout` and ``R`` is its length.
    """
    t = _THEME
    reserved, order = _layout()
    R = len(order)
    lend = R - 1 if reserved else None                  # the regular slot whose colour is the accent
    own = None
    if reserved:
        holders = [l for l in labels if t._slots.get(l) == 'A']
        if holders:                                     # a label that had the accent before keeps it
            own = holders[0]
        else:                                           # else the first of your methods that is new here takes it
            fresh = [l for l in labels if _is_ours(l) and l not in t._slots]
            own = fresh[0] if fresh else None
    taken, out = {}, {}
    if own is not None:
        t._slots[own] = 'A'
        taken['A'] = own
        out[own] = 'A'
    for l in labels:                                    # earlier slots are kept where they are free
        s = t._slots.get(l)
        if l in out or s is None or s == 'A' or s in taken:
            continue
        if own is not None and lend is not None and s % R == lend:
            continue                                    # its colour is the accent, which your method uses here
        taken[s] = l
        out[l] = s
    usage = {}
    for s in t._slots.values():
        usage[s] = usage.get(s, 0) + 1
    for l in labels:
        if l in out:
            continue
        free = [k for k in range(R) if k not in taken and k != lend]
        if free:
            s = min(free, key=lambda k: (usage.get(k, 0), k))
        elif lend is not None and own is None and lend not in taken:
            s = lend
        else:
            s = R
            while s in taken or (lend is not None and s % R == lend):
                s += 1
        if l in t._slots:
            other = taken.get(t._slots[l], own)
            _warn_once(('clash', l, other),
                       '%r and %r were given the same colour in earlier figures, where they did not appear together; in '
                       'this figure %r is drawn in another one. Pin colours with expost.set_colors({...}) to fix them, or '
                       'call expost.reset_colors() to start afresh.' % (l, other, l))
        else:
            t._slots[l] = s
            usage[s] = usage.get(s, 0) + 1
        taken[s] = l
        out[l] = s
    return out


def _greys(n, uniform=False):
    """Greys for the series that a highlight pushes back."""
    if uniform:
        return [NEUTRALS['mid']] * n
    if n <= len(MUTED):
        return list(MUTED[:n])
    return [mix('#66727E', '#C3C9CF', 1.0 - i / (n - 1.0)) for i in range(n)]       # dark first


def _resolve(slot):
    """``(colour, marker, index of the line style)`` of a slot."""
    pal = _THEME.palette
    if slot == 'A':
        return pal.colors[pal.accent], MARKERS[0], 0
    reserved, order = _layout()
    marker = MARKERS[(slot + (1 if reserved else 0)) % len(MARKERS)]
    return pal.colors[order[slot % len(order)]], marker, slot // len(order)


def style_for(labels, highlight=None, colors=None, uniform=False):
    """Colour, marker and line style for each label: ``{label: {"color", "marker", "linestyle", "lw", "ms",
    "zorder", "muted"}}``.

    A label keeps what it was given the first time it was seen, in every later figure, until
    :func:`reset_colors` - so a method has one colour throughout a paper, whatever subset a figure shows.
    Your own method (see :func:`use`) holds the palette's accent; the other colours are handed out in the
    palette's order, a new label taking the colour that the fewest earlier labels hold. When one figure has
    more series than the palette has colours, hues repeat with another line style and marker (and a
    warning), never with an invented colour.

    ``highlight`` names the label(s) to emphasise: they keep their colour and all others turn grey
    (``"auto"`` highlights your own method); ``uniform=True`` makes those greys one and the same, for charts
    that name each mark on the axis. ``colors`` overrides colours for this call: ``{label: colour}``.
    ``lw`` and ``ms`` are multipliers for the line width and marker size.
    """
    _ensure()
    t = _THEME
    labels = list(labels)
    slots = _assign(labels)
    if highlight == _AUTO:
        hl = set(l for l in labels if _is_ours(l))
    elif highlight:
        hl = set([highlight] if isinstance(highlight, str) else highlight)
        unknown = [h for h in hl if h not in labels]
        if unknown:
            raise KeyError('cannot highlight %s: not among %s' % (', '.join(map(repr, unknown)), ', '.join(map(str, labels))))
    else:
        hl = set()
    out = {}
    greys = _greys(sum(1 for l in labels if hl and l not in hl), uniform)
    n_muted = 0
    wrapped = False
    for l in labels:
        color, marker, wrap = _resolve(slots[l])
        color = t._pinned.get(l, color)
        ours = _is_ours(l)
        s = {'color': color, 'marker': marker, 'linestyle': LINESTYLES[wrap % len(LINESTYLES)], 'lw': 1.2 if ours else 1.0,
             'ms': 1.3 if ours else 1.0, 'zorder': 3.0 if ours else 2.5, 'muted': False}
        if hl and l not in hl:
            s.update(color=greys[n_muted], lw=1.0, ms=1.0, zorder=2.0, muted=True)
            n_muted += 1
        elif hl:
            s['zorder'] = 3.2
        if colors and l in colors:
            s['color'] = to_hex(colors[l])
        wrapped = wrapped or wrap > 0
        out[l] = s
    if wrapped and not hl:
        _warn_once(('wrap', t.palette.name, len(labels)),
                   '%d series in one figure but palette %r has %d colours: hues repeat with a different line style and '
                   'marker. Consider highlight=..., small multiples (expost.facet) or a longer palette.'
                   % (len(labels), t.palette.name, len(t.palette)))
    return out


def colors_for(labels, highlight=None):
    """``{label: colour}`` for the labels, using the same stable assignment as the plots."""
    return dict((l, s['color']) for l, s in style_for(labels, highlight).items())


def set_colors(mapping=None, **more):
    """Pin colours to labels for the rest of the session: ``set_colors({"Baseline": "#808D99"})``."""
    for label, color in dict(mapping or {}, **more).items():
        _THEME._pinned[str(label)] = to_hex(color)


def reset_colors(keep_pinned=False):
    """Forget which label has which colour and marker (and, unless ``keep_pinned``, the pinned colours)."""
    _THEME._slots = {}
    _THEME._warned = set()
    if not keep_pinned:
        _THEME._pinned = {}


# ---------------------------------------------------------------------------------------------- small helpers
def panel_labels(axes, labels=None, fmt=_AUTO, loc='above', weight='bold', size=None, pad=2.5):
    """Letter the panels: ``(a)``, ``(b)`` ... above the top-left corner of each axes.

    ``fmt`` is a pattern containing ``a`` or ``A``: ``"(a)"``, ``"a"``, ``"A"``, ``"a)"``. The default is
    ``"(a)"`` for serif venues and a bare bold ``a`` for sans-serif ones (the Nature convention).
    ``loc="inside"`` puts the letter inside the corner and ``loc="left"`` just left of it; ``labels`` gives
    the texts yourself. When a panel carries a legend above its axes, the letters move left of the corner
    (as with ``loc="left"``) so that the two do not overlap.
    """
    import numpy as np
    t = _ensure()
    axs = [a for a in np.ravel(np.asarray(axes, dtype=object))]
    if loc not in ('above', 'inside', 'left'):
        raise ValueError("loc must be 'above', 'inside' or 'left'")
    if fmt == _AUTO:
        fmt = 'a' if t.venue.font == 'sans' else '(a)'
    size = (t.size + t.scale) if size is None else size
    if loc == 'above' and any(getattr(a.get_legend(), '_expost_top', False) for a in axs):
        loc = 'left'
    out = []
    for i, ax in enumerate(axs):
        if labels is not None:
            text = labels[i]
        elif 'a' in fmt:
            text = fmt.replace('a', chr(ord('a') + i))
        else:
            text = fmt.replace('A', chr(ord('A') + i))
        if loc == 'inside':
            kw = dict(xytext=(pad + 1.5, -(pad + 1.5)), ha='left', va='top')
        elif loc == 'left':
            kw = dict(xytext=(-pad, pad), ha='right', va='bottom')
        else:
            kw = dict(xytext=(0, pad), ha='left', va='bottom')
        out.append(ax.annotate(text, xy=(0, 1), xycoords='axes fraction', textcoords='offset points', fontweight=weight,
                               fontsize=size, **kw))
    return out


def caption(obj):
    """The sentence a plot of this package recorded about itself - what the marks and error bars are - to be
    pasted into the figure caption. Accepts an Axes or a Figure."""
    if hasattr(obj, '_expost_caption'):
        return obj._expost_caption
    axes = getattr(obj, 'axes', None)
    if isinstance(axes, list):
        parts = []
        for a in axes:
            c = getattr(a, '_expost_caption', '')
            if c and c not in parts:
                parts.append(c)
        return ' '.join(parts)
    return ''
