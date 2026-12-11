# -*- coding: utf-8 -*-
"""Colour palettes, and a checker that says whether a palette survives colour-vision deficiency.

Three kinds of palette, one per job a colour can do:

* **categorical** (identity: which method is this?) - the registry below; :func:`get_palette`.
* **sequential** (magnitude) - one hue from light to dark; :func:`sequential_cmap`.
* **diverging** (polarity around a midpoint) - two hues and a neutral middle; :func:`diverging_cmap`.

About the "journal" palettes: journals do not publish official colour palettes. ``npg``, ``aaas``,
``nejm``, ``lancet``, ``jama`` and ``jco`` are the journal-*inspired* palettes made popular by the R package
ggsci; machine-learning conferences prescribe page geometry and fonts, not colours. Every palette records
where its values were taken from (``Palette.source``).
"""
from __future__ import annotations

import difflib
import re

import numpy as np

from ._frame import Frame

__all__ = ['Palette', 'PaletteReport', 'get_palette', 'list_palettes', 'register_palette', 'check_palette',
           'palette_table', 'show_palettes', 'sequential_cmap', 'diverging_cmap', 'to_rgb', 'to_hex', 'mix',
           'contrast_ratio', 'text_color_on', 'NEUTRALS', 'SEQUENTIAL_HUES']

# ---------------------------------------------------------------------------------------------- colour maths
_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]])
_M1_INV = np.linalg.inv(_M1)
_M2_INV = np.linalg.inv(_M2)
# Machado, Oliveira & Fernandes (2009), severity 1.0, applied to linear RGB
_CVD = {
    'protan': np.array([[0.152286, 1.052583, -0.204868], [0.114503, 0.786281, 0.099216], [-0.003882, -0.048116, 1.051998]]),
    'deutan': np.array([[0.367322, 0.860646, -0.227968], [0.280085, 0.672501, 0.047413], [-0.011820, 0.042940, 0.968881]]),
    'tritan': np.array([[1.255528, -0.076749, -0.178779], [-0.078411, 0.930809, 0.147602], [0.004733, 0.691367, 0.303900]]),
}
_HEX6 = re.compile(r'^#?[0-9a-fA-F]{6}$')
_HEX3 = re.compile(r'^#?[0-9a-fA-F]{3}$')


def to_rgb(color):
    """A colour as an ``(r, g, b)`` tuple of floats in 0..1. Accepts hex strings, tuples (0..1 or 0..255) and,
    with matplotlib installed, any matplotlib colour name."""
    if isinstance(color, str):
        s = color.strip()
        if _HEX6.match(s):
            s = s.lstrip('#')
            return tuple(int(s[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
        if _HEX3.match(s):
            s = s.lstrip('#')
            return tuple(int(ch * 2, 16) / 255.0 for ch in s)
        from matplotlib.colors import to_rgb as _mpl_to_rgb
        return tuple(float(c) for c in _mpl_to_rgb(s))
    seq = tuple(float(c) for c in color)[:3]
    if len(seq) != 3:
        raise ValueError('not a colour: %r' % (color,))
    if max(seq) > 1.0:
        seq = tuple(c / 255.0 for c in seq)
    return seq


def to_hex(color):
    """A colour as an upper-case ``#RRGGBB`` string."""
    return '#%02X%02X%02X' % tuple(int(round(min(1.0, max(0.0, c)) * 255)) for c in to_rgb(color))


def mix(color, other='#FFFFFF', amount=0.5):
    """Blend ``color`` with ``other``: ``amount`` is the share of ``color`` (like ``color!50!other`` in xcolor)."""
    a, b = np.array(to_rgb(color)), np.array(to_rgb(other))
    return to_hex(tuple(amount * a + (1.0 - amount) * b))


def _linear(rgb):
    c = np.asarray(rgb, dtype=float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _gamma(lin):
    c = np.clip(np.asarray(lin, dtype=float), 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1.0 / 2.4) - 0.055)


def _oklab_from_linear(lin):
    return _M2 @ np.cbrt(_M1 @ np.asarray(lin, dtype=float))


def _oklab(color):
    return _oklab_from_linear(_linear(to_rgb(color)))


def _from_oklab(lab):
    lms = (_M2_INV @ np.asarray(lab, dtype=float)) ** 3
    return to_hex(tuple(_gamma(_M1_INV @ lms)))


def _lch(color):
    L, a, b = _oklab(color)
    return float(L), float(np.hypot(a, b)), float(np.degrees(np.arctan2(b, a)) % 360.0)


def _luminance(color):
    r, g, b = _linear(to_rgb(color))
    return float(0.2126 * r + 0.7152 * g + 0.0722 * b)


def contrast_ratio(color, other='#FFFFFF'):
    """WCAG 2 contrast ratio between two colours (1 = identical, 21 = black on white)."""
    la, lb = _luminance(color), _luminance(other)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def text_color_on(color, dark='#000000', light='#FFFFFF'):
    """Black or white, whichever reads better on a fill of ``color`` (for numbers printed in heat-map cells)."""
    return dark if contrast_ratio(color, dark) >= contrast_ratio(color, light) else light


def _delta_e(c1, c2, vision=None):
    """Distance in OKLab x 100, optionally as seen with a colour-vision deficiency."""
    l1, l2 = _linear(to_rgb(c1)), _linear(to_rgb(c2))
    if vision is not None:
        m = _CVD[vision]
        l1, l2 = np.clip(m @ l1, 0.0, 1.0), np.clip(m @ l2, 0.0, 1.0)
    return float(100.0 * np.linalg.norm(_oklab_from_linear(l1) - _oklab_from_linear(l2)))


# ---------------------------------------------------------------------------------------------- the checker
class PaletteReport(object):
    """Result of :func:`check_palette`. ``verdict`` is ``"pass"``, ``"warn"`` or ``"fail"``; ``messages`` say why;
    ``swatches`` and ``pairs`` are tables with the numbers."""

    def __init__(self, colors, background, pairs_mode, swatches, pairs, messages, verdict, worst):
        self.colors = colors
        self.background = background
        self.pairs_mode = pairs_mode
        self.swatches = swatches
        self.pairs = pairs
        self.messages = messages
        self.verdict = verdict
        self.worst = worst

    @property
    def ok(self):
        return self.verdict != 'fail'

    def __str__(self):
        head = 'palette check (%d colours, %s pairs, on %s): %s' % (len(self.colors), self.pairs_mode, self.background,
                                                                  self.verdict.upper())
        lines = [head]
        if self.worst:
            lines.append('  closest pair for colour-blind readers: %s / %s (dE %.1f);  for full-colour readers: %s / %s (dE %.1f)'
                         % (self.worst['cvd'][1], self.worst['cvd'][2], self.worst['cvd'][0],
                            self.worst['normal'][1], self.worst['normal'][2], self.worst['normal'][0]))
        lines += ['  - ' + m for m in self.messages]
        return '\n'.join(lines)

    __repr__ = __str__


def check_palette(colors, pairs='adjacent', background='#FFFFFF', cvd_target=8.0, cvd_floor=6.0, normal_floor=15.0,
                  lightness=(0.43, 0.78), chroma_floor=0.10, contrast_floor=3.0):
    """Check a categorical palette for separability and legibility.

    Colour differences are Euclidean distances in OKLab (x 100). Colour-vision deficiency is simulated with the
    matrices of Machado et al. (2009) for full protanopia and deuteranopia (tritanopia is reported but not
    judged). The verdict:

    * **fail** - a pair is closer than ``normal_floor`` for full-colour readers, or closer than ``cvd_floor``
      for colour-blind readers: the two series cannot be told apart by colour.
    * **warn** - a pair is between ``cvd_floor`` and ``cvd_target`` (use a second cue: marker, line style or a
      direct label), or a colour has less than ``contrast_floor``:1 contrast against the background (thin
      lines and small markers in it are hard to see; WCAG asks 3:1 for graphical objects).
    * Lightness outside ``lightness`` and chroma below ``chroma_floor`` are reported as style notes only.

    ``pairs="adjacent"`` tests neighbouring slots (how a fixed-order palette is used in bars and lines);
    ``pairs="all"`` tests every pair (scatter plots, where any two series can touch). The thresholds are
    working heuristics, not a standard; they are arguments so that you can tighten them.

    ``colors`` is a palette name, a :class:`Palette` or a list of colours.
    """
    if isinstance(colors, (str, Palette)):
        colors = get_palette(colors).colors
    cols = [to_hex(c) for c in colors]
    if pairs not in ('adjacent', 'all'):
        raise ValueError("pairs must be 'adjacent' or 'all'")
    background = to_hex(background)
    messages, notes = [], []
    sw_rows = []
    for c in cols:
        L, C, h = _lch(c)
        cr = contrast_ratio(c, background)
        sw_rows.append({'color': c, 'lightness': L, 'chroma': C, 'hue': h, 'contrast': cr})
    idx = ([(i, i + 1) for i in range(len(cols) - 1)] if pairs == 'adjacent'
           else [(i, j) for i in range(len(cols)) for j in range(i + 1, len(cols))])
    pr_rows = []
    verdict = 'pass'
    worst = {}
    for i, j in idx:
        dn = _delta_e(cols[i], cols[j])
        dp, dd, dt = (_delta_e(cols[i], cols[j], v) for v in ('protan', 'deutan', 'tritan'))
        dc = min(dp, dd)
        state = 'pass'
        if dn < normal_floor or dc < cvd_floor:
            state = 'fail'
        elif dc < cvd_target:
            state = 'warn'
        pr_rows.append({'a': cols[i], 'b': cols[j], 'normal': dn, 'protan': dp, 'deutan': dd, 'tritan': dt, 'cvd': dc,
                        'verdict': state})
        if 'cvd' not in worst or dc < worst['cvd'][0]:
            worst['cvd'] = (dc, cols[i], cols[j])
        if 'normal' not in worst or dn < worst['normal'][0]:
            worst['normal'] = (dn, cols[i], cols[j])
    fails = [r for r in pr_rows if r['verdict'] == 'fail']
    warns = [r for r in pr_rows if r['verdict'] == 'warn']
    if fails:
        verdict = 'fail'
        for r in fails[:4]:
            who = 'full-colour readers' if r['normal'] < normal_floor else 'colour-blind readers'
            messages.append('%s and %s are too close for %s (dE %.1f normal, %.1f protan, %.1f deutan)'
                            % (r['a'], r['b'], who, r['normal'], r['protan'], r['deutan']))
        if len(fails) > 4:
            messages.append('... and %d more failing pair(s); see .pairs' % (len(fails) - 4))
    if warns:
        verdict = 'warn' if verdict == 'pass' else verdict
        messages.append('%d pair(s) are only marginally distinct for colour-blind readers (dE %.0f-%.0f): add markers, '
                        'line styles or direct labels' % (len(warns), cvd_floor, cvd_target))
    low = [r['color'] for r in sw_rows if r['contrast'] < contrast_floor]
    if low:
        verdict = 'warn' if verdict == 'pass' else verdict
        messages.append('low contrast against the background (< %g:1): %s - fine for fills, weak for thin lines and text'
                        % (contrast_floor, ', '.join(low)))
    off = [r['color'] for r in sw_rows if not (lightness[0] <= r['lightness'] <= lightness[1])]
    if off:
        notes.append('style note: lightness outside %.2f-%.2f for %s (uneven visual weight)' % (lightness[0], lightness[1],
                                                                                              ', '.join(off)))
    dull = [r['color'] for r in sw_rows if r['chroma'] < chroma_floor]
    if dull:
        notes.append('style note: nearly grey (chroma < %.2f): %s' % (chroma_floor, ', '.join(dull)))
    if not messages:
        messages.append('every tested pair is distinct for full-colour and colour-blind readers')
    return PaletteReport(cols, background, pairs, Frame(sw_rows), Frame(pr_rows), messages + notes, verdict, worst)


# ---------------------------------------------------------------------------------------------- palettes
class Palette(object):
    """A named list of colours. ``accent`` is the index of the colour reserved for *your* method."""

    def __init__(self, name, colors, kind='categorical', accent=0, source='', note=''):
        self.name = str(name)
        self.colors = [to_hex(c) for c in colors]
        if not self.colors:
            raise ValueError('a palette needs at least one colour')
        self.kind = kind
        self.accent = int(accent) % len(self.colors)
        self.source = source
        self.note = note

    def __len__(self):
        return len(self.colors)

    def __iter__(self):
        return iter(self.colors)

    def __getitem__(self, i):
        return self.colors[i]

    def take(self, n):
        """The first ``n`` colours. Raises when the palette is shorter: recycling hues silently is how two
        different methods end up with one colour."""
        if n > len(self.colors):
            raise ValueError('palette %r has %d colours, %d were asked for; use markers or line styles as a second '
                             'cue, small multiples, or a longer palette' % (self.name, len(self.colors), n))
        return self.colors[:n]

    def check(self, **kwargs):
        """Run :func:`check_palette` on this palette."""
        return check_palette(self.colors, **kwargs)

    def safe_n(self, target=8.0):
        """How many leading colours stay distinct for colour-blind readers in *every* pairing (smallest
        simulated distance at least ``target``). Beyond that number, markers and line styles carry the identity."""
        key = float(target)
        cache = self.__dict__.setdefault('_safe', {})
        if key not in cache:
            safe = 1
            for m in range(2, len(self.colors) + 1):
                if check_palette(self.colors[:m], pairs='all').worst['cvd'][0] >= key:
                    safe = m
                else:
                    break
            cache[key] = safe
        return cache[key]

    def __repr__(self):
        return 'Palette(%r, %d colours: %s)' % (self.name, len(self.colors), ' '.join(self.colors))


#: Greys for context series, reference lines and de-emphasised marks (part of the default look).
NEUTRALS = {'slate': '#808D99', 'light': '#C7C7C7', 'mid': '#A7B0B9', 'ink': '#222222', 'grid': '#E0E0E0'}

_GGSCI = 'values as in the R package ggsci (R/palettes.R); journal-inspired, not an official journal palette'
_MPL = 'values as shipped in matplotlib (color_sequences)'
_TOL = "Paul Tol's colour schemes, values from his tol_colors.py (v2022.10); black and the grey reserved for missing data left out"
_BUILTIN = [
    ('paper', ['#B2182B', '#2166AC', '#DD7733', '#1F9EB7', '#762A83', '#1B7837', '#66A61E', '#E78AC3'], 0,
     'this package: the five hues of the default look (red, blue, orange, purple, green) plus teal, olive and pink, '
     'ordered so that the first four are distinct in every pairing under colour-vision deficiency',
     'default; red is the accent reserved for your method. From the fifth colour on, some pairs (blue/purple, red/green) '
     'rely on the marker shape as well', ('default',)),
    ('okabe-ito', ['#E69F00', '#56B4E9', '#009E73', '#F0E442', '#0072B2', '#D55E00', '#CC79A7', '#000000'], 5,
     'Okabe & Ito, Color Universal Design; values and order as in the R package colorblindr', 'the palette of Wong (2011), '
     'Nature Methods 8:441', ('okabeito', 'cud', 'wong', 'colorblind')),
    ('tol-bright', ['#4477AA', '#EE6677', '#228833', '#CCBB44', '#66CCEE', '#AA3377', '#BBBBBB'], 1, _TOL, '', ('bright',)),
    ('tol-vibrant', ['#EE7733', '#0077BB', '#33BBEE', '#EE3377', '#CC3311', '#009988', '#BBBBBB'], 4, _TOL, '', ('vibrant',)),
    ('tol-muted', ['#CC6677', '#332288', '#DDCC77', '#117733', '#88CCEE', '#882255', '#44AA99', '#999933', '#AA4499'], 0,
     _TOL, '', ('muted',)),
    ('tol-high-contrast', ['#004488', '#DDAA33', '#BB5566'], 2, _TOL, 'also distinct in greyscale print', ('highcontrast',)),
    ('tol-light', ['#77AADD', '#EE8866', '#EEDD88', '#FFAABB', '#99DDFF', '#44BB99', '#BBCC33', '#AAAA00'], 1, _TOL,
     'for fills behind black text', ('light',)),
    ('npg', ['#E64B35', '#4DBBD5', '#00A087', '#3C5488', '#F39B7F', '#8491B4', '#91D1C2', '#DC0000', '#7E6148', '#B09C85'], 0,
     _GGSCI, 'Nature Publishing Group style', ('nature',)),
    ('aaas', ['#3B4992', '#EE0000', '#008B45', '#631879', '#008280', '#BB0021', '#5F559B', '#A20056', '#808180', '#1B1919'], 1,
     _GGSCI, 'Science / AAAS style', ('science',)),
    ('nejm', ['#BC3C29', '#0072B5', '#E18727', '#20854E', '#7876B1', '#6F99AD', '#FFDC91', '#EE4C97'], 0, _GGSCI,
     'New England Journal of Medicine style', ()),
    ('lancet', ['#00468B', '#ED0000', '#42B540', '#0099B4', '#925E9F', '#FDAF91', '#AD002A', '#ADB6B6', '#1B1919'], 1, _GGSCI,
     'Lancet style', ()),
    ('jama', ['#374E55', '#DF8F44', '#00A1D5', '#B24745', '#79AF97', '#6A6599', '#80796B'], 3, _GGSCI, 'JAMA style', ()),
    ('jco', ['#0073C2', '#EFC000', '#868686', '#CD534C', '#7AA6DC', '#003C67', '#8F7700', '#3B3B3B', '#A73030', '#4A6990'], 3,
     _GGSCI, 'Journal of Clinical Oncology style', ()),
    ('tab10', ['#1F77B4', '#FF7F0E', '#2CA02C', '#D62728', '#9467BD', '#8C564B', '#E377C2', '#7F7F7F', '#BCBD22', '#17BECF'], 3,
     _MPL, 'the matplotlib default (Tableau 10, 2016 version)', ('matplotlib', 'tableau-new')),
    ('tableau10', ['#4E79A7', '#F28E2C', '#E15759', '#76B7B2', '#59A14F', '#EDC949', '#AF7AA1', '#FF9DA7', '#9C755F', '#BAB0AB'],
     2, 'values as in d3-scale-chromatic (schemeTableau10)', 'the current Tableau 10', ('tableau',)),
    ('seaborn-deep', ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3', '#937860', '#DA8BC3', '#8C8C8C', '#CCB974',
                      '#64B5CD'], 3, 'values as in seaborn (palettes.py)', 'the seaborn default', ('deep', 'seaborn')),
    ('seaborn-colorblind', ['#0173B2', '#DE8F05', '#029E73', '#D55E00', '#CC78BC', '#CA9161', '#FBAFE4', '#949494', '#ECE133',
                            '#56B4E9'], 3, 'values as in seaborn (palettes.py)', '', ()),
    ('set1', ['#E41A1C', '#377EB8', '#4DAF4A', '#984EA3', '#FF7F00', '#FFFF33', '#A65628', '#F781BF', '#999999'], 0,
     'ColorBrewer 2.0 (Brewer & Harrower), ' + _MPL, '', ()),
    ('set2', ['#66C2A5', '#FC8D62', '#8DA0CB', '#E78AC3', '#A6D854', '#FFD92F', '#E5C494', '#B3B3B3'], 1,
     'ColorBrewer 2.0 (Brewer & Harrower), ' + _MPL, 'soft fills', ()),
    ('dark2', ['#1B9E77', '#D95F02', '#7570B3', '#E7298A', '#66A61E', '#E6AB02', '#A6761D', '#666666'], 1,
     'ColorBrewer 2.0 (Brewer & Harrower), ' + _MPL, '', ()),
    ('paired', ['#A6CEE3', '#1F78B4', '#B2DF8A', '#33A02C', '#FB9A99', '#E31A1C', '#FDBF6F', '#FF7F00', '#CAB2D6', '#6A3D9A',
                '#FFFF99', '#B15928'], 5, 'ColorBrewer 2.0 (Brewer & Harrower), ' + _MPL,
     'light/dark pairs: for a method with and without one component', ()),
    ('petroff10', ['#3F90DA', '#FFA90E', '#BD1F01', '#94A4A2', '#832DB6', '#A96B59', '#E76300', '#B9AC70', '#717581', '#92DADD'],
     2, 'Petroff (2021), accessible colour sequences; ' + _MPL, 'optimised for colour-vision deficiency', ('petroff',)),
    ('petroff8', ['#1845FB', '#FF5E02', '#C91F16', '#C849A9', '#ADAD7D', '#86C8DD', '#578DFF', '#656364'], 2,
     'Petroff (2021), accessible colour sequences; ' + _MPL, '', ()),
    ('petroff6', ['#5790FC', '#F89C20', '#E42536', '#964A8B', '#9C9CA1', '#7A21DD'], 2,
     'Petroff (2021), accessible colour sequences; ' + _MPL, '', ()),
    ('ibm', ['#648FFF', '#785EF0', '#DC267F', '#FE6100', '#FFB000'], 2,
     'IBM Design Language colour-blind-safe palette; values as listed on lospec.com', '', ('ibm-colorblind',)),
    ('grayscale', ['#1A1A1A', '#595959', '#8C8C8C', '#BFBFBF'], 0, 'this package',
     'for black-and-white print; always combine with markers or line styles', ('greyscale', 'gray', 'grey', 'mono')),
]

_REGISTRY = {}
_ALIASES = {}


def _key(name):
    return re.sub(r'[\s_\-]+', '', str(name).lower())


def register_palette(name, colors, accent=0, source='user defined', note='', aliases=(), kind='categorical',
                     overwrite=False):
    """Add a palette under ``name`` so that ``use(palette=name)`` finds it. Returns the :class:`Palette`.

    >>> register_palette('lab', ['#0B3954', '#FF6663', '#BFD7EA'], accent=1)
    """
    k = _key(name)
    if (k in _REGISTRY or k in _ALIASES) and not overwrite:
        raise ValueError('a palette named %r exists already; pass overwrite=True to replace it' % name)
    pal = Palette(name, colors, kind=kind, accent=accent, source=source, note=note)
    _REGISTRY[k] = pal
    for a in aliases:
        _ALIASES[_key(a)] = k
    return pal


for _n, _c, _a, _s, _note, _al in _BUILTIN:
    register_palette(_n, _c, accent=_a, source=_s, note=_note, aliases=_al)


def list_palettes():
    """Names of the registered categorical palettes."""
    return [p.name for p in _REGISTRY.values()]


def get_palette(name=None):
    """Look a palette up by name (case, spaces, ``-`` and ``_`` are ignored), or wrap a list of colours.

    Names that are not registered here are looked up among matplotlib's named colour sequences.
    """
    if name is None:
        return _REGISTRY['paper']
    if isinstance(name, Palette):
        return name
    if isinstance(name, str):
        k = _key(name)
        k = _ALIASES.get(k, k)
        if k in _REGISTRY:
            return _REGISTRY[k]
        try:
            from matplotlib import color_sequences
            if name in color_sequences:
                return Palette(name, list(color_sequences[name]), source='matplotlib color_sequences')
        except Exception:
            pass
        known = sorted(set(list(_REGISTRY) + list(_ALIASES)))
        close = difflib.get_close_matches(k, known, n=3)
        raise KeyError('no palette named %r%s; see expost.list_palettes()'
                       % (name, ' (did you mean %s?)' % ', '.join(close) if close else ''))
    return Palette('custom', list(name), source='given as a list')


def palette_table(names=None):
    """A table of the palettes with their size and how they fare in :func:`check_palette`.

    ``cvd_adjacent`` / ``cvd_all`` are the smallest colour-blind distances between neighbouring slots and
    between any two slots; ``safe_n`` is how many leading colours stay distinct (dE >= 8) for colour-blind
    readers in every pairing.
    """
    rows = []
    for n in (names or list_palettes()):
        p = get_palette(n)
        adj = check_palette(p.colors, pairs='adjacent')
        allp = check_palette(p.colors, pairs='all') if len(p) > 1 else adj
        rows.append({'palette': p.name, 'n': len(p), 'accent': p.colors[p.accent],
                     'cvd_adjacent': adj.worst['cvd'][0] if adj.worst else float('nan'),
                     'cvd_all': allp.worst['cvd'][0] if allp.worst else float('nan'), 'safe_n': p.safe_n(),
                     'source': p.source})
    return Frame(rows)


# ---------------------------------------------------------------------------------------------- ramps
#: Base hues for sequential colour maps (the hues of the default palette).
SEQUENTIAL_HUES = {'blue': '#2166AC', 'red': '#B2182B', 'green': '#1B7837', 'purple': '#762A83', 'orange': '#DD7733',
                   'teal': '#1F9EB7', 'gray': '#595959', 'grey': '#595959'}


def _ramp(color, light=0.972, dark=None, steps=9):
    """Colours from a pale tint to a dark shade of one hue, evenly spaced in OKLab lightness."""
    L, a, b = _oklab(SEQUENTIAL_HUES.get(str(color).lower(), color) if isinstance(color, str) else color)
    C = float(np.hypot(a, b))
    ua, ub = (a / C, b / C) if C > 1e-9 else (0.0, 0.0)
    if dark is None:
        dark = max(0.22, L - 0.20)
    out = []
    for Lt in np.linspace(light, dark, steps):
        if Lt >= L:                                     # tint: chroma grows from almost none to the base chroma
            t = (light - Lt) / max(light - L, 1e-9)
            Ct = C * (0.06 + 0.94 * t)
        else:                                           # shade: chroma eases off
            t = (L - Lt) / max(L - dark, 1e-9)
            Ct = C * (1.0 - 0.30 * t)
        out.append(_from_oklab((Lt, Ct * ua, Ct * ub)))
    return out


def sequential_cmap(color='blue', name=None, reverse=False):
    """A sequential colour map for magnitudes: one hue, light (low) to dark (high).

    ``color`` is a hue name from ``SEQUENTIAL_HUES`` or any colour; names of matplotlib colour maps (for example
    ``"viridis"`` or ``"cividis"``) are passed through.
    """
    import matplotlib
    from matplotlib.colors import LinearSegmentedColormap
    if isinstance(color, str) and color.lower() not in SEQUENTIAL_HUES and not _HEX6.match(color) and not _HEX3.match(color):
        try:
            return matplotlib.colormaps[color]
        except (AttributeError, KeyError):
            try:
                from matplotlib import cm
                return cm.get_cmap(color)
            except Exception:
                pass
    cols = _ramp(color, steps=17)
    if reverse:
        cols = cols[::-1]
    return LinearSegmentedColormap.from_list(name or 'expost_%s' % _key(color).lstrip('#'), cols, N=256)


def diverging_cmap(low='blue', high='red', mid='#F2F2F2', name=None):
    """A diverging colour map for signed values: ``low`` hue - neutral grey - ``high`` hue.

    The midpoint is a neutral grey on purpose: a hue there would read as a third category.
    """
    from matplotlib.colors import LinearSegmentedColormap
    lo = _ramp(low, light=_lch(mid)[0], steps=9)[::-1]
    hi = _ramp(high, light=_lch(mid)[0], steps=9)
    cols = lo[:-1] + [to_hex(mid)] + hi[1:]
    return LinearSegmentedColormap.from_list(name or 'expost_div', cols, N=256)


def show_palettes(names=None, width=6.5, fontsize=8.0):
    """Draw the palettes as rows of swatches and return the figure (for choosing one by eye).

    The colour reserved for your own method (the accent) carries a small dot. The number after each row
    is how many leading colours stay distinct for colour-blind readers in every pairing.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    names = list(names or list_palettes())
    pals = [get_palette(n) for n in names]
    longest = max(len(p) for p in pals)
    row_h = 0.24
    label_w = 0.085 * max(len(p.name) for p in pals) * fontsize / 8.0 + 0.1        # inches for the names
    tail_w = 0.75 * fontsize / 8.0                                                 # ... for the count after each row
    head, foot = 0.26 * fontsize / 8.0, 0.04                                       # ... for the heading above it
    height = row_h * len(pals) + head + foot
    fig = plt.figure(figsize=(width, height))
    try:                                                 # the swatches sit in hand-placed axes: no automatic layout
        fig.set_layout_engine('none')                    # matplotlib >= 3.6
    except (AttributeError, ValueError):
        fig.set_constrained_layout(False)
        fig.set_tight_layout(False)
    left = label_w / width
    ax = fig.add_axes([left, foot / height, 1.0 - left - tail_w / width, row_h * len(pals) / height])
    for row, p in enumerate(pals):
        y = len(pals) - 1 - row
        for i, c in enumerate(p.colors):
            ax.add_patch(Rectangle((i, y + 0.12), 0.94, 0.76, facecolor=c, edgecolor='none'))
        ax.plot([p.accent + 0.47], [y + 0.5], marker='o', markersize=2.6, color=text_color_on(p.colors[p.accent]),
                linestyle='none')
        ax.text(-0.25, y + 0.5, p.name, ha='right', va='center', fontsize=fontsize)
        ax.text(longest + 0.25, y + 0.5, '%d' % p.safe_n(), ha='left', va='center', fontsize=fontsize, color='#555555')
    ax.text(longest + 0.25, len(pals) + 0.1, 'CVD-safe', ha='left', va='bottom', fontsize=fontsize - 1, color='#555555')
    ax.set_xlim(0, longest)
    ax.set_ylim(0, len(pals))
    ax.axis('off')
    return fig
