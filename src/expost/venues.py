# -*- coding: utf-8 -*-
"""Figure widths and fonts of conference and journal templates.

A figure that is drawn at its final width needs no scaling in LaTeX, so its 7 pt text is 7 pt on the page.
``Venue.single`` is the column width and ``Venue.double`` the full text width, both in inches; one-column
formats (NeurIPS, ICLR, JMLR ...) carry the text width in both.

**Check the width against your own template.** Templates change between years, and some entries here are
quoted from memory (``verified=False``). Put ``\\the\\columnwidth`` and ``\\the\\textwidth`` in your LaTeX
document, read the two numbers in the PDF, and pass them on: ``figsize(width="241.14749pt")`` or
``register_venue("mine", single="241.14749pt", double="506.295pt")``.
"""
from __future__ import annotations

import difflib
import re

from ._frame import Frame

__all__ = ['Venue', 'get_venue', 'list_venues', 'register_venue', 'venue_table', 'parse_length']

_UNITS = {'in': 1.0, 'inch': 1.0, 'inches': 1.0, 'pt': 1.0 / 72.27, 'bp': 1.0 / 72.0, 'mm': 1.0 / 25.4, 'cm': 1.0 / 2.54,
          'pc': 12.0 / 72.27, 'pica': 12.0 / 72.27, 'picas': 12.0 / 72.27}
_LENGTH = re.compile(r'^\s*([0-9]*\.?[0-9]+)\s*([a-zA-Z]+)\s*$')


def parse_length(value):
    """A length in inches from a number (inches) or a string with a unit: ``"88mm"``, ``"8.7cm"``, ``"3.5in"``,
    ``"241.15pt"`` (TeX points, 72.27 per inch), ``"240bp"`` (PostScript points, 72 per inch), ``"21pc"``."""
    if isinstance(value, (int, float)):
        return float(value)
    m = _LENGTH.match(str(value))
    if not m or m.group(2).lower() not in _UNITS:
        raise ValueError('cannot read the length %r; write a number of inches or use a unit: in, pt, bp, mm, cm, pc' % (value,))
    return float(m.group(1)) * _UNITS[m.group(2).lower()]


class Venue(object):
    """Column width, text width and lettering of one template."""

    def __init__(self, name, single, double=None, onehalf=None, font='serif', fontsize=7.0, title='', source='',
                 verified=False, note=''):
        self.name = str(name)
        self.single = parse_length(single)
        self.double = parse_length(double) if double is not None else self.single
        self.onehalf = parse_length(onehalf) if onehalf is not None else None
        if font not in ('serif', 'sans'):
            raise ValueError("font must be 'serif' or 'sans'")
        self.font = font
        self.fontsize = float(fontsize)
        self.title = title or self.name
        self.source = source
        self.verified = bool(verified)
        self.note = note

    @property
    def columns(self):
        return 1 if abs(self.single - self.double) < 1e-9 else 2

    def width(self, which='single'):
        """Width in inches for ``"single"`` (one column), ``"double"`` (full text width), ``"onehalf"``, a
        percentage of the text width (``"60%"``), a length with a unit (``"88mm"``) or a number of inches."""
        if isinstance(which, (int, float)):
            return float(which)
        s = str(which).strip().lower()
        if s in ('single', 'column', 'col', 'half', 'one', 'narrow'):
            return self.single
        if s in ('double', 'full', 'text', 'page', 'two', 'wide'):
            return self.double
        if s in ('onehalf', '1.5', 'medium', 'one-and-a-half'):
            return self.onehalf if self.onehalf is not None else 0.5 * (self.single + self.double)
        if s.endswith('%'):
            return self.double * float(s[:-1]) / 100.0
        return parse_length(s)

    def __repr__(self):
        cols = ('%.3f in' % self.single) if self.columns == 1 else ('%.3f / %.3f in' % (self.single, self.double))
        return 'Venue(%r: %s, %s %g pt%s)' % (self.name, cols, self.font, self.fontsize,
                                             '' if self.verified else ', widths not verified')


_TUE = 'tueplots (figsizes.py), which tabulates the style files'
_MEM = 'quoted from memory of the author guidelines'
_ONE = 'one-column format'
_BUILTIN = [
    # name, title, single, double, onehalf, font, fontsize, verified, source, note, aliases
    ('paper', 'Default: a two-column paper on US letter', 3.3125, 7.0, None, 'serif', 7, True,
     'computed from the LaTeX geometry: letter paper, 0.75 in margins, 0.375 in column gap', '', ('default',)),
    ('neurips', 'NeurIPS', 5.5, 5.5, None, 'serif', 8, True, _TUE, _ONE, ('nips',)),
    ('iclr', 'ICLR', 5.5, 5.5, None, 'serif', 8, True, _TUE, _ONE, ()),
    ('colm', 'CoLM', 5.5, 5.5, None, 'serif', 8, True, _TUE, _ONE, ()),
    ('icml', 'ICML', 3.25, 6.75, None, 'serif', 7, True, _TUE, '', ()),
    ('aistats', 'AISTATS', 3.25, 6.75, None, 'serif', 7, True, _TUE, '', ()),
    ('uai', 'UAI', 3.25, 6.75, None, 'serif', 7, True, _TUE, '', ()),
    ('aaai', 'AAAI', 3.3, 6.975, None, 'serif', 7, True, _TUE, '', ()),
    ('cvpr', 'CVPR / ICCV / WACV', 3.25, 6.875, None, 'serif', 7, True, _TUE + ' (CVPR 2024)',
     'the CVPR 2022 style file gave 3.281 in columns; ICCV and WACV use the same template family', ('iccv', 'wacv')),
    ('eccv', 'ECCV (Springer LNCS)', 4.8, 4.8, None, 'serif', 7, True, _TUE, _ONE + ' (122 mm)', ('lncs', 'miccai', 'accv')),
    ('jmlr', 'JMLR', 6.0, 6.0, None, 'serif', 8, True, _TUE, _ONE, ()),
    ('tmlr', 'TMLR', 6.5, 6.5, None, 'serif', 8, True, _TUE, _ONE, ()),
    ('ieee', 'IEEE Transactions and conferences (TPAMI, TIP, TNNLS, ICRA ...)', 3.5, 7.16, None, 'serif', 7, True,
     'IEEE Author Center, graphics size guidance (3.5 in / 21 picas; 7.16 in / 43 picas)', '',
     ('ieeetran', 'tpami', 'tip', 'tnnls', 'tits', 'tkde', 'tmi', 'tsp', 'tro', 'tcyb', 'tiv', 'icra', 'iros', 'icassp')),
    ('nature', 'Nature Portfolio journals', '89mm', '183mm', '120mm', 'sans', 7, False,
     'widths ' + _MEM + ' (89 mm, 183 mm); the lettering rule (sans-serif, 5-7 pt) was read from the Nature figure guide',
     'panel labels: 8 pt bold lower-case a, b, c', ('ncomms', 'naturecommunications', 'natmi', 'naturemachineintelligence',
                                                   'naturemethods', 'nmeth')),
    ('science', 'Science family journals', '5.7cm', '18.4cm', '12.1cm', 'sans', 7, False, _MEM + ' (5.7, 12.1, 18.4 cm)', '',
     ('scienceadvances', 'sciadv', 'sciencerobotics')),
    ('pnas', 'PNAS', '8.7cm', '17.8cm', '11.4cm', 'sans', 7, False, _MEM + ' (8.7, 11.4, 17.8 cm)', '', ()),
    ('cell', 'Cell Press journals', '85mm', '174mm', '114mm', 'sans', 7, False, _MEM + ' (85, 114, 174 mm)', '',
     ('neuron', 'patterns', 'cellpress')),
    ('acl', 'ACL / EMNLP / NAACL', '7.7cm', '16cm', None, 'serif', 7, False, _MEM + ' (7.7 cm columns, 16 cm text width)', '',
     ('emnlp', 'naacl', 'eacl', 'coling', 'tacl', 'aclrollingreview', 'arr')),
    ('acm', 'ACM sigconf (KDD, WWW, SIGIR, MM, CHI ...)', 3.33, 7.0, None, 'serif', 7, False,
     _MEM + ' (3.33 in columns, 7 in text width)', '', ('sigconf', 'kdd', 'www', 'sigir', 'cikm', 'wsdm', 'acmmm', 'chi',
                                                     'siggraph', 'tog', 'recsys')),
    ('elsevier', 'Elsevier journals', '90mm', '190mm', '140mm', 'serif', 7, False, _MEM + ' (90, 140, 190 mm)', '',
     ('patternrecognition', 'neuralnetworks', 'neurocomputing', 'informationsciences', 'media', 'aij')),
    ('springer', 'Springer journals (IJCV, Machine Learning ...)', '84mm', '174mm', '129mm', 'sans', 8, False,
     _MEM + ' (84, 129, 174 mm; sans-serif lettering)', '', ('ijcv', 'mlj', 'machinelearning')),
]

_REGISTRY = {}
_ALIASES = {}


def _key(name):
    return re.sub(r'[\s_\-/.]+', '', str(name).lower())


def register_venue(name, single, double=None, onehalf=None, font='serif', fontsize=7.0, title='', source='user defined',
                   verified=True, note='', aliases=(), overwrite=True):
    """Add (or replace) a venue. Widths are numbers of inches or strings with a unit.

    >>> register_venue('mythesis', single='418.25pt', fontsize=9)          # \\the\\textwidth of your document
    """
    k = _key(name)
    if (k in _REGISTRY or k in _ALIASES) and not overwrite:
        raise ValueError('a venue named %r exists already' % name)
    v = Venue(name, single, double, onehalf, font, fontsize, title, source, verified, note)
    _ALIASES.pop(k, None)
    _REGISTRY[k] = v
    for a in aliases:
        if _key(a) not in _REGISTRY:
            _ALIASES[_key(a)] = k
    return v


for (_n, _t, _s, _d, _o, _f, _fs, _ver, _src, _note, _al) in _BUILTIN:
    register_venue(_n, _s, _d, _o, _f, _fs, _t, _src, _ver, _note, _al)


def list_venues():
    """Names of the registered venues."""
    return [v.name for v in _REGISTRY.values()]


def get_venue(name=None):
    """Look a venue up by name or alias (``"tpami"`` gives the IEEE entry). Case and punctuation are ignored."""
    if name is None:
        return _REGISTRY['paper']
    if isinstance(name, Venue):
        return name
    k = _key(name)
    k = _ALIASES.get(k, k)
    k = re.sub(r'(19|20)\d\d$', '', k) if k not in _REGISTRY else k            # "cvpr2026" -> "cvpr"
    k = _ALIASES.get(k, k)
    if k in _REGISTRY:
        return _REGISTRY[k]
    close = difflib.get_close_matches(k, sorted(set(list(_REGISTRY) + list(_ALIASES))), n=3)
    raise KeyError('no venue named %r%s; see expost.list_venues(), or register your own with register_venue()'
                   % (name, ' (did you mean %s?)' % ', '.join(close) if close else ''))


def venue_table():
    """The venues as a table: widths in inches and millimetres, lettering, and where the numbers come from."""
    rows = []
    for v in _REGISTRY.values():
        aliases = sorted(a for a, k in _ALIASES.items() if k == _key(v.name))
        rows.append({'venue': v.name, 'single_in': v.single, 'double_in': v.double, 'single_mm': v.single * 25.4,
                     'double_mm': v.double * 25.4, 'font': v.font, 'pt': v.fontsize,
                     'verified': 'yes' if v.verified else 'NO - check', 'aliases': ', '.join(aliases), 'source': v.source})
    return Frame(rows)
