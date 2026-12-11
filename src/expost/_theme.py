# -*- coding: utf-8 -*-
"""The current settings (venue, palette, your own method ...), kept apart from :mod:`expost.style` so that code
which only needs to read them - the chart recommender, for one - does not have to import matplotlib."""
from __future__ import annotations

import re

from .palettes import get_palette
from .venues import get_venue

_AUTO = 'auto'
_OURS = re.compile(r'(?i)(\bours?\b|\bproposed\b|本文|本方法|我们)')


class Theme(object):
    """The current settings. Read it with :func:`expost.theme`; change it with :func:`expost.use`."""

    def __init__(self):
        self.venue = get_venue('paper')
        self.palette = get_palette('paper')
        self.style = 'paper'
        self.font = None                    # None: the venue's family
        self.fontsize = None                # None: the venue's size
        self.ours = None                    # None: detect by name; (): nobody; tuple of labels
        self.grid = None                    # None: the style's grid
        self.tex = False
        self.cjk = _AUTO
        self.scale = 1.0
        self.active = False
        self._slots = {}
        self._pinned = {}
        self._warned = set()

    @property
    def size(self):
        """Lettering size in points (tick labels, axis labels, legends); titles are one point larger."""
        return (self.venue.fontsize if self.fontsize is None else self.fontsize) * self.scale

    def _snapshot(self):
        d = dict(self.__dict__)
        for k in ('_slots', '_pinned'):
            d[k] = dict(d[k])
        d['_warned'] = set(d['_warned'])
        return d

    def __repr__(self):
        return ('Theme(venue=%r, palette=%r, style=%r, lettering %g pt, single column %.3f in, text width %.3f in)'
                % (self.venue.name, self.palette.name, self.style, self.size, self.venue.single, self.venue.double))


_THEME = Theme()                            # the one instance; it is changed in place, never replaced


def theme():
    """The current :class:`Theme` (venue, palette, style, lettering size)."""
    return _THEME


def _is_ours(label):
    """Is this label your own method? Named with ``use(ours=...)``, or recognised by its name."""
    if _THEME.ours is not None:
        return label in _THEME.ours
    return bool(_OURS.search(str(label)))
