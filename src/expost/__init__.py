# -*- coding: utf-8 -*-
"""expost - from experiment results to the tables and figures of a paper.

    import expost

    R = expost.load('runs.csv', value='accuracy', method='method', group='dataset', seed='seed')
    print(R.summary())                                   # mean, sample std, standard error, CI per cell
    print(expost.compare(R, target='Ours'))              # paired t-tests, Holm-corrected, effect sizes
    print(expost.table(R, target='Ours').to_latex())     # booktabs table: mean +- std, best bold, marks
    print(expost.recommend(R))                           # which figure suits this data, and why
    ax = expost.auto_plot(R)                             # ... and draw it
    expost.save(ax, 'fig_main', formats=('pdf', 'png'))

    expost.use(venue='icml', palette='okabe-ito')        # another venue, another palette: one line

The pieces:

``load`` / ``Results``      tidy results from CSV, JSON, DataFrames, dicts, learning curves or summary statistics
``stats``                   mean/std/CI, t-tests, Wilcoxon, permutation, bootstrap, effect sizes, corrections,
                            correlations, Friedman/Nemenyi - NumPy only, checked against SciPy
``compare``                 the right test for the design (paired when seeds are shared), with multiple-comparison
                            correction; ``rank_summary`` for many data sets
``table``                   LaTeX (booktabs), Markdown, CSV or text
``use`` / ``context``       venue sizes and fonts, palettes, the look of the figures
``bar`` ``dot`` ``line`` ``box`` ``violin`` ``strip`` ``hist`` ``ecdf`` ``scatter`` ``tradeoff`` ``heatmap``
``paired`` ``forest`` ``cd_diagram`` ``facet``    the plots
``recommend`` / ``auto_plot``    which form suits the data, and why

Importing ``expost`` does not import matplotlib; the plotting names are loaded on first use.
"""
from __future__ import annotations

__version__ = '0.1.0'

from . import stats
from ._frame import Frame, format_p
from .compare import TESTS, Comparison, RankSummary, compare, rank_summary
from .data import Results, infer_direction, load
from .palettes import (NEUTRALS, Palette, PaletteReport, check_palette, diverging_cmap, get_palette, list_palettes,
                       palette_table, register_palette, sequential_cmap, show_palettes)
from .recommend import GOALS, Profile, Recommendation, Suggestion, auto_plot, profile, recommend
from .stats import *                                      # noqa: F401,F403  (the names in stats.__all__)
from .tables import Table, latex_escape, latex_table, make_table, markdown_table
from ._theme import Theme, theme
from .venues import Venue, get_venue, list_venues, parse_length, register_venue, venue_table

table = make_table

_LAZY = {}
for _name in ('use', 'context', 'figsize', 'figure', 'subplots', 'save', 'style_for', 'colors_for', 'set_colors',
              'reset_colors', 'panel_labels', 'caption', 'STYLES', 'MARKERS', 'LINESTYLES'):
    _LAZY[_name] = 'style'
for _name in ('bar', 'dot', 'box', 'violin', 'strip', 'line', 'scatter', 'tradeoff', 'heatmap', 'paired', 'forest',
              'cd_diagram', 'hist', 'ecdf', 'facet', 'shared_legend', 'draw', 'KINDS'):
    _LAZY[_name] = 'plots'
del _name


def __getattr__(name):
    """Load the plotting side (and with it matplotlib) the first time one of its names is used."""
    import importlib
    if name in _LAZY:
        value = getattr(importlib.import_module('.' + _LAZY[name], __name__), name)
        globals()[name] = value
        return value
    if name in ('style', 'plots'):
        return importlib.import_module('.' + name, __name__)
    raise AttributeError('module %r has no attribute %r' % (__name__, name))


def __dir__():
    return sorted(set(list(globals()) + list(_LAZY) + ['style', 'plots']))


__all__ = sorted(set(
    ['Frame', 'format_p', 'TESTS', 'Comparison', 'RankSummary', 'compare', 'rank_summary', 'Results', 'infer_direction', 'load',
     'NEUTRALS', 'Palette', 'PaletteReport', 'check_palette', 'diverging_cmap', 'get_palette', 'list_palettes',
     'palette_table', 'register_palette', 'sequential_cmap', 'show_palettes', 'GOALS', 'Profile', 'Recommendation',
     'Suggestion', 'auto_plot', 'profile', 'recommend', 'Table', 'latex_escape', 'latex_table', 'make_table',
     'markdown_table', 'table', 'Theme', 'theme', 'Venue', 'get_venue', 'list_venues', 'parse_length', 'register_venue',
     'venue_table', 'stats', '__version__'] + list(stats.__all__) + list(_LAZY)))
