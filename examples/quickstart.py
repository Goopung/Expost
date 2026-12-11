# -*- coding: utf-8 -*-
"""Quick start: from a file of runs to a figure, a table and the sentence for the caption.

    python examples/quickstart.py

The data are synthetic (see make_synthetic_data.py); the outputs go to examples/out/.
"""
import os

import matplotlib
matplotlib.use('Agg')                                    # write files; no window is needed

import expost                                            # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')

R = expost.load(os.path.join(HERE, 'data', 'synthetic_main.csv'))
print(R)                                                 # what was found, and which column was taken for what
print()
print(expost.recommend(R))                               # which figure suits these data, and why

ax = expost.auto_plot(R)                                 # draw the first suggestion
print('figure:  ' + ', '.join(expost.save(ax, os.path.join(OUT, 'main'), formats=('pdf', 'png'))))
print('caption: ' + expost.caption(ax))
print()

comparison = expost.compare(R, target='Ours', metric='rare_error')
print(comparison)                                        # one row per test: difference, interval, p-value, effect size
print(comparison.describe())                             # the sentence for the paper: which test, which correction
print()

table = expost.table(R, target='Ours')
print(table)                                             # as text; table.to_latex() is the booktabs version
print('table:   ' + table.save(os.path.join(OUT, 'main_table.tex')))
