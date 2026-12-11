# -*- coding: utf-8 -*-
"""From a run sheet to a table and a figure, while the experiments are still running.

    python examples/run_sheet.py [sheet.csv]

A run sheet is the file many projects keep during the experiments: one row per planned run, and result
columns that are filled in as the jobs finish. This example reads such a sheet, keeps the training runs,
builds the method name from two columns and reports what is there so far. Without an argument it reads a
synthetic sheet (see make_synthetic_data.py). For your own sheet, pass its path and change the column names
in ROLES and WHERE, and the name in OURS.
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')                                    # write files; no window is needed

import expost                                            # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')
SHEET = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'data', 'synthetic_run_sheet.csv')

# Which column plays which part. Two columns name the method: "Ours" with the setting "no-gate" is an
# ablation and must not be pooled with "Ours" / "default" (expost.load warns when that happens).
ROLES = dict(method=['method', 'setting'], group='benchmark', seed='seed', value=['err_rare', 'err_normal'])
WHERE = {'type': 'train'}                                # leave the evaluation-only rows out
OURS = 'Ours / default'

R = expost.load(SHEET, where=WHERE, **ROLES)
print(R)                                                 # also counts the value cells that are still empty
if R.empty:
    sys.exit('No run has finished yet: there is nothing to report.')
expost.use(ours=OURS)                                    # the accent colour and the bold label go to this method

print()
print(R.summary(metric='err_rare'))                      # n, mean, std, standard error and interval per cell
print()
comparison = expost.compare(R, target=OURS, metric='err_rare')
print(comparison)                                        # unfinished cells: paired on the seeds both methods have
print(comparison.describe())
print()
table = expost.table(R, target=OURS)
print(table)
print('table:   ' + table.save(os.path.join(OUT, 'run_sheet_table.tex')))
ax = expost.auto_plot(R)
print('figure:  ' + ', '.join(expost.save(ax, os.path.join(OUT, 'run_sheet'), formats=('pdf', 'png'))))
print('caption: ' + expost.caption(ax))

if len(sys.argv) == 1:
    # A benchmark on which nothing has finished gives empty results that say so, not a table of blanks.
    pending = expost.load(SHEET, where=dict(WHERE, benchmark='Bench C'), **ROLES)
    print()
    print(pending)
