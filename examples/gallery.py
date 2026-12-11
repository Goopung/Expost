# -*- coding: utf-8 -*-
"""Draw every kind of figure on the synthetic example data and write a gallery page.

    python examples/gallery.py

writes ``docs/gallery/*.png`` and ``docs/gallery/README.md`` (each picture with the call that made it and the
caption sentence the plot recorded). The numbers come from ``examples/make_synthetic_data.py``: they are made
up, and every picture says so.
"""
from __future__ import annotations

import io
import os
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt                                              # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
try:
    import expost                                                            # noqa: E402
except ImportError:                                      # a source checkout that has not been installed
    sys.path.insert(0, os.path.join(ROOT, 'src'))
    import expost                                                            # noqa: E402

DATA = os.path.join(ROOT, 'examples', 'data')
OUT = os.path.join(ROOT, 'docs', 'gallery')

# (file name, heading, code). The code is run as written and shown on the gallery page; it leaves the figure
# (or its axes) in ``out``. R, curves, many, cost and runs are the five example data sets.
FIGURES = [
    ('dot', 'Grouped dot plot (what `auto_plot` picks for a few runs per cell)',
     'out = expost.auto_plot(R)'),
    ('bar', 'Bar chart with significance brackets',
     'out = expost.bar(R, metric="rare_error", sig=True)'),
    ('highlight', 'One method in colour, the rest in grey',
     'out = expost.bar(R, metric="rare_error", highlight="auto", values=True)'),
    ('facet_metrics', 'Two metrics, two panels (never two y axes)',
     'out = expost.facet(R, "dot", by="metric")'),
    ('line', 'Learning curves with a band of one standard deviation',
     'out = expost.line(curves, group="Task A", end_labels=True)'),
    ('facet_line', 'One panel per task, one shared legend',
     'out = expost.facet(curves, "line", letters=True)'),
    ('tradeoff', 'Accuracy against cost, with the Pareto front',
     'out = expost.tradeoff(cost, x="latency_ms", y="accuracy")'),
    ('scatter', 'One metric against another, every run a point',
     'out = expost.scatter(R, x="normal_error", y="rare_error", group="Dataset A")'),
    ('forest', 'Differences to your method with confidence intervals',
     'out = expost.forest(R, target="Ours", metric="rare_error")'),
    ('paired', 'The same seeds under two methods',
     'out = expost.paired(R, methods=["Method C", "Ours"], group="Dataset A", metric="rare_error")'),
    ('cd', 'Critical-difference diagram over twelve data sets',
     'out = expost.cd_diagram(many)'),
    ('heatmap', 'Methods by data sets, as differences to a baseline',
     'out = expost.heatmap(many, relative_to="Method A")'),
    ('box', 'Box plot (80 runs per method)',
     'out = expost.box(runs)'),
    ('violin', 'Violin plot',
     'out = expost.violin(runs)'),
    ('strip', 'Strip plot: every run',
     'out = expost.strip(R, metric="rare_error", group="Dataset A")'),
    ('hist', 'Histogram on common bins',
     'out = expost.hist(runs.filter(method=["Baseline", "Ours"]))'),
    ('ecdf', 'Empirical cumulative distribution',
     'out = expost.ecdf(runs)'),
    ('panels', 'Your own grid: two plots, one legend, panel letters',
     'fig, axes = expost.subplots(1, 2)\n'
     'expost.bar(R, metric="rare_error", ax=axes[0])\n'
     'expost.bar(R, metric="normal_error", ax=axes[1])\n'
     'expost.shared_legend(fig)\n'
     'expost.panel_labels(axes)\n'
     'out = fig'),
]

# The same call under four looks: (file name, heading, arguments of expost.use)
LOOKS = [
    ('look_paper', 'The default look', dict(venue='paper', palette='paper', style='paper')),
    ('look_icml', 'ICML column, Okabe-Ito colours', dict(venue='icml', palette='okabe-ito', style='paper')),
    ('look_nature', 'Nature column, sans-serif, NPG colours, open frame', dict(venue='nature', palette='npg', style='open')),
    ('look_ieee', 'IEEE column, Tol bright colours, no grid', dict(venue='ieee', palette='tol-bright', style='clean')),
]
LOOK_CODE = 'out = expost.dot(R, metric="rare_error", group=["Dataset A", "Dataset B"])'


def stamp(fig):
    """Say on the picture itself that the numbers are made up."""
    fig.supxlabel('synthetic data', x=0.995, ha='right', fontsize=5, color='#8A8A8A')


def main():
    os.makedirs(OUT, exist_ok=True)
    data = {
        'R': expost.load(os.path.join(DATA, 'synthetic_main.csv')),
        'curves': expost.load(os.path.join(DATA, 'synthetic_curves.csv'), value='accuracy'),
        'many': expost.load(os.path.join(DATA, 'synthetic_many_datasets.csv')),
        'cost': expost.load(os.path.join(DATA, 'synthetic_tradeoff.csv')),
        'runs': expost.load(os.path.join(DATA, 'synthetic_returns.csv')),
    }
    page = ['# Gallery', '',
            'Every picture below was drawn by `examples/gallery.py` on **synthetic data** (made-up numbers from',
            '`examples/make_synthetic_data.py`), with the call shown above it. The sentence under each picture is',
            'what `expost.caption(...)` returns for it: paste it into the figure caption.', '']

    def draw(name, heading, code):
        ns = dict(data, expost=expost)
        exec(code, ns)                                   # the code shown on the page is the code that runs
        out = ns['out']
        fig = out if hasattr(out, 'savefig') else out.figure
        caption = expost.caption(out)
        stamp(fig)
        expost.save(fig, os.path.join(OUT, name + '.png'), dpi=200)
        plt.close('all')
        print('%-16s %s' % (name, heading))
        page.extend(['## ' + heading, '', '```python', code, '```', '', '![%s](%s.png)' % (heading, name), ''])
        if caption:
            page.extend(['> ' + caption, ''])

    expost.use(venue='paper', palette='paper', style='paper')
    for name, heading, code in FIGURES:
        draw(name, heading, code)

    page.extend(['# One call, four looks', '',
                 'The same call after `expost.use(...)` with another venue, palette and style. Widths and lettering',
                 'follow the venue, so the pictures differ in size as they would on the page.', ''])
    for name, heading, look in LOOKS:
        with expost.context(**look):
            args = ', '.join('%s="%s"' % kv for kv in look.items())
            draw(name, heading, 'expost.use(%s)\n%s' % (args, LOOK_CODE))

    page.extend(['# Palettes', '', 'The dot marks the accent colour (your own method). The number is how many leading colours',
                 'stay distinct in every pairing for colour-blind readers.', '', '```python',
                 'out = expost.show_palettes()', '```', '', '![palettes](palettes.png)', ''])
    expost.save(expost.show_palettes(), os.path.join(OUT, 'palettes.png'), dpi=200)
    plt.close('all')
    print('%-16s %s' % ('palettes', 'all built-in palettes'))

    with io.open(os.path.join(OUT, 'README.md'), 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(page).rstrip('\n') + '\n')
    print('wrote %d pictures and README.md to %s' % (len(FIGURES) + len(LOOKS) + 1, OUT))


if __name__ == '__main__':
    main()
