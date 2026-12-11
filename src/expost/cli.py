# -*- coding: utf-8 -*-
"""Command line: ``python -m expost <command> ...`` (``expost <command> ...`` once the package is installed).

    expost summary   runs.csv --value acc --method method --group dataset --seed seed
    expost compare   runs.csv --target Ours
    expost table     runs.csv --target Ours --format latex -o table.tex
    expost recommend runs.csv --lang zh
    expost plot      runs.csv -o fig.pdf --venue icml --palette okabe-ito
    expost palettes  [-o palettes.png]
    expost venues

Column roles that are not named are guessed from common column names (``method``/``model``,
``dataset``/``task``, ``seed``/``run``, ``step``/``epoch``); what was guessed is printed.
"""
from __future__ import annotations

import argparse
import sys
import warnings

from . import __version__


def _emit(text, path=None):
    """Print, or write a UTF-8 file when a path is given (its folder is created when it does not exist yet)."""
    text = text if text.endswith('\n') else text + '\n'
    if path:
        from ._frame import write_text
        write_text(path, text)
        sys.stderr.write('wrote %s\n' % path)
        return
    try:
        sys.stdout.write(text)
    except UnicodeEncodeError:                           # a console that cannot show the characters
        enc = sys.stdout.encoding or 'ascii'
        sys.stdout.write(text.encode(enc, 'replace').decode(enc))


def _role(value):
    """A column name, a list of names for ``a,b`` (their labels are joined), or False for the literal
    'none' (the data has no such column: do not guess)."""
    if value is None:
        return None
    if value.strip().lower() == 'none':
        return False
    parts = [p.strip() for p in value.split(',') if p.strip()]
    return parts if len(parts) > 1 else value


def _load(args):
    from .data import load, pooled_message
    roles = {}
    if args.value:
        cols = [c for item in args.value for c in item.split(',') if c]
        roles['value'] = cols[0] if len(cols) == 1 else cols
    for name in ('method', 'group', 'seed', 'x'):
        v = _role(getattr(args, name))
        if isinstance(v, list) and name in ('seed', 'x'):
            raise ValueError('--%s takes one column, got %r' % (name, getattr(args, name)))
        if v is not None:
            roles[name] = v
    if args.metric_column:
        roles['metric'] = args.metric_column
    where = {}
    for item in args.where or []:
        if '=' not in item:
            raise ValueError('--where expects COLUMN=VALUE (several values: COLUMN=a,b), got %r' % item)
        col, val = item.split('=', 1)
        vals = val.split(',')
        where[col] = vals[0] if len(vals) == 1 else vals
    if where:
        roles['where'] = where
    if args.higher_is_better:
        roles['higher_is_better'] = True
    elif args.lower_is_better:
        roles['higher_is_better'] = False
    with warnings.catch_warnings():                      # pooled runs are reported below, in the words of the shell
        warnings.filterwarnings('ignore', message='expost.load: the same seed', category=UserWarning)
        R = load(args.file, **roles)
    pooled = R.pooled
    if R.empty:
        raise ValueError('no numeric values found in %s for these columns (are the runs finished?)' % args.file)
    for note in R.notes:
        if not (pooled and note.startswith('the same seed occurs more than once')):
            sys.stderr.write('note: %s\n' % note)
    if R.n_dropped:
        sys.stderr.write('note: %d empty value cell%s skipped\n' % (R.n_dropped, '' if R.n_dropped == 1 else 's'))
    if pooled:
        sys.stderr.write('warning: %s\n' % pooled_message(shell=True, **pooled))
    if args.scale:
        R = R.scale(args.scale)
    return R


def _data_options(p):
    p.add_argument('file', help='CSV, TSV, JSON or JSON-lines file with the results (xlsx and parquet need pandas)')
    g = p.add_argument_group('columns')
    g.add_argument('--value', nargs='+', metavar='COL', help='column(s) holding the numbers; several columns are several metrics')
    g.add_argument('--method', metavar='COL', help='column naming the method (COL1,COL2 joins two columns, e.g. method,setting)')
    g.add_argument('--group', metavar='COL', help='column naming the data set / task ("none": there is none; COL1,COL2 joins)')
    g.add_argument('--seed', metavar='COL', help='column naming the seed / run ("none": there is none)')
    g.add_argument('--x', metavar='COL', help='column with an ordered setting such as the training step ("none": there is none)')
    g.add_argument('--metric-column', metavar='COL', help='column naming the metric, for files with one value column')
    g.add_argument('--where', action='append', metavar='COL=VALUE',
                   help='keep only matching rows (repeatable; COL=a,b for several values)')
    d = g.add_mutually_exclusive_group()
    d.add_argument('--higher-is-better', action='store_true',
                   help='larger values are better (default: guessed from the metric name)')
    d.add_argument('--lower-is-better', action='store_true', help='smaller values are better')
    g.add_argument('--scale', type=float, metavar='F', help='multiply the values by F (100 turns fractions into percent)')
    p.add_argument('--metric', help='the metric to analyse when there are several')


def _cmd_summary(args):
    R = _load(args)
    frame = R.summary(metric=args.metric, x='last')
    body = {'markdown': frame.to_markdown, 'csv': frame.to_csv, 'text': frame.to_text}[args.format]()
    head = repr(R).split('\n')[0] + '\n\n' if (args.format == 'text' and not args.output) else ''
    _emit(head + body, args.output)


def _cmd_compare(args):
    from .compare import compare
    R = _load(args)
    if not args.reference and not args.target:
        raise ValueError('compare needs --reference NAME (every method against a baseline) or --target NAME (your method '
                         'against the others)')
    c = compare(R, reference=args.reference, target=args.target, against=args.against, metric=args.metric, test=args.test,
                correction=args.correction, family=args.family, alternative=args.alternative)
    body = {'markdown': c.to_markdown, 'csv': c.to_csv, 'text': c.to_text}[args.format]()
    _emit(body + ('\n\n' + c.describe() if args.format == 'text' else ''), args.output)


def _cmd_table(args):
    from .tables import make_table
    R = _load(args)
    kw = dict(fmt=args.fmt, digits=args.digits, marks=args.marks, family=args.family)
    if args.metric:
        kw['metric'] = args.metric
    if args.target:
        kw['target'] = args.target
    if args.reference:
        kw['reference'] = args.reference
    t = make_table(R, **kw)
    fmt = args.format
    if fmt is None:
        ext = args.output.rsplit('.', 1)[-1].lower() if (args.output and '.' in args.output) else ''
        fmt = {'tex': 'latex', 'md': 'markdown', 'csv': 'csv', 'txt': 'text'}.get(ext, 'text' if not args.output else 'latex')
    body = {'latex': t.to_latex, 'markdown': t.to_markdown, 'csv': t.to_csv, 'text': t.to_text}[fmt]()
    _emit(body, args.output)
    for note in t.notes:
        sys.stderr.write('note: %s\n' % note)


def _cmd_recommend(args):
    from .recommend import recommend
    R = _load(args)
    _emit(str(recommend(R, metric=args.metric, goal=args.goal, lang=args.lang, top=args.top)))


def _cmd_plot(args):
    import matplotlib
    matplotlib.use('Agg')
    from . import style
    from .recommend import auto_plot
    R = _load(args)
    look = {}
    for name in ('venue', 'palette', 'style', 'font'):
        if getattr(args, name):
            look[name] = getattr(args, name)
    if args.fontsize:
        look['fontsize'] = args.fontsize
    if args.ours:
        look['ours'] = args.ours
    style.use(**look)
    kw = {}
    if args.width:
        kw['width'] = args.width
    if args.highlight:
        kw['highlight'] = args.highlight
    if args.sig:
        kw['sig'] = True
    out = auto_plot(R, kind=args.kind, metric=args.metric, goal=args.goal, explain=(args.kind == 'auto'), lang=args.lang, **kw)
    formats = [f for item in (args.formats or []) for f in item.split(',') if f]
    for path in style.save(out, args.output, formats=formats or None, dpi=args.dpi):
        sys.stderr.write('wrote %s\n' % path)
    cap = style.caption(out)
    if cap:
        _emit('Caption: ' + cap)


def _cmd_palettes(args):
    from .palettes import palette_table, show_palettes
    if args.output:
        import matplotlib
        matplotlib.use('Agg')
        fig = show_palettes()
        fig.savefig(args.output, dpi=200)
        sys.stderr.write('wrote %s\n' % args.output)
    _emit(palette_table().to_text(digits=3))


def _cmd_venues(args):
    from .venues import venue_table
    _emit(venue_table().to_text(digits=4))


def build_parser():
    p = argparse.ArgumentParser(prog='expost', description='From experiment results to the tables and figures of a paper.')
    p.add_argument('--version', action='version', version='expost ' + __version__)
    sub = p.add_subparsers(dest='command', metavar='command')

    s = sub.add_parser('summary', help='mean, standard deviation, standard error and confidence interval per cell')
    _data_options(s)
    s.add_argument('--format', choices=('text', 'markdown', 'csv'), default='text')
    s.add_argument('-o', '--output', help='write to this file instead of the terminal')
    s.set_defaults(func=_cmd_summary)

    s = sub.add_parser('compare', help='significance tests between methods, with multiple-comparison correction')
    _data_options(s)
    s.add_argument('--reference', help='compare every method against this one')
    s.add_argument('--target', help='compare this method (yours) against the others')
    s.add_argument('--against', default='all', help='"all" (default) or "best": only the strongest other method')
    s.add_argument('--test', default='auto', help='auto (paired t-test when seeds are shared, else Welch), paired-t, welch, '
                                                  'wilcoxon, mannwhitney, permutation, sign')
    s.add_argument('--correction', default='holm', help='holm (default), bonferroni, fdr_bh, none ...')
    s.add_argument('--family', default='group', choices=('group', 'all'),
                   help='correct the p-values within each group (default) or over all comparisons')
    s.add_argument('--alternative', default='two-sided', choices=('two-sided', 'greater', 'less'))
    s.add_argument('--format', choices=('text', 'markdown', 'csv'), default='text')
    s.add_argument('-o', '--output')
    s.set_defaults(func=_cmd_compare)

    s = sub.add_parser('table', help='a result table: LaTeX (booktabs), Markdown, CSV or text')
    _data_options(s)
    s.add_argument('--target', help='your method: marks where it is significantly better than the best other method')
    s.add_argument('--reference', help='a baseline: marks the methods that differ significantly from it')
    s.add_argument('--fmt', default='mean±std', help='cell content: mean±std (default), mean±sem, mean±ci, mean, mean(std), '
                                                     'median[iqr]')
    s.add_argument('--digits', type=int, default=2)
    s.add_argument('--marks', default='stars', choices=('stars', 'dagger'))
    s.add_argument('--family', default='group', choices=('group', 'all'),
                   help='correct the marks within each column (default) or over the whole table (stricter)')
    s.add_argument('--format', choices=('latex', 'markdown', 'csv', 'text'), help='default: from the extension of --output')
    s.add_argument('-o', '--output')
    s.set_defaults(func=_cmd_table)

    s = sub.add_parser('recommend', help='which figure suits this data, and why')
    _data_options(s)
    s.add_argument('--goal', help='compare, trend, distribution, difference, ranking, tradeoff, relation or table')
    s.add_argument('--lang', help='en or zh (default: the environment variable EXPOST_LANG, else en)')
    s.add_argument('--top', type=int, default=4)
    s.set_defaults(func=_cmd_recommend)

    s = sub.add_parser('plot', help='draw the recommended figure (or the one named with --kind)')
    _data_options(s)
    s.add_argument('-o', '--output', required=True, help='file to write; the extension picks the format (pdf, png, svg ...)')
    s.add_argument('--formats', nargs='+', metavar='FMT', help='write several formats next to each other, e.g. pdf png')
    s.add_argument('--kind', default='auto', help='auto (default), bar, dot, line, box, violin, strip, hist, ecdf, heatmap, '
                                                  'paired, forest, cd, or facet:<kind> for one panel per group')
    s.add_argument('--goal', help='what the figure is for (see "recommend")')
    s.add_argument('--venue', help='icml, neurips, cvpr, ieee, nature ... (see "expost venues")')
    s.add_argument('--palette', help='paper, okabe-ito, tol-bright, npg, aaas ... (see "expost palettes")')
    s.add_argument('--style', help='paper, open, clean or minimal')
    s.add_argument('--font', help='serif, sans or a font name')
    s.add_argument('--fontsize', type=float)
    s.add_argument('--width', help='single, double, 60%%, 88mm ...')
    s.add_argument('--ours', help='the label of your own method (gets the accent colour)')
    s.add_argument('--highlight', help='emphasise this label and grey out the others ("auto": your method)')
    s.add_argument('--sig', action='store_true', help='add significance brackets')
    s.add_argument('--dpi', type=float, help='resolution of raster formats (default 600)')
    s.add_argument('--lang', help='language of the explanation: en or zh')
    s.set_defaults(func=_cmd_plot)

    s = sub.add_parser('palettes', help='list the built-in palettes with their colour-blind checks')
    s.add_argument('-o', '--output', help='also draw the swatches into this image file')
    s.set_defaults(func=_cmd_palettes)

    s = sub.add_parser('venues', help='list the built-in venues with their column widths and fonts')
    s.set_defaults(func=_cmd_venues)
    return p


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, 'func', None):
        parser.print_help()
        return 2
    try:
        args.func(args)
    except (KeyError, ValueError, TypeError, OSError) as exc:
        msg = exc.args[0] if (isinstance(exc, KeyError) and exc.args) else str(exc)
        sys.stderr.write('expost: error: %s\n' % msg)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
