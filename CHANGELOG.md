# Changelog

## 0.1.0

First version.

- **Data**: `load` reads CSV, TSV, JSON, JSON lines, lists of dicts and nested dicts (Excel, Parquet and DataFrames
  with pandas), works out which column is the method, the data set, the seed, the x axis and the values, and says
  what it guessed. `where=` keeps part of the rows and `method=["method", "setting"]` builds a name from several
  columns, so a run sheet can be read as it is. Empty cells of runs that have not finished are skipped and
  counted. `Results` filters, renames, reorders and rescales.
- **Safeguards while loading**: a warning when the same seed occurs twice in one cell, which means that a column
  telling two settings apart was not named and the settings were pooled; the warning names the column.
  `Results.pairing()` says whether the methods share all, some or none of their seeds. Lists given in a dict
  name no seeds: they are paired by position only when the methods have equally many values, and the results,
  the comparison, the table notes and the recommender say that the pairs were assumed (`Results.seeds_assumed`).
- **Statistics**: summaries and confidence intervals; paired, Welch, pooled and one-sample t-tests (also from
  summary statistics alone); Wilcoxon, Mann-Whitney, sign and permutation tests with exact p-values for small
  samples; ANOVA, Kruskal-Wallis, Friedman, Nemenyi; bootstrap intervals; effect sizes; correlations;
  corrections for multiple comparisons. SciPy is needed only for the Shapiro-Wilk test and for Nemenyi critical
  values outside the built-in table.
- **Comparison**: `compare` picks the test from the design of the data (paired on the seeds two methods have in
  common, Welch otherwise), corrects the p-values and reports in one sentence what it did. `rank_summary` ranks
  methods over many data sets.
- **Tables**: `table` writes booktabs LaTeX, Markdown, CSV and text, with the best and second-best results marked,
  significance marks and a caption that says what the numbers are.
- **Figures**: bar, dot, box, violin, strip, line, histogram, ECDF, scatter, trade-off, heat map, paired,
  forest and critical-difference plots, plus `facet` for one panel per data set or metric and `shared_legend`
  for grids you lay out yourself. Each figure carries a caption sentence (`caption`). Text is kept readable
  without hand-tuning: legends read along their rows, value labels are set vertically when they are wider than
  their mark, the numbers of a heat map shrink or are left out when the cells are too small, and labels at the
  ends of lines are joined to their lines.
- **Look**: 21 venues (column widths and lettering), 26 colour palettes with a colour-blindness check, 4 styles;
  one call to `use` changes every figure. A method keeps its colour across figures, and your own method keeps the
  accent colour.
- **Recommender**: `recommend` proposes charts for the data at hand and explains why, in English or Chinese;
  `auto_plot` draws the first. Its notes say which test `compare` will use on these data.
- **Command line**: `expost summary | compare | table | recommend | plot | palettes | venues`.
- **Files**: figures, tables and CSV files create the folder they are written to when it does not exist yet.
- **Examples and tests**: `examples/quickstart.py`, `examples/run_sheet.py` and a gallery of every chart on
  synthetic data. The test suite runs from a checkout with `python -m unittest discover -s tests`, or against
  an installed copy with `EXPOST_TEST_INSTALLED=1`; it also runs the code of both READMEs.
