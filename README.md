# Expost

**From experiment results to the tables and figures of a paper.**

`expost` (*ex post*: what happens after the runs have finished) reads your results and produces what goes into
the paper: mean ± standard deviation, significance tests with the corrections reviewers ask about, booktabs
tables, and figures drawn at the column width and lettering of the venue you submit to. One call switches every
figure to another venue or colour palette, and a recommender says which chart suits the data at hand, and why.

[中文说明](README.zh-CN.md) · [Gallery of every chart](docs/gallery/README.md) · [Changelog](CHANGELOG.md)

<p align="center">
<img src="docs/gallery/dot.png" width="32%" alt="Grouped dot plot with significance brackets">
<img src="docs/gallery/tradeoff.png" width="32%" alt="Trade-off plot with the Pareto front">
<img src="docs/gallery/forest.png" width="32%" alt="Forest plot of differences">
</p>
<p align="center"><img src="docs/gallery/facet_line.png" width="97%" alt="Learning curves, one panel per task"></p>

*All pictures here were drawn by the package from **synthetic data** (`examples/make_synthetic_data.py`); the
method and data set names are generic on purpose.*

## Contents

[Install](#install) · [Quick start](#quick-start) · [The look](#the-look-venue-palette-style) ·
[Loading results](#loading-results) · [Statistics](#statistics) · [Comparing methods](#comparing-methods) ·
[Tables](#tables) · [Figures](#figures) · [Colours](#colours) · [Which chart?](#which-chart-the-recommender) ·
[Command line](#command-line) · [What the defaults do](#what-the-defaults-do-and-why) ·
[Tested and not tested](#tested-and-not-tested) · [Limits](#limits) · [Related packages](#related-packages)

## Install

The package is not on PyPI. Install it from this folder (the one that holds `pyproject.toml`):

```bash
pip install .            # NumPy and Matplotlib are the only requirements
pip install ".[all]"     # adds pandas and SciPy, both optional
```

It needs Python 3.8 or newer, NumPy 1.20 or newer and Matplotlib 3.5 or newer. pandas is used only for
DataFrames and for `.xlsx` and `.parquet` files. SciPy is used only for the Shapiro-Wilk test and for Nemenyi
critical values outside the built-in table (more than 50 methods, or a level other than 0.10, 0.05 and 0.01);
every other test is implemented in the package and checked against SciPy in the test suite.

## Quick start

```python
import expost

R = expost.load("examples/data/synthetic_main.csv")     # CSV, TSV, JSON, Excel, a DataFrame, a dict ...
print(R)                                                 # what was found, and which column was taken for what
print(expost.recommend(R))                               # which figure suits these data, and why

ax = expost.auto_plot(R)                                 # draw the first suggestion
expost.save(ax, "out/main", formats=("pdf", "png"))      # fonts embedded in the PDF, 600 dpi for the PNG
print(expost.caption(ax))                                # the sentence for the figure caption

print(expost.compare(R, target="Ours", metric="rare_error"))    # tests, effect sizes, corrected p-values
expost.table(R, target="Ours").save("out/main_table.tex")       # booktabs: best in bold, second best underlined
```

The file has one row per run (`method, dataset, seed, rare_error, normal_error`). `print(R)` reports how it was
read, so that a wrong guess is caught before it reaches a table:

```text
Results(150 values | 5 methods | 3 groups | 2 metrics (rare_error, normal_error) | 5 runs per cell, paired by seed)
  method taken from column 'method'
  group taken from column 'dataset'
  seed taken from column 'seed'
  numeric column(s) 'rare_error', 'normal_error' taken as the value
```

The recommender answers with ranked suggestions, the line of code for each, and notes on the statistics
(shortened here):

```text
Data: 5 methods x 3 datasets, metric "rare_error" (lower is better), 5 runs per cell on shared
      seeds. Other metrics: normal_error.

 1. Grouped dot plot    <- recommended
    expost.dot(results, metric="rare_error", sig=True)
    Within a dataset the means differ by only 12% of their level, which bars starting at zero
    would flatten. Grouped dot plot: one cluster per dataset, markers at the mean with ±1
    standard deviation, and the 5 runs beside them.

 2. Table
    print(expost.make_table(results).to_latex())
    ...
Notes
  - All methods share their seeds, so comparisons use paired tests (expost.compare does this by
    itself), which are more sensitive than unpaired ones. With 5 pairs a Wilcoxon signed-rank
    test cannot go below p = 0.0625; the paired t-test (the default) can.
  - 12 comparisons against one method: p-values are Holm-corrected within each dataset by
    default, so that a few lucky ones do not pass as findings.
```

Every figure carries the sentence that describes it, written from what was actually drawn and tested:

```text
Markers show the mean over 5 runs; error bars show ±1 standard deviation; small dots are the individual
runs. Brackets: paired t-test (two-sided), p-values Holm-corrected within each group (* p<0.05, ** p<0.01,
*** p<0.001).
```

`examples/quickstart.py` is this example as a script, and `examples/run_sheet.py` starts from a run sheet whose
runs are not all finished.

## The look: venue, palette, style

The default look is that of a two-column paper on US letter: Times lettering at 7 pt, a 0.4 pt frame with
outward ticks, a hairline grid, 0.9 pt lines, markers with a thin black edge and a legend without a frame.
Figures are drawn at their final size (one column is 3.31 in, the text width 7 in), so they go into LaTeX with
`\includegraphics{...}` and no scaling, and the lettering comes out at the size you chose.

```python
expost.use(venue="icml", palette="okabe-ito")            # from here on: ICML column width, Okabe-Ito colours
ax = expost.bar(R, metric="rare_error", sig=True)
expost.save(ax, "out/main_icml.pdf")

with expost.context(venue="nature", palette="npg", style="open"):    # only inside this block
    fig = expost.facet(R, "dot", metric="rare_error")
    expost.save(fig, "out/main_nature.pdf")

expost.use(venue="paper", palette="paper")               # back to the default look
print(expost.theme())
```

The same call, `expost.dot(R, metric="rare_error", group=["Dataset A", "Dataset B"])`, under four looks:

| default (`paper`) | `venue="icml"`, `palette="okabe-ito"` |
| --- | --- |
| <img src="docs/gallery/look_paper.png" width="100%"> | <img src="docs/gallery/look_icml.png" width="100%"> |
| **`venue="nature"`, `palette="npg"`, `style="open"`** | **`venue="ieee"`, `palette="tol-bright"`, `style="clean"`** |
| <img src="docs/gallery/look_nature.png" width="100%"> | <img src="docs/gallery/look_ieee.png" width="100%"> |

`expost.use` also takes `font` (`"serif"`, `"sans"` or a font name), `fontsize`, `grid`, `scale` (for slides
and posters), `ours` (see [Colours](#colours)), `cjk` (a Chinese, Japanese or Korean fallback font is added
automatically when one is installed) and `tex=True` (typeset with LaTeX). The four styles are `paper` (full
frame, hairline grid), `open` (no top and right frame lines, horizontal hairlines only), `clean` (full frame,
no grid) and `minimal` (no top and right frame lines, no grid).

### Venues

A venue fixes the column width, the text width and the lettering. `width="single"` and `width="double"` in any
plotting call (and in `expost.figsize`, `expost.subplots`) refer to it; `"60%"`, `"88mm"`, `"3.3in"` and plain
numbers (inches) also work.

| Venue | Column | Text width | Lettering | Width checked | Also answers to |
| --- | --- | --- | --- | --- | --- |
| `paper` | 3.312 in | 7.000 in | serif, 7 pt | yes | default |
| `neurips` | 5.500 in | 5.500 in | serif, 8 pt | yes | nips |
| `iclr` | 5.500 in | 5.500 in | serif, 8 pt | yes | |
| `colm` | 5.500 in | 5.500 in | serif, 8 pt | yes | |
| `icml` | 3.250 in | 6.750 in | serif, 7 pt | yes | |
| `aistats` | 3.250 in | 6.750 in | serif, 7 pt | yes | |
| `uai` | 3.250 in | 6.750 in | serif, 7 pt | yes | |
| `aaai` | 3.300 in | 6.975 in | serif, 7 pt | yes | |
| `cvpr` | 3.250 in | 6.875 in | serif, 7 pt | yes | iccv, wacv |
| `eccv` | 4.800 in | 4.800 in | serif, 7 pt | yes | accv, lncs, miccai |
| `jmlr` | 6.000 in | 6.000 in | serif, 8 pt | yes | |
| `tmlr` | 6.500 in | 6.500 in | serif, 8 pt | yes | |
| `ieee` | 3.500 in | 7.160 in | serif, 7 pt | yes | tpami, tnnls, tip, tits, tiv, tkde, tmi, tcyb, tro, tsp, icra, iros, icassp, ieeetran |
| `nature` | 89 mm | 183 mm | sans, 7 pt | **no** | ncomms, natmi, nmeth, naturecommunications, naturemachineintelligence, naturemethods |
| `science` | 57 mm | 184 mm | sans, 7 pt | **no** | sciadv, scienceadvances, sciencerobotics |
| `pnas` | 87 mm | 178 mm | sans, 7 pt | **no** | |
| `cell` | 85 mm | 174 mm | sans, 7 pt | **no** | cellpress, neuron, patterns |
| `acl` | 77 mm | 160 mm | serif, 7 pt | **no** | emnlp, naacl, eacl, coling, tacl, arr, aclrollingreview |
| `acm` | 3.330 in | 7.000 in | serif, 7 pt | **no** | kdd, www, sigir, chi, cikm, wsdm, recsys, acmmm, siggraph, tog, sigconf |
| `elsevier` | 90 mm | 190 mm | serif, 7 pt | **no** | neurocomputing, neuralnetworks, patternrecognition, informationsciences, aij, media |
| `springer` | 84 mm | 174 mm | sans, 8 pt | **no** | ijcv, mlj, machinelearning |

"Checked" means the width was taken from the style file (through the tables of the `tueplots` package), for
IEEE from the publisher's graphics guidance, and for `paper` computed from the page geometry. The rows marked
**no** were written down from memory of the author guidelines and have not been compared with the current ones:
check them before you rely on them. The lettering size (7 or 8 pt) is a choice of this package, not a rule
quoted from the venue; change it with `fontsize=`. Templates change from year to year, so the safe way is to
measure your own document and register it:

```latex
\typeout{column: \the\columnwidth, text: \the\textwidth}   % prints the widths in pt to the LaTeX log
```

```python
print(expost.venue_table())                              # widths, lettering, and which entries were checked
expost.register_venue("thesis", single="418.25pt", fontsize=9)  # \the\textwidth of your own document class
with expost.context(venue="thesis"):
    print(expost.figsize("single"))
```

### Palettes

<p align="center"><img src="docs/gallery/palettes.png" width="62%" alt="The built-in palettes"></p>

The dot marks the accent colour, which goes to your own method. "Safe" (the number at the end of each row) is
how many leading colours stay distinct in every pairing for readers with a red-green colour-vision deficiency:
the smallest colour difference under simulated protanopia and deuteranopia (Machado et al., 2009) stays at 8
or more in OKLab units × 100. It is the number of series you can tell apart by colour alone; the threshold is
a working heuristic, not a standard. Tritanopia is reported by `expost.check_palette` but not counted.

| Palette | Colours | Safe | Where the values come from |
| --- | --- | --- | --- |
| `paper` | 8 | 4 | this package: the hues of the default look, ordered so that the first four are safe |
| `okabe-ito` | 8 | 6 | Okabe & Ito, Color Universal Design |
| `tol-bright` | 7 | 6 | Paul Tol's colour schemes |
| `tol-vibrant` | 7 | 5 | Paul Tol's colour schemes |
| `tol-muted` | 9 | 6 | Paul Tol's colour schemes |
| `tol-high-contrast` | 3 | 3 | Paul Tol's colour schemes |
| `tol-light` | 8 | 5 | Paul Tol's colour schemes |
| `npg` | 10 | 4 | R package ggsci (after Nature Publishing Group figures) |
| `aaas` | 10 | 3 | R package ggsci (after Science figures) |
| `nejm` | 8 | 3 | R package ggsci (after NEJM figures) |
| `lancet` | 9 | 2 | R package ggsci (after Lancet figures) |
| `jama` | 7 | 3 | R package ggsci (after JAMA figures) |
| `jco` | 10 | 6 | R package ggsci (after Journal of Clinical Oncology figures) |
| `tab10` | 10 | 2 | Matplotlib's default cycle |
| `tableau10` | 10 | 4 | Tableau 10, values as in d3-scale-chromatic |
| `seaborn-deep` | 10 | 2 | seaborn |
| `seaborn-colorblind` | 10 | 5 | seaborn |
| `set1` | 9 | 2 | ColorBrewer |
| `set2` | 8 | 3 | ColorBrewer |
| `dark2` | 8 | 3 | ColorBrewer |
| `paired` | 12 | 4 | ColorBrewer |
| `petroff10` | 10 | 7 | Petroff (2021), accessible colour sequences |
| `petroff8` | 8 | 8 | Petroff (2021) |
| `petroff6` | 6 | 6 | Petroff (2021) |
| `ibm` | 5 | 5 | IBM Design Language |
| `grayscale` | 4 | 4 | this package, for print without colour |

The journal palettes (`npg`, `aaas`, `nejm`, `lancet`, `jama`, `jco`) are the journal-*inspired* palettes of
ggsci. No journal prescribes them, and no venue requires a particular palette; what venues do ask for is that
figures remain readable without colour, which is why marker shapes and line styles differ too.

```python
print(expost.palette_table())                            # every palette with its colour-blindness checks
print(expost.check_palette(["#B2182B", "#2166AC", "#DD7733"]))  # check colours of your own
expost.register_palette("lab", ["#0B3954", "#FF6663", "#BFD7EA"], accent=1)
fig = expost.show_palettes(["paper", "okabe-ito", "npg", "lab"])
expost.save(fig, "out/palettes.png", dpi=200)
```

## Loading results

`expost.load` takes a file (`.csv`, `.tsv`, `.json`, `.jsonl`; `.xlsx` and `.parquet` with pandas), a pandas
DataFrame, a list of dicts or nested dicts. Each row is one run. The columns play roles: the **method**, the
**group** (data set, task, benchmark), the **seed**, an optional **x** (training step, budget, noise level) and
one or more **value** columns (the metrics). Roles are guessed from common column names (`method`/`model`,
`dataset`/`task`, `seed`/`run`, `step`/`epoch`) and reported; name them when the guess is wrong.

```python
# A file: the roles are guessed from the column names. Name them when the guess is wrong.
R = expost.load("examples/data/synthetic_main.csv", method="method", group="dataset", seed="seed",
                value=["rare_error", "normal_error"])

# Plain Python: {method: runs} or {method: {data set: runs}}.
small = expost.load({"Baseline": [71.2, 70.8, 71.5], "Ours": [72.9, 72.4, 73.1]}, metric="accuracy")

# Numbers copied from another paper: (mean, standard deviation, number of runs).
theirs = expost.Results.from_summary({"Baseline": (71.2, 0.4, 5), "Ours": (72.9, 0.5, 5)}, metric="accuracy")
print(expost.compare(theirs, reference="Baseline"))      # Welch's t-test from the summary statistics

# Learning curves: {method: array of shape (seeds, steps)}.
import numpy as np
rng = np.random.default_rng(0)
logged = expost.Results.from_curves({"Baseline": rng.random((4, 20)).cumsum(axis=1),
                                     "Ours": 1.1 * rng.random((4, 20)).cumsum(axis=1)},
                                    x=np.arange(1, 21) * 500, metric="reward")

# A run sheet with unfinished runs: keep some rows, build the method name from two columns.
sheet = expost.load("examples/data/synthetic_run_sheet.csv", where={"type": "train"},
                    method=["method", "setting"], group="benchmark", seed="seed", value=["err_rare", "err_normal"])
print(sheet)

# Reshape: keep, rename, reorder, rescale.
part = R.filter(group=["Dataset A", "Dataset B"]).rename(methods={"Ours": "Ours (full)"})
print(R.summary(metric="rare_error").where(method="Ours"))
```

Things the loader does so that a table cannot be quietly wrong:

- **Unfinished runs.** Empty cells and the usual spellings of "missing" are skipped and counted
  (`36 empty value cells skipped`). Results in which nothing has finished say so
  (`Results(no values: all 30 value cells are empty or not numbers)`) and refuse to be tabulated or plotted.
- **Pooled settings.** If the same seed occurs twice in one cell, a column that tells the runs apart was
  probably not named, and two settings were averaged as one method. The loader warns and names the column:
  `rows that differ in column 'setting' were pooled ... make it part of the method (method=['method', 'setting'])`.
- **Which way is better.** It is guessed from the metric's name (`error`, `loss`, `fid` are lower-is-better;
  `accuracy`, `f1`, `reward` are higher-is-better) and decides what "best" means in tables and plots. The guess
  is only a default: pass `higher_is_better=True` or `False`, or a dict per metric, when it is wrong or unknown.
- **Pairing.** Methods that ran on the same seeds are compared with paired tests. While runs are missing, two
  methods are paired on the seeds they have in common, and the comparison says how many those were. Lists in
  a dict name no seeds: value *i* of every method is taken as the same seed when the methods have equally many
  values, and the runs are left unpaired when they do not. The results say which was assumed when they are
  printed, and so do the comparison, the notes of a table and the recommender when a paired test rests on
  it; `paired=True` or `paired=False` settles it yourself.

A `Results` object also gives `values`, `stat`, `summary`, `matrix`, `to_dataframe`, `to_csv`, `order`,
`scale`, and the shortcuts `R.compare(...)`, `R.table(...)`, `R.recommend(...)` and `R.plot(...)`.

## Statistics

The functions work on plain lists and arrays, without loading anything. A test returns an object that prints
as one line, carries `statistic`, `pvalue`, `df`, `estimate`, `ci`, `effect` and `notes`, and unpacks like
SciPy's results (`statistic, pvalue = expost.ttest_paired(a, b)`).

```python
ours = [72.9, 72.4, 73.1, 72.6, 73.3]                    # five seeds
base = [71.2, 70.8, 71.5, 71.4, 71.0]                    # the same five seeds

print(expost.mean_std(ours))                             # sample standard deviation (n - 1)
print(expost.mean_ci(ours))                              # mean with its 95% confidence interval
print(expost.ttest_paired(ours, base))                   # same seeds: paired t-test
print(expost.ttest_welch(ours, base))                    # different seeds: Welch's t-test
print(expost.wilcoxon(ours, base))                       # says that five pairs cannot reach p < 0.05
print(expost.permutation_test(ours, base, paired=True))  # exact for small samples
print(expost.bootstrap_ci(ours, base, stat=lambda a, b: a.mean() - b.mean(), paired=True))
print(expost.hedges_g(ours, base, paired=True))          # effect size, corrected for small samples
print(expost.adjust_pvalues([0.01, 0.04, 0.03], method="holm"))
print(expost.ttest_from_stats(72.9, 0.5, 5, 71.2, 0.4, 5))      # from the numbers in a table
print(expost.choose_test(5, paired=True))                # which test, and why
```

```text
(72.86, 0.36469165057620695)
(72.86, 72.40717550703401, 73.31282449296599)
paired t-test: statistic = 9.481, df = 4, p = 0.0006906, estimate = 1.68, 95% CI [1.188, 2.172], Cohen's d_z = 4.24
Welch's t-test: statistic = 8.102, df = 7.574, p = 5.439e-05, estimate = 1.68, 95% CI [1.197, 2.163], Cohen's d = 5.12
Wilcoxon signed-rank test: statistic = 0, p = 0.0625, estimate = 1.6, rank-biserial r = 1 (exact)
  note: with 5 non-zero pairs the smallest possible two-sided p-value is 0.0625, so this test cannot reach p < 0.05
paired permutation test (mean): statistic = 1.68, p = 0.0625, estimate = 1.68 (exact, 32 sign patterns)
  note: the smallest possible two-sided p-value at these sample sizes is 0.0625
1.68, 95% CI [1.38, 2.02] (bootstrap percentile)
3.3919500056404397
[0.03 0.06 0.06]
Welch's t-test: statistic = 5.937, df = 7.632, p = 0.0004161, estimate = 1.7, 95% CI [1.034, 2.366], Cohen's d = 3.75 (from summary statistics)
('paired-t', 'the methods share 5 seeds, so each seed is its own control and the paired t-test removes the seed-to-seed variation; a Wilcoxon or sign-flip test cannot go below p = 0.0625 at this sample size')
```

| For | Functions |
| --- | --- |
| Summaries | `describe`, `mean_std`, `sem`, `mean_ci`, `trim_mean`, `iqm`, `bootstrap_ci` |
| Two methods | `ttest_paired`, `ttest_welch`, `ttest_ind`, `ttest_1samp`, `ttest_from_stats`, `wilcoxon`, `mannwhitney`, `sign_test`, `permutation_test` |
| Several methods | `anova_oneway`, `kruskal`, `friedman`, `rank_matrix`, `nemenyi_q`, `nemenyi_cd`, `cd_cliques` |
| Effect sizes | `cohens_d`, `hedges_g`, `cliffs_delta`, `prob_superiority` |
| Multiple comparisons | `adjust_pvalues` (Holm, Bonferroni, Šidák, Hochberg, Benjamini-Hochberg, Benjamini-Yekutieli), `significance_marks` |
| Correlation | `pearsonr`, `spearmanr`, `kendalltau`, `partial_corr`, `corr` |
| Choosing and checking | `choose_test`, `min_pvalue`, `shapiro` (needs SciPy) |

## Comparing methods

`expost.compare` runs the tests over a whole set of results: every method against a reference, your method
against all others, or all pairs. With `test="auto"` it uses the paired t-test when the two methods share seeds
and Welch's t-test otherwise; `"wilcoxon"`, `"mannwhitney"`, `"permutation"`, `"sign"` and `"student"` can be
asked for by name. P-values are corrected for multiple comparisons, by Holm's method within each data set unless
you say otherwise (`correction=`, `family="all"`).

```python
c = expost.compare(R, target="Ours", metric="rare_error")       # Ours against every other method
print(c.describe())                                      # the sentence for the paper
print(len(c.significant(0.05)), "of", len(c), "comparisons are significant")
print(c.lookup("Ours", "Baseline", group="Dataset A")["p_adj"])

best = expost.compare(R, target="Ours", against="best", family="all")   # only the strongest competitor
rank = expost.compare(R, target="Ours", test="wilcoxon", correction="fdr_bh", metric="rare_error")
print(best.describe())
print(rank.describe())
```

```text
paired t-test (two-sided), p-values Holm-corrected within each group
12 of 12 comparisons are significant
9.048482074315602e-06
paired t-test (two-sided), p-values Holm-corrected over all 6 comparisons
Wilcoxon signed-rank test (two-sided), p-values Benjamini-Hochberg-corrected within each group
```

Each row holds both means, the difference with its confidence interval, the test, the statistic, the raw and
the corrected p-value, the significance mark and an effect size. `describe()` states what was done, in the words
a methods section needs; it never claims a correction that was not applied.

With many data sets, the question "which method is better overall" is answered with ranks (Demšar, 2006):

```python
many = expost.load("examples/data/synthetic_many_datasets.csv")  # 6 methods on 12 data sets
print(expost.rank_summary(many))                         # mean ranks, Friedman test, Nemenyi critical difference
ax = expost.cd_diagram(many)
expost.save(ax, "out/ranks.pdf")
print(expost.caption(ax))
```

```text
method    mean_rank
--------  ---------
Ours          1.167
Method D      1.833
Method C      3.083
Method E      3.917
Method B          5
Method A          6
Friedman test: chi2 = 58.52, df = 5, p = 2.452e-11; Iman-Davenport F = 436.1, df = (5, 55), p = 6.322e-43 (n = 12 blocks, k = 6 treatments)
Nemenyi critical difference (alpha = 0.05): 2.176
```

<p align="center"><img src="docs/gallery/cd.png" width="55%" alt="Critical-difference diagram"></p>

## Tables

```python
t = expost.table(R, target="Ours", digits=1)
print(t)                                                 # aligned text in a terminal, Markdown in a notebook
print(t.to_latex(label="tab:main"))                      # also: t.to_markdown(), t.to_csv(), t.save("x.tex")
print(t.caption_hint)                                    # what the numbers and the marks mean

sem = expost.table(R, metric="rare_error", fmt="mean±sem", bold="tied")
grouped = expost.table(R, metric="rare_error", labels={"rare_error": "Rare error (%)"},
                       row_groups={"Prior work": ["Baseline", "Method A", "Method B", "Method C"], "This paper": ["Ours"]})
grouped.save("out/rare_table.tex", caption="Rare-scenario error.", label="tab:rare")
print(sem)
print(open("out/rare_table.tex", encoding="utf-8").read())
```

`print(t)` shows the table as text, with `[ ]` for bold and `_ _` for underlined:

```text
Method    Dataset A / rare_error  Dataset A / normal_error  Dataset B / rare_error  Dataset B / normal_error  ...
--------  ----------------------  ------------------------  ----------------------  ------------------------
Baseline  41.8 ± 0.3              _14.1 ± 0.1_              35.8 ± 0.1              _13.1 ± 0.1_
Method A  39.6 ± 0.5              [14.0 ± 0.1]              33.6 ± 0.7              [13.0 ± 0.1]
Method B  39.3 ± 0.3              [14.0 ± 0.1]              33.1 ± 0.3              _13.1 ± 0.1_
Method C  _38.9 ± 0.4_            [14.0 ± 0.1]              _32.9 ± 0.4_            [13.0 ± 0.1]
Ours      [36.9 ± 0.4***]         14.2 ± 0.1                [31.0 ± 0.5***]         13.2 ± 0.1
```

and the LaTeX needs only `\usepackage{booktabs}`:

```latex
\begin{tabular}{@{}l cc cc cc@{}}
\toprule
 & \multicolumn{2}{c}{Dataset A} & \multicolumn{2}{c}{Dataset B} & \multicolumn{2}{c}{Dataset C}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}
Method & rare\_error & normal\_error & rare\_error & normal\_error & rare\_error & normal\_error\\
\midrule
Baseline & 41.8{\scriptsize$\,\pm\,$0.3} & \underline{14.1{\scriptsize$\,\pm\,$0.1}} & ...\\
...
Ours & \textbf{36.9{\scriptsize$\,\pm\,$0.4}}$^{***}$ & 14.2{\scriptsize$\,\pm\,$0.1} & ...\\
\bottomrule
\end{tabular}
\caption{Mean $\pm$ standard deviation over 5 runs; lower is better. Best result per column in bold, second
best underlined. *, **, ***: Ours better than the strongest other method of the column at $p<$0.05, 0.01,
0.001 (paired t-test (two-sided), one comparison per group and metric, p-values not corrected for multiple
comparisons).}
```

- Values are ranked after rounding, so numbers that look the same are marked together (three methods share
  the bold 14.0 above).
- `bold="tied"` also bolds every result that is not significantly worse than the best, the honest choice when
  there are few seeds.
- `target="Ours"` marks where your method is significantly better than the strongest other method of the
  column; `reference="Baseline"` instead marks every method that is significantly better than the baseline.
  The caption says which test and which correction were used.
- `fmt` is `"mean±std"`, `"mean±sem"`, `"mean±ci"`, `"mean"`, `"mean(std)"`, `"median"` or `"median[iqr]"`.

## Figures

| Function | Shows | Typical use |
| --- | --- | --- |
| `bar`, `dot` | mean with error bars and the individual runs; brackets with `sig=True` | a few runs per method |
| `box`, `violin`, `strip` | the distribution of the runs | twenty runs or more |
| `hist`, `ecdf` | histogram, cumulative distribution | one or a few large samples |
| `line` | a metric against the x role, with a band or error bars | learning curves, sweeps |
| `scatter` | one marker per run or method on two metrics, with a correlation | do two metrics move together? |
| `tradeoff` | quality against cost with the Pareto front | accuracy against latency or parameters |
| `heatmap` | methods by data sets (or by x) as a coloured table | many cells; differences to a baseline |
| `paired` | each seed joined across methods | does the gain hold seed by seed? |
| `forest` | differences with confidence intervals | effect sizes and their uncertainty |
| `cd_diagram` | average ranks with the Nemenyi critical difference | many data sets |
| `facet` | any of the above, one panel per data set or metric, one legend | grids |

```python
curves = expost.load("examples/data/synthetic_curves.csv", value="accuracy")    # the step column becomes x
fig = expost.facet(curves, "line")                       # one panel per task under one legend
expost.save(fig, "out/curves.pdf")
ax = expost.line(curves, group="Task A", end_labels=True)        # names at the line ends, no legend

cost = expost.load("examples/data/synthetic_tradeoff.csv")
ax = expost.tradeoff(cost, x="latency_ms", y="accuracy")         # with the Pareto front
expost.save(ax, "out/tradeoff.pdf")

runs = expost.load("examples/data/synthetic_returns.csv")        # 80 runs per method
ax = expost.box(runs)                                    # also: violin, strip, hist, ecdf

ax = expost.forest(R, target="Ours", metric="rare_error")        # differences with confidence intervals
ax = expost.heatmap(many, relative_to="Method A")        # differences to a baseline, centred at zero
ax = expost.paired(R, methods=["Method C", "Ours"], group="Dataset A", metric="rare_error")
ax = expost.scatter(R, x="normal_error", y="rare_error", corr="spearman")
print(expost.caption(ax))
```

<p align="center">
<img src="docs/gallery/line.png" width="32%" alt="Line plot with labels at the line ends">
<img src="docs/gallery/box.png" width="32%" alt="Box plot">
<img src="docs/gallery/paired.png" width="32%" alt="Paired plot">
</p>
<p align="center"><img src="docs/gallery/heatmap.png" width="97%" alt="Heat map of differences to a baseline"></p>

Every plotting function returns the Matplotlib axes (`facet` returns the figure), accepts `ax=` to draw into
axes of your own, and takes `labels={"rare_error": "Rare error (%)"}` to rename anything that is printed. The
[gallery](docs/gallery/README.md) shows each chart with the call that drew it.

For a layout of your own, `expost.subplots` gives axes sized for the venue:

```python
fig, axes = expost.subplots(1, 2, width="double")        # the full text width of the venue
expost.bar(R, metric="rare_error", ax=axes[0])
expost.bar(R, metric="normal_error", ax=axes[1])
expost.shared_legend(fig)                                # one legend above both panels
expost.panel_labels(axes)                                # (a), (b)
expost.save(fig, "out/two_panels.pdf")

print(expost.figsize("single"), expost.figsize("60%"), expost.figsize("88mm"))
```

<p align="center"><img src="docs/gallery/panels.png" width="97%" alt="Two panels with a shared legend"></p>

## Colours

A label keeps its colour, marker and line style in every figure of a session, so a method looks the same in
Figure 2 and in Figure 7. Your own method gets the palette's accent colour, the circle marker and a heavier
mark; it is recognised by its name (`Ours`, `Proposed`, 本文, 本方法) unless you name it with `use(ours=...)`.
`use(ours=False)` treats all methods alike.

```python
expost.use(ours="Method C")                              # which method is yours (default: a label like "Ours")
ax = expost.dot(R, metric="rare_error", highlight="auto")        # yours in colour, the others in grey
expost.set_colors({"Baseline": "#808D99"})               # pin a colour to a label
print(expost.colors_for(["Baseline", "Method C", "Ours"]))
expost.use(ours="auto")
expost.reset_colors()                                    # forget the assignments and the pinned colours
```

<p align="center"><img src="docs/gallery/highlight.png" width="45%" alt="One method in colour, the rest in grey"></p>

## Which chart? The recommender

`expost.recommend` measures the data (how many methods, data sets, runs and metrics; whether seeds are shared;
how large the differences are next to the level of the values; whether there is an ordered setting) and applies
rules that are written down in one place, `src/expost/recommend.py`. Each suggestion comes with its reason and
the line of code; `goal=` moves the forms that serve a purpose to the top (`compare`, `trend`, `distribution`,
`difference`, `ranking`, `tradeoff`, `relation`, `table`); `lang="zh"` answers in Chinese.

```python
rec = expost.recommend(R, goal="difference", lang="zh")  # say what the figure is for; English or Chinese
print(rec)
print(rec.best.code())                                   # the line to paste into your script
ax = rec.plot()                                          # or draw it right away
ax = expost.auto_plot(R, kind="heatmap")                 # your own choice of form, same look
print(expost.caption(ax))
```

With `lang="zh"` (or the environment variable `EXPOST_LANG=zh`) the advice comes in Chinese:

```text
数据：5 个方法 × 3 个 dataset，指标“rare_error”（越低越好），每格 5 次运行（各方法共用种子）。其
      他指标：normal_error。

 1. 森林图（差值及置信区间）    ← 推荐
    expost.forest(results, metric="rare_error", target="Ours")
    每个 dataset 上，Ours 与其他各方法的差值及 95% 置信区间：效应大小和不确定性一目了然。
    ...
```

| The data | What it puts first | Because |
| --- | --- | --- |
| a metric against an ordered setting (step, budget, noise level) | line plot; one panel per data set when there are several | a trend is read from the shape of a line |
| one quantity with fewer than twenty runs | a sentence (mean ± standard deviation, number of runs), no figure | a figure would add nothing |
| twenty or more runs per method | box plot; then violin (rated higher from fifty runs), ECDF, histogram | enough runs for quartiles and densities |
| a few runs per method, differences under 20% of the level of the values | dot plot | bars starting at zero would flatten the differences |
| a few runs per method, larger differences | dot plot, then bars from zero (bars first when there is one value per method) | the runs stay visible; lengths can be compared |
| two methods on the same seeds | paired plot, next to the dot plot | shows whether the gain holds seed by seed |
| methods by data sets, up to 18 cells and 6 methods | grouped dots or bars; one panel per data set when their levels are more than 2.5 times apart | on a shared axis the lower data sets would be squashed |
| more cells than that | a table, then a heat map | readers look these numbers up |
| three or more methods on five or more data sets | critical-difference diagram (first from ten data sets) | "better overall" is a question about ranks |
| a cost metric and a quality metric, three or more methods | trade-off plot with the Pareto front | no single number orders the methods |
| several metrics | one table, or one panel per metric | never two y axes |

The order of the suggestions comes from scores set by these rules, so it is a reasoned default and not a
verdict: print the recommendation and read the reasons. The notes that come with it are part of the advice:
which test `expost.compare` will run on these data, how many comparisons are corrected for, how many colours
of the palette are safe for the number of methods, and what is missing (a metric whose direction is unknown,
cells without runs, a single run per cell).

## Command line

Everything above is also available without writing Python, as `expost` after installation or as
`python -m expost`:

```bash
expost summary   examples/data/synthetic_main.csv --metric rare_error
expost compare   examples/data/synthetic_main.csv --target Ours --metric rare_error --against best
expost table     examples/data/synthetic_main.csv --target Ours --metric rare_error -o out/main_table.tex
expost recommend examples/data/synthetic_main.csv --lang zh --top 2
expost plot      examples/data/synthetic_main.csv -o out/main.pdf --venue icml --palette okabe-ito
expost plot      examples/data/synthetic_run_sheet.csv --where type=train --method method,setting \
                 --group benchmark --seed seed --value err_rare err_normal --ours "Ours / default" -o out/sheet.png
expost palettes  -o out/palettes.png
expost venues
```

The data options are the same for every command: `--value`, `--method`, `--group`, `--seed`, `--x`,
`--metric-column`, `--where COL=VALUE`, `--scale`, `--higher-is-better` and `--lower-is-better`. `expost plot`
also takes `--kind`, `--goal`, `--style`, `--font`, `--fontsize`, `--width`, `--ours`, `--highlight`, `--sig`,
`--formats` and `--dpi`, and prints the chosen form, the reason for it and the caption sentence. Notes and
warnings go to the error stream, so the output of `summary`, `compare` and `table` can be piped into a file.

## What the defaults do, and why

- **The spread is the sample standard deviation** (n − 1), and every caption says what the error bars are:
  standard deviation, standard error or a confidence interval (`error="std"`, `"sem"`, `"ci"`).
- **The runs are shown.** With twelve runs or fewer per cell, the individual runs are drawn next to the mean,
  because a bar with an error bar hides whether there were three runs or thirty.
- **Bars start at zero**, always. When the differences are small next to the level of the values, the
  recommender proposes a dot plot, which may zoom in, instead of cutting the axis of a bar chart.
- **One y axis.** Two metrics get two panels or a table. In a plot with two y axes, the crossing points depend
  on the axis ranges and not on the data.
- **Colour is never the only cue.** Markers and line styles differ as well, and the recommender says how many
  colours of the palette are safe for the number of methods you show.
- **P-values are corrected** when a figure or a table carries several comparisons, and the caption says how.
  A table that makes one comparison per column says that these are not corrected.
- **The paired t-test is the default for shared seeds**, because with five seeds a Wilcoxon signed-rank test
  cannot go below p = 0.0625. With so few pairs the t-test leans on the normality of the differences (the
  comparison notes this when three pairs or fewer are left); `expost.permutation_test` and
  `expost.bootstrap_ci` are there as a check.
- **Files are ready for submission**: PDF and EPS with embedded TrueType fonts (type 42, no Type 3 fonts),
  SVG with real text, PNG at 600 dpi, on a white background at the exact size.

## Tested and not tested

The test suite covers the statistics (against SciPy and against worked examples), the loader, the tables, every
chart, the recommender, the command line, the packaging, and the Python blocks of both READMEs, which are run in
order with warnings treated as errors. It runs straight from a checkout, with no installation:

```bash
python -m unittest discover -s tests
```

What was run for this version:

- the whole suite on **one** setup: Python 3.11, NumPy 2.3, Matplotlib 3.11, SciPy 1.17 and pandas 3.0 on
  Windows 11, once against the source and once against the wheel built from it and installed into an empty
  folder;
- the suite again with SciPy and pandas made unimportable: everything passes, and the cross-checks that need
  them are skipped;
- the command-line examples of this page, as written, with the installed `expost` command;
- a compile of every file under Python 3.14, with warnings as errors (syntax only: NumPy and Matplotlib were
  not installed for that Python, so nothing was executed there).

What was **not** run: the declared minimum versions (Python 3.8, NumPy 1.20, Matplotlib 3.5), Linux and macOS,
and `tex=True`. The source is written for the old versions: a test rejects syntax and standard-library names
newer than Python 3.8, and the newer Matplotlib calls that are used have fallbacks. That was checked by
reading the code, not by running it, so until someone runs the suite on an older setup, treat that support as
intended and not as verified. Nothing in the package is specific to Windows, but fonts differ between systems
(the fallback order is Times New Roman, Times, Nimbus Roman, TeX Gyre Termes, Liberation Serif, STIX, DejaVu
Serif).

## Limits

- **Venue widths** marked "no" in the table above were not checked against the current guidelines.
- **Journal palettes** are ggsci's journal-inspired colours, not official ones.
- **The default palette** is safe for colour-blind readers in its first four colours only. With more methods,
  rely on the markers, or use `okabe-ito` or `petroff8`.
- **Chinese, Japanese and Korean labels** work through a fallback font, but a label that mixes such text with
  `$math$` shows missing glyphs. Keep mathematics in labels of its own.
- **`tex=True`** has not been tested here; it needs a LaTeX installation with the packages `type1cm`,
  `type1ec` and `underscore`.
- **Global state.** The first plotting call applies the look to Matplotlib's global settings, like
  `plt.style.use`. Use `expost.context(...)` to limit a change to one block.
- **Not included**: Bayesian comparison, mixed-effects models, interactive charts, and three-dimensional plots.

## Related packages

`expost` joins steps that other packages do one at a time, and borrows from them:
[tueplots](https://github.com/pnkraemer/tueplots) (figure sizes for venues; several widths here come from its
tables), [SciencePlots](https://github.com/garrettj403/SciencePlots) (Matplotlib styles),
[ggsci](https://github.com/nanxstats/ggsci) (the journal-inspired palettes),
[rliable](https://github.com/google-research/rliable) (interquartile means and stratified bootstrap for
reinforcement learning), [autorank](https://github.com/sherbold/autorank) (automatic choice of ranking tests),
[statannotations](https://github.com/trevismd/statannotations) (significance brackets for seaborn),
and of course SciPy, statsmodels and seaborn. If you need only one of these steps, they are fine choices.

## Development

```bash
python -m unittest discover -s tests          # the whole suite, on the source in this folder
python examples/make_synthetic_data.py        # rewrite the example data (fixed seed)
python examples/gallery.py                    # redraw docs/gallery and its page
python -m pip wheel . --no-deps -w dist       # build the wheel (offline: add --no-build-isolation --no-index)
```

The tests put the `src` folder of the checkout first on the import path, so they test the source next to them
whether or not a copy is installed. To test an installed copy instead (the wheel you just built, for example),
set the environment variable `EXPOST_TEST_INSTALLED=1`. The two example scripts (`examples/quickstart.py`,
`examples/run_sheet.py`) are written the way you would write your own, so they need the package installed.

## Licence

MIT, see [LICENSE](LICENSE). The palettes keep the credit of their authors; their sources are listed in
`expost.palette_table()`.
