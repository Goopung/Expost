# Gallery

Every picture below was drawn by `examples/gallery.py` on **synthetic data** (made-up numbers from
`examples/make_synthetic_data.py`), with the call shown above it. The sentence under each picture is
what `expost.caption(...)` returns for it: paste it into the figure caption.

## Grouped dot plot (what `auto_plot` picks for a few runs per cell)

```python
out = expost.auto_plot(R)
```

![Grouped dot plot (what `auto_plot` picks for a few runs per cell)](dot.png)

> Markers show the mean over 5 runs; error bars show ±1 standard deviation; small dots are the individual runs. Brackets: paired t-test (two-sided), p-values Holm-corrected within each group (* p<0.05, ** p<0.01, *** p<0.001).

## Bar chart with significance brackets

```python
out = expost.bar(R, metric="rare_error", sig=True)
```

![Bar chart with significance brackets](bar.png)

> Bars show the mean over 5 runs; error bars show ±1 standard deviation; small dots are the individual runs. Brackets: paired t-test (two-sided), p-values Holm-corrected within each group (* p<0.05, ** p<0.01, *** p<0.001).

## One method in colour, the rest in grey

```python
out = expost.bar(R, metric="rare_error", highlight="auto", values=True)
```

![One method in colour, the rest in grey](highlight.png)

> Bars show the mean over 5 runs; error bars show ±1 standard deviation; small dots are the individual runs.

## Two metrics, two panels (never two y axes)

```python
out = expost.facet(R, "dot", by="metric")
```

![Two metrics, two panels (never two y axes)](facet_metrics.png)

> Markers show the mean over 5 runs; error bars show ±1 standard deviation; small dots are the individual runs. One panel per metric.

## Learning curves with a band of one standard deviation

```python
out = expost.line(curves, group="Task A", end_labels=True)
```

![Learning curves with a band of one standard deviation](line.png)

> Lines show the mean over 4 runs; shaded bands show ±1 standard deviation.

## One panel per task, one shared legend

```python
out = expost.facet(curves, "line", letters=True)
```

![One panel per task, one shared legend](facet_line.png)

> Lines show the mean over 4 runs; shaded bands show ±1 standard deviation. One panel per task.

## Accuracy against cost, with the Pareto front

```python
out = expost.tradeoff(cost, x="latency_ms", y="accuracy")
```

![Accuracy against cost, with the Pareto front](tradeoff.png)

> Each marker is one method (mean over 3 runs; error bars: ±1 standard deviation in both directions). The dashed line is the Pareto front: no method on it is beaten on both axes at once.

## One metric against another, every run a point

```python
out = expost.scatter(R, x="normal_error", y="rare_error", group="Dataset A")
```

![One metric against another, every run a point](scatter.png)

> Each marker is one run.

## Differences to your method with confidence intervals

```python
out = expost.forest(R, target="Ours", metric="rare_error")
```

![Differences to your method with confidence intervals](forest.png)

> Markers show the mean difference with its 95% confidence interval; filled markers are significant at p<0.05 (paired t-test (two-sided), p-values Holm-corrected within each group).

## The same seeds under two methods

```python
out = expost.paired(R, methods=["Method C", "Ours"], group="Dataset A", metric="rare_error")
```

![The same seeds under two methods](paired.png)

> Each grey line is one seed measured under every method (5 seeds); black bars mark the means. Δ is the mean paired difference (Ours minus Method C) with its 95% confidence interval; p from a two-sided paired t-test.

## Critical-difference diagram over twelve data sets

```python
out = expost.cd_diagram(many)
```

![Critical-difference diagram over twelve data sets](cd.png)

> Critical-difference diagram: average rank of each method over 12 data sets (rank 1 is the best). Methods joined by a bar do not differ significantly (Nemenyi test, alpha = 0.05, CD = 2.18). Friedman test: chi-square = 58.52, df = 5, p = 2.5e-11.

## Methods by data sets, as differences to a baseline

```python
out = expost.heatmap(many, relative_to="Method A")
```

![Methods by data sets, as differences to a baseline](heatmap.png)

> Cell colour and number: difference in mean accuracy from Method A (same data set).

## Box plot (80 runs per method)

```python
out = expost.box(runs)
```

![Box plot (80 runs per method)](box.png)

> Boxes span the quartiles of 80 runs with the median as a line; whiskers reach the furthest run within 1.5 interquartile ranges; open dots are runs beyond the whiskers.

## Violin plot

```python
out = expost.violin(runs)
```

![Violin plot](violin.png)

> Violins show a Gaussian kernel density estimate (Scott bandwidth) of 80 runs, cut at the extreme runs; the thick bar is the interquartile range and the white dot the median.

## Strip plot: every run

```python
out = expost.strip(R, metric="rare_error", group="Dataset A")
```

![Strip plot: every run](strip.png)

> Each dot is one run (5 runs per category); the black line marks the mean.

## Histogram on common bins

```python
out = expost.hist(runs.filter(method=["Baseline", "Ours"]))
```

![Histogram on common bins](hist.png)

> Histogram of 80 runs per method on 11 common bins.

## Empirical cumulative distribution

```python
out = expost.ecdf(runs)
```

![Empirical cumulative distribution](ecdf.png)

> Empirical cumulative distribution of 80 runs per method.

## Your own grid: two plots, one legend, panel letters

```python
fig, axes = expost.subplots(1, 2)
expost.bar(R, metric="rare_error", ax=axes[0])
expost.bar(R, metric="normal_error", ax=axes[1])
expost.shared_legend(fig)
expost.panel_labels(axes)
out = fig
```

![Your own grid: two plots, one legend, panel letters](panels.png)

> Bars show the mean over 5 runs; error bars show ±1 standard deviation; small dots are the individual runs.

# One call, four looks

The same call after `expost.use(...)` with another venue, palette and style. Widths and lettering
follow the venue, so the pictures differ in size as they would on the page.

## The default look

```python
expost.use(venue="paper", palette="paper", style="paper")
out = expost.dot(R, metric="rare_error", group=["Dataset A", "Dataset B"])
```

![The default look](look_paper.png)

> Markers show the mean over 5 runs; error bars show ±1 standard deviation; small dots are the individual runs.

## ICML column, Okabe-Ito colours

```python
expost.use(venue="icml", palette="okabe-ito", style="paper")
out = expost.dot(R, metric="rare_error", group=["Dataset A", "Dataset B"])
```

![ICML column, Okabe-Ito colours](look_icml.png)

> Markers show the mean over 5 runs; error bars show ±1 standard deviation; small dots are the individual runs.

## Nature column, sans-serif, NPG colours, open frame

```python
expost.use(venue="nature", palette="npg", style="open")
out = expost.dot(R, metric="rare_error", group=["Dataset A", "Dataset B"])
```

![Nature column, sans-serif, NPG colours, open frame](look_nature.png)

> Markers show the mean over 5 runs; error bars show ±1 standard deviation; small dots are the individual runs.

## IEEE column, Tol bright colours, no grid

```python
expost.use(venue="ieee", palette="tol-bright", style="clean")
out = expost.dot(R, metric="rare_error", group=["Dataset A", "Dataset B"])
```

![IEEE column, Tol bright colours, no grid](look_ieee.png)

> Markers show the mean over 5 runs; error bars show ±1 standard deviation; small dots are the individual runs.

# Palettes

The dot marks the accent colour (your own method). The number is how many leading colours
stay distinct in every pairing for colour-blind readers.

```python
out = expost.show_palettes()
```

![palettes](palettes.png)
