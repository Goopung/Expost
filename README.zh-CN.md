# Expost

**从实验结果到论文里的表和图。**

`expost`（*ex post*，意思是“事后”：实验跑完之后要做的事）读入你的实验结果，产出论文里要用的东西：
均值 ± 标准差、带多重比较校正的显著性检验、booktabs 表格，以及按投稿会议或期刊的栏宽和字号画好的图。
改一个参数，所有图就换成另一个会议/期刊的版式或另一套配色。它还会看数据，推荐适合用哪种图，并说明理由。

[English](README.md) · [全部图表示例](docs/gallery/README.md) · [更新记录](CHANGELOG.md)

<p align="center">
<img src="docs/gallery/dot.png" width="32%" alt="带显著性括号的分组点图">
<img src="docs/gallery/tradeoff.png" width="32%" alt="带帕累托前沿的权衡图">
<img src="docs/gallery/forest.png" width="32%" alt="差值的森林图">
</p>
<p align="center"><img src="docs/gallery/facet_line.png" width="97%" alt="学习曲线，每个任务一幅小图"></p>

*这里的图片全部由本包用**合成数据**画出（`examples/make_synthetic_data.py`），方法名和数据集名都是特意取的通用名字。*

## 目录

[安装](#安装) · [快速上手](#快速上手) · [外观](#外观) · [读入结果](#读入结果) · [统计](#统计) ·
[方法比较](#方法比较) · [表格](#表格) · [图](#图) · [颜色](#颜色) · [选哪种图](#选哪种图) ·
[命令行](#命令行) · [默认做法及理由](#默认做法及理由) · [测试范围](#测试范围) · [局限](#局限) ·
[相关的包](#相关的包)

## 安装

这个包还没有发布到 PyPI。在本文件夹（有 `pyproject.toml` 的那一层）里安装：

```bash
pip install .            # 只依赖 NumPy 和 Matplotlib
pip install ".[all]"     # 另外装上 pandas 和 SciPy，两者都是可选的
```

需要 Python 3.8 及以上、NumPy 1.20 及以上、Matplotlib 3.5 及以上。pandas 只在读写 DataFrame 以及
`.xlsx`、`.parquet` 文件时用到。SciPy 只在两处用到：Shapiro-Wilk 检验，以及内置表之外的 Nemenyi
临界值（方法多于 50 个，或显著性水平不是 0.10、0.05、0.01）。其余检验都由本包自己实现，并在测试里与
SciPy 的结果逐一对照。

## 快速上手

```python
import expost

R = expost.load("examples/data/synthetic_main.csv")     # CSV、TSV、JSON、Excel、DataFrame、字典等都可以
print(R)                                                 # 读到了什么，哪一列被当成了什么
print(expost.recommend(R))                               # 这份数据适合画什么图，为什么

ax = expost.auto_plot(R)                                 # 直接画出排第一的建议
expost.save(ax, "out/main", formats=("pdf", "png"))      # PDF 内嵌字体，PNG 为 600 dpi
print(expost.caption(ax))                                # 图注里可以直接用的一句话

print(expost.compare(R, target="Ours", metric="rare_error"))    # 检验、效应量、校正后的 p 值
expost.table(R, target="Ours").save("out/main_table.tex")       # booktabs 表：最优加粗，次优下划线
```

这个文件每行是一次运行（`method, dataset, seed, rare_error, normal_error`）。`print(R)` 会说明它是怎么读的，
这样猜错的地方在进入表格之前就能发现：

```text
Results(150 values | 5 methods | 3 groups | 2 metrics (rare_error, normal_error) | 5 runs per cell, paired by seed)
  method taken from column 'method'
  group taken from column 'dataset'
  seed taken from column 'seed'
  numeric column(s) 'rare_error', 'normal_error' taken as the value
```

推荐器给出排好序的建议，每条都附一行代码和理由，最后是统计方面的备注（下面有删节）。默认输出英文；
加上 `lang="zh"`，或者设置环境变量 `EXPOST_LANG=zh`，就输出中文（见[选哪种图](#选哪种图)）：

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

每幅图都带着一句描述它的话，是根据实际画出的内容和实际做的检验写出来的：

```text
Markers show the mean over 5 runs; error bars show ±1 standard deviation; small dots are the individual
runs. Brackets: paired t-test (two-sided), p-values Holm-corrected within each group (* p<0.05, ** p<0.01,
*** p<0.001).
```

`examples/quickstart.py` 就是这个例子的脚本版；`examples/run_sheet.py` 从一张还有实验没跑完的运行表开始。

## 外观

默认外观是 US letter 纸双栏论文的样子：7 pt 的 Times 字体，0.4 pt 的边框，刻度朝外，极细的网格线，
0.9 pt 的线条，标记带细黑边，图例不加框。图按最终尺寸绘制（单栏 3.31 英寸，版心宽 7 英寸），所以在
LaTeX 里直接 `\includegraphics{...}` 即可，不需要缩放，图中文字就是你选的字号。

```python
expost.use(venue="icml", palette="okabe-ito")            # 从这里开始：ICML 的栏宽，Okabe-Ito 配色
ax = expost.bar(R, metric="rare_error", sig=True)
expost.save(ax, "out/main_icml.pdf")

with expost.context(venue="nature", palette="npg", style="open"):    # 只在这个代码块里生效
    fig = expost.facet(R, "dot", metric="rare_error")
    expost.save(fig, "out/main_nature.pdf")

expost.use(venue="paper", palette="paper")               # 换回默认外观
print(expost.theme())
```

同一行代码 `expost.dot(R, metric="rare_error", group=["Dataset A", "Dataset B"])` 在四种外观下的效果：

| 默认（`paper`） | `venue="icml"`, `palette="okabe-ito"` |
| --- | --- |
| <img src="docs/gallery/look_paper.png" width="100%"> | <img src="docs/gallery/look_icml.png" width="100%"> |
| **`venue="nature"`, `palette="npg"`, `style="open"`** | **`venue="ieee"`, `palette="tol-bright"`, `style="clean"`** |
| <img src="docs/gallery/look_nature.png" width="100%"> | <img src="docs/gallery/look_ieee.png" width="100%"> |

`expost.use` 还可以设置：`font`（`"serif"`、`"sans"` 或某个字体名）、`fontsize`、`grid`、`scale`（做幻灯片和海报
时整体放大）、`ours`（见[颜色](#颜色)）、`cjk`（系统里装有中日韩字体时会自动加为后备字体）和 `tex=True`（用
LaTeX 排版文字）。四种样式是：`paper`（完整边框，细网格）、`open`（去掉上、右边框，只留横向细线）、
`clean`（完整边框，无网格）和 `minimal`（去掉上、右边框，无网格）。

### 会议和期刊（venue）

venue 决定栏宽、版心宽度和图中文字的字体字号。所有画图函数（以及 `expost.figsize`、`expost.subplots`）里的
`width="single"` 和 `width="double"` 指的就是它的单栏宽和版心宽；也可以写 `"60%"`、`"88mm"`、`"3.3in"`
或者直接写数字（英寸）。

| Venue | 单栏 | 版心宽 | 图中文字 | 宽度是否核对过 | 别名 |
| --- | --- | --- | --- | --- | --- |
| `paper` | 3.312 in | 7.000 in | 衬线，7 pt | 是 | default |
| `neurips` | 5.500 in | 5.500 in | 衬线，8 pt | 是 | nips |
| `iclr` | 5.500 in | 5.500 in | 衬线，8 pt | 是 | |
| `colm` | 5.500 in | 5.500 in | 衬线，8 pt | 是 | |
| `icml` | 3.250 in | 6.750 in | 衬线，7 pt | 是 | |
| `aistats` | 3.250 in | 6.750 in | 衬线，7 pt | 是 | |
| `uai` | 3.250 in | 6.750 in | 衬线，7 pt | 是 | |
| `aaai` | 3.300 in | 6.975 in | 衬线，7 pt | 是 | |
| `cvpr` | 3.250 in | 6.875 in | 衬线，7 pt | 是 | iccv, wacv |
| `eccv` | 4.800 in | 4.800 in | 衬线，7 pt | 是 | accv, lncs, miccai |
| `jmlr` | 6.000 in | 6.000 in | 衬线，8 pt | 是 | |
| `tmlr` | 6.500 in | 6.500 in | 衬线，8 pt | 是 | |
| `ieee` | 3.500 in | 7.160 in | 衬线，7 pt | 是 | tpami, tnnls, tip, tits, tiv, tkde, tmi, tcyb, tro, tsp, icra, iros, icassp, ieeetran |
| `nature` | 89 mm | 183 mm | 无衬线，7 pt | **否** | ncomms, natmi, nmeth, naturecommunications, naturemachineintelligence, naturemethods |
| `science` | 57 mm | 184 mm | 无衬线，7 pt | **否** | sciadv, scienceadvances, sciencerobotics |
| `pnas` | 87 mm | 178 mm | 无衬线，7 pt | **否** | |
| `cell` | 85 mm | 174 mm | 无衬线，7 pt | **否** | cellpress, neuron, patterns |
| `acl` | 77 mm | 160 mm | 衬线，7 pt | **否** | emnlp, naacl, eacl, coling, tacl, arr, aclrollingreview |
| `acm` | 3.330 in | 7.000 in | 衬线，7 pt | **否** | kdd, www, sigir, chi, cikm, wsdm, recsys, acmmm, siggraph, tog, sigconf |
| `elsevier` | 90 mm | 190 mm | 衬线，7 pt | **否** | neurocomputing, neuralnetworks, patternrecognition, informationsciences, aij, media |
| `springer` | 84 mm | 174 mm | 无衬线，8 pt | **否** | ijcv, mlj, machinelearning |

“核对过”的意思是：宽度取自官方样式文件（通过 `tueplots` 包整理的表）；IEEE 的取自出版方的图片尺寸说明；
`paper` 的由页面设置算出。标 **否** 的几行是凭对投稿指南的记忆写下的，没有和现行版本核对过，用之前请先
自己核对。字号（7 或 8 pt）是本包的选择，不是引自会议或期刊的规定，可以用 `fontsize=` 修改。模板每年都
可能变，最稳妥的办法是量一下你自己的文档，然后注册进来：

```latex
\typeout{column: \the\columnwidth, text: \the\textwidth}   % 把宽度（单位 pt）写进 LaTeX 日志
```

```python
print(expost.venue_table())                              # 各 venue 的宽度、字号，以及哪些核对过
expost.register_venue("thesis", single="418.25pt", fontsize=9)  # 你自己文档类的 \the\textwidth
with expost.context(venue="thesis"):
    print(expost.figsize("single"))
```

### 配色

<p align="center"><img src="docs/gallery/palettes.png" width="62%" alt="内置配色"></p>

带圆点的是强调色，留给你自己的方法。“安全数”（每行末尾的数字）是指：对红绿色觉障碍的读者来说，前多少
种颜色在任意两两组合下都分得清。具体做法是模拟红色盲和绿色盲（Machado 等，2009），要求最小色差不低于 8
（OKLab 距离 × 100）。也就是只靠颜色能区分的系列数。这个阈值是经验值，不是标准。蓝黄色盲的结果
`expost.check_palette` 会给出，但不计入这个数。

| 配色 | 颜色数 | 安全数 | 颜色值的来源 |
| --- | --- | --- | --- |
| `paper` | 8 | 4 | 本包：默认外观的色相，排序保证前四种是安全的 |
| `okabe-ito` | 8 | 6 | Okabe 和 Ito 的 Color Universal Design |
| `tol-bright` | 7 | 6 | Paul Tol 的配色方案 |
| `tol-vibrant` | 7 | 5 | Paul Tol 的配色方案 |
| `tol-muted` | 9 | 6 | Paul Tol 的配色方案 |
| `tol-high-contrast` | 3 | 3 | Paul Tol 的配色方案 |
| `tol-light` | 8 | 5 | Paul Tol 的配色方案 |
| `npg` | 10 | 4 | R 包 ggsci（仿 Nature 系列期刊的图） |
| `aaas` | 10 | 3 | R 包 ggsci（仿 Science 的图） |
| `nejm` | 8 | 3 | R 包 ggsci（仿 NEJM 的图） |
| `lancet` | 9 | 2 | R 包 ggsci（仿 Lancet 的图） |
| `jama` | 7 | 3 | R 包 ggsci（仿 JAMA 的图） |
| `jco` | 10 | 6 | R 包 ggsci（仿 Journal of Clinical Oncology 的图） |
| `tab10` | 10 | 2 | Matplotlib 的默认颜色循环 |
| `tableau10` | 10 | 4 | Tableau 10，取值同 d3-scale-chromatic |
| `seaborn-deep` | 10 | 2 | seaborn |
| `seaborn-colorblind` | 10 | 5 | seaborn |
| `set1` | 9 | 2 | ColorBrewer |
| `set2` | 8 | 3 | ColorBrewer |
| `dark2` | 8 | 3 | ColorBrewer |
| `paired` | 12 | 4 | ColorBrewer |
| `petroff10` | 10 | 7 | Petroff (2021) 的无障碍颜色序列 |
| `petroff8` | 8 | 8 | Petroff (2021) |
| `petroff6` | 6 | 6 | Petroff (2021) |
| `ibm` | 5 | 5 | IBM Design Language |
| `grayscale` | 4 | 4 | 本包，用于黑白印刷 |

期刊配色（`npg`、`aaas`、`nejm`、`lancet`、`jama`、`jco`）是 ggsci 里“仿期刊风格”的配色，并不是期刊的官方
规定，也没有哪个会议或期刊要求必须用某一套配色。会议和期刊真正要求的是：不靠颜色也能看懂图。所以本包
里不同方法的标记形状和线型也各不相同。

```python
print(expost.palette_table())                            # 每个配色及其色觉障碍检查结果
print(expost.check_palette(["#B2182B", "#2166AC", "#DD7733"]))  # 检查你自己的颜色
expost.register_palette("lab", ["#0B3954", "#FF6663", "#BFD7EA"], accent=1)
fig = expost.show_palettes(["paper", "okabe-ito", "npg", "lab"])
expost.save(fig, "out/palettes.png", dpi=200)
```

## 读入结果

`expost.load` 可以读文件（`.csv`、`.tsv`、`.json`、`.jsonl`；装了 pandas 还能读 `.xlsx` 和 `.parquet`）、pandas
DataFrame、字典列表或嵌套字典。每行是一次运行。各列有各自的角色：**方法**（method）、**分组**（group：
数据集、任务、基准）、**种子**（seed）、可选的 **x**（训练步数、预算、噪声强度）以及一个或多个**数值**列
（指标）。角色按常见列名来猜（`method`/`model`、`dataset`/`task`、`seed`/`run`、`step`/`epoch`），并且会
告诉你猜的结果；猜错时自己指明即可。

```python
# 文件：各列的角色按列名猜；猜错时自己指明。
R = expost.load("examples/data/synthetic_main.csv", method="method", group="dataset", seed="seed",
                value=["rare_error", "normal_error"])

# 纯 Python 数据：{方法: 各次运行} 或 {方法: {数据集: 各次运行}}。
small = expost.load({"Baseline": [71.2, 70.8, 71.5], "Ours": [72.9, 72.4, 73.1]}, metric="accuracy")

# 从别的论文抄来的数字：(均值, 标准差, 运行次数)。
theirs = expost.Results.from_summary({"Baseline": (71.2, 0.4, 5), "Ours": (72.9, 0.5, 5)}, metric="accuracy")
print(expost.compare(theirs, reference="Baseline"))      # 由汇总统计量做 Welch t 检验

# 学习曲线：{方法: 形状为 (种子数, 步数) 的数组}。
import numpy as np
rng = np.random.default_rng(0)
logged = expost.Results.from_curves({"Baseline": rng.random((4, 20)).cumsum(axis=1),
                                     "Ours": 1.1 * rng.random((4, 20)).cumsum(axis=1)},
                                    x=np.arange(1, 21) * 500, metric="reward")

# 还有实验没跑完的运行表：只保留一部分行，用两列拼出方法名。
sheet = expost.load("examples/data/synthetic_run_sheet.csv", where={"type": "train"},
                    method=["method", "setting"], group="benchmark", seed="seed", value=["err_rare", "err_normal"])
print(sheet)

# 整理：筛选、改名、排序、换单位。
part = R.filter(group=["Dataset A", "Dataset B"]).rename(methods={"Ours": "Ours (full)"})
print(R.summary(metric="rare_error").where(method="Ours"))
```

为了不让表格悄悄出错，读入时会做这几件事：

- **没跑完的实验。** 空单元格和常见的“缺失”写法会被跳过并计数（`36 empty value cells skipped`）。如果
  一个结果都还没有，会明确告诉你（`Results(no values: all 30 value cells are empty or not numbers)`），
  并且拒绝制表和画图。
- **被混在一起的设置。** 如果同一格里同一个种子出现了两次，多半是漏指定了一个用来区分运行的列，结果把
  两种设置当成一个方法取了平均。这时会给出警告并指出是哪一列：
  `rows that differ in column 'setting' were pooled ... make it part of the method (method=['method', 'setting'])`。
- **越高越好还是越低越好。** 按指标名来猜（`error`、`loss`、`fid` 越低越好；`accuracy`、`f1`、`reward`
  越高越好），它决定表和图里什么算“最优”。这只是默认值：猜错或猜不出时，用 `higher_is_better=True` 或
  `False` 指明，多个指标可以传字典。
- **配对。** 用相同种子跑的方法之间用配对检验。还有实验没跑完时，两个方法在它们共有的种子上配对，比较
  结果里会注明用了几个。用字典传入的列表没有种子信息：各方法的数值个数相同时，把每个列表的第 *i* 个值
  当作同一个种子；个数不同时不配对。打印结果时会注明用的是哪种假设；配对检验建立在这个假设上时，比较
  结果、表格的备注和推荐里也会写明。也可以用 `paired=True` 或 `paired=False` 自己指定。

`Results` 对象还提供 `values`、`stat`、`summary`、`matrix`、`to_dataframe`、`to_csv`、`order`、`scale`，以及
快捷方式 `R.compare(...)`、`R.table(...)`、`R.recommend(...)` 和 `R.plot(...)`。

## 统计

这些函数直接接受列表和数组，不需要先读入数据。检验返回的对象打印出来是一行，带有 `statistic`、
`pvalue`、`df`、`estimate`、`ci`、`effect` 和 `notes`，也可以像 SciPy 的结果那样解包
（`statistic, pvalue = expost.ttest_paired(a, b)`）。

```python
ours = [72.9, 72.4, 73.1, 72.6, 73.3]                    # 五个种子
base = [71.2, 70.8, 71.5, 71.4, 71.0]                    # 同样的五个种子

print(expost.mean_std(ours))                             # 样本标准差（除以 n - 1）
print(expost.mean_ci(ours))                              # 均值及其 95% 置信区间
print(expost.ttest_paired(ours, base))                   # 种子相同：配对 t 检验
print(expost.ttest_welch(ours, base))                    # 种子不同：Welch t 检验
print(expost.wilcoxon(ours, base))                       # 会提示：五对数据达不到 p < 0.05
print(expost.permutation_test(ours, base, paired=True))  # 小样本下是精确检验
print(expost.bootstrap_ci(ours, base, stat=lambda a, b: a.mean() - b.mean(), paired=True))
print(expost.hedges_g(ours, base, paired=True))          # 效应量，做了小样本修正
print(expost.adjust_pvalues([0.01, 0.04, 0.03], method="holm"))
print(expost.ttest_from_stats(72.9, 0.5, 5, 71.2, 0.4, 5))      # 直接用表里的数字
print(expost.choose_test(5, paired=True))                # 该用哪种检验，为什么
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

| 用途 | 函数 |
| --- | --- |
| 描述统计 | `describe`, `mean_std`, `sem`, `mean_ci`, `trim_mean`, `iqm`, `bootstrap_ci` |
| 两个方法 | `ttest_paired`, `ttest_welch`, `ttest_ind`, `ttest_1samp`, `ttest_from_stats`, `wilcoxon`, `mannwhitney`, `sign_test`, `permutation_test` |
| 多个方法 | `anova_oneway`, `kruskal`, `friedman`, `rank_matrix`, `nemenyi_q`, `nemenyi_cd`, `cd_cliques` |
| 效应量 | `cohens_d`, `hedges_g`, `cliffs_delta`, `prob_superiority` |
| 多重比较 | `adjust_pvalues`（Holm、Bonferroni、Šidák、Hochberg、Benjamini-Hochberg、Benjamini-Yekutieli）, `significance_marks` |
| 相关 | `pearsonr`, `spearmanr`, `kendalltau`, `partial_corr`, `corr` |
| 选择与检查 | `choose_test`, `min_pvalue`, `shapiro`（需要 SciPy） |

## 方法比较

`expost.compare` 对整套结果做检验：每个方法对一个基线，你的方法对其他所有方法，或者两两比较。
`test="auto"` 时，两个方法共用种子就用配对 t 检验，否则用 Welch t 检验；也可以点名用 `"wilcoxon"`、
`"mannwhitney"`、`"permutation"`、`"sign"` 或 `"student"`。p 值会做多重比较校正，默认在每个数据集内用
Holm 方法，可以用 `correction=` 和 `family="all"` 改。

```python
c = expost.compare(R, target="Ours", metric="rare_error")       # Ours 对其他每个方法
print(c.describe())                                      # 可以写进论文的一句话
print(len(c.significant(0.05)), "of", len(c), "comparisons are significant")
print(c.lookup("Ours", "Baseline", group="Dataset A")["p_adj"])

best = expost.compare(R, target="Ours", against="best", family="all")   # 只和最强的对手比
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

每一行有两个均值、差值及其置信区间、所用的检验、统计量、原始 p 值和校正后的 p 值、显著性标记和效应量。
`describe()` 用“方法”一节需要的措辞说明实际做了什么；没做的校正它不会写。

数据集很多时，“哪个方法总体上更好”要用排名来回答（Demšar, 2006）：

```python
many = expost.load("examples/data/synthetic_many_datasets.csv")  # 6 个方法，12 个数据集
print(expost.rank_summary(many))                         # 平均排名、Friedman 检验、Nemenyi 临界差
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

<p align="center"><img src="docs/gallery/cd.png" width="55%" alt="临界差图"></p>

## 表格

```python
t = expost.table(R, target="Ours", digits=1)
print(t)                                                 # 终端里是对齐的文本，notebook 里是 Markdown
print(t.to_latex(label="tab:main"))                      # 还有 t.to_markdown()、t.to_csv()、t.save("x.tex")
print(t.caption_hint)                                    # 数字和标记各是什么意思

sem = expost.table(R, metric="rare_error", fmt="mean±sem", bold="tied")
grouped = expost.table(R, metric="rare_error", labels={"rare_error": "Rare error (%)"},
                       row_groups={"Prior work": ["Baseline", "Method A", "Method B", "Method C"], "This paper": ["Ours"]})
grouped.save("out/rare_table.tex", caption="Rare-scenario error.", label="tab:rare")
print(sem)
print(open("out/rare_table.tex", encoding="utf-8").read())
```

`print(t)` 把表显示成文本，`[ ]` 表示加粗，`_ _` 表示下划线：

```text
Method    Dataset A / rare_error  Dataset A / normal_error  Dataset B / rare_error  Dataset B / normal_error  ...
--------  ----------------------  ------------------------  ----------------------  ------------------------
Baseline  41.8 ± 0.3              _14.1 ± 0.1_              35.8 ± 0.1              _13.1 ± 0.1_
Method A  39.6 ± 0.5              [14.0 ± 0.1]              33.6 ± 0.7              [13.0 ± 0.1]
Method B  39.3 ± 0.3              [14.0 ± 0.1]              33.1 ± 0.3              _13.1 ± 0.1_
Method C  _38.9 ± 0.4_            [14.0 ± 0.1]              _32.9 ± 0.4_            [13.0 ± 0.1]
Ours      [36.9 ± 0.4***]         14.2 ± 0.1                [31.0 ± 0.5***]         13.2 ± 0.1
```

LaTeX 版本只需要 `\usepackage{booktabs}`：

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

- 排名是按四舍五入之后的数值来排的，所以看起来一样的数字会一起标出（上面有三个方法同为加粗的 14.0）。
- `bold="tied"` 会把和最优结果没有显著差别的结果也加粗。种子很少时，这样做更诚实。
- `target="Ours"` 在你的方法显著优于该列最强的其他方法时加标记；`reference="Baseline"` 则给每个显著优于
  基线的方法加标记。表注会写明用了哪种检验、哪种校正。
- `fmt` 可以是 `"mean±std"`、`"mean±sem"`、`"mean±ci"`、`"mean"`、`"mean(std)"`、`"median"` 或 `"median[iqr]"`。

## 图

| 函数 | 画的是什么 | 典型用途 |
| --- | --- | --- |
| `bar`, `dot` | 均值加误差棒，并画出每次运行；`sig=True` 加显著性括号 | 每个方法只有几次运行 |
| `box`, `violin`, `strip` | 各次运行的分布 | 二十次运行以上 |
| `hist`, `ecdf` | 直方图、累积分布 | 一两组大样本 |
| `line` | 指标随 x 变化，带阴影带或误差棒 | 学习曲线、参数扫描 |
| `scatter` | 两个指标上每次运行（或每个方法）一个点，可带相关系数 | 两个指标是否同向变化 |
| `tradeoff` | 质量对代价，带帕累托前沿 | 精度对延迟或参数量 |
| `heatmap` | 方法 × 数据集（或 × x）的着色表 | 格子很多；与基线的差值 |
| `paired` | 把每个种子在各方法上的结果连起来 | 提升是否在每个种子上都成立 |
| `forest` | 差值及其置信区间 | 效应大小及其不确定性 |
| `cd_diagram` | 平均排名加 Nemenyi 临界差 | 数据集很多 |
| `facet` | 以上任意一种，每个数据集或指标一幅小图，共用图例 | 小图阵列 |

```python
curves = expost.load("examples/data/synthetic_curves.csv", value="accuracy")    # step 列自动成为 x
fig = expost.facet(curves, "line")                       # 每个任务一幅小图，共用一个图例
expost.save(fig, "out/curves.pdf")
ax = expost.line(curves, group="Task A", end_labels=True)        # 名称标在线尾，不用图例

cost = expost.load("examples/data/synthetic_tradeoff.csv")
ax = expost.tradeoff(cost, x="latency_ms", y="accuracy")         # 带帕累托前沿
expost.save(ax, "out/tradeoff.pdf")

runs = expost.load("examples/data/synthetic_returns.csv")        # 每个方法 80 次运行
ax = expost.box(runs)                                    # 还有 violin、strip、hist、ecdf

ax = expost.forest(R, target="Ours", metric="rare_error")        # 差值及置信区间
ax = expost.heatmap(many, relative_to="Method A")        # 与基线的差值，颜色以零为中心
ax = expost.paired(R, methods=["Method C", "Ours"], group="Dataset A", metric="rare_error")
ax = expost.scatter(R, x="normal_error", y="rare_error", corr="spearman")
print(expost.caption(ax))
```

<p align="center">
<img src="docs/gallery/line.png" width="32%" alt="名称标在线尾的折线图">
<img src="docs/gallery/box.png" width="32%" alt="箱线图">
<img src="docs/gallery/paired.png" width="32%" alt="配对图">
</p>
<p align="center"><img src="docs/gallery/heatmap.png" width="97%" alt="与基线差值的热力图"></p>

每个画图函数都返回 Matplotlib 的 axes（`facet` 返回 figure），都可以用 `ax=` 画到你自己的 axes 里，也都
可以用 `labels={"rare_error": "Rare error (%)"}` 给图上出现的任何名称改名。[示例页](docs/gallery/README.md)
里有每种图和画出它的那行代码。

要自己排版时，`expost.subplots` 给出按 venue 定好尺寸的 axes：

```python
fig, axes = expost.subplots(1, 2, width="double")        # 当前 venue 的整个版心宽度
expost.bar(R, metric="rare_error", ax=axes[0])
expost.bar(R, metric="normal_error", ax=axes[1])
expost.shared_legend(fig)                                # 两幅小图上方共用一个图例
expost.panel_labels(axes)                                # (a)、(b)
expost.save(fig, "out/two_panels.pdf")

print(expost.figsize("single"), expost.figsize("60%"), expost.figsize("88mm"))
```

<p align="center"><img src="docs/gallery/panels.png" width="97%" alt="共用图例的两幅小图"></p>

## 颜色

同一个名称在一次会话的所有图里保持同样的颜色、标记和线型，所以一个方法在图 2 和图 7 里长得一样。你自己
的方法使用配色里的强调色和圆形标记，画得更醒目一些；默认按名称识别（`Ours`、`Proposed`、本文、本方法），
也可以用 `use(ours=...)` 指明。`use(ours=False)` 则对所有方法一视同仁。

```python
expost.use(ours="Method C")                              # 指明哪个方法是你的（默认按 "Ours" 这类名称识别）
ax = expost.dot(R, metric="rare_error", highlight="auto")        # 你的方法用彩色，其他用灰色
expost.set_colors({"Baseline": "#808D99"})               # 给某个名称固定一种颜色
print(expost.colors_for(["Baseline", "Method C", "Ours"]))
expost.use(ours="auto")
expost.reset_colors()                                    # 清除已分配和已固定的颜色
```

<p align="center"><img src="docs/gallery/highlight.png" width="45%" alt="一个方法用彩色，其余用灰色"></p>

## 选哪种图

`expost.recommend` 先量一量数据（有多少方法、数据集、运行次数和指标；种子是否共用；差异相对于数值水平
有多大；有没有有序的自变量），再套用规则。规则都写在同一个地方：`src/expost/recommend.py`。每条建议都
附理由和一行代码；`goal=` 把符合用途的图排到前面（`compare`、`trend`、`distribution`、`difference`、
`ranking`、`tradeoff`、`relation`、`table`）；`lang="zh"` 用中文回答，也可以设置环境变量 `EXPOST_LANG=zh`。

```python
rec = expost.recommend(R, goal="difference", lang="zh")  # 说明这幅图的用途；中文或英文
print(rec)
print(rec.best.code())                                   # 可以直接粘进脚本的那行代码
ax = rec.plot()                                          # 或者马上画出来
ax = expost.auto_plot(R, kind="heatmap")                 # 自己指定图的类型，外观不变
print(expost.caption(ax))
```

```text
数据：5 个方法 × 3 个 dataset，指标“rare_error”（越低越好），每格 5 次运行（各方法共用种子）。其
      他指标：normal_error。

 1. 森林图（差值及置信区间）    ← 推荐
    expost.forest(results, metric="rare_error", target="Ours")
    每个 dataset 上，Ours 与其他各方法的差值及 95% 置信区间：效应大小和不确定性一目了然。

 2. 分组点图
    expost.dot(results, metric="rare_error", sig=True)
    ...
备注
  - 各方法共用种子，因此比较时使用配对检验（expost.compare 会自动这样做），它比非配对检验更灵
    敏。只有 5 对数据时，Wilcoxon 符号秩检验的 p 值最小只能到 0.0625；默认的配对 t 检验没有这个
    限制。
```

| 数据的样子 | 排在最前面的建议 | 理由 |
| --- | --- | --- |
| 指标随有序自变量变化（步数、预算、噪声强度） | 折线图；有多个数据集时每个一幅小图 | 趋势要从线的形状看 |
| 只有一个量，运行不到二十次 | 一句话（均值 ± 标准差、运行次数），不画图 | 画图不会增加信息 |
| 每个方法二十次运行以上 | 箱线图；其次是小提琴图（五十次以上时评分更高）、累积分布图、直方图 | 运行次数足以估计四分位数和密度 |
| 每个方法只有几次运行，差异不到数值水平的 20% | 点图 | 从零开始的柱子会把差异压平 |
| 每个方法只有几次运行，差异较大 | 点图，其次是从零开始的柱状图（每个方法只有一个数值时柱状图在前） | 每次运行都看得见；长度可以直接比较 |
| 两个方法，种子相同 | 配对图，与点图并列在前 | 看得出提升是否在每个种子上都成立 |
| 方法 × 数据集，不超过 18 格且不超过 6 个方法 | 分组点图或柱状图；各数据集的数值水平相差 2.5 倍以上时每个数据集一幅小图 | 共用纵轴会把数值小的数据集压扁 |
| 格子更多 | 表格，其次是热力图 | 这些数字是读者要查的 |
| 三个以上方法，五个以上数据集 | 临界差图（十个数据集以上时排第一） | “总体上谁更好”是关于排名的问题 |
| 一个代价指标加一个质量指标，三个以上方法 | 带帕累托前沿的权衡图 | 没有哪一个数字能给方法排出先后 |
| 多个指标 | 一张表，或每个指标一幅小图 | 不要用双纵轴 |

建议的先后由这些规则给出的评分决定，所以它是有理由的默认选择，而不是定论：把推荐结果打印出来，看看
理由再决定。随建议一起给出的备注也是建议的一部分：`expost.compare` 会对这份数据做哪种检验，校正了
多少次比较，当前配色对这么多方法有几种颜色是安全的，以及还缺什么（指标方向未知、有的格子没有运行、
每格只有一次运行）。

## 命令行

上面的功能不写 Python 也能用：安装后直接用 `expost` 命令，或者 `python -m expost`：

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

所有命令的数据选项都一样：`--value`、`--method`、`--group`、`--seed`、`--x`、`--metric-column`、
`--where COL=VALUE`、`--scale`、`--higher-is-better` 和 `--lower-is-better`。`expost plot` 另外还有 `--kind`、
`--goal`、`--style`、`--font`、`--fontsize`、`--width`、`--ours`、`--highlight`、`--sig`、`--formats` 和
`--dpi`，并且会打印选了哪种图、理由和图注用的那句话。提示和警告写到标准错误流，所以 `summary`、
`compare` 和 `table` 的输出可以直接重定向到文件。

## 默认做法及理由

- **离散程度用样本标准差**（除以 n − 1），而且每条图注都会说明误差棒是什么：标准差、标准误还是置信区间
  （`error="std"`、`"sem"`、`"ci"`）。
- **把每次运行画出来。** 每格不超过十二次运行时，各次运行的原始值会画在均值旁边，因为只有一根柱子加
  误差棒时，看不出是三次运行还是三十次。
- **柱子一律从零开始。** 差异相对于数值水平很小时，推荐器会建议改用点图（点图可以放大坐标范围），而不是
  截断柱状图的纵轴。
- **只用一个纵轴。** 两个指标就画两幅小图，或者放进表格。双纵轴图里两条线在哪里交叉取决于坐标范围，
  而不是数据。
- **不只靠颜色区分。** 标记形状和线型也各不相同；推荐器还会告诉你，当前配色对你要画的方法数有几种颜色是
  安全的。
- **p 值要校正。** 一幅图或一张表里有多次比较时会做校正，图注和表注会写明怎么做的。每列只做一次比较的
  表会写明没有校正。
- **种子相同时默认用配对 t 检验**，因为只有五个种子时，Wilcoxon 符号秩检验的 p 值最小只能到 0.0625。
  配对数这么少时，t 检验依赖差值服从正态分布这一假设（只剩三对或更少时，比较结果里会注明这一点）；
  可以用 `expost.permutation_test` 和 `expost.bootstrap_ci` 再核对一遍。
- **文件可以直接投稿**：PDF 和 EPS 内嵌 TrueType 字体（type 42，没有 Type 3 字体），SVG 保留真实文字，
  PNG 为 600 dpi，白色背景，尺寸不变。

## 测试范围

测试覆盖：统计函数（与 SciPy 对照，并与手算例子对照）、数据读入、表格、每一种图、推荐器、命令行、
打包，以及中英文两份 README 里的 Python 代码（按顺序运行，警告视为错误）。不用安装，在源码目录里就能跑：

```bash
python -m unittest discover -s tests
```

这个版本实际跑过的有：

- 在**一套**环境上跑完整套测试：Windows 11 上的 Python 3.11、NumPy 2.3、Matplotlib 3.11、SciPy 1.17 和
  pandas 3.0。跑了两遍：一遍对源码，一遍对由源码打出并装进空文件夹的 wheel。
- 把 SciPy 和 pandas 屏蔽掉（无法导入）之后再跑一遍：全部通过，需要它们的对照测试自动跳过。
- 本页的命令行示例，用安装后的 `expost` 命令按原样运行。
- 用 Python 3.14 编译每个文件，警告视为错误（只检查了语法：那个 Python 没有装 NumPy 和 Matplotlib，所以
  没有在上面实际运行）。

**没有**跑过的有：声明支持的最低版本（Python 3.8、NumPy 1.20、Matplotlib 3.5）、Linux 和 macOS，以及
`tex=True`。源码是按旧版本写的：有一个测试专门拒绝 Python 3.8 之后才有的语法和标准库名称，用到的较新的
Matplotlib 调用也都留了后备写法。但这只是读代码核对的，没有实际运行过。在有人用旧环境跑通测试之前，请把
对旧版本的支持看作“设计目标”，而不是“已验证”。包里没有任何只适用于 Windows 的东西，但不同系统的字体不
一样（后备顺序是 Times New Roman、Times、Nimbus Roman、TeX Gyre Termes、Liberation Serif、STIX、DejaVu
Serif）。

## 局限

- **venue 宽度**：上表中标“否”的几行没有和现行投稿指南核对过。
- **期刊配色**是 ggsci 的“仿期刊风格”颜色，不是官方配色。
- **默认配色**只有前四种颜色对色觉障碍读者是安全的。方法更多时请依靠标记形状，或者改用 `okabe-ito`、
  `petroff8`。
- **中日韩文字标签**通过后备字体显示，但同一个标签里混用这类文字和 `$数学公式$` 时会缺字。请把公式放在
  单独的标签里。
- **`tex=True`** 在这里没有测试过；它需要装有 `type1cm`、`type1ec` 和 `underscore` 宏包的 LaTeX。
- **全局状态。** 第一次调用画图函数时，会把外观应用到 Matplotlib 的全局设置上，和 `plt.style.use` 一样。
  想把改动限制在一段代码里，请用 `expost.context(...)`。
- **没有包含**：贝叶斯比较、混合效应模型、交互式图表和三维图。

## 相关的包

`expost` 把别的包各自完成的几个步骤接在了一起，也借鉴了它们：
[tueplots](https://github.com/pnkraemer/tueplots)（各会议的图片尺寸；这里有几个宽度取自它的表）、
[SciencePlots](https://github.com/garrettj403/SciencePlots)（Matplotlib 样式）、
[ggsci](https://github.com/nanxstats/ggsci)（仿期刊风格的配色）、
[rliable](https://github.com/google-research/rliable)（强化学习里的四分位均值和分层自助法）、
[autorank](https://github.com/sherbold/autorank)（自动选择排名检验）、
[statannotations](https://github.com/trevismd/statannotations)（给 seaborn 图加显著性括号），
当然还有 SciPy、statsmodels 和 seaborn。如果你只需要其中某一步，它们都是很好的选择。

## 开发

```bash
python -m unittest discover -s tests          # 整套测试，测的是本文件夹里的源码
python examples/make_synthetic_data.py        # 重新生成示例数据（固定随机种子）
python examples/gallery.py                    # 重画 docs/gallery 及其页面
python -m pip wheel . --no-deps -w dist       # 打 wheel 包（离线时加 --no-build-isolation --no-index）
```

测试会把本文件夹的 `src` 放在导入路径的最前面，所以不管有没有装过这个包，测的都是旁边的源码。想改测已
安装的版本（比如刚打好的 wheel），设置环境变量 `EXPOST_TEST_INSTALLED=1`。两个示例脚本
（`examples/quickstart.py`、`examples/run_sheet.py`）是按你自己写脚本的方式写的，所以需要先安装这个包。

## 许可

MIT，见 [LICENSE](LICENSE)。各配色的署名归原作者所有，来源列在 `expost.palette_table()` 里。
