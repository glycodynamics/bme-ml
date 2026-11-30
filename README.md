# Biomedical Data Science — Hands On

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/glycodynamics/bme-ml/blob/main/01_BioMed_DataScience.ipynb)
![Python](https://img.shields.io/badge/python-3.x-3776ab)
![Topic](https://img.shields.io/badge/topic-exploratory%20data%20analysis-0f7b6c)

A hands-on introduction to biomedical data analysis in Python, built around a
classic heart disease dataset. You load real clinical data, describe it,
visualize it, and test a few simple hypotheses before moving on to
classification.

**The whole lesson is written out below**, with every command, its expected
output and every figure, so you can follow it here without opening the
notebook. Run it in Colab when you want to change things and see what happens.

**The task.** Given 13 measurements for each of 303 individuals, decide whether
that individual has heart disease.

---

## Contents

- [Getting started](#getting-started)
- [The dataset](#the-dataset)
- [1. Import the libraries](#1-import-the-libraries)
- [2. Read data from a GitHub repository](#2-read-data-from-a-github-repository)
- [3. Inspect the data frame](#3-inspect-the-data-frame)
- [4. Summary statistics and missing values](#4-summary-statistics-and-missing-values)
- [5. Visualize distributions and relationships](#5-visualize-distributions-and-relationships)
- [6. Automated profiling](#6-automated-profiling)
- [7. Basic hypothesis tests](#7-basic-hypothesis-tests)
- [8. Prepare features for modelling](#8-prepare-features-for-modelling)
- [Next lesson: logistic regression](#next-lesson-logistic-regression)
- [Exercises](#exercises)

---

## Getting started

Open the notebook in Colab with the badge above, or run it locally:

```bash
git clone https://github.com/glycodynamics/bme-ml.git
cd bme-ml
pip install pandas numpy scipy matplotlib seaborn ydata-profiling
jupyter notebook 01_BioMed_DataScience.ipynb
```

The notebook reads the dataset straight from this repository over the network,
so there is no local path to set up.

---

## The dataset

`data/heart.csv` holds 303 rows and 14 columns. It comes from a 1988 study
pooling four databases: Cleveland, Hungary, Switzerland and Long Beach V.

> [!IMPORTANT]
> This file uses **zero-based codes** for the categorical columns. The original
> UCI documentation numbers them from 1, so every published description of
> `cp`, `slope` and `thal` is shifted by one relative to what is actually in
> this CSV. Check the values in the data before interpreting a category, and
> treat the mappings below as the working assumption for this file rather than
> as ground truth.

### Columns

| # | Column | Meaning | Values in this file |
| --- | --- | --- | --- |
| 1 | `age` | Age in years | 29 to 77 |
| 2 | `sex` | Sex | 1 = male, 0 = female |
| 3 | `cp` | Chest pain type | 0 = typical angina, 1 = atypical angina, 2 = non-anginal pain, 3 = asymptomatic |
| 4 | `trestbps` | Resting blood pressure on admission, mm Hg | 94 to 200 |
| 5 | `chol` | Serum cholesterol, mg/dl | 126 to 564 |
| 6 | `fbs` | Fasting blood sugar above 120 mg/dl | 1 = yes, 0 = no |
| 7 | `restecg` | Resting electrocardiographic result | 0 = normal, 1 = ST-T wave abnormality, 2 = probable or definite left ventricular hypertrophy |
| 8 | `thalach` | Maximum heart rate achieved | 71 to 202 |
| 9 | `exang` | Exercise-induced angina | 1 = yes, 0 = no |
| 10 | `oldpeak` | ST depression induced by exercise, relative to rest | 0 to 6.2 |
| 11 | `slope` | Slope of the peak exercise ST segment | 0 = upsloping, 1 = flat, 2 = downsloping |
| 12 | `ca` | Number of major vessels coloured by fluoroscopy | 0 to 4 |
| 13 | `thal` | Thalassemia | 1 = normal, 2 = fixed defect, 3 = reversible defect, 0 = missing |
| 14 | `target` | Heart disease | 1 = present, 0 = absent |

A rough expectation for `thalach` is 220 minus age, which makes it a useful
column to sanity-check against `age`.

### Quirks worth knowing before you model

- **Missing values are hidden as categories.** `ca = 4` and `thal = 0` are not
  real measurements; they encode missing data in this version of the file. A
  plain `isnull()` check will not find them, so the dataset looks complete when
  it is not.
- **One duplicate row.** Two rows are identical across all 14 columns.
- **Class balance.** 165 cases with disease and 138 without, so accuracy is a
  tolerable first metric here, though still not a sufficient one.

### Source

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989).
*Heart Disease* [Dataset]. UCI Machine Learning Repository.
[doi:10.24432/C52P4X](https://doi.org/10.24432/C52P4X) ·
[archive.ics.uci.edu](https://archive.ics.uci.edu/ml/datasets/Heart+Disease)

---

## 1. Import the libraries

```python
import pandas as pd
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns
```

`pandas` handles the table, `numpy` the arrays underneath it, `scipy.stats` the
hypothesis tests, and `matplotlib` with `seaborn` the figures.

---

## 2. Read data from a GitHub repository

Reading straight from GitHub keeps the notebook and the data together, which
matters when several people share the same analysis.

1. **Find the repository.** It must be public, or you must have access.
2. **Find the file.** Note its path relative to the repository root, here
   `data/heart.csv`.
3. **Build the raw URL.** GitHub serves file contents directly if you insert
   `raw` into the path, giving
   `https://github.com/glycodynamics/bme-ml/raw/main/data/heart.csv`.
4. **Read it.** Use the pandas reader that matches the format, `pd.read_csv()`
   here, or `pd.read_excel()` for a spreadsheet.

```python
data = pd.read_csv("https://github.com/glycodynamics/bme-ml/raw/main/data/heart.csv")
data
```

```text
     age  sex  cp  trestbps  chol  fbs  restecg  thalach  exang  oldpeak  slope  ca  thal  target
0     63    1   3       145   233    1        0      150      0      2.3      0   0     1       1
1     37    1   2       130   250    0        1      187      0      3.5      0   0     2       1
2     41    0   1       130   204    0        0      172      0      1.4      2   0     2       1
3     56    1   1       120   236    0        1      178      0      0.8      2   0     2       1
4     57    0   0       120   354    0        1      163      1      0.6      2   0     2       1
..   ...  ...  ..       ...   ...  ...      ...      ...    ...      ...    ...  ..   ...     ...
298   57    0   0       140   241    0        1      123      1      0.2      1   0     3       0
299   45    1   3       110   264    0        1      132      0      1.2      1   0     3       0
300   68    1   0       144   193    1        1      141      0      3.4      1   2     3       0
301   57    1   0       130   131    0        1      115      1      1.2      1   1     3       0
302   57    0   1       130   236    0        0      174      0      0.0      1   1     2       0

[303 rows x 14 columns]
```

---

## 3. Inspect the data frame

```python
# Display the first few rows
data.head()

# Display the last few rows
data.tail()

# First two rows for columns 'age' and 'target'
data.head(2)[['age', 'target']]
data.loc[0:2, ['age', 'target']]

# Get the dimensions
print(data.shape)

# Get the column names and types
data.info()

# Position-based indexing
data.iloc[0:2, [0, 13]]
```

```text
(303, 14)
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 303 entries, 0 to 302
Data columns (total 14 columns):
 #   Column    Non-Null Count  Dtype
---  ------    --------------  -----
 0   age       303 non-null    int64
 1   sex       303 non-null    int64
 2   cp        303 non-null    int64
 3   trestbps  303 non-null    int64
 4   chol      303 non-null    int64
 5   fbs       303 non-null    int64
 6   restecg   303 non-null    int64
 7   thalach   303 non-null    int64
 8   exang     303 non-null    int64
 9   oldpeak   303 non-null    float64
 10  slope     303 non-null    int64
 11  ca        303 non-null    int64
 12  thal      303 non-null    int64
 13  target    303 non-null    int64
dtypes: float64(1), int64(13)
memory usage: 33.3 KB

   age  target
0   63       1
1   37       1
```

> [!NOTE]
> A notebook cell only displays its **last** expression. Above, only
> `data.iloc[0:2, [0, 13]]` is shown, while `head()`, `tail()` and `loc[...]`
> are computed and thrown away. `print()` and `info()` write directly to the
> output, which is why they appear. To see each result, put it in its own cell
> or wrap it in `display()`.

Three ways of selecting are worth separating:

| Expression | Selects by |
| --- | --- |
| `data.head(2)[['age', 'target']]` | first rows, then columns by name |
| `data.loc[0:2, ['age', 'target']]` | row **labels** and column names, end inclusive |
| `data.iloc[0:2, [0, 13]]` | row and column **positions**, end exclusive |

---

## 4. Summary statistics and missing values

`describe()` reports, for every numeric column: the count of non-empty values,
the mean, the standard deviation, the minimum, the 25th, 50th and 75th
percentiles, and the maximum. A percentile is the value below which that
fraction of observations falls.

```python
data.describe()
```

```text
              age     sex      cp  trestbps    chol     fbs  restecg
count      303.00  303.00  303.00    303.00  303.00  303.00   303.00
mean        54.37    0.68    0.97    131.62  246.26    0.15     0.53
std          9.08    0.47    1.03     17.54   51.83    0.36     0.53
min         29.00    0.00    0.00     94.00  126.00    0.00     0.00
25%         47.50    0.00    0.00    120.00  211.00    0.00     0.00
50%         55.00    1.00    1.00    130.00  240.00    0.00     1.00
75%         61.00    1.00    2.00    140.00  274.50    0.00     1.00
max         77.00    1.00    3.00    200.00  564.00    1.00     2.00

          thalach   exang  oldpeak   slope      ca    thal  target
count      303.00  303.00   303.00  303.00  303.00  303.00  303.00
mean       149.65    0.33     1.04    1.40    0.73    2.31    0.54
std         22.91    0.47     1.16    0.62    1.02    0.61    0.50
min         71.00    0.00     0.00    0.00    0.00    0.00    0.00
25%        133.50    0.00     0.00    1.00    0.00    2.00    0.00
50%        153.00    0.00     0.80    1.00    0.00    2.00    1.00
75%        166.00    1.00     1.60    2.00    1.00    3.00    1.00
max        202.00    1.00     6.20    2.00    4.00    3.00    1.00
```

Then check for empty values. Use `.sum()` to get a count per column rather than
a 303-row table of `True` and `False`:

```python
data.isnull().sum()
```

Every column returns `0`. As warned above, that does **not** mean the data is
complete: the missing entries are disguised as `ca = 4` and `thal = 0`. Count
them directly:

```python
(data['ca'] == 4).sum(), (data['thal'] == 0).sum()
```

---

## 5. Visualize distributions and relationships

### Age distribution by diagnosis

```python
sns.displot(data=data, x='age', hue='target', kind='kde', palette='Set2', fill=True)
plt.title('Distribution of Age based on Target')
```

![Kernel density of age, split by diagnosis](images/fig1_age_kde_by_target.png)

`kind` also accepts `'hist'` for a histogram and `'ecdf'` for a cumulative
distribution. Try all three.

### Age by diagnosis and sex

```python
sns.boxplot(data=data, x='target', y='age', hue='sex', palette='Set2').set_ylim(15, 90)
```

![Box plot of age by diagnosis and sex](images/fig2_age_box_by_target_sex.png)

A violin plot shows the same comparison with the full distribution shape rather
than just the quartiles:

```python
sns.violinplot(data=data, x='target', y='age', hue='sex', palette='Set2').set_ylim(15, 90)
```

![Violin plot of age by diagnosis and sex](images/fig3_age_violin_by_target_sex.png)

### Cholesterol against age

```python
print('Age vs Cholesterol (all patients)')
sns.jointplot(data=data, x='chol', y='age', hue='sex')
```

![Joint plot of cholesterol against age](images/fig4_chol_vs_age_joint.png)

A joint plot draws the scatter and both marginal distributions together. Try
`kind='hex'` with `cmap='Reds'` for a density view instead of points.

### Correlation heat map

```python
plt.figure(figsize=(12, 10))
sns.heatmap(data.corr(), annot=True, cmap='magma', fmt='.2f')
```

![Correlation heat map of all 14 columns](images/fig5_correlation_heatmap.png)

`annot=True` writes the coefficient into each cell and `fmt='.2f'` rounds it.
Read the bottom row to see which measurements move with the diagnosis.

> [!TIP]
> `sns.pairplot(data)` draws every pairwise scatter at once. It is informative
> but slow on 14 columns, so run it when you have a moment to wait.

---

## 6. Automated profiling

`ydata-profiling`, previously called pandas-profiling, produces a full
exploratory report from one line. It covers each variable's distribution,
missing values, correlations and interactions, and exports to HTML or JSON.

```python
pip install ydata-profiling
```

```python
from ydata_profiling import ProfileReport

ProfileReport(data)
```

> [!WARNING]
> Older material uses `import pandas_profiling as pp`. That package is
> deprecated and no longer installs, so use the `ydata_profiling` import above.

---

## 7. Basic hypothesis tests

### Does sex affect the diagnosis?

Both variables are categorical, so the right test is chi-squared on the
contingency table.

```python
contingency_table = pd.crosstab(data['sex'], data['target'])
chi2, p_value, _, _ = stats.chi2_contingency(contingency_table)
print("Chi-square statistic:", chi2)
print("P-value:", p_value)
```

```text
Chi-square statistic: 22.717227046576355
P-value: 1.8767776216941503e-06
```

The association is strong and very unlikely under the null hypothesis.

### Does age affect the diagnosis?

Age is continuous, so compare the mean age of the two diagnosis groups with a
t-test. `equal_var=False` gives Welch's version, which does not assume the two
groups share a variance.

```python
age_hd_0 = data[data['target'] == 0]['age']
age_hd_1 = data[data['target'] == 1]['age']
t_statistic, p_value = stats.ttest_ind(age_hd_0, age_hd_1, equal_var=False)
print("T-statistic:", t_statistic)
print("P-value:", p_value)
```

```text
T-statistic: 4.079669145481814
P-value: 5.781030372508417e-05
```

Group means make the direction clear:

```python
data.groupby('target')['age'].mean()
```

```text
target
0    56.601449
1    52.496970
Name: age, dtype: float64
```

Patients diagnosed with heart disease in this dataset are on average about four
years **younger**, which is worth pausing on. It reflects how these cases were
collected, not a protective effect of age.

> [!CAUTION]
> **A test that looks fine and means nothing.** You may see this written:
>
> ```python
> stats.ttest_ind(data['age'], data['target'], equal_var=False)
> # t-statistic: 103.0,  p-value: 2.5e-238
> ```
>
> It compares a column of ages, ranging from 29 to 77, against a column of
> zeros and ones. The enormous t-statistic only says that the number 54 differs
> from the number 0.5. A t-test compares **one measurement across two groups**,
> so the grouping has to come from a second variable, as in the correct version
> above. A tiny p-value is never on its own evidence that a test was the right
> one.

---

## 8. Prepare features for modelling

Split the table into a feature matrix and a target vector. The features are
every column except the last; the target is the last.

```python
x = data.iloc[:, :-1].values
y = data.iloc[:, -1].values
```

`x` has shape `(303, 13)` and `y` has shape `(303,)`.

---

## Next lesson: logistic regression

1. **Collect columns.** Choose the features and the target.
2. **Split the data.** Hold out a test set so the model is scored on data it
   has not seen.
3. **Normalize.** Put features on a comparable scale, which matters for several
   model families.
4. **Fit the model** on the training set.
5. **Predict** on the test set.
6. **Measure accuracy**, and think about whether accuracy is the right measure.

---

## Exercises

1. [Heart Disease Analysis](https://colab.research.google.com/drive/1YuFgxiw57YHaFqwlj2rvgldEOT3JgYQ-?usp=sharing)
2. Count the hidden missing values in `ca` and `thal`, then decide whether to
   drop those rows or impute them. Justify the choice.
3. Find the duplicate row and decide whether it should stay.
4. Re-run the age t-test after removing rows with hidden missing values. Does
   the conclusion change?

---

## Repository layout

```
01_BioMed_DataScience.ipynb   the lesson notebook
data/heart.csv                303 patients, 14 columns
data/info                     notes on the data file
images/                       figures used in this README
```

---

## Course

Taught by **Sushil Mishra**, Department of Biomedical Engineering, The
University of Mississippi.
[Group website](https://glycodynamics.github.io) ·
[More tutorials](https://github.com/glycodynamics?tab=repositories)
