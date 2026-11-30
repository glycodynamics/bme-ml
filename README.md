# Biomedical Data Science — Hands On

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/glycodynamics/bme-ml/blob/main/01_BioMed_DataScience.ipynb)
![Python](https://img.shields.io/badge/python-3.x-3776ab)
![Topic](https://img.shields.io/badge/topic-exploratory%20data%20analysis-0f7b6c)

A hands-on introduction to biomedical data analysis in Python, built around a
classic heart disease dataset. You load real clinical data, describe it,
visualize it, and test a few simple hypotheses before moving on to
classification.

Heart disease covers any disorder of the heart, and remains a leading cause of
death worldwide. Data-driven systems that predict it well support both
research and prevention, which is what makes this dataset a useful teaching
example.

**The task.** Given 13 measurements for each of 303 individuals, decide whether
that individual has heart disease.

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
so no local path setup is needed.

---

## What the notebook covers

| Section | Content |
| --- | --- |
| 1 | Importing pandas, numpy, scipy, matplotlib and seaborn |
| 2 | Reading a CSV directly from a GitHub repository |
| 3 | Inspecting the frame: `head`, `tail`, `shape`, `info`, label- and position-based indexing |
| 4 | Summary statistics and missing-value checks |
| 5 | Distributions and relationships: KDE plots, box plots, violin plots, joint plots, a correlation heat map |
| — | An automated profiling report with `ydata-profiling` |
| 6 | Hypothesis tests: chi-squared for sex against diagnosis, t-test for age |
| — | Setting up the feature matrix for logistic regression, covered in the next lesson |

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

### Quirks worth knowing before you model

- **Missing values are hidden as categories.** `ca = 4` and `thal = 0` are not
  real measurements; they encode missing data in this version of the file. A
  plain `isnull()` check will not find them, so the dataset looks complete when
  it is not.
- **One duplicate row.** Two rows are identical across all 14 columns.
- **Class balance.** 165 cases with disease and 138 without, so accuracy is a
  tolerable first metric here, though still not a sufficient one.
- **Maximum heart rate.** A rough expectation is 220 minus age, which makes
  `thalach` a useful column to sanity-check against `age`.

### Source

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989).
*Heart Disease* [Dataset]. UCI Machine Learning Repository.
[doi:10.24432/C52P4X](https://doi.org/10.24432/C52P4X) ·
[archive.ics.uci.edu](https://archive.ics.uci.edu/ml/datasets/Heart+Disease)

---

## Repository layout

```
01_BioMed_DataScience.ipynb   the lesson notebook
data/heart.csv                303 patients, 14 columns
data/info                     notes on the data file
```

---

## Exercises

1. [Heart Disease Analysis](https://colab.research.google.com/drive/1YuFgxiw57YHaFqwlj2rvgldEOT3JgYQ-?usp=sharing)

---

## Course

Taught by **Sushil Mishra**, Department of Biomedical Engineering, The
University of Mississippi.
[Group website](https://glycodynamics.github.io) ·
[More tutorials](https://github.com/glycodynamics?tab=repositories)
