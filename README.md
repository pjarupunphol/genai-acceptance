# Students' acceptance, concerns, and use of generative AI — data and analysis code

Replication material for:

> Buathong, W., Jitkamnuengsook, S., Pakakeaw, T., & Jarupunphol, P.
> *University students' acceptance, concerns, and use of generative artificial intelligence.*
> Journal of Education and Learning (EduLearn).

Everything reported in the paper — every table, every figure, every coefficient —
is produced by the scripts in `src/` from the single data file in `data/`.

## Contents

| Path | What it is |
|---|---|
| `data/genai_acceptance_396.csv` | The survey data: 396 respondents, 43 variables, no missing values |
| `data/demographic_summary.csv` | Aggregate demographic counts, as reported in Section 4.1 |
| `CODEBOOK.md` | Every variable, its response options and its analysis coding |
| `src/00_prepare_data.py` | Recodes the raw responses and computes construct scores |
| `src/01_measurement_structural.py` | Reliability, validity, CFA and structural model (Tables 1–3) |
| `src/02_sensitivity.py` | Ordinal re-estimation and split-outcome check (Table 4) |
| `src/03_association_rules.py` | Association rule mining and threshold sensitivity (Tables 5–6) |
| `src/04_figures.py` | Figures 1–3 at 400 dpi |
| `src/polychoric.py` | Polychoric correlation, used by step 2 |
| `run_all.sh` | Runs all five steps in order |

## Reproducing the results

```bash
pip install -r requirements.txt
./run_all.sh
```

The scripts locate the data file themselves, so they run whether the repository
keeps the `data/` and `src/` folders or holds every file in one directory.

Results are written to `output/`. On an ordinary laptop the whole pipeline takes a
few minutes; step 2 is the slowest because it estimates 231 polychoric correlations.

## What each step should produce

Checking a few values is the quickest way to confirm the pipeline ran correctly.

- **Step 0** — construct means PEOU 4.535, PU 4.442, IQC 4.484, LCC 4.528, PR 4.592;
  correlation between the two usage indicators .469
- **Step 1** — Cronbach's alpha .804 to .923 for the five perception constructs and
  .629 for usage; CFA fit CFI .902, TLI .884, RMSEA .078 [.071, .084], SRMR .050;
  structural fit CFI .899, TLI .882, RMSEA .078 [.072, .085], SRMR .056;
  ease of use to usage *B* = 0.639, *SE* = 0.077, *z* = 8.333, beta = .732
- **Step 2** — polychoric/ULS fit CFI .987, TLI .985; ease of use to usage beta .726;
  split outcomes beta .510 (frequency) and .574 (duration)
- **Step 3** — 3,256 frequent itemsets, 77,878 rules, reduced to 3,219 unique itemsets
  and then 105 structurally distinct rules; highest lift 5.39
- **Step 4** — three PNG figures in `output/figures/`

## Notes on the data

The survey was administered to students at one public university in southern Thailand
between 15 April and 30 July 2026, following approval by the university's Human
Research Ethics Committee (certificate PKRU2569/07, study code SC2569/07, dated
7 April 2026). Participation was voluntary and responses were anonymous.

Of the 400 responses collected, four were excluded because the respondent reported
an age below the study's 18-year eligibility threshold, leaving the 396 cases
published here. This file is the analysed dataset, so it reproduces the manuscript
exactly.

Two columns in the authors' working file were removed before release: a row index,
and the respondent's academic department. Several departments had only one or two
respondents, so that column combined with gender, age, degree level and faculty would
have allowed individual respondents to be identified. Neither column is used in any
reported analysis, so their removal does not affect reproducibility.

## Two implementation details worth knowing

**Polychoric correlations are computed locally.** `src/polychoric.py` implements the
two-step estimator with a Drezner–Wesolowsky bivariate normal CDF, because semopy's
own routine depends on SciPy and pandas interfaces that have since been removed.
Running `python src/polychoric.py` validates it against `scipy.stats.multivariate_normal`
and against simulated data with known correlations.

**The rule reduction is deterministic.** Collapsing 77,411 association rules to a
readable set uses a greedy filter, and greedy filters depend on processing order.
The order is fixed by sorting on lift, then confidence, then support, then a canonical
alphabetical key of the itemset, under a stable sort, so the script returns identical
output every time it is run.

## How to cite

If you use this material, please cite the paper above and the repository:

> Buathong, W., Jitkamnuengsook, S., Pakakeaw, T., & Jarupunphol, P. (2026).
> *Replication package: University students' acceptance, concerns, and use of
> generative artificial intelligence* [Data set and code].
> https://github.com/pjarupunphol/genai-acceptance

## Licence

Data: CC BY 4.0. Code: MIT. See `LICENSE`.
