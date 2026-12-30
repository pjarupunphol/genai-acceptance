# Codebook

Dataset: `data/genai_acceptance_400.csv` — 400 respondents, 43 variables, no missing values.

All variables are respondent-level. Two columns present in the authors’ working file (`No.`, a row index, and `Department`, the respondent’s academic department) were removed before release: `Department` had several categories with one or two respondents, which combined with gender, age, degree level and faculty would have allowed individual respondents to be identified. Neither column is used in any reported analysis.

## Demographic variables

| Variable | Type | Response options |
|---|---|---|
| `Gender` | categorical | Female (n=223); Male (n=177) |
| `Age` | categorical | 18 - 20 years (n=224); 21 - 23 years (n=154); 24 - 26 years (n=5); Over 26 years (n=13); Under 18 years (n=4) |
| `Education Level` | categorical | Bachelor's Degree (n=385); Master's Degree (n=15) |
| `Faculty` | categorical | Agricultural Technology (n=5); Education (n=89); Humanities and Social Sciences (n=108); Management Science (n=151); Science and Technology (n=47) |

## Usage variables

Two usage blocks were administered in different parts of the questionnaire. `USE_FRE` and `USE_DUR` are the indicators used in the structural model; `Usage Frequency` and `Usage Duration` come from the demographic block and are used only to describe the sample. The two blocks agree only weakly at the respondent level, which is reported in the manuscript.

| Variable | Type | Response options | Numeric code used in analysis |
|---|---|---|---|
| `USE_FRE` | ordered categorical | Once every few months; 1-2 times a month; 2-3 times a week; Daily | 1; 2; 3; 4 |
| `USE_DUR` | ordered categorical | Less than 30 minutes; 30 minutes - 1 hour; More than 1 hour | 1; 2; 3 |
| `Usage Frequency` | ordered categorical | same four options as `USE_FRE` | descriptive only |
| `Usage Duration` | ordered categorical | same three options as `USE_DUR` | descriptive only |

## Platform use (multiple response)

Each variable records whether the respondent reported using that platform. `Y` = yes, `N` = no, recoded to 1/0 in `src/00_prepare_data.py`. Respondents could select more than one platform, so counts do not sum to 400.

| Variable | n reporting Y | % of 400 |
|---|---|---|
| `ChatGPT` | 385 | 96.25 |
| `Google Gemini` | 310 | 77.50 |
| `Microsoft Copilot` | 55 | 13.75 |
| `Claude` | 19 | 4.75 |
| `Midjourney` | 13 | 3.25 |
| `NotebookLM` | 12 | 3.00 |
| `Dall-E` | 5 | 1.25 |
| `Perplexity` | 2 | 0.50 |
| `Deepseek` | 1 | 0.25 |
| `Manus` | 1 | 0.25 |
| `Not Using All AI Platforms` | 1 | 0.25 |

## Purpose of use (multiple response)

| Variable | n reporting Y | % of 400 |
|---|---|---|
| `Education` | 375 | 93.75 |
| `Work` | 226 | 56.50 |
| `Entertainment` | 178 | 44.50 |
| `Translation` | 1 | 0.25 |

## Likert items

Twenty items, four per construct, each answered on a seven-point scale (1 = strongly disagree to 7 = strongly agree). Construct scores used in the analysis are the unweighted mean of the four items, computed in `src/00_prepare_data.py`.

| Construct | Items | Observed range | Construct mean (SD) |
|---|---|---|---|
| Perceived ease of use (`PEOU`) | `PEOU1`-`PEOU4` | 1-7 | 4.534 (0.805) |
| Perceived usefulness (`PU`) | `PU1`-`PU4` | 1-7 | 4.441 (1.556) |
| Information quality and ethical concerns (`IQC`) | `IQC1`-`IQC4` | 1-7 | 4.484 (0.731) |
| Learning and cognitive challenges (`LCC`) | `LCC1`-`LCC4` | 1-7 | 4.519 (1.047) |
| Promotion and ethical guidelines (`PR`) | `PR1`-`PR4` | 1-7 | 4.588 (1.117) |

## Derived variables created by the analysis scripts

These are not in the CSV; `src/00_prepare_data.py` writes them to `output/clean.csv`.

| Variable | Definition |
|---|---|
| `PEOU_score` … `PR_score` | mean of the four items of that construct |
| `USE_FRE_n`, `USE_DUR_n` | numeric codes for `USE_FRE` and `USE_DUR` (see above) |
| `DEMO_FRE_n`, `DEMO_DUR_n` | numeric codes for the demographic usage block |
| `Frequent_User` | 1 if `USE_FRE_n` >= 3 (daily or 2-3 times a week) |
| `Long_Duration_User` | 1 if `USE_DUR_n` = 3 (more than one hour) |
| `High_PEOU` … `High_PR` | 1 if the construct mean is at least 5 on the seven-point scale |
