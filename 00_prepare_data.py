"""Step 0: derive analysis variables from the published dataset.

Recodes Y/N platform and purpose items to 1/0, maps the ordered usage
categories to integers, and computes four-item construct means.
Writes output/clean.csv, which every later step reads.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from _common import DATA, OUT, CONSTRUCTS, PLATFORMS, PURPOSES, FRE_MAP, DUR_MAP

df = pd.read_csv(DATA)
print(f'rows x cols: {df.shape}')

for c in PLATFORMS + PURPOSES:
    df[c] = (df[c].astype(str).str.strip().str.upper() == 'Y').astype(int)

df['USE_FRE_n'] = df['USE_FRE'].map(FRE_MAP)
df['USE_DUR_n'] = df['USE_DUR'].map(DUR_MAP)
df['DEMO_FRE_n'] = df['Usage Frequency'].map(FRE_MAP)
df['DEMO_DUR_n'] = df['Usage Duration'].map(DUR_MAP)

for c in CONSTRUCTS:
    df[f'{c}_score'] = df[[f'{c}{i}' for i in range(1, 5)]].mean(axis=1)

items = [f'{c}{i}' for c in CONSTRUCTS for i in range(1, 5)]
assert df[items].isna().sum().sum() == 0, 'missing Likert responses'
assert df[['USE_FRE_n', 'USE_DUR_n']].isna().sum().sum() == 0, 'unmapped usage category'
print(f'missing values: 0 | duplicate rows: {int(df.duplicated().sum())}')

for c in CONSTRUCTS:
    s = df[f'{c}_score']
    print(f'{c}: M={s.mean():.3f} SD={s.std(ddof=1):.3f} '
          f'skew={s.skew():.3f} kurt={s.kurt():.3f}')
print(f"USE_FRE_n / USE_DUR_n correlation: {df['USE_FRE_n'].corr(df['USE_DUR_n']):.3f}")

df.to_csv(os.path.join(OUT, 'clean.csv'), index=False)
print(f"wrote {os.path.join(OUT, 'clean.csv')}")
