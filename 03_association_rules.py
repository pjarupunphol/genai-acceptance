"""Step 3: association rule mining with a deterministic rule-reduction procedure.

Reproduces Section 4.5, Table 5 and Table 6. The greedy redundancy filter is
order dependent, so the ordering is fixed with an explicit tie-break and a
stable sort; running this script twice gives identical output.
"""
import sys, os, json, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from _common import OUT, CONSTRUCTS, load_clean
warnings.filterwarnings('ignore')

df = load_clean()

B = pd.DataFrame(index=df.index)
for src, name in {'ChatGPT': 'Platform_ChatGPT', 'Google Gemini': 'Platform_Gemini',
                  'Microsoft Copilot': 'Platform_Copilot', 'Claude': 'Platform_Claude',
                  'Midjourney': 'Platform_Midjourney', 'NotebookLM': 'Platform_NotebookLM'}.items():
    B[name] = df[src].astype(bool)
for p in ['Work', 'Education', 'Entertainment']:
    B[f'Purpose_{p}'] = df[p].astype(bool)
B['Frequent_User'] = df['USE_FRE_n'].isin([3, 4])          # daily or 2-3 times a week
B['Long_Duration_User'] = df['USE_DUR_n'].eq(3)            # more than one hour
for c in CONSTRUCTS:
    B[f'High_{c}'] = df[f'{c}_score'] >= 5                 # above the neutral midpoint

print(f'transaction matrix: {B.shape[0]} transactions x {B.shape[1]} binary items\n')
print('item support:')
for c in B.columns:
    print(f'  {c:24s} {B[c].mean():.4f}  (n={int(B[c].sum())})')


def reduce_rules(min_support=0.05, min_conf=0.50, min_lift=1.0):
    fi = apriori(B, min_support=min_support, use_colnames=True)
    rules = association_rules(fi, metric='confidence', min_threshold=min_conf)
    rules = rules[rules['lift'] >= min_lift].copy()
    if rules.empty:
        return len(fi), 0, 0, rules
    rules['ant'] = rules['antecedents'].apply(lambda s: ' + '.join(sorted(s)))
    rules['con'] = rules['consequents'].apply(lambda s: ' + '.join(sorted(s)))
    rules['union'] = [frozenset(a) | frozenset(c)
                      for a, c in zip(rules['antecedents'], rules['consequents'])]
    rules['ukey'] = rules['union'].apply(lambda u: '|'.join(sorted(u)))
    # deterministic order: lift, confidence, support desc; then canonical keys asc
    rules = rules.sort_values(['lift', 'confidence', 'support', 'ukey', 'ant'],
                              ascending=[False, False, False, True, True],
                              kind='mergesort').reset_index(drop=True)
    stage1 = rules.drop_duplicates('ukey', keep='first')     # one rule per itemset
    kept_u, kept = [], []
    for _, r in stage1.iterrows():                           # drop nested itemsets
        u = r['union']
        if any(u <= k or k <= u for k in kept_u):
            continue
        kept_u.append(u); kept.append(r)
    return len(fi), len(rules), len(stage1), pd.DataFrame(kept)


n_fi, n_rules, n_s1, distinct = reduce_rules()
print(f'\nreduction cascade: {n_rules:,} rules -> {n_s1:,} unique itemsets '
      f'-> {len(distinct)} structurally distinct -> 5 reported')
print(f'frequent itemsets: {n_fi:,}\n')
print('Table 5 - five highest-lift structurally distinct rules:')
for i, (_, r) in enumerate(distinct.head(5).iterrows(), 1):
    print(f"{i}. {r['ant']}\n   => {r['con']}")
    print(f"   support={r['support']:.3f} confidence={r['confidence']:.3f} lift={r['lift']:.2f}")

print('\nTable 6 - threshold sensitivity:')
sens = []
for sup in (0.03, 0.05, 0.10):
    for conf in (0.40, 0.50, 0.60):
        for lift in (1.0, 1.2, 1.5):
            f, r, s1, d = reduce_rules(sup, conf, lift)
            row = dict(min_support=sup, min_confidence=conf, min_lift=lift,
                       itemsets=f, rules=r)
            if r:
                fi_, ru, _, _ = f, r, s1, d
                rules_all = association_rules(apriori(B, min_support=sup, use_colnames=True),
                                              metric='confidence', min_threshold=conf)
                rules_all = rules_all[rules_all['lift'] >= lift]
                row['max_lift'] = round(float(rules_all['lift'].max()), 3)
                row['median_lift'] = round(float(rules_all['lift'].median()), 3)
            sens.append(row)
            if conf == 0.50 and lift == 1.0:
                print(f"  support={sup:.2f} conf={conf:.2f} lift={lift:.1f}: "
                      f"itemsets={f:,} rules={r:,} max_lift={row.get('max_lift')}")
pd.DataFrame(sens).to_csv(os.path.join(OUT, 'table6_arm_sensitivity.csv'), index=False)

json.dump({'itemsets': int(n_fi), 'rules': int(n_rules),
           'stage1_unique_itemsets': int(n_s1),
           'stage2_distinct_rules': int(len(distinct)),
           'top5': [{'antecedent': r['ant'], 'consequent': r['con'],
                     'support': round(float(r['support']), 3),
                     'confidence': round(float(r['confidence']), 3),
                     'lift': round(float(r['lift']), 2)}
                    for _, r in distinct.head(5).iterrows()],
           'item_support': {c: round(float(B[c].mean()), 4) for c in B.columns}},
          open(os.path.join(OUT, 'step3_arm.json'), 'w'), indent=1)
print(f'\nwrote {OUT}/step3_arm.json and table6_arm_sensitivity.csv')
