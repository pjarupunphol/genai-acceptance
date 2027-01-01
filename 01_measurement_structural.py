"""Step 1: CFA and structural model (maximum likelihood, Wishart objective).

Reproduces Tables 1-3 of the manuscript: reliability and convergent validity,
fit indices with a 90% confidence interval for RMSEA, and the structural path
estimates reported as unstandardized B with SE, z, p, standardized beta and CI.
"""
import sys, os, json, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, semopy
from scipy.stats import ncx2
from _common import OUT, CONSTRUCTS, MEASUREMENT, STRUCTURAL, LATENT, load_clean
warnings.filterwarnings('ignore')

df = load_clean()
N = len(df)


def srmr(m):
    S, Sigma = m.mx_cov, m.calc_sigma()[0]
    d = np.sqrt(np.diag(S))
    R_o, R_i = S / np.outer(d, d), Sigma / np.outer(d, d)
    p = S.shape[0]; iu = np.tril_indices(p)
    return float(np.sqrt((((R_o - R_i)[iu]) ** 2).sum() / (p * (p + 1) / 2)))


def stats(m):
    s = semopy.calc_stats(m).loc['Value'].to_dict()
    s['SRMR'] = srmr(m)
    return s


def rmsea_ci(chi2, dof, n, conf=0.90):
    """Non-central chi-square confidence interval for RMSEA."""
    def solve(target):
        if ncx2.cdf(chi2, dof, 0) < target:
            return 0.0
        lo, hi = 0.0, max(chi2 * 4, 1000.0)
        for _ in range(300):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if ncx2.cdf(chi2, dof, mid) > target else (lo, mid)
        return (lo + hi) / 2
    f = dof * (n - 1)
    return np.sqrt(solve(1 - (1 - conf) / 2) / f), np.sqrt(solve((1 - conf) / 2) / f)


def cronbach(X):
    k = X.shape[1]
    return k / (k - 1) * (1 - X.var(0, ddof=1).sum() / X.sum(1).var(ddof=1))


res = {}

# ---- reliability and convergent validity (Table 1) ----
cfa = semopy.Model(MEASUREMENT); cfa.fit(df)
ins = cfa.inspect(std_est=True); ins.columns = [c.strip() for c in ins.columns]
load = ins[(ins['op'] == '~') & (~ins['lval'].isin(LATENT)) & ins['rval'].isin(LATENT)]
print('--- reliability and convergent validity ---')
rel = []
for c in CONSTRUCTS + ['USE']:
    items = ([f'{c}{i}' for i in range(1, 5)] if c != 'USE' else ['USE_FRE_n', 'USE_DUR_n'])
    lam = load[load['rval'] == c]['Est. Std'].astype(float).values
    err = 1 - lam ** 2
    cr = lam.sum() ** 2 / (lam.sum() ** 2 + err.sum())
    ave = (lam ** 2).mean()
    a = cronbach(df[items].values)
    rel.append(dict(construct=c, alpha=round(a, 3), CR=round(cr, 3), AVE=round(ave, 3)))
    print(f'  {c:5s} alpha={a:.3f}  CR={cr:.3f}  AVE={ave:.3f}')
res['reliability'] = rel
res['loadings'] = [dict(construct=r['rval'], indicator=r['lval'],
                        std_loading=float(r['Est. Std']))
                   for _, r in load.iterrows()]
print(f"  loadings range: {min(x['std_loading'] for x in res['loadings']):.3f}"
      f"-{max(x['std_loading'] for x in res['loadings']):.3f}")

# ---- fit indices (Table 2) ----
print('\n--- fit indices ---')
for name, desc in [('CFA', MEASUREMENT), ('SEM', MEASUREMENT + STRUCTURAL)]:
    m = semopy.Model(desc); m.fit(df)
    s = stats(m)
    lo, hi = rmsea_ci(s['chi2'], int(s['DoF']), N)
    res[f'{name}_fit'] = {k: (float(v) if not isinstance(v, str) else v) for k, v in s.items()}
    res[f'{name}_fit'].update(RMSEA_CI90_low=float(lo), RMSEA_CI90_high=float(hi))
    print(f"  {name}: chi2={s['chi2']:.3f} df={int(s['DoF'])} CFI={s['CFI']:.3f} "
          f"TLI={s['TLI']:.3f} RMSEA={s['RMSEA']:.3f} [{lo:.3f}, {hi:.3f}] SRMR={s['SRMR']:.3f}")
    if name == 'SEM':
        sem = m

# ---- structural paths (Table 3) ----
ins = sem.inspect(std_est=True); ins.columns = [c.strip() for c in ins.columns]
paths = ins[(ins['op'] == '~') & ins['lval'].isin(LATENT) & ins['rval'].isin(LATENT)]
print('\n--- structural paths ---')
print(f"  {'path':16s} {'B':>8s} {'SE':>7s} {'z':>7s} {'p':>8s} {'beta':>7s}   95% CI for B")
rows = []
for _, r in paths.iterrows():
    B, se, z = float(r['Estimate']), float(r['Std. Err']), float(r['z-value'])
    p = 0.0 if str(r['p-value']).strip() == '-' else float(r['p-value'])
    beta = float(r['Est. Std'])
    rows.append(dict(predictor=r['rval'], dependent=r['lval'], B=B, SE=se, z=z, p=p,
                     beta=beta, ci_low=B - 1.959964 * se, ci_high=B + 1.959964 * se))
    print(f"  {r['rval']+'->'+r['lval']:16s} {B:8.3f} {se:7.3f} {z:7.3f} {p:8.3f} {beta:7.3f}"
          f"   [{B-1.959964*se:6.3f}, {B+1.959964*se:6.3f}]")
res['paths'] = rows

# explained variance for the endogenous constructs
resid = ins[(ins['op'] == '~~') & (ins['lval'] == ins['rval']) & ins['lval'].isin(LATENT)]
res['r_squared'] = {r['lval']: 1 - float(r['Est. Std']) for _, r in resid.iterrows()
                    if r['lval'] != 'PR'}
print('\n--- explained variance ---')
for k, v in res['r_squared'].items():
    print(f'  R2 {k:5s} = {v:.3f}')

pd.DataFrame(rows).to_csv(os.path.join(OUT, 'table3_paths.csv'), index=False)
json.dump(res, open(os.path.join(OUT, 'step1_results.json'), 'w'), indent=1)
print(f'\nwrote {OUT}/table3_paths.csv and step1_results.json')
