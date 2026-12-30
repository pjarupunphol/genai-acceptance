"""Step 2: sensitivity analyses reported in Section 4.4 and Table 4.

(a) Re-estimates the structural model on a polychoric correlation matrix using
    unweighted least squares, an estimator appropriate for ordered-categorical
    indicators.
(b) Replaces the latent usage factor with usage frequency and session duration
    as two separate observed outcomes.

The polychoric routine is implemented locally in polychoric.py because semopy's
own version depends on SciPy and pandas APIs that have since been removed.
"""
import sys, os, json, time, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, semopy
from itertools import combinations
from polychoric import polychoric
from _common import OUT, OBS, MEASUREMENT, STRUCTURAL, LATENT, load_clean
warnings.filterwarnings('ignore')

df = load_clean()
N = len(df)
res = {}


def srmr(m):
    S, Sigma = m.mx_cov, m.calc_sigma()[0]
    d = np.sqrt(np.diag(S))
    p = S.shape[0]; iu = np.tril_indices(p)
    return float(np.sqrt((((S / np.outer(d, d) - Sigma / np.outer(d, d))[iu]) ** 2).sum()
                         / (p * (p + 1) / 2)))


def paths_of(m, outcomes=None):
    ins = m.inspect(std_est=True); ins.columns = [c.strip() for c in ins.columns]
    sel = ins[(ins['op'] == '~') & ins['rval'].isin(LATENT)]
    sel = sel[sel['lval'].isin(outcomes)] if outcomes else sel[sel['lval'].isin(LATENT)]
    out = []
    for _, r in sel.iterrows():
        p = r['p-value']
        out.append(dict(predictor=r['rval'], dependent=r['lval'],
                        beta=float(r['Est. Std']),
                        p=(None if str(p).strip() == '-' else float(p))))
    return out


# ---- (a) polychoric + ULS ----
print('computing polychoric correlation matrix (231 pairs) ...')
t0 = time.time()
X = df[OBS].to_numpy(float).T
R = np.eye(len(OBS))
for a, b in combinations(range(len(OBS)), 2):
    R[a, b] = R[b, a] = polychoric(X[a], X[b])
print(f'  done in {time.time() - t0:.0f}s; min eigenvalue {np.linalg.eigvalsh(R).min():.6f}')
R = pd.DataFrame(R, index=OBS, columns=OBS)

m = semopy.Model(MEASUREMENT + STRUCTURAL)
m.fit(cov=R, n_samples=N, obj='ULS')
s = semopy.calc_stats(m).loc['Value'].to_dict(); s['SRMR'] = srmr(m)
print(f"\nordinal (polychoric + ULS): chi2={s['chi2']:.3f} df={int(s['DoF'])} "
      f"CFI={s['CFI']:.3f} TLI={s['TLI']:.3f} RMSEA={s['RMSEA']:.3f} SRMR={s['SRMR']:.3f}")
res['polychoric_ULS'] = {'fit': {k: float(v) for k, v in s.items() if not isinstance(v, str)},
                         'paths': paths_of(m)}
for p in res['polychoric_ULS']['paths']:
    pv = 'p < .001' if p['p'] is not None and p['p'] < .001 else f"p = {p['p']:.3f}"
    print(f"  {p['predictor']+'->'+p['dependent']:14s} beta={p['beta']:7.3f}  {pv}")

# ---- (b) split outcomes ----
SPLIT = MEASUREMENT.replace('USE =~ USE_FRE_n + USE_DUR_n\n', '') + """
PU ~ PEOU + IQC + LCC + PR
PEOU ~ PR
IQC ~ PR
LCC ~ PR + IQC
USE_FRE_n ~ PEOU + PU + IQC + LCC
USE_DUR_n ~ PEOU + PU + IQC + LCC
"""
m2 = semopy.Model(SPLIT); m2.fit(df)
s2 = semopy.calc_stats(m2).loc['Value'].to_dict(); s2['SRMR'] = srmr(m2)
print(f"\nsplit outcomes: chi2={s2['chi2']:.3f} df={int(s2['DoF'])} CFI={s2['CFI']:.3f} "
      f"TLI={s2['TLI']:.3f} RMSEA={s2['RMSEA']:.3f} SRMR={s2['SRMR']:.3f}")
sp = paths_of(m2, outcomes=['USE_FRE_n', 'USE_DUR_n'])
for p in sp:
    pv = 'p < .001' if p['p'] is not None and p['p'] < .001 else f"p = {p['p']:.3f}"
    print(f"  {p['dependent']:11s} <- {p['predictor']:5s} beta={p['beta']:7.3f}  {pv}")
res['split_outcomes'] = {'fit': {k: float(v) for k, v in s2.items() if not isinstance(v, str)},
                         'paths': sp}

json.dump(res, open(os.path.join(OUT, 'step2_sensitivity.json'), 'w'), indent=1)
print(f'\nwrote {OUT}/step2_sensitivity.json')
