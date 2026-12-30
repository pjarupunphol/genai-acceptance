"""Revised figures addressing Reviewer B comment 6 (legibility and interpretability)."""
"""Step 4: regenerate Figures 1-3 at publication resolution."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import OUT, load_clean
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, FancyArrowPatch, Patch
from matplotlib.lines import Line2D
import numpy as np, pandas as pd, json, warnings
from mlxtend.frequent_patterns import apriori, association_rules
warnings.filterwarnings('ignore')

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Liberation Serif', 'DejaVu Serif'],
    'mathtext.fontset': 'dejavuserif',
    'savefig.dpi': 400, 'figure.dpi': 130,
    'axes.spines.top': False, 'axes.spines.right': False,
})
SAVE = dict(dpi=400, bbox_inches='tight', facecolor='white')
FIGDIR = os.path.join(OUT, 'figures')
os.makedirs(FIGDIR, exist_ok=True)

df = load_clean()
S = json.load(open(os.path.join(OUT, 'step1_results.json')))
paths = {(p['predictor'], p['dependent']): p for p in S['paths']}
R2OFF = {'PU': (-1.15, 0.10), 'PEOU': (0.95, 0.06), 'LCC': (-0.10, -0.04)}
R2 = {'PEOU': .383, 'PU': .624, 'IQC': .403, 'LCC': .573, 'USE': .655}

INK, GREY, BLUE, GREEN = '#1A1A1A', '#9AA0A6', '#2E5090', '#2E7D54'

# =====================================================================
# Figure 1 — structural path diagram (legibility rebuild)
# =====================================================================
pos = {'PR': (1.45, 3.55), 'PEOU': (5.05, 6.45), 'IQC': (5.05, 0.70),
       'LCC': (8.05, 2.00), 'PU': (8.05, 5.15), 'USE': (11.35, 3.55)}
EW, EH = 2.25, 1.20
LBL = {'PR': 'Promotion &\nEthical Guidelines', 'PEOU': 'Perceived\nEase of Use',
       'PU': 'Perceived\nUsefulness', 'IQC': 'Information Quality\n& Ethical Concerns',
       'LCC': 'Learning & Cognitive\nChallenges', 'USE': 'GenAI Usage\nIntensity'}
CODE = {'PR': '(PR)', 'PEOU': '(PEOU)', 'PU': '(PU)', 'IQC': '(IQC)',
        'LCC': '(LCC)', 'USE': '(USE)'}

fig, ax = plt.subplots(figsize=(12.4, 7.4))
ax.set_xlim(0, 12.9); ax.set_ylim(-0.15, 7.75); ax.axis('off')


def border(frm, to, rad):
    x0, y0 = pos[frm]; x1, y1 = pos[to]
    ang = np.arctan2(y1 - y0, x1 - x0) + rad * 0.55
    a, b = EW / 2, EH / 2
    r0 = a * b / np.hypot(b * np.cos(ang), a * np.sin(ang))
    ang2 = np.arctan2(y0 - y1, x0 - x1) - rad * 0.55
    r1 = a * b / np.hypot(b * np.cos(ang2), a * np.sin(ang2))
    return (x0 + r0 * np.cos(ang), y0 + r0 * np.sin(ang)), \
           (x1 + r1 * np.cos(ang2), y1 + r1 * np.sin(ang2))


def arrow(frm, to, rad=0.0, lx=0.0, ly=0.0):
    p = paths[(frm, to)]
    sig = p['p'] < 0.05
    (xs, ys), (xe, ye) = border(frm, to, rad)
    ax.add_patch(FancyArrowPatch(
        (xs, ys), (xe, ye), connectionstyle=f'arc3,rad={rad}',
        arrowstyle='-|>', mutation_scale=15,
        linewidth=2.0 if sig else 1.1, color=INK if sig else GREY,
        linestyle='-' if sig else (0, (4.5, 3)), zorder=2))
    mx, my = (xs + xe) / 2, (ys + ye) / 2
    mx += -rad * (ye - ys) * 0.52 + lx
    my += rad * (xe - xs) * 0.52 + ly
    pt = 'p < .001' if p['p'] < 0.001 else f"p = {p['p']:.3f}".replace('0.', '.')
    txt = f"$\\beta$ = {p['beta']:.3f}".replace('0.', '.').replace('-.', '\u2212.')
    ax.text(mx, my, f"{txt}\n{pt}", ha='center', va='center',
            fontsize=10.5 if sig else 9.8, color=INK if sig else '#5F6368',
            fontweight='bold' if sig else 'normal', linespacing=1.25, zorder=6,
            bbox=dict(boxstyle='round,pad=0.22', fc='white',
                      ec='#D6D9DC' if sig else 'none', lw=0.6, alpha=0.96))


arrow('PR', 'PEOU', rad=0.14, lx=-0.30, ly=0.46)
arrow('PR', 'IQC', rad=-0.14, lx=-0.32, ly=-0.42)
arrow('PR', 'PU', rad=0.05, lx=-0.15, ly=0.28)
arrow('PR', 'LCC', rad=-0.06, lx=0.15, ly=-0.72)
arrow('IQC', 'LCC', rad=-0.14, lx=0.00, ly=-0.52)
arrow('IQC', 'PU', rad=0.20, lx=-0.18, ly=-0.38)
arrow('PEOU', 'PU', rad=0.00, lx=0.72, ly=0.42)
arrow('LCC', 'PU', rad=0.22, lx=0.95, ly=-0.10)
arrow('PEOU', 'USE', rad=0.16, lx=0.62, ly=0.72)
arrow('PU', 'USE', rad=0.00, lx=0.42, ly=0.46)
arrow('IQC', 'USE', rad=-0.22, lx=0.90, ly=-0.78)
arrow('LCC', 'USE', rad=-0.05, lx=0.18, ly=-0.52)

for c, (x, y) in pos.items():
    if c in ('PEOU', 'PU'):
        fc, ec = '#EDF2FA', BLUE
    elif c == 'USE':
        fc, ec = '#EAF5EE', GREEN
    else:
        fc, ec = '#FFFFFF', '#3C4043'
    ax.add_patch(Ellipse((x, y), EW, EH, facecolor=fc, edgecolor=ec,
                         linewidth=1.9, zorder=7))
    ax.text(x, y + 0.13, LBL[c], ha='center', va='center',
            fontsize=10.2, fontweight='bold', linespacing=1.2, zorder=8)
    ax.text(x, y - 0.34, CODE[c], ha='center', va='center',
            fontsize=9.4, color='#3C4043', zorder=8)
    if c in R2:
        dx, dy = R2OFF.get(c, (0.0, 0.0))
        ax.text(x + dx, y - EH / 2 - 0.26 + dy, f'$R^2$ = {R2[c]:.3f}'.replace('0.', '.'),
                ha='center', fontsize=10.0, style='italic', color=BLUE, zorder=8,
                bbox=dict(boxstyle='round,pad=0.12', fc='white', ec='none', alpha=0.9))

ax.legend(handles=[
    Line2D([0], [0], color=INK, lw=2.0, label='Significant path (p < .05)'),
    Line2D([0], [0], color=GREY, lw=1.1, ls=(0, (4.5, 3)), label='Non-significant path')],
    loc='upper left', bbox_to_anchor=(0.0, 1.015), fontsize=10,
    frameon=True, framealpha=0.95, edgecolor='#D6D9DC')
ax.text(12.86, 0.02, 'Standardized coefficients; unstandardized estimates in Table 3',
        fontsize=9.2, style='italic', color='#5F6368', ha='right')
plt.savefig(os.path.join(FIGDIR, 'figure1_sem_path_diagram.png'), **SAVE); plt.close()
print('fig1 saved')

# =====================================================================
# Figure 2 — ARM rule space (interpretability rebuild)
# =====================================================================
B = pd.DataFrame(index=df.index)
for src, name in {'ChatGPT': 'Platform_ChatGPT', 'Google Gemini': 'Platform_Gemini',
                  'Microsoft Copilot': 'Platform_Copilot', 'Claude': 'Platform_Claude',
                  'Midjourney': 'Platform_Midjourney', 'NotebookLM': 'Platform_NotebookLM'}.items():
    B[name] = df[src].astype(bool)
for p in ['Work', 'Education', 'Entertainment']:
    B[f'Purpose_{p}'] = df[p].astype(bool)
B['Frequent_User'] = df['USE_FRE_n'].isin([3, 4])
B['Long_Duration_User'] = df['USE_DUR_n'].eq(3)
for c in ['PEOU', 'PU', 'IQC', 'LCC', 'PR']:
    B[f'High_{c}'] = df[f'{c}_score'] >= 5

fi = apriori(B, min_support=0.05, use_colnames=True)
rules = association_rules(fi, metric='confidence', min_threshold=0.5)
rules = rules[rules['lift'] >= 1.0].copy()
rules['ant'] = rules['antecedents'].apply(lambda s: ' + '.join(sorted(s)))
rules['union'] = [frozenset(a) | frozenset(c)
                  for a, c in zip(rules['antecedents'], rules['consequents'])]
rules['ukey'] = rules['union'].apply(lambda u: '|'.join(sorted(u)))
# identical deterministic ordering to src/arm_dedup.py
rules = rules.sort_values(['lift', 'confidence', 'support', 'ukey', 'ant'],
                          ascending=[False, False, False, True, True],
                          kind='mergesort').reset_index(drop=True)
stage1 = rules.drop_duplicates('ukey', keep='first')
kept_u, kept = [], []
for _, r in stage1.iterrows():
    u = r['union']
    if any(u <= k or k <= u for k in kept_u):
        continue
    kept_u.append(u); kept.append(r)
distinct = pd.DataFrame(kept)

fig, ax = plt.subplots(figsize=(8.6, 5.3))
hb = ax.hexbin(rules['support'], rules['confidence'], gridsize=46,
               bins='log', cmap='Greys', mincnt=1, linewidths=0)
cb = plt.colorbar(hb, ax=ax, pad=0.015)
cb.set_label('All rules per bin (log scale)', fontsize=10)
cb.ax.tick_params(labelsize=9)
sc = ax.scatter(distinct['support'], distinct['confidence'],
                c=distinct['lift'], cmap='YlOrRd', s=40, vmin=1,
                vmax=distinct['lift'].max(), edgecolors='#3C4043',
                linewidths=0.5, zorder=4,
                label=f'Structurally distinct rules (n = {len(distinct)})')
cb2 = plt.colorbar(sc, ax=ax, pad=0.015); cb2.set_label('Lift', fontsize=10)
cb2.ax.tick_params(labelsize=9)
top5 = distinct.nlargest(5, 'lift')
ax.scatter(top5['support'], top5['confidence'], s=135, facecolors='none',
           edgecolors='#C62828', linewidths=1.7, zorder=5,
           label='Five highest-lift rules (Table 5)')
for rank, (_, rr) in enumerate(top5.iterrows(), 1):
    ax.annotate(str(rank), (rr['support'], rr['confidence']),
                textcoords='offset points', xytext=(11, 6), fontsize=9.5,
                fontweight='bold', color='#C62828', zorder=6)
ax.set_xlabel('Support (proportion of the 400 respondents)', fontsize=11)
ax.set_ylabel('Confidence', fontsize=11)
ax.tick_params(labelsize=9.5)
ax.legend(fontsize=9.2, loc='upper right', framealpha=0.95, edgecolor='#D6D9DC')
ax.text(0.015, 0.025,
        f'{len(rules):,} rules  \u2192  {len(stage1):,} unique itemsets  \u2192  '
        f'{len(distinct)} distinct  \u2192  5 reported',
        transform=ax.transAxes, fontsize=9.3, style='italic', color='#3C4043',
        bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='#D6D9DC', lw=0.6))
ax.grid(alpha=0.18, linewidth=0.5)
plt.tight_layout(); plt.savefig(os.path.join(FIGDIR, 'figure2_arm_rule_space.png'), **SAVE); plt.close()
print(f'fig2 saved  (rules={len(rules)}, stage1={len(stage1)}, distinct={len(distinct)})')

# =====================================================================
# Figure 3 — platform x purpose heatmap (axis labels + explained values)
# =====================================================================
plats = [('ChatGPT', 'Platform_ChatGPT'), ('Google Gemini', 'Platform_Gemini'),
         ('Microsoft Copilot', 'Platform_Copilot'), ('Claude', 'Platform_Claude'),
         ('Midjourney', 'Platform_Midjourney'), ('NotebookLM', 'Platform_NotebookLM')]
purps = ['Education', 'Work', 'Entertainment']
M = np.zeros((len(plats), len(purps)))
ns = []
for i, (lab, col) in enumerate(plats):
    sub = df[B[col].values]
    ns.append(len(sub))
    for j, p in enumerate(purps):
        M[i, j] = 100.0 * sub[p].mean()

fig, ax = plt.subplots(figsize=(7.6, 4.5))
im = ax.imshow(M, cmap='YlGnBu', vmin=0, vmax=100, aspect='auto')
ax.set_xticks(range(len(purps)))
ax.set_xticklabels(purps, fontsize=10.5)
ax.set_yticks(range(len(plats)))
ax.set_yticklabels([f'{lab}\n(n = {n})' for (lab, _), n in zip(plats, ns)], fontsize=10)
ax.set_xlabel('Reported purpose of generative AI use', fontsize=11, labelpad=8)
ax.set_ylabel('Generative AI platform', fontsize=11, labelpad=8)
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f'{M[i, j]:.1f}%', ha='center', va='center', fontsize=10.5,
                color='white' if M[i, j] > 58 else INK,
                fontweight='bold' if M[i, j] > 58 else 'normal')
cb = plt.colorbar(im, ax=ax, pad=0.02)
cb.set_label("Users of the platform reporting the purpose (%)", fontsize=9.8)
cb.ax.tick_params(labelsize=9)
ax.spines[:].set_visible(False)
ax.tick_params(length=0)
plt.tight_layout(); plt.savefig(os.path.join(FIGDIR, 'figure3_platform_purpose.png'), **SAVE); plt.close()
print('fig3 saved')

print('figures written to ' + FIGDIR)
