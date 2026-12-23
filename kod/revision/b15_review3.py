# -*- coding: utf-8 -*-
"""Second-round revision (Reviewer 3). Uses archived outputs only; no model is refitted.
1) Table 4 with the same fixed baseline settings for all outcomes (a1_metrik, a2_w_std, a2_w_ham)
2) Residual correlogram of the first spatial repetition split into within-block and across-block pairs
3) Decomposition of squared error under spatial blocking into centred residuals and block-mean bias
4) RMS difference between the predictor forest and the tuned kNN baseline (first random repetition)
Run from the repository root:  python kod/revision/b15_review3.py
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, 'kod/revision')
from common import veri, koord
from scipy.spatial.distance import pdist

O = 'sonuclar/revision/out/'; TB = 'sonuclar/revision/tab/'
# Intervals use the bootstrap routine of e1_tables.py (imported, so its tables are rebuilt first);
# its memo returns the same interval for the same vector, so rows shared with Table 2 match exactly.
import e1_tables as E

# ---------- 1) Table 4, fixed settings
R = ['Random', 'Spatial', 'State']
BASE = [('coords_RF', 'Random forest'), ('coords_kNN', 'k-nearest neighbours (k = 10)'),
        ('coords_GP', 'Gaussian process (length scale 2)'), ('coords_TPS', 'Thin-plate spline (penalty 1)')]
OUT = [('a1_metrik', 'Published, smoothed'), ('a2_w_std', 'WONDER, age-standardised'), ('a2_w_ham', 'WONDER, crude')]
rows = []
for f, lab in OUT:
    P = pd.read_csv(O + f + '.csv').pivot_table(index='tohum', columns=['arm', 'rejim'], values='R2_havuz')
    for b, bl in BASE:
        inc = {r: (P[('A_preds', r)] - P[(b, r)]).values for r in R}
        rec = dict(outcome=lab, baseline=bl, n_rep=len(P))
        for r in R:
            rec[f'pred_{r}'] = P[('A_preds', r)].mean(); rec[f'base_{r}'] = P[(b, r)].mean()
            rec[f'diff_{r}'] = inc[r].mean()
        for t in ['Spatial', 'State']:
            rec[f'chg_{t}'] = (inc[t] - inc['Random']).mean(); rec[f'chg_{t}_ci'] = E.ci(inc[t] - inc['Random'])
        rows.append(rec)
T4 = pd.DataFrame(rows); T4.to_csv(TB + 'T4_fixed.csv', index=False)
pd.set_option('display.width', 250); print(T4.round(3).to_string())

# ---------- 2) residual correlogram, within vs across blocks (seed 42, predictor RF, set A)
d, FA, FB = veri(); xy, km = koord(d); y = d.kalp_olum_hizi.values
oS = np.load(O + 'oof_A_preds_Spatial.npy'); blk = np.load(O + 'blok_A_preds_Spatial.npy')
res = y - oS; z = (res - res.mean()) / res.std()
n = len(y); iu = np.triu_indices(n, 1); D = pdist(km); same = blk[iu[0]] == blk[iu[1]]
def corr(m):
    a = np.r_[z[iu[0]][m], z[iu[1]][m]]; b = np.r_[z[iu[1]][m], z[iu[0]][m]]
    return np.corrcoef(a, b)[0, 1], int(m.sum())
rows = []
for lo, hi in [(0, 25), (25, 50), (50, 75), (75, 100), (100, 150), (150, 200), (200, 300), (300, 400)]:
    m = (D >= lo) & (D < hi)
    (ca, na), (cw, nw), (cx, nx) = corr(m), corr(m & same), corr(m & ~same)
    rows.append(dict(band_km=f'{lo}-{hi}', r_all=ca, pairs_all=na, r_within=cw, pairs_within=nw, r_across=cx, pairs_across=nx))
C = pd.DataFrame(rows); C.to_csv(TB + 'S2b_resid_within_across.csv', index=False); print(C.round(3).to_string())

# ---------- 3) error decomposition under spatial blocking (seed 42)
ARMS = [('Predictors, random forest', 'oof_A_preds_Spatial.npy'), ('Coordinates, random forest', 'oof_coords_RF_Spatial.npy'),
        ('Coordinates, kNN (fixed)', 'oof_coords_kNN_Spatial.npy'), ('Coordinates, GP (fixed)', 'oof_coords_GP_Spatial.npy'),
        ('Coordinates, TPS (fixed)', 'oof_coords_TPS_Spatial.npy'), ('Coordinates, kNN (tuned)', 'b3_atlas_oof_kNN_Spatial.npy'),
        ('Coordinates, GP (tuned)', 'b3_atlas_oof_GP_Spatial.npy'), ('Coordinates, TPS (tuned)', 'b3_atlas_oof_TPS_Spatial.npy')]
U = np.unique(blk); SSTw = sum(((y[blk == b] - y[blk == b].mean()) ** 2).sum() for b in U)
rows = []
for lab, f in ARMS:
    r = y - np.load(O + f); sse = (r ** 2).sum()
    cen = sum(((r[blk == b] - r[blk == b].mean()) ** 2).sum() for b in U)
    bias = sum((blk == b).sum() * r[blk == b].mean() ** 2 for b in U)
    assert np.isclose(cen + bias, sse)
    rows.append(dict(model=lab, pooled_R2=1 - sse / ((y - y.mean()) ** 2).sum(), within_block_R2=1 - sse / SSTw,
                     share_centred=cen / sse, share_block_mean_bias=bias / sse, within_block_R2_centred=1 - cen / SSTw))
W = pd.DataFrame(rows); W.to_csv(TB + 'S9c_within_decomposition.csv', index=False); print(W.round(3).to_string())

# ---------- 4) agreement in performance vs agreement in predictions (seed 42, random CV)
oR = np.load(O + 'oof_A_preds_Random.npy'); kR = np.load(O + 'b3_atlas_oof_kNN_Random.npy')
V = np.var(y); f = lambda o: (1 - np.mean((y - o) ** 2) / V, np.sqrt(np.mean((y - o) ** 2)))
(r2a, ra), (r2k, rk) = f(oR), f(kR)
print(f"RF R2 {r2a:.3f} RMSE {ra:.2f}; tuned kNN R2 {r2k:.3f} RMSE {rk:.2f}; RMS difference {np.sqrt(np.mean((oR-kR)**2)):.2f}")
