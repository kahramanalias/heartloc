# -*- coding: utf-8 -*-
"""Supplementary Table S15: post hoc sensitivity analysis of the thin-plate spline baseline with a wider penalty grid.
The primary grid of b3_tuned.py (0.001, 0.01, 0.1, 1 times the training size) is extended by 0.0001 and 0.00001.
Same outer folds, seeds and inner splits as b3_tuned.py; every fixed penalty is evaluated and the penalty is also
re-selected by nested inner cross-validation over the six values. Checkpointed; N_REP repetitions (default 10)."""
import os, sys, time, numpy as np, pandas as pd
sys.path.insert(0, 'kod/revision')
from common import veri, koord, bolucu, bloklar
from sklearn.model_selection import KFold, GroupKFold
from scipy.interpolate import RBFInterpolator
from joblib import Parallel, delayed
OUT = os.environ.get('OUTDIR', 'sonuclar/revision/out')
GRID = [1e-05, 0.0001, 0.001, 0.01, 0.1, 1.0]; ILK = [0.001, 0.01, 0.1, 1.0]
d, FA, FB = veri(); xy, _ = koord(d); y = d.kalp_olum_hizi.values.astype(float); n = len(y); VAR = np.var(y, ddof=1)
eyalet = d.eyalet.values

def tps(Xtr, ytr, Xte, p):
    return RBFInterpolator(Xtr, ytr, kernel='thin_plate_spline', smoothing=len(ytr)*p)(Xte)

def ic_bolme(rejim, tr, seed):                     # identical to b3_tuned.py
    if rejim == 'Random': return list(KFold(3, shuffle=True, random_state=seed).split(tr))
    g = bloklar(xy[tr], seed+7, 5) % 3 if rejim == 'Spatial' else pd.factorize(eyalet[tr])[0]
    return list(GroupKFold(3).split(tr, groups=g))

def katlama(rejim, seed, tr, te):
    ic = ic_bolme(rejim, tr, seed)
    sse = [sum(np.sum((y[tr][b]-tps(xy[tr][a], y[tr][a], xy[tr][b], p))**2) for a, b in ic) for p in GRID]
    return te, sse, [tps(xy[tr], y[tr], xy[te], p) for p in GRID]

CK = f'{OUT}/b16_tps_ext.csv'; cv = pd.read_csv(CK) if os.path.exists(CK) else pd.DataFrame()
t0 = time.time()
for seed in [42+1000*s for s in range(int(os.environ.get('N_REP', 10)))]:
    for rejim in ['Random', 'Spatial', 'State']:
        if len(cv) and ((cv.rejim == rejim) & (cv.tohum == seed)).any(): continue
        spl, grp = bolucu(rejim, d, xy, seed)
        S = Parallel(n_jobs=-1)(delayed(katlama)(rejim, seed, tr, te) for tr, te in spl.split(xy, y, grp))
        oof = {p: np.zeros(n) for p in GRID}; ayar = np.zeros(n); ayar4 = np.zeros(n); secim = []; secim4 = []
        for te, sse, tah in S:
            for p, t in zip(GRID, tah): oof[p][te] = t
            i = int(np.argmin(sse)); i4 = min((GRID.index(p) for p in ILK), key=lambda j: sse[j])
            ayar[te] = tah[i]; ayar4[te] = tah[i4]; secim.append(GRID[i]); secim4.append(GRID[i4])
        r2 = lambda o: 1-np.mean((y-o)**2)/VAR
        rec = {'model': 'TPS', 'rejim': rejim, 'tohum': seed, 'R2_ayarli_genis': r2(ayar), 'R2_ayarli_ilk': r2(ayar4),
               'secim_genis': '|'.join(map(str, secim)), 'secim_ilk': '|'.join(map(str, secim4))}
        rec.update({f'R2_p{p}': r2(oof[p]) for p in GRID})
        cv = pd.concat([cv, pd.DataFrame([rec])], ignore_index=True); cv.to_csv(CK, index=False)
        print(f"{seed} {rejim:<8} genis={rec['R2_ayarli_genis']:.3f} ilk={rec['R2_ayarli_ilk']:.3f} "
              + ' '.join(f'{p}:{r2(oof[p]):.3f}' for p in GRID) + f' ({time.time()-t0:.0f}s)', flush=True)
# ---- Supplementary Table S15 (bootstrap of the paired repetitions as in c1_summary.py)
rng = np.random.default_rng(20261225)
def ci(x, B=10000):
    x = np.asarray(x, float); bs = rng.choice(x, (B, len(x))).mean(1)
    return f'{x.mean():+.3f} ({np.percentile(bs, 2.5):+.3f} to {np.percentile(bs, 97.5):+.3f})'
A = pd.read_csv('sonuclar/revision/out/a1_metrik.csv'); A = A[A.arm == 'A_preds'].pivot(index='tohum', columns='rejim', values='R2_havuz')
T = []
for c, ad in [('R2_ayarli_ilk', 'tuned, primary grid'), ('R2_ayarli_genis', 'tuned, extended grid')] + [(f'R2_p{p}', f'fixed {p}') for p in GRID]:
    P = cv.pivot(index='tohum', columns='rejim', values=c); f = A.loc[P.index]-P
    row = {'penalty': ad}
    for r in ['Random', 'Spatial', 'State']: row[f'R2_{r}'] = f'{P[r].mean():.3f}'; row[f'min_{r}'] = f'{P[r].min():.3f}'; row[f'max_{r}'] = f'{P[r].max():.3f}'; row[f'diff_{r}'] = ci(f[r]); row[f'n_spline_ahead_{r}'] = int((f[r] < 0).sum())
    row['Spatial_minus_Random'] = ci(f['Spatial']-f['Random']); row['State_minus_Random'] = ci(f['State']-f['Random']); T.append(row)
T = pd.DataFrame(T); T.to_csv(OUT.replace('/out', '/tab')+'/S15_tps_ext.csv', index=False); print(T.T.to_string())
for r in ['Random', 'Spatial', 'State']:
    print(r, 'folds selecting each penalty:', pd.Series('|'.join(cv[cv.rejim == r].secim_genis).split('|')).value_counts().to_dict())
print('BITTI', time.time()-t0)
