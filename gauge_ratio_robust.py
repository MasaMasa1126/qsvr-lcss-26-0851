#!/usr/bin/env python3
# Robust gauge-norm-ratio diagnostic: states from ACTUAL nominal
# closed-loop trajectories, swept over ridge lambda, sample size, seed.
import numpy as np
from plants import Attitude3DOFStab
from qsvr_core import Lmat

pl = Attitude3DOFStab()
def nominal_traj(seed, T=20.0):
    rng = np.random.default_rng(seed)
    x = pl.x0(rng); out=[]
    for k in range(int(T/pl.dt)):
        t = k*pl.dt
        u = pl.u_nom(x, t)
        x = pl.step(x, u, pl.dist(x))
        out.append(x.copy())
    return np.array(out)

SIGA = 1.0
g = lambda A,B: np.exp(-((A[:,None,:]-B[None,:,:])**2).sum(-1)/(2*SIGA**2))
rows=[]
for seed in range(5):
    tr = nominal_traj(seed)
    for n in (80,160,320):
        idx = np.linspace(0, len(tr)-1, n).astype(int)
        S = tr[idx]
        phis = np.array([pl.phi(s) for s in S])
        G = g(phis, phis)
        Y_un = np.array([np.concatenate([[0.0], pl.dist(s)]) for s in S])
        Y_ga = np.array([Lmat(pl.embed_q(S[i])).T @ Y_un[i] for i in range(n)])
        for lam in (1e-8,1e-6,1e-4,1e-2):
            Gl = G + lam*np.eye(n)
            def nrm(Y):
                B = np.linalg.solve(Gl, Y)
                return float(np.einsum("ic,ij,jc->", B, G, B))
            rows.append((seed,n,lam,nrm(Y_ga)/nrm(Y_un)))
R = np.array([r[3] for r in rows])
print(f"gauge norm ratio over {len(rows)} configs "
      f"(5 seeds x n in 80/160/320 x lam 1e-8..1e-2):")
print(f"  min={R.min():.3f} median={np.median(R):.3f} max={R.max():.3f}")
for lam in (1e-8,1e-6,1e-4,1e-2):
    v=[r[3] for r in rows if r[2]==lam]
    print(f"  lam={lam:.0e}: median={np.median(v):.3f} range=[{min(v):.3f},{max(v):.3f}]")
