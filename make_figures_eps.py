#!/usr/bin/env python3
# LOOP 1 -- publication figures, grayscale EPS (L-CSS pipeline).
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["ps.fonttype"] = 42     # embed TrueType (Type 42), never Type 3
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8,
    "legend.fontsize": 6.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "font.family": "DejaVu Serif", "mathtext.fontset": "dejavuserif"})
import os
_DIR = "final" if os.path.isdir("final") else "out"
def load(p,r,s): return np.load(f"{_DIR}/{p}_{r}_s{s}.npz", allow_pickle=True)
def save(fig, name):
    fig.tight_layout(pad=0.4)
    fig.savefig(f"figs/{name}.eps", format="eps")
    fig.savefig(f"figs/{name}.pdf")
    fig.savefig(f"figs/{name}.png", dpi=140)
    plt.close(fig)

import pathlib; pathlib.Path("figs").mkdir(exist_ok=True)

# ---- figure1: block diagram (redrawn, large labels) ----
fig, ax = plt.subplots(figsize=(3.45, 1.9)); ax.axis("off")
def box(x,y,w,h,txt,fs=7):
    ax.add_patch(plt.Rectangle((x,y),w,h,fill=False,lw=0.9))
    ax.text(x+w/2,y+h/2,txt,ha="center",va="center",fontsize=fs)
def arr(x0,y0,x1,y1,txt=None,dy=0.03,fs=6.5):
    ax.annotate("",xy=(x1,y1),xytext=(x0,y0),
                arrowprops=dict(arrowstyle="->",lw=0.9))
    if txt: ax.text((x0+x1)/2,(y0+y1)/2+dy,txt,ha="center",fontsize=fs)
box(0.03,0.55,0.20,0.28,"nominal\ncontroller $u_0$")
box(0.40,0.55,0.22,0.28,"plant\n$\\dot x=f_0+B(u+\\Pi f^\\star)$")
box(0.36,0.06,0.30,0.30,"QSVR learner\nPA-I + spectral repair\n(cert. $\\varepsilon_t^{\\rm cert}$, $\\lambda_{\\min}\\geq\\bar\\lambda$)",6.2)
box(0.76,0.55,0.21,0.28,"state $x$")
arr(0.23,0.69,0.33,0.69,"$u_0$")
arr(0.62,0.69,0.76,0.69)
arr(0.865,0.55,0.865,0.30); arr(0.865,0.30,0.66,0.21)
ax.text(0.90,0.42,"$x_t$",fontsize=6.5)
arr(0.36,0.21,0.10,0.21); arr(0.10,0.21,0.10,0.55)
ax.text(0.16,0.30,"$-\\Pi\\hat f_t(x)$",fontsize=6.5)
ax.annotate("",xy=(0.33,0.62),xytext=(0.28,0.62))
ax.text(0.29,0.44,"$y_t=f^\\star(x_t)+\\eta_t$",fontsize=6.0)
save(fig,"figure1_blockdiagram_r1")

# ---- figure2: T1 error curves ----
fig, ax = plt.subplots(figsize=(3.45,2.0))
for rid, lab, c, ls in [("A1","QSVR (proposed)","0.0","-"),
                        ("A2","real PA-SVR","0.35","--"),
                        ("A4","nominal only","0.6",":")]:
    E = np.array([load("attitude_stab",rid,s)["err"] for s in range(5)])
    t = load("attitude_stab",rid,0)["t"]
    ax.plot(t, E.mean(0), color=c, ls=ls, lw=1.0, label=lab)
    ax.fill_between(t, E.mean(0)-E.std(0), E.mean(0)+E.std(0),
                    color="0.85", lw=0)
ax.set_xlabel("$t$ [s]"); ax.set_ylabel("attitude error norm")
ax.set_yscale("log"); ax.legend()
save(fig,"figure2_t1_error_r1")

# ---- figure3: (a) lambda_min guard/ablation (b) SV count from 0 ----
fig, (a1,a2) = plt.subplots(1,2,figsize=(3.45,1.9))
for rid, lab, c in [("A1","guard on","0.0"),("C1","guard off","0.55")]:
    for s in range(5):
        lam = np.array(load("attitude_stab",rid,s)["lam_min"])
        a1.plot(lam[:,0], np.maximum(lam[:,1],1e-16), color=c, lw=0.7,
                label=lab if s==0 else None)
a1.axhline(1e-3,color="0.0",ls=":",lw=0.8,label=r"$\bar\lambda$")
a1.set_yscale("log"); a1.set_xlabel("$t$ [s]")
a1.set_ylabel(r"$\lambda_{\min}(\widetilde G_t)$"); a1.legend()
d = load("attitude_stab","A1",0)
a2.step(d["t"], d["M"], where="post", color="0.0", lw=0.9)
ev_t, ev_k, M, t = d["ev_t"], d["ev_kind"], d["M"], d["t"]
for k,m,lab in [("insert","o","insert"),("swap","x","repair swap")]:
    sel = ev_k==k
    a2.plot(ev_t[sel],[M[np.searchsorted(t,tt)] for tt in ev_t[sel]],
            m,color="0.0",ms=3.2,ls="none",label=lab)
a2.set_xlabel("$t$ [s]"); a2.set_ylabel("$M_t$"); a2.set_ylim(bottom=0)
a2.legend()
a1.set_title("(a)",fontsize=7); a2.set_title("(b)",fontsize=7)
save(fig,"figure3_guard_r1")

# ---- figure4: certificate vs realized (pend B1) ----
fig, ax = plt.subplots(figsize=(3.45,1.9))
d = load("pend","B1",0)
acc = d["cert_branch"]=="accept"
cert = float(d["eps"])+float(d["eta_bar"])+d["delta_pr"]
ax.plot(d["t"], d["res_real"], color="0.6", lw=0.6, label="realized residual")
ax.plot(d["t"][acc], cert[acc], ".", color="0.0", ms=2.0,
        label=r"$\varepsilon_t^{\mathrm{cert}}$ (accepted)")
ax.axhline(float(d["eps"]),color="0.0",ls=":",lw=0.7,label=r"$\varepsilon$")
ax.set_xlabel("$t$ [s]")
ax.set_ylabel(r"residual $\|f^\star-\hat f_t\|$")
ax.legend()
save(fig,"figure4_certificate_r1")
print("EPS figures written to ./figs/")
