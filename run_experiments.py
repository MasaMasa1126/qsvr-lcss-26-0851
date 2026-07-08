#!/usr/bin/env python3
# =====================================================================
# run_experiments.py — L-CSS 26-0851 revision experiment harness
#
# Usage:
#   python run_experiments.py --plant attitude --runs A1 A2 A3 A4 B1 B2 C1
#   python run_experiments.py --plant pend --runs A1 A2 A4 --T 20
#   python run_experiments.py --smoke              (fast sanity check)
#   python run_experiments.py --summary out/       (stats from saved npz)
#
# Writes, per (plant, run, seed): out/<plant>_<run>_s<seed>.npz with the
# full logging schema of benchmark_3dof_spec.md §6, plus a preregistration
# JSON (out/prereg_<plant>_<timestamp>.json) written BEFORE the first run.
# =====================================================================
from __future__ import annotations
import argparse, hashlib, json, time
from pathlib import Path

import numpy as np
from scipy import stats as sps

from qsvr_core import QSVRLearner, RealPASVR, QKLMS, pure, qnorm
from plants import PLANTS

ETA_NOISY = 0.01
SEEDS = [0, 1, 2, 3, 4]

RUNS = {
    # run_id: (learner, eta_bar, guard_on)
    "A1": ("qsvr", 0.0, True),
    "A2": ("real", 0.0, True),
    "A3": ("qklms", 0.0, True),
    "A4": ("none", 0.0, True),
    "B1": ("qsvr", ETA_NOISY, True),
    "B2": ("real", ETA_NOISY, True),
    "C1": ("qsvr", 0.0, False),
    "A2p": ("realp", 0.0, True),
}

HYPER = {  # per-plant learner hyperparameters (log in npz; retune via pilot)
    "pend":     dict(sigma=0.5, eps=0.02, nmax=80, lambda_bar=1e-3, beta=0.1),
    "cartpole": dict(sigma=0.8, eps=0.02, nmax=80, lambda_bar=1e-3, beta=0.1),
    "attitude": dict(sigma=1.0, eps=0.02, nmax=80, lambda_bar=1e-3, beta=0.1),
    "attitude_stab": dict(sigma=1.0, eps=0.02, nmax=80, lambda_bar=1e-3, beta=0.1),
}

# F-guard levels: 4 x max pilot ||f||_HK (seed 0, measured before n=5).
F_GUARD = {"pend": 4.0, "cartpole": 4.0, "attitude": 1.0,
           "attitude_stab": 1.0}  # 4 x max pilot ||f||_HK (seed 0)


def make_learner(kind, plant, hp, guard_on):
    if kind == "qsvr":
        return QSVRLearner(plant.embed_q, plant.phi, plant.out_dim,
                           guard_on=guard_on, **hp)
    if kind == "real":
        return RealPASVR(plant.phi_r, plant.out_dim, guard_on=guard_on, **hp)
    if kind == "realp":
        return RealPASVR(plant.phi, plant.out_dim, guard_on=guard_on, **hp)
    if kind == "qklms":
        return QKLMS(plant.embed_q, plant.phi, plant.out_dim,
                     sigma=hp["sigma"], nmax=hp["nmax"])
    return None


def bounded_noise(rng, dim, eta_bar):
    if eta_bar <= 0.0:
        return np.zeros(dim)
    v = rng.normal(size=dim)
    v /= np.linalg.norm(v)
    return eta_bar * rng.uniform() ** (1.0 / dim) * v


def run_one(plant_name, run_id, seed, T, outdir):
    kind, eta_bar, guard_on = RUNS[run_id]
    plant = PLANTS[plant_name]()
    hp = HYPER[plant_name]
    rng = np.random.default_rng(seed)
    learner = make_learner(kind, plant, hp, guard_on)
    if learner is not None and hasattr(learner, 'F_guard'):
        fg = F_GUARD.get(plant_name)
        learner.F_guard = np.inf if fg is None else fg

    x = plant.x0(rng)
    n = int(T / plant.dt)
    log = dict(t=[], err=[], V=[], M=[], res_real=[], cert_branch=[],
               delta_pr=[], h_loc=[], lam_min=[], fnorm=[])
    for k in range(n):
        t = k * plant.dt
        d_true = plant.dist(x)
        # control
        try:
            un = plant.u_nom(x, t)
        except TypeError:
            un = plant.u_nom(x)
        u = un if learner is None else un - learner.predict(x)
        # measurement + learning
        branch, dpr, hloc = "none", 0.0, np.nan
        if learner is not None:
            eta = bounded_noise(rng, plant.out_dim, eta_bar)
            y_vec = d_true + eta
            y_obs = y_vec if isinstance(learner, RealPASVR) else pure(y_vec)
            _, info = learner.update(t, x, y_obs, plant.gradVB(x))
            branch = info.get("branch", "?")
            dpr = info.get("delta_pr", 0.0)
            hloc = info.get("h_loc", np.nan)
        # realized residual (oracle, logging only)
        if learner is None:
            res = float(np.linalg.norm(d_true))
        else:
            res = float(np.linalg.norm(d_true - learner.predict(x)))
        # log every step (cheap fields), lam_min sparsely
        log["t"].append(t)
        try:
            log["err"].append(plant.err_norm(x, t))
        except TypeError:
            log["err"].append(plant.err_norm(x))
        try:
            log["V"].append(plant.V(x, t))
        except TypeError:
            log["V"].append(plant.V(x))
        log["M"].append(len(getattr(learner, "Z", [])) if learner else 0)
        log["res_real"].append(res)
        log["cert_branch"].append(branch)
        log["delta_pr"].append(dpr)
        log["h_loc"].append(hloc)
        if learner is not None and hasattr(learner, "lam_min_current") \
                and (k % 200 == 0):
            log["lam_min"].append([t, learner.lam_min_current()])
        if learner is not None and hasattr(learner, "rkhs_norm") \
                and (k % 200 == 0):
            log["fnorm"].append([t, learner.rkhs_norm()])
        # step plant
        x = plant.step(x, u, d_true)

    out = {k: np.array(v) for k, v in log.items() if k != "cert_branch"}
    out["cert_branch"] = np.array(log["cert_branch"])
    out["eps"] = hp["eps"]; out["eta_bar"] = eta_bar
    out["config_md5"] = hashlib.md5(
        json.dumps({**hp, "run": run_id, "seed": seed, "T": T,
                    "plant": plant_name}, sort_keys=True).encode()
    ).hexdigest()
    if learner is not None and hasattr(learner, "events"):
        out.update(learner.events.as_npz_dict())
    path = Path(outdir) / f"{plant_name}_{run_id}_s{seed}.npz"
    np.savez_compressed(path, **out)
    # terminal metric: mean err over last 5 s
    i0 = int(2.0 / plant.dt)            # prereg: full-run RMSE, t >= 2 s
    return float(np.sqrt(np.mean(np.array(log["err"][i0:]) ** 2)))


def write_prereg(plant_name, runs, T, outdir):
    prereg = {
        "title": "L-CSS 26-0851 revision experiments",
        "plant": plant_name,
        "runs": runs,
        "seeds": SEEDS,
        "T_seconds": T,
        "primary_hypothesis": (
            "Primary comparison: QSVR (A1) vs parameter-matched Real "
            "PA-SVR (A2), FULL-RUN RMSE of the error norm (t >= 2 s, "
            "includes transients). Two-sided; no directional claim is "
            "preregistered: based on the pilot, a statistical tie is the "
            "expected outcome for smooth matched disturbances under "
            "universal kernels, and will be reported as a finding. "
            "Secondary: both learners vs nominal-only (A4), where "
            "learning is expected to reduce transient RMSE; and the "
            "near-equilibrium eps-injection effect (nominal may win "
            "terminally where d(x_eq)=0), preregistered as EXPECTED, "
            "confirming the gamma(eps_bar) ultimate bound."),
        "primary_test": "Welch two-sided t-test, alpha = 0.05, n = 5 seeds",
        "effect_size": "Cohen's d, pooled SD",
        "secondary": [
            "1-DOF/2-DOF: same comparison, no directional claim "
            "(low rotation content; Real >= QSVR is the expected and "
            "honestly reportable outcome)",
            "B1 vs A1: noise robustness, eps >= eta_bar regime",
            "C1: lambda_min collapse without guard (descriptive)"],
        "hyperparameters": HYPER[plant_name],
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": ("Written programmatically before execution of the runs "
                 "listed above; any deviation must be reported in the "
                 "response letter."),
    }
    blob = json.dumps(prereg, indent=2, ensure_ascii=False)
    prereg["md5"] = hashlib.md5(blob.encode()).hexdigest()
    path = Path(outdir) / f"prereg_{plant_name}_{int(time.time())}.json"
    path.write_text(json.dumps(prereg, indent=2, ensure_ascii=False))
    return path


def welch_summary(metrics: dict):
    """metrics: run_id -> list of terminal RMSE over seeds."""
    lines = []
    def paired(a_id, b_id, label):
        if a_id in metrics and b_id in metrics:
            a, b = np.array(metrics[a_id]), np.array(metrics[b_id])
            tt = sps.ttest_rel(a, b); d = a - b
            dz = d.mean()/d.std(ddof=1) if d.std(ddof=1) > 0 else float("nan")
            lines.append(f"PAIRED  {label}: t = {tt.statistic:.3f}, "
                         f"p = {tt.pvalue:.4f}, dz = {dz:.3f}")
    paired("A1", "A2",  "A1 vs A2  (architecture)")
    paired("A1", "A2p", "A1 vs A2p (same-phi comparator)")
    paired("A1", "A4",  "A1 vs A4  (learning value)")
    paired("B1", "A1",  "B1 vs A1  (noise robustness)")
    for rid, vals in sorted(metrics.items()):
        v = np.array(vals)
        lines.append(f"{rid}: terminal RMSE = {v.mean():.4f} +- {v.std(ddof=1):.4f}  (n={len(v)})")
    if "A1" in metrics and "A2" in metrics:
        a, b = np.array(metrics["A1"]), np.array(metrics["A2"])
        tt = sps.ttest_ind(a, b, equal_var=False)
        sp = np.sqrt(((len(a)-1)*a.var(ddof=1) + (len(b)-1)*b.var(ddof=1))
                     / (len(a)+len(b)-2))
        d = (a.mean() - b.mean()) / sp if sp > 0 else np.nan
        lines.append(f"PRIMARY  A1 vs A2: Welch t = {tt.statistic:.3f}, "
                     f"p = {tt.pvalue:.4f}, Cohen's d = {d:.3f} "
                     f"(negative favors QSVR)")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plant", choices=list(PLANTS), default="attitude")
    ap.add_argument("--runs", nargs="*", default=["A1", "A2", "A4"])
    ap.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    ap.add_argument("--T", type=float, default=20.0)
    ap.add_argument("--out", default="final")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.T, args.seeds = 3.0, [0]
        args.runs = ["A1", "A2", "A4"]

    Path(args.out).mkdir(exist_ok=True, parents=True)
    prereg_path = write_prereg(args.plant, args.runs, args.T, args.out)
    print(f"[prereg] {prereg_path}")

    metrics = {}
    for rid in args.runs:
        vals = []
        for sd in args.seeds:
            t0 = time.time()
            m = run_one(args.plant, rid, sd, args.T, args.out)
            vals.append(m)
            print(f"[{args.plant} {rid} seed {sd}] terminal RMSE = {m:.4f}"
                  f"  ({time.time()-t0:.1f}s)")
        metrics[rid] = vals
    print("\n" + welch_summary(metrics))


if __name__ == "__main__":
    main()
