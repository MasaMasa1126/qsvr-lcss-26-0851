# Certified Quaternion Kernel Learning Control (QSVR) — Simulation Code

Simulation code accompanying the IEEE Control Systems Letters submission
**26-0851 (revision, under review)**:

> M. Sugimoto, "Lyapunov-Aware Online Quaternion Kernel Regression for
> Stable Learning Control of Mechanical Systems with Rotational Degrees
> of Freedom."

This repository reproduces **every figure, table entry, and statistical
test** in the paper: the certified-ISS experiments on four benchmarks
(1-DOF pendulum, 2-DOF cart-pole, 3-DOF rigid-body attitude), the
preregistered paired statistics, and the gauge-equivalence verification
of Proposition 1 / Corollary 2.

Results are reproducible to four decimal places on Linux and Windows
(verified with numpy 2.2/2.4, scipy 1.15/1.17).

```
pip install -r requirements.txt
```

Files
-----
qsvr_core.py          Algorithm 1 (quaternion PA-I + quantized branch +
                      sigma-prioritized spectral-repair replacement +
                      freeze tier), parameter-matched real PA-SVR with
                      identical machinery, QKLMS baseline, full runtime
                      certificate/guard instrumentation (Lemmas 3-7).
plants.py             Benchmarks: 1-DOF pendulum, 2-DOF cart-pole,
                      3-DOF rigid-body attitude (T1 stabilization /
                      T2 re-orientation), each with nominal controller,
                      Lyapunov function, and disturbance f*.
run_experiments.py    Experiment harness: writes the preregistration
                      JSON before execution, runs the A1-C1 matrix
                      (n = 5 paired seeds), logs the npz schema of
                      Sec. V, prints paired statistics.
make_figures_eps.py   Regenerates Figs. 2-4 (and the block diagram)
                      from the saved npz logs.
gauge_ratio_robust.py Gauge-norm-ratio diagnostic of Corollary 2
                      (5 seeds x n in {80,160,320} x ridge lambda in
                      [1e-8,1e-2]); also numerically verifies
                      Proposition 1 to machine precision.

Reproduction
------------
Table + primary statistics:
  python run_experiments.py --plant pend          --runs A1 A2 A3 A4 B1 B2 C1 --T 20 --out final
  python run_experiments.py --plant cartpole      --runs A1 A2 A4             --T 20 --out final
  python run_experiments.py --plant attitude_stab --runs A1 A2 A2p A3 A4 B1 B2 C1 --T 20 --out final
  python run_experiments.py --plant attitude      --runs A1 A2 A2p A4         --T 20 --out final
Figures 2-4 (requires the attitude_stab and pend runs above; reads
the saved logs from ./final/, falling back to ./out/):
  python make_figures_eps.py
Proposition 1 verification and Corollary 2 diagnostic:
  python gauge_ratio_robust.py
