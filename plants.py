#!/usr/bin/env python3
# =====================================================================
# plants.py — benchmark plants for L-CSS 26-0851 revision
#
# Each plant provides:
#   x0(rng)        : random initial state
#   step(x, u, d)  : one integration step (RK4)
#   u_nom(x)       : nominal stabilizing controller
#   dist(x)        : true unknown disturbance f* (oracle, for measurement
#                    generation and realized-residual logging ONLY)
#   gradVB(x)      : (dV/dx)^T B(x), row vector hitting the matched channel
#   V(x)           : Lyapunov function value (logged)
#   phi(x)         : QSVR real feature vector
#   embed_q(x)     : QSVR embedding quaternion
#   phi_r(x)       : Real PA-SVR feature vector (may include scalar part)
#   out_dim        : matched-channel dimension (1 or 3)
#
# Measurement channel: y = pure(dist(x)) + bounded noise (uniform ball,
# radius eta_bar). NOTE: oracle disturbance measurement — replace by the
# original paper's measurement construction if it differed (verify against
# the v1 experiment code before quoting results).
# =====================================================================
from __future__ import annotations
import numpy as np
from scipy.linalg import solve_continuous_are
from qsvr_core import qmul, qconj


# ----------------------------- 1-DOF pendulum ------------------------
class Pendulum1DOF:
    """m = L = 1, b = 0.05, g = 9.81; LQR Q = diag(10,1), R = 0.1.
    f* identical to the v1 manuscript expression."""
    out_dim = 1
    dt = 0.01

    def __init__(self):
        A = np.array([[0.0, 1.0], [9.81, -0.05]])
        B = np.array([[0.0], [1.0]])
        Q = np.diag([10.0, 1.0]); R = np.array([[0.1]])
        self.P = solve_continuous_are(A, B, Q, R)
        self.Kg = (np.linalg.inv(R) @ B.T @ self.P).ravel()

    def x0(self, rng):
        return rng.uniform(-0.6, 0.6, size=2)

    def dist(self, x):
        th, thd = x
        return np.array([
            -np.sign(thd)*(1.0-np.exp(-3.0*abs(thd)))
            + 0.6*np.sin(2.0*th) + 0.4*np.sin(3.0*th)*np.cos(thd)])

    def _f(self, x, u, d):
        th, thd = x
        return np.array([thd, 9.81*np.sin(th) - 0.05*thd + u[0] + d[0]])

    def step(self, x, u, d):
        dt = self.dt
        k1 = self._f(x, u, d)
        k2 = self._f(x + 0.5*dt*k1, u, d)
        k3 = self._f(x + 0.5*dt*k2, u, d)
        k4 = self._f(x + dt*k3, u, d)
        return x + dt*(k1 + 2*k2 + 2*k3 + k4)/6.0

    def u_nom(self, x):
        return np.array([-self.Kg @ x])

    def V(self, x):
        return float(x @ self.P @ x)

    def gradVB(self, x):
        return np.array([2.0 * (x @ self.P)[1]])

    def phi(self, x):
        return np.asarray(x, dtype=float)

    def embed_q(self, x):
        th = x[0]
        return np.array([np.cos(th/2), 0.0, 0.0, np.sin(th/2)])

    def phi_r(self, x):
        return np.asarray(x, dtype=float)

    def err_norm(self, x):
        return float(np.linalg.norm(x))


# ----------------------------- 2-DOF cart-pole -----------------------
class CartPole2DOF:
    """States [p, pdot, th, thdot]; matched disturbance on the force
    channel. Low rotation content by construction (control benchmark).
    TODO(verify): replace dist() with the EXACT v1-manuscript 2-DOF f*
    before quoting any comparison against v1 numbers."""
    out_dim = 1
    dt = 0.01
    mc, mp, l, g = 1.0, 0.1, 0.5, 9.81

    def __init__(self):
        mc, mp, l, g = self.mc, self.mp, self.l, self.g
        A = np.zeros((4, 4))
        A[0, 1] = 1.0; A[2, 3] = 1.0
        A[1, 2] = -mp*g/mc
        A[3, 2] = (mc+mp)*g/(mc*l)
        B = np.array([[0.0], [1.0/mc], [0.0], [-1.0/(mc*l)]])
        Q = np.diag([10.0, 1.0, 10.0, 1.0]); R = np.array([[0.1]])
        self.P = solve_continuous_are(A, B, Q, R)
        self.Kg = (np.linalg.inv(R) @ B.T @ self.P).ravel()
        self.Bcol = B.ravel()

    def x0(self, rng):
        return rng.uniform([-0.5, -0.2, -0.3, -0.2], [0.5, 0.2, 0.3, 0.2])

    def dist(self, x):
        p, pd, th, thd = x
        return np.array([0.5*np.tanh(2.0*pd) + 0.4*np.sin(1.5*p)
                         + 0.3*thd*np.cos(th)])

    def _f(self, x, u, d):
        mc, mp, l, g = self.mc, self.mp, self.l, self.g
        p, pd, th, thd = x
        F = u[0] + d[0]
        sin, cos = np.sin(th), np.cos(th)
        den = mc + mp*sin**2
        pdd = (F + mp*sin*(l*thd**2 - g*cos)) / den
        thdd = (-F*cos - mp*l*thd**2*sin*cos + (mc+mp)*g*sin) / (l*den)
        return np.array([pd, pdd, thd, thdd])

    def step(self, x, u, d):
        dt = self.dt
        k1 = self._f(x, u, d)
        k2 = self._f(x + 0.5*dt*k1, u, d)
        k3 = self._f(x + 0.5*dt*k2, u, d)
        k4 = self._f(x + dt*k3, u, d)
        return x + dt*(k1 + 2*k2 + 2*k3 + k4)/6.0

    def u_nom(self, x):
        return np.array([-self.Kg @ x])

    def V(self, x):
        return float(x @ self.P @ x)

    def gradVB(self, x):
        return np.array([2.0 * float((x @ self.P) @ self.Bcol)])

    def phi(self, x):
        return np.asarray(x, dtype=float)

    def embed_q(self, x):
        th = x[2]
        return np.array([np.cos(th/2), 0.0, 0.0, np.sin(th/2)])

    def phi_r(self, x):
        return np.asarray(x, dtype=float)

    def err_norm(self, x):
        return float(np.linalg.norm(x))


# ----------------------------- 3-DOF attitude ------------------------
def qrotmat(q):
    """Rotation matrix R(q), body-to-inertial, scalar-first unit q."""
    w, x, y, z = q
    return np.array([
        [1-2*(y*y+z*z), 2*(x*y-w*z),   2*(x*z+w*y)],
        [2*(x*y+w*z),   1-2*(x*x+z*z), 2*(y*z-w*x)],
        [2*(x*z-w*y),   2*(y*z+w*x),   1-2*(x*x+y*y)]])


class Attitude3DOF:
    """Rigid body attitude control, re-orientation sequence: target
    attitude q_d switches every t_man seconds (4 maneuvers in 20 s).
    Keeps visiting new attitudes so that generalization differences
    between learners remain visible (the eps-tube saturates any single
    set-point). State x = [q(4), omega(3)], q canonicalized eta >= 0.
    Spec: benchmark_3dof_spec.md (+ maneuver-sequence amendment)."""
    out_dim = 3
    dt = 0.005
    t_man = 5.0
    J = np.diag([1.0, 0.8, 0.5])
    Jinv = np.diag([1.0, 1.25, 2.0])
    kq = 4.0
    Kw = np.diag([4.0, 4.0, 4.0])
    w0, Da, cm = 0.3, 0.05, 0.2
    b0 = np.array([0.5, -0.5, 0.707])
    mbar = np.array([0.0, 0.0, 1.0])

    def __init__(self, rng=None):
        self.targets = [np.array([1.0, 0, 0, 0])]  # replaced in x0()

    @staticmethod
    def _rand_q(rng, ang_lo=0.8, ang_hi=1.6):
        ax = rng.normal(size=3); ax /= np.linalg.norm(ax)
        ang = rng.uniform(ang_lo, ang_hi)
        return np.concatenate([[np.cos(ang/2)], np.sin(ang/2)*ax])

    def x0(self, rng):
        # maneuver schedule drawn from the SAME seed => reproducible
        self.targets = [self._rand_q(rng) for _ in range(8)]
        q = self._rand_q(rng, 0.3, 0.8)
        w = rng.uniform(-0.2, 0.2, size=3)
        return np.concatenate([q, w])

    def q_d(self, t):
        return self.targets[min(int(t / self.t_man), len(self.targets)-1)]

    def q_err(self, x, t):
        qe = qmul(qconj(self.q_d(t)), x[:4])
        return qe if qe[0] >= 0 else -qe

    def dist(self, x):
        q, w = x[:4], x[4:]
        Rt = qrotmat(q).T
        n3 = Rt @ np.array([0.0, 0.0, 1.0])
        gg = 3.0*self.w0**2 * np.cross(n3, self.J @ n3)
        drag = self.Da * np.linalg.norm(w) * w
        mag = self.cm * np.cross(Rt @ self.b0, self.mbar)
        return gg + drag + mag

    def _f(self, x, u, d):
        q, w = x[:4], x[4:]
        wdot = self.Jinv @ (-np.cross(w, self.J @ w) + u + d)
        qdot = 0.5 * qmul(q, np.concatenate([[0.0], w]))
        return np.concatenate([qdot, wdot])

    def step(self, x, u, d):
        dt = self.dt
        k1 = self._f(x, u, d)
        k2 = self._f(x + 0.5*dt*k1, u, d)
        k3 = self._f(x + 0.5*dt*k2, u, d)
        k4 = self._f(x + dt*k3, u, d)
        xn = x + dt*(k1 + 2*k2 + 2*k3 + k4)/6.0
        xn[:4] /= np.linalg.norm(xn[:4])
        if xn[0] < 0:
            xn[:4] = -xn[:4]      # canonical double-cover representative
        return xn

    def u_nom(self, x, t=0.0):
        qe = self.q_err(x, t)
        w = x[4:]
        return -self.kq*qe[1:4] - self.Kw @ w

    def V(self, x, t=0.0):
        qe = self.q_err(x, t)
        w = x[4:]
        return float(0.5*w @ self.J @ w + 2.0*self.kq*(1.0-abs(qe[0])))

    def gradVB(self, x):
        return x[4:].copy()

    def phi(self, x):
        return np.concatenate([x[1:4], x[4:]])      # [vec(q); omega]

    def embed_q(self, x):
        return x[:4].copy()                          # the plant's own q

    def phi_r(self, x):
        return np.concatenate([x[:1], x[1:4], x[4:]])  # full q + omega

    def err_norm(self, x, t=0.0):
        qe = self.q_err(x, t)
        ang = 2.0*np.arccos(np.clip(abs(qe[0]), -1.0, 1.0))
        return float(np.sqrt(ang**2 + np.sum(x[4:]**2)))


class Attitude3DOFStab(Attitude3DOF):
    """T1: fixed target q_d = identity — matches the theorem's setting.
    All certificate/guard figures come from this task."""
    def x0(self, rng):
        self.targets = [np.array([1.0, 0.0, 0.0, 0.0])]
        q = self._rand_q(rng, 0.8, 1.6)
        w = rng.uniform(-0.3, 0.3, size=3)
        return np.concatenate([q, w])


PLANTS = {"pend": Pendulum1DOF, "cartpole": CartPole2DOF,
          "attitude": Attitude3DOF, "attitude_stab": Attitude3DOFStab}
