#!/usr/bin/env python3
# =====================================================================
# qsvr_core.py — L-CSS 26-0851 revision, Algorithm 1 (revised)
#
# Learners:
#   QSVRLearner   : quaternion PA-I + sigma-prioritized spectral-repair
#                   replacement (Definition: spectral_repair) + runtime
#                   certificate instrumentation (Lemma B').
#   RealPASVR     : parameter-matched real vector-output PA-I with the
#                   SAME guard/repair/certificate machinery (Rev 3 #4).
#   QKLMS         : quantized quaternion kernel LMS baseline
#                   (Paul & Ogunfunmi, IEEE TNNLS 26(10), 2015 — cite
#                   the verified reference, not this code comment).
#
# Conventions: quaternions scalar-first [w, x, y, z], Hamilton product,
# right-sided coefficients f(x) = sum K(x, z_i) alpha_i.
# Type-(II) kernel: K(x,y) = exp(-||phi_x-phi_y||^2/2sigma^2) (q_x q_y*),
# kappa = K(x,x) = 1 (unit embedding quaternions).
# =====================================================================
from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import Callable, List, Optional


# ----------------------------- quaternion ops ------------------------
def qmul(p, q):
    p0, p1, p2, p3 = p
    q0, q1, q2, q3 = q
    return np.array([
        p0*q0 - p1*q1 - p2*q2 - p3*q3,
        p0*q1 + p1*q0 + p2*q3 - p3*q2,
        p0*q2 - p1*q3 + p2*q0 + p3*q1,
        p0*q3 + p1*q2 - p2*q1 + p3*q0])


def qconj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]])


def qnorm(q):
    return float(np.linalg.norm(q))


def Lmat(q):
    q0, q1, q2, q3 = q
    return np.array([
        [q0, -q1, -q2, -q3],
        [q1,  q0, -q3,  q2],
        [q2,  q3,  q0, -q1],
        [q3, -q2,  q1,  q0]])


def pure(v):
    """Embed a 1- or 3-vector as a pure quaternion."""
    v = np.atleast_1d(np.asarray(v, dtype=float))
    if v.size == 1:
        return np.array([0.0, 0.0, 0.0, float(v[0])])
    if v.size == 3:
        return np.array([0.0, v[0], v[1], v[2]])
    raise ValueError("pure() expects dim 1 or 3")


def unpure(q, dim):
    return np.array([q[3]]) if dim == 1 else np.asarray(q[1:4])


# ----------------------------- event log -----------------------------
@dataclass
class EventLog:
    t: List[float] = field(default_factory=list)
    kind: List[str] = field(default_factory=list)     # insert/swap/reject/skip
    lam_min: List[float] = field(default_factory=list)
    delta_pr: List[float] = field(default_factory=list)
    h_loc: List[float] = field(default_factory=list)
    M: List[int] = field(default_factory=list)

    def add(self, t, kind, lam=np.nan, dpr=0.0, hloc=np.nan, M=0):
        self.t.append(t); self.kind.append(kind); self.lam_min.append(lam)
        self.delta_pr.append(dpr); self.h_loc.append(hloc); self.M.append(M)

    def as_npz_dict(self, prefix=""):
        return {
            prefix+"ev_t": np.array(self.t),
            prefix+"ev_kind": np.array(self.kind),
            prefix+"ev_lam": np.array(self.lam_min),
            prefix+"ev_dpr": np.array(self.delta_pr),
            prefix+"ev_hloc": np.array(self.h_loc),
            prefix+"ev_M": np.array(self.M),
        }


# ----------------------------- QSVR ----------------------------------
class QSVRLearner:
    """Quaternion PA-I with sigma-prioritized spectral-repair replacement.

    embed_q : x -> unit quaternion (plant-specific attitude embedding)
    phi     : x -> real feature vector
    out_dim : 1 or 3, dimension of Pi(f) used by the controller
    """

    def __init__(self, embed_q: Callable, phi: Callable, out_dim: int,
                 sigma=1.0, eps=0.02, nmax=80, lambda_bar=1e-3,
                 beta=0.1, guard_on=True, quant_sim=0.98):
        self.embed_q, self.phi, self.out_dim = embed_q, phi, out_dim
        self.quant_sim = quant_sim
        self.sigma, self.eps, self.nmax = sigma, eps, nmax
        self.lambda_bar, self.beta, self.guard_on = lambda_bar, beta, guard_on
        self.Z: List[np.ndarray] = []     # feature vectors phi(z_i)
        self.X: List[np.ndarray] = []     # raw states (state-metric h_loc)
        self.F_guard = np.inf             # set after pilot: 4*max||f||
        self.frozen = False
        self.freeze_log: List[float] = []
        self.Q: List[np.ndarray] = []     # embedding quaternions q_{z_i}
        self.A: List[np.ndarray] = []     # coefficients alpha_i in H
        self.Y: List[np.ndarray] = []     # stored observations y_i in H
        self.Kq: Optional[np.ndarray] = None   # cached M x M x 4 kernel
        self.events = EventLog()

    # ---- kernel pieces ----
    def _g(self, pa, pb):
        return float(np.exp(-np.sum((pa - pb)**2) / (2.0*self.sigma**2)))

    def _kq(self, pa, qa, pb, qb):
        return self._g(pa, pb) * qmul(qa, qconj(qb))

    def predict_q(self, x):
        if not self.Z:
            return np.zeros(4)
        p, q = self.phi(x), self.embed_q(x)
        out = np.zeros(4)
        for z, qz, a in zip(self.Z, self.Q, self.A):
            out += qmul(self._kq(p, q, z, qz), a)
        return out

    def predict(self, x):
        return unpure(self.predict_q(x), self.out_dim)

    # ---- Gram / guard ----
    def _gram_lam_min(self, Zs, Qs):
        M = len(Zs)
        G = np.zeros((4*M, 4*M))
        for i in range(M):
            for j in range(i, M):
                B = Lmat(self._kq(Zs[i], Qs[i], Zs[j], Qs[j]))
                G[4*i:4*i+4, 4*j:4*j+4] = B
                G[4*j:4*j+4, 4*i:4*i+4] = B.T
        return float(np.linalg.eigvalsh(0.5*(G+G.T))[0])

    def lam_min_current(self):
        if len(self.Z) == 0:
            return np.nan
        return self._gram_lam_min(self.Z, self.Q)

    # ---- Lyapunov-aware score (evaluated at current state) ----
    def _scores(self, p, q, gradVB):
        out = []
        for z, qz, a in zip(self.Z, self.Q, self.A):
            contrib = unpure(qmul(self._kq(p, q, z, qz), a), self.out_dim)
            lyap = abs(float(np.dot(np.atleast_1d(gradVB), contrib)))
            out.append(lyap + self.beta * qnorm(a))
        return np.array(out)

    def h_loc(self, x_or_p):
        # STATE-space metric (Assumption iii / Lemma B' consistency)
        ref = self.X if self.X else self.Z
        if not ref:
            return np.inf
        v = np.asarray(x_or_p, dtype=float)
        return min(float(np.linalg.norm(v - r)) for r in ref)

    def rkhs_norm(self):
        """Exact ||f||_HK = sqrt(sum_ij Re(alpha_i^* K_ij alpha_j))."""
        if not self.Z:
            return 0.0
        s = 0.0
        for i in range(len(self.Z)):
            for j in range(len(self.Z)):
                Kij = self._kq(self.Z[i], self.Q[i], self.Z[j], self.Q[j])
                v = qmul(Kij, self.A[j])
                # Re<a_i, K_ij a_j>_H = scalar part of a_i^* (K_ij a_j)
                #                     = dot(a_i, v) in R^4 coordinates
                s += float(np.dot(self.A[i], v))
        return float(np.sqrt(max(s, 0.0)))

    def dict_residual(self):
        """E_t^D: max residual over stored dictionary observations."""
        if not self.Z:
            return 0.0
        E = 0.0
        for i, (z, y) in enumerate(zip(self.Z, self.Y)):
            # reconstruct a state-free evaluation: features only
            out = np.zeros(4)
            for zj, qj, aj in zip(self.Z, self.Q, self.A):
                out += qmul(self._g(z, zj) * qmul(self.Q[i], qconj(qj)), aj)
            E = max(E, qnorm(y - out))
        return E

    # ---- main update ----
    def update(self, t, x, y_q, gradVB):
        """Process one sample. Returns (a_t, eps_cert_components dict)."""
        xs = np.asarray(x, dtype=float).copy()
        if self.frozen:
            if self.rkhs_norm() <= self.F_guard:
                self.frozen = False   # thaw
            else:
                self.events.add(t, 'freeze', M=len(self.Z))
                self.freeze_log.append(t)
                return 0, {'branch': 'freeze', 'h_loc': self.h_loc(xs)}
        p, q = self.phi(x), self.embed_q(x)
        fq = self.predict_q(x)
        r = y_q - fq
        rho = qnorm(r)
        loss = max(0.0, rho - self.eps)
        if loss <= 0.0:
            self.events.add(t, "skip", hloc=self.h_loc(xs), M=len(self.Z))
            return 0, {"branch": "skip", "h_loc": self.h_loc(xs)}

        s = r / rho
        alpha_new = loss * s          # kappa = 1

        # ---- quantized-update branch (R1): if the nearest center is
        # within the quantization similarity, correct ITS coefficient
        # instead of proposing a near-duplicate atom. The correction is
        # exact: post-update residual at x_t equals eps (anchor holds,
        # delta_pr = 0, dictionary unchanged).
        if self.Z:
            sims = [self._g(p, z) for z in self.Z]
            j = int(np.argmax(sims))
            if sims[j] >= self.quant_sim:
                kq = self._kq(p, q, self.Z[j], self.Q[j])
                kinv = qconj(kq) / max(qnorm(kq)**2, 1e-300)
                self.A[j] = self.A[j] + qmul(kinv, loss * s)
                self.events.add(t, "quant", M=len(self.Z))
                self._freeze_check(t)
                return 1, {"branch": "accept", "delta_pr": 0.0}

        Zt, Qt = self.Z + [p], self.Q + [q]

        if not self.guard_on:
            # ablation C1: plain insertion, FIFO capacity prune
            self.Z, self.Q = Zt, Qt
            self.X.append(xs)
            self.A.append(alpha_new); self.Y.append(y_q.copy())
            dpr = 0.0
            if len(self.Z) > self.nmax:
                dpr = qnorm(self.A[0])  # k_bar = 1
                for L_ in (self.Z, self.Q, self.A, self.Y, self.X):
                    L_.pop(0)
            self.events.add(t, "insert", lam=np.nan, dpr=dpr, M=len(self.Z))
            self._freeze_check(t)
            return 1, {"branch": "accept", "delta_pr": dpr}

        lam_temp = self._gram_lam_min(Zt, Qt)
        if len(Zt) <= self.nmax and lam_temp >= self.lambda_bar:
            self.Z, self.Q = Zt, Qt
            self.X.append(xs)
            self.A.append(alpha_new); self.Y.append(y_q.copy())
            self.events.add(t, "insert", lam=lam_temp, M=len(self.Z))
            self._freeze_check(t)
            return 1, {"branch": "accept", "delta_pr": 0.0}

        # spectral repair: test removals in ascending sigma order,
        # first feasible == sigma-minimal feasible removal
        order = np.argsort(self._scores(p, q, gradVB))
        for r_idx in order:
            Zr = [z for k, z in enumerate(self.Z) if k != r_idx] + [p]
            Qr = [qq for k, qq in enumerate(self.Q) if k != r_idx] + [q]
            lam_r = self._gram_lam_min(Zr, Qr)
            if lam_r >= self.lambda_bar:
                dpr = qnorm(self.A[r_idx])      # k_bar = 1 (measured cert.)
                for L_ in (self.Z, self.Q, self.A, self.Y, self.X):
                    L_.pop(r_idx)
                self.Z.append(p); self.Q.append(q); self.X.append(xs)
                self.A.append(alpha_new); self.Y.append(y_q.copy())
                self.events.add(t, "swap", lam=lam_r, dpr=dpr, M=len(self.Z))
                self._freeze_check(t)
                return 1, {"branch": "accept", "delta_pr": dpr}

        hl = self.h_loc(xs)
        self.events.add(t, "reject", lam=lam_temp, hloc=hl, M=len(self.Z))
        return 0, {"branch": "reject", "h_loc": hl}

    def _freeze_check(self, t):
        if self.rkhs_norm() > self.F_guard:
            self.frozen = True
            self.events.add(t, 'freeze_on', M=len(self.Z))
            self.freeze_log.append(t)


# ----------------------------- Real PA-SVR ---------------------------
class RealPASVR:
    """Parameter-matched real vector-output PA-I with identical
    guard/repair/certificate machinery. Features phi_r may differ from
    QSVR's phi (e.g., include the scalar quaternion part)."""

    def __init__(self, phi_r: Callable, out_dim: int,
                 sigma=1.0, eps=0.02, nmax=80, lambda_bar=1e-3,
                 beta=0.1, guard_on=True, quant_sim=0.98):
        self.phi_r, self.out_dim = phi_r, out_dim
        self.quant_sim = quant_sim
        self.sigma, self.eps, self.nmax = sigma, eps, nmax
        self.lambda_bar, self.beta, self.guard_on = lambda_bar, beta, guard_on
        self.Z: List[np.ndarray] = []
        self.X: List[np.ndarray] = []
        self.A: List[np.ndarray] = []
        self.Y: List[np.ndarray] = []
        self.F_guard = np.inf
        self.frozen = False
        self.freeze_log: List[float] = []
        self.events = EventLog()

    def _g(self, pa, pb):
        return float(np.exp(-np.sum((pa - pb)**2) / (2.0*self.sigma**2)))

    def predict(self, x):
        if not self.Z:
            return np.zeros(self.out_dim)
        p = self.phi_r(x)
        out = np.zeros(self.out_dim)
        for z, a in zip(self.Z, self.A):
            out += self._g(p, z) * a
        return out

    def _gram_lam_min(self, Zs):
        M = len(Zs)
        G = np.empty((M, M))
        for i in range(M):
            for j in range(i, M):
                G[i, j] = G[j, i] = self._g(Zs[i], Zs[j])
        return float(np.linalg.eigvalsh(G)[0])

    def lam_min_current(self):
        return self._gram_lam_min(self.Z) if self.Z else np.nan

    def _scores(self, p, gradVB):
        out = []
        for z, a in zip(self.Z, self.A):
            contrib = self._g(p, z) * a
            lyap = abs(float(np.dot(np.atleast_1d(gradVB), contrib)))
            out.append(lyap + self.beta * float(np.linalg.norm(a)))
        return np.array(out)

    def h_loc(self, x_or_p):
        # STATE-space metric (Assumption iii / Lemma B' consistency)
        ref = self.X if self.X else self.Z
        if not ref:
            return np.inf
        v = np.asarray(x_or_p, dtype=float)
        return min(float(np.linalg.norm(v - r)) for r in ref)

    def rkhs_norm(self):
        """Exact ||f||_HK = sqrt(sum_ij g(z_i,z_j) <a_i, a_j>)."""
        if not self.Z:
            return 0.0
        s = 0.0
        for i in range(len(self.Z)):
            for j in range(len(self.Z)):
                s += self._g(self.Z[i], self.Z[j]) * float(
                    np.dot(np.atleast_1d(self.A[i]), np.atleast_1d(self.A[j])))
        return float(np.sqrt(max(s, 0.0)))

    def _freeze_check(self, t):
        if self.rkhs_norm() > self.F_guard:
            self.frozen = True
            self.events.add(t, 'freeze_on', M=len(self.Z))
            self.freeze_log.append(t)

    def update(self, t, x, y_vec, gradVB):
        xs = np.asarray(x, dtype=float).copy()
        if self.frozen:
            if self.rkhs_norm() <= self.F_guard:
                self.frozen = False
            else:
                self.events.add(t, 'freeze', M=len(self.Z))
                self.freeze_log.append(t)
                return 0, {'branch': 'freeze', 'h_loc': self.h_loc(xs)}
        p = self.phi_r(x)
        r = np.atleast_1d(y_vec) - self.predict(x)
        rho = float(np.linalg.norm(r))
        loss = max(0.0, rho - self.eps)
        if loss <= 0.0:
            self.events.add(t, "skip", hloc=self.h_loc(xs), M=len(self.Z))
            return 0, {"branch": "skip", "h_loc": self.h_loc(xs)}
        alpha_new = loss * r / rho
        if self.Z:
            sims = [self._g(p, z) for z in self.Z]
            j = int(np.argmax(sims))
            if sims[j] >= self.quant_sim:
                self.A[j] = self.A[j] + (loss / sims[j]) * (r / rho)
                self.events.add(t, 'quant', M=len(self.Z))
                self._freeze_check(t)
                return 1, {'branch': 'accept', 'delta_pr': 0.0}
        Zt = self.Z + [p]
        if not self.guard_on:
            self.Z = Zt; self.X.append(xs)
            self.A.append(alpha_new); self.Y.append(np.atleast_1d(y_vec).copy())
            dpr = 0.0
            if len(self.Z) > self.nmax:
                dpr = float(np.linalg.norm(self.A[0]))
                for L_ in (self.Z, self.A, self.Y, self.X):
                    L_.pop(0)
            self.events.add(t, "insert", dpr=dpr, M=len(self.Z))
            return 1, {"branch": "accept", "delta_pr": dpr}
        lam_temp = self._gram_lam_min(Zt)
        if len(Zt) <= self.nmax and lam_temp >= self.lambda_bar:
            self.Z = Zt; self.X.append(xs)
            self.A.append(alpha_new); self.Y.append(np.atleast_1d(y_vec).copy())
            self.events.add(t, "insert", lam=lam_temp, M=len(self.Z))
            self._freeze_check(t)
            return 1, {"branch": "accept", "delta_pr": 0.0}
        order = np.argsort(self._scores(p, gradVB))
        for r_idx in order:
            Zr = [z for k, z in enumerate(self.Z) if k != r_idx] + [p]
            lam_r = self._gram_lam_min(Zr)
            if lam_r >= self.lambda_bar:
                dpr = float(np.linalg.norm(self.A[r_idx]))
                for L_ in (self.Z, self.A, self.Y, self.X):
                    L_.pop(r_idx)
                self.Z.append(p); self.X.append(xs); self.A.append(alpha_new)
                self.Y.append(np.atleast_1d(y_vec).copy())
                self.events.add(t, "swap", lam=lam_r, dpr=dpr, M=len(self.Z))
                self._freeze_check(t)
                return 1, {"branch": "accept", "delta_pr": dpr}
        hl = self.h_loc(xs)
        self.events.add(t, "reject", lam=lam_temp, hloc=hl, M=len(self.Z))
        return 0, {"branch": "reject", "h_loc": hl}


# ----------------------------- QKLMS ---------------------------------
class QKLMS:
    """Quantized quaternion kernel LMS baseline: fixed step size, nearest-
    center coefficient update when within quantization radius, budget cap
    with FIFO drop. Deliberately simple; serves as the literature baseline."""

    def __init__(self, embed_q, phi, out_dim, sigma=1.0, mu=0.5,
                 quant_radius=0.1, nmax=80):
        self.embed_q, self.phi, self.out_dim = embed_q, phi, out_dim
        self.sigma, self.mu, self.qr, self.nmax = sigma, mu, quant_radius, nmax
        self.Z, self.Q, self.A = [], [], []
        self.events = EventLog()

    def _g(self, pa, pb):
        return float(np.exp(-np.sum((pa - pb)**2) / (2.0*self.sigma**2)))

    def predict_q(self, x):
        if not self.Z:
            return np.zeros(4)
        p, q = self.phi(x), self.embed_q(x)
        out = np.zeros(4)
        for z, qz, a in zip(self.Z, self.Q, self.A):
            out += qmul(self._g(p, z) * qmul(q, qconj(qz)), a)
        return out

    def predict(self, x):
        return unpure(self.predict_q(x), self.out_dim)

    def update(self, t, x, y_q, gradVB=None):
        p, q = self.phi(x), self.embed_q(x)
        e = y_q - self.predict_q(x)
        if self.Z:
            d = [float(np.linalg.norm(p - z)) for z in self.Z]
            j = int(np.argmin(d))
            if d[j] <= self.qr:
                self.A[j] = self.A[j] + self.mu * e
                return 1, {"branch": "quant"}
        self.Z.append(p); self.Q.append(q); self.A.append(self.mu * e)
        if len(self.Z) > self.nmax:
            for L_ in (self.Z, self.Q, self.A):
                L_.pop(0)
        return 1, {"branch": "insert"}
