"""Kalman filter and smoother with exact diffuse initialisation (plan task P2.7).

State space (levels; timing as in model.solver):

    y_t = d + Z x_t + u_t,          u_t ~ N(0, H), H diagonal
    x_t = c + T x_{t-1} + R e_t,    e_t ~ N(0, Q_t)

Q_t may vary over time (COVID variance scaling, decision D5): pass Q with shape
(nobs, k, k), or a constant (k, k) Q plus ``shock_scale`` — per-period factors
s_t (nobs,) or (nobs, k) — giving Q_t = S_t Q S_t with S_t = diag(s_t).

- Filter: univariate (one observation at a time; Durbin & Koopman 2012, 6.4)
  with exact diffuse initialisation (DK 5.2): P_1 = kappa*P_inf + P_star as
  kappa -> inf. Missing observations (NaN) are skipped. The log-likelihood uses
  DK's diffuse form, -0.5*log(2*pi*F_inf) for informative diffuse steps (as statsmodels).
- Smoother: Durbin-Koopman backward recursions (DK 4.4, exact diffuse 5.3),
  session-3 decision: equal to RTS but with no inversion of P, which is singular
  here (identities, lag states, no measurement error).
- ``diffuse_init`` splits T into its unit-root and stable Schur blocks: P_inf
  spans the unit-root subspace; P_star is the stationary covariance of the rest.

Usage:
    a1, Pstar, Pinf = diffuse_init(T, R, Q, c)
    f = kalman_filter(y, Z, d, H, T, c, R, Q, a1, Pstar, Pinf)
    s = kalman_smoother(f)                  # s.states (nobs x n), s.cov (nobs x n x n)
"""

from dataclasses import dataclass

import numpy as np
from scipy import linalg

TOL_DIFFUSE = 1e-8      # F_inf below this counts as zero
TOL_F = 1e-11           # F_star below this: observation carries no information (skipped)


def diffuse_init(T, R, Q, c=None, tol=1e-6):
    """(a1, P_star, P_inf) for x_1: unit roots of T diffuse, stable part at its stationary moments."""
    n = T.shape[0]
    c = np.zeros(n) if c is None else c
    S, U, nu = linalg.schur(T, output="real", sort=lambda re, im: np.hypot(re, im) > 1 - tol)
    U1, U2 = U[:, :nu], U[:, nu:]
    S22 = S[nu:, nu:]
    RQR = R @ Q @ R.T
    if nu < n:
        Sigma22 = linalg.solve_discrete_lyapunov(S22, U2.T @ RQR @ U2)
        mu2 = np.linalg.solve(np.eye(n - nu) - S22, U2.T @ c)
    else:
        Sigma22, mu2 = np.zeros((0, 0)), np.zeros(0)
    Pstar = U2 @ Sigma22 @ U2.T
    return U2 @ mu2, (Pstar + Pstar.T) / 2, U1 @ U1.T


@dataclass
class FilterResult:
    loglike: float
    loglikes: np.ndarray       # per period
    a: np.ndarray              # predicted states a_t = E[x_t | y_1..y_{t-1}], nobs x n
    P: np.ndarray              # predicted P_star_t, nobs x n x n
    Pinf: np.ndarray           # predicted P_inf_t (zero after the diffuse periods)
    filtered: np.ndarray       # E[x_t | y_1..y_t]
    v: np.ndarray              # forecast errors, nobs x p (NaN where skipped)
    F: np.ndarray              # F_star per element
    Finf: np.ndarray           # F_inf per element
    M: np.ndarray              # P_star z' per element, nobs x p x n
    Minf: np.ndarray           # P_inf z' per element
    kind: np.ndarray           # per element: 0 skipped, 1 regular, 2 diffuse F_inf > 0, 3 diffuse F_inf = 0
    nobs_diffuse: int
    Z: np.ndarray
    T: np.ndarray


def period_Q(Q, shock_scale, nobs):
    """Q_t for every period, nobs x k x k (constant Q scaled by shock_scale, or Q as given)."""
    Q = np.asarray(Q, float)
    if Q.ndim == 3:
        return Q
    Qs = np.broadcast_to(Q, (nobs, *Q.shape)).copy()
    if shock_scale is not None:
        s = np.asarray(shock_scale, float)
        s = np.broadcast_to(s[:, None] if s.ndim == 1 else s, (nobs, Q.shape[0]))
        Qs = Qs * s[:, :, None] * s[:, None, :]
    return Qs


def kalman_filter(y, Z, d, H, T, c, R, Q, a1, Pstar1, Pinf1=None, shock_scale=None):
    """Univariate exact-diffuse Kalman filter. y: nobs x p with NaN for missing."""
    y = np.atleast_2d(np.asarray(y, float))
    nobs, p = y.shape
    n = T.shape[0]
    h = np.diag(H) if np.ndim(H) == 2 else np.broadcast_to(np.asarray(H, float), (p,))
    Qs = period_Q(Q, shock_scale, nobs)
    a, P = np.array(a1, float), np.array(Pstar1, float)
    Pinf = np.zeros((n, n)) if Pinf1 is None else np.array(Pinf1, float)
    diffuse = np.abs(Pinf).max() > TOL_DIFFUSE

    A, Ps, Pis, filt = (np.empty((nobs, n)), np.empty((nobs, n, n)), np.zeros((nobs, n, n)),
                        np.empty((nobs, n)))
    V, F, Finf = np.full((nobs, p), np.nan), np.zeros((nobs, p)), np.zeros((nobs, p))
    M, Minf = np.zeros((nobs, p, n)), np.zeros((nobs, p, n))
    kind, ll = np.zeros((nobs, p), int), np.zeros(nobs)
    nobs_diffuse = 0
    log2pi = np.log(2 * np.pi)

    for t in range(nobs):
        A[t], Ps[t] = a, P
        if diffuse:
            Pis[t] = Pinf
        for i in range(p):
            if np.isnan(y[t, i]):
                continue
            z = Z[i]
            v = y[t, i] - d[i] - z @ a
            m = P @ z
            f = z @ m + h[i]
            if diffuse:
                minf = Pinf @ z
                finf = z @ minf
                if finf > TOL_DIFFUSE:
                    k = minf / finf
                    a = a + k * v
                    P = (P + np.outer(minf, minf) * (f / finf**2)
                         - (np.outer(m, minf) + np.outer(minf, m)) / finf)
                    Pinf = Pinf - np.outer(minf, minf) / finf
                    ll[t] -= 0.5 * (log2pi + np.log(finf))
                    V[t, i], F[t, i], Finf[t, i], M[t, i], Minf[t, i], kind[t, i] = v, f, finf, m, minf, 2
                    continue
                if f > TOL_F:
                    kind[t, i], Minf[t, i] = 3, minf
            if f <= TOL_F:
                continue
            a = a + m * (v / f)
            P = P - np.outer(m, m) / f
            ll[t] -= 0.5 * (log2pi + np.log(f) + v * v / f)
            V[t, i], F[t, i], M[t, i] = v, f, m
            kind[t, i] = kind[t, i] or 1
        filt[t] = a
        if diffuse:
            nobs_diffuse = t + 1
            Pinf = T @ Pinf @ T.T
            diffuse = np.abs(Pinf).max() > TOL_DIFFUSE
            if not diffuse:
                Pinf = np.zeros((n, n))
        a = c + T @ a
        if t + 1 < nobs:
            P = T @ P @ T.T + R @ Qs[t + 1] @ R.T
            P = (P + P.T) / 2

    return FilterResult(float(ll.sum()), ll, A, Ps, Pis, filt, V, F, Finf, M, Minf, kind, nobs_diffuse,
                        np.asarray(Z, float), T)


@dataclass
class SmootherResult:
    states: np.ndarray     # E[x_t | all y], nobs x n
    cov: np.ndarray        # Var[x_t | all y], nobs x n x n


def kalman_smoother(f):
    """Durbin-Koopman fixed-interval smoother (exact diffuse), from a FilterResult."""
    nobs, n = f.a.shape
    p = f.Z.shape[0]
    T, Z = f.T, f.Z
    r0, r1 = np.zeros(n), np.zeros(n)
    N0, N1, N2 = np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n))
    states, cov = np.empty((nobs, n)), np.empty((nobs, n, n))

    for t in range(nobs - 1, -1, -1):
        for i in range(p - 1, -1, -1):
            kd = f.kind[t, i]
            if kd == 0:
                continue
            z, v = Z[i], f.v[t, i]
            if kd == 2:                                     # diffuse, F_inf > 0
                finf, fs, m, minf = f.Finf[t, i], f.F[t, i], f.M[t, i], f.Minf[t, i]
                k0 = minf / finf                            # L0 = I - k0 z'
                k1 = m / finf - minf * fs / finf**2         # L1 = -k1 z'
                # r1 <- z v/finf + L0' r1 + L1' r0 ;  r0 <- L0' r0
                r1 = z * (v / finf) + r1 - z * (k0 @ r1) - z * (k1 @ r0)
                r0 = r0 - z * (k0 @ r0)
                # N terms with L0 = I - k0 z', L1 = -k1 z' (all products done as rank-one updates)
                zz = np.outer(z, z)
                N0k0, N1k0, N2k0, N0k1, N1k1 = N0 @ k0, N1 @ k0, N2 @ k0, N0 @ k1, N1 @ k1
                L0tN0L0 = N0 - np.outer(z, k0 @ N0) - np.outer(N0k0, z) + (k0 @ N0k0) * zz
                L0tN1L0 = N1 - np.outer(z, k0 @ N1) - np.outer(N1k0, z) + (k0 @ N1k0) * zz
                L0tN2L0 = N2 - np.outer(z, k0 @ N2) - np.outer(N2k0, z) + (k0 @ N2k0) * zz
                L1tN0L0 = -np.outer(z, k1 @ N0) + (k1 @ N0k0) * zz
                L0tN1L1 = -np.outer(N1k1, z) + (k0 @ N1k1) * zz
                L1tN0L1 = (k1 @ N0k1) * zz
                # DK (5.23): N2 gets L0' N1 L1 + L1' N1' L0; N1 need not be symmetric
                N2 = zz * (-fs / finf**2) + L0tN2L0 + L0tN1L1 + L0tN1L1.T + L1tN0L1
                N1 = zz / finf + L0tN1L0 + L1tN0L0 + L1tN0L0.T
                N0 = L0tN0L0
            else:                                           # regular (or diffuse with F_inf = 0)
                fs, m = f.F[t, i], f.M[t, i]
                k = m / fs                                  # L = I - k z'
                r0 = z * (v / fs) + r0 - z * (k @ r0)
                Nk = N0 @ k
                zz = np.outer(z, z)
                N0 = zz / fs + N0 - np.outer(z, k @ N0) - np.outer(Nk, z) + (k @ Nk) * zz
                if kd == 3:                                 # N1 <- N1 L0, with L0 = I - k z'
                    N1 = N1 - np.outer(N1 @ k, z)
        P, Pinf = f.P[t], f.Pinf[t]
        states[t] = f.a[t] + P @ r0 + Pinf @ r1
        PN1P = Pinf @ N1 @ P
        cov[t] = P - P @ N0 @ P - PN1P - PN1P.T - Pinf @ N2 @ Pinf
        # step back to the end of period t-1
        r0, r1 = T.T @ r0, T.T @ r1
        N0, N1, N2 = T.T @ N0 @ T, T.T @ N1 @ T, T.T @ N2 @ T
    return SmootherResult(states, cov)
