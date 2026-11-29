"""
Macquart+2020 / James+2022-style DM likelihood for localized FRBs (FRB_DM upgrade, 2026-11-27).

    DM_exc = <DM_cosmic>(z) * Delta + DM_halo + DM_host / (1 + z) + beta_v * L_void

* <DM_cosmic>(z) = K f_d chi_e int_0^z (1+z') / E(z') dz',  K = 3 c H0 Omega_b / (8 pi G m_p)
* p(Delta) = A Delta^-beta exp[-(Delta^-alpha - C0)^2 / (2 alpha^2 sigma^2)], alpha = beta = 3,
  sigma = F z^-1/2, with A and C0 fixed by normalisation and <Delta> = 1 (Macquart+2020 eq. 4)
* ln DM_host ~ Normal(mu_host, sigma_host) in the host rest frame (observed as DM_host / (1+z))
* DM_halo ~ Normal(per-burst value or 50, 15) pc cm^-3
* beta_v: DM change per comoving Mpc of void path (purely observational; no Superblock kernel)

Only numpy/scipy. Template E stays honest: nothing here is a Superblock prediction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import optimize, stats

# Planck 2018 VI (TT,TE,EE+lowE+lensing) and Macquart+2020 conventions
H0_KM_S_MPC = 67.36
OMEGA_B_H2 = 0.02237
OMEGA_M = 0.315
F_DIFFUSE = 0.844  # f_d, fraction of baryons in diffuse ionised gas (Macquart+2020 adopted value)
CHI_E = 7.0 / 8.0  # electrons per baryon for Y_He = 0.25, H and He fully ionised
ALPHA = 3.0
BETA_PDF = 3.0
HALO_DEFAULT = 50.0  # pc cm^-3 (Macquart+2020 / Prochaska & Zheng 2019 convention)
HALO_SIGMA = 15.0

_C_CM_S = 2.99792458e10
_G_CGS = 6.67430e-8
_M_P_G = 1.67262192e-24
_MPC_CM = 3.0856775814913673e24
_PC_CM = 3.0856775814913673e18


def dm_cosmic_coefficient(h0: float = H0_KM_S_MPC, omega_b_h2: float = OMEGA_B_H2) -> float:
    """K f_d chi_e in pc cm^-3 (multiplies the dimensionless redshift integral)."""
    h = h0 / 100.0
    omega_b = omega_b_h2 / h**2
    h0_s = h0 * 1.0e5 / _MPC_CM
    k = 3.0 * _C_CM_S * h0_s * omega_b / (8.0 * np.pi * _G_CGS * _M_P_G)  # cm^-2 ... per unit length
    return float(k * F_DIFFUSE * CHI_E / _PC_CM * (1.0))


def mean_dm_cosmic(z: np.ndarray, *, h0: float = H0_KM_S_MPC, omega_m: float = OMEGA_M,
                   brake: float = 0.0) -> np.ndarray:
    """<DM_cosmic>(z) in pc cm^-3; ``brake`` adds a constant Omega_orb term to E^2 (friction check)."""
    z = np.atleast_1d(np.asarray(z, dtype=float))
    grid = np.linspace(0.0, max(float(np.max(z)), 1e-6), 4001)
    e = np.sqrt(omega_m * (1 + grid) ** 3 + (1 - omega_m) + brake)
    f = (1 + grid) / e
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(grid))])
    return dm_cosmic_coefficient(h0) * np.interp(z, grid, cum)


# ----------------------------------------------------------------------------- p(Delta)
_DELTA = np.geomspace(1e-3, 1.0e3, 900)


def _shape(delta: np.ndarray, sigma: np.ndarray, c0: np.ndarray) -> np.ndarray:
    d = delta[None, :]
    logp = -BETA_PDF * np.log(d) - ((d ** (-ALPHA) - c0) ** 2) / (2.0 * ALPHA**2 * sigma**2)
    return np.exp(logp - logp.max(axis=1, keepdims=True))  # unnormalised, max-scaled (no underflow)


def _solve_c0(sigma: np.ndarray, delta: np.ndarray = _DELTA) -> np.ndarray:
    """C0(sigma) such that <Delta> = 1 (vectorised bisection; mean decreases as C0 grows)."""
    sigma = np.atleast_1d(np.asarray(sigma, dtype=float))[:, None]
    lo = np.full(sigma.shape, -2000.0)
    hi = np.full(sigma.shape, 50.0)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        p = _shape(delta, sigma, mid)
        m = (np.trapezoid(p * delta[None, :], delta, axis=1) / np.trapezoid(p, delta, axis=1) - 1.0)[:, None]
        lo = np.where(m > 0, mid, lo)
        hi = np.where(m > 0, hi, mid)
    return 0.5 * (lo + hi)


_SIG_TABLE = np.geomspace(0.01, 40.0, 600)
_C0_TABLE = _solve_c0(_SIG_TABLE)[:, 0]


def delta_pdf(sigma: np.ndarray, delta: np.ndarray = _DELTA, *, exact: bool = False) -> np.ndarray:
    """Normalised Macquart+2020 p(Delta) on ``delta`` for each sigma (rows), with <Delta> = 1.

    C0(sigma) comes from a 600-point table (log-interpolated) unless ``exact``; the unit test checks the
    tabulated mean stays within 1e-3 of 1.
    """
    sigma = np.atleast_1d(np.asarray(sigma, dtype=float))
    if exact or delta is not _DELTA:
        c0 = _solve_c0(sigma, delta)
    else:
        c0 = np.interp(np.log(np.clip(sigma, _SIG_TABLE[0], _SIG_TABLE[-1])), np.log(_SIG_TABLE), _C0_TABLE)[:, None]
    p = _shape(delta, sigma[:, None], c0)
    return p / np.trapezoid(p, delta, axis=1)[:, None]


# ----------------------------------------------------------------------------- data + model
@dataclass
class DMData:
    dm_exc: np.ndarray  # DM_obs - DM_ISM
    z: np.ndarray
    halo: np.ndarray
    l_void_mpc: np.ndarray
    mean_cosmic: np.ndarray
    names: list[str] = field(default_factory=list)
    mw_sigma: np.ndarray | None = None  # per-burst Gaussian sigma of (halo + ISM-model error)


def make_data(dm_exc, z, halo, l_void_mpc, names=None, *, brake: float = 0.0, dm_ism=None,
              ism_frac_err: float = 0.2) -> DMData:
    """``mw_sigma = sqrt(HALO_SIGMA^2 + (ism_frac_err * DM_ISM)^2)`` when DM_ISM is given."""
    z = np.asarray(z, dtype=float)
    halo = np.asarray(halo, dtype=float)
    if dm_ism is None:
        mw = np.full(z.size, HALO_SIGMA)
    else:
        mw = np.hypot(HALO_SIGMA, ism_frac_err * np.abs(np.asarray(dm_ism, dtype=float)))
    return DMData(np.asarray(dm_exc, dtype=float), z, halo, np.asarray(l_void_mpc, dtype=float),
                  mean_dm_cosmic(z, brake=brake), list(names or []), mw)


_HALO_NODES, _HALO_W = np.polynomial.hermite_e.hermegauss(9)
_HALO_W = _HALO_W / _HALO_W.sum()


def _mw_sigma(data: DMData) -> np.ndarray:
    return np.full(data.z.size, HALO_SIGMA) if data.mw_sigma is None else data.mw_sigma


def per_burst_likelihood(data: DMData, mu_host: float, sigma_host: float, F: float, beta_v: float) -> np.ndarray:
    pdel = delta_pdf(F / np.sqrt(data.z))  # (n, m)
    cos = data.mean_cosmic[:, None] * _DELTA[None, :]  # (n, m)
    like = np.zeros(data.z.size)
    for hn, hw in zip(_HALO_NODES, _HALO_W):
        halo = data.halo + _mw_sigma(data) * hn
        y = (data.dm_exc - halo - beta_v * data.l_void_mpc)[:, None] - cos  # observed-frame host DM
        host_rest = np.clip(y, 1e-12, None) * (1.0 + data.z)[:, None]
        ph = np.where(
            y > 0,
            stats.lognorm.pdf(host_rest, s=sigma_host, scale=np.exp(mu_host)) * (1.0 + data.z)[:, None],
            0.0,
        )
        like += hw * np.trapezoid(pdel * ph, _DELTA, axis=1) / 1.0
    # pdel is a density in Delta; convert d(Delta) -> d(DM_cos): integrand already in DM_host density,
    # integration variable Delta, so no Jacobian (DM_exc density = int p(Delta) p_host(x - <DM>Delta) dDelta).
    return np.clip(like, 1e-300, None)


def neg_loglike(theta: np.ndarray, data: DMData, fixed_beta: float | None = None) -> float:
    if fixed_beta is None:
        mu, ls, lf, beta = theta
    else:
        mu, ls, lf = theta
        beta = fixed_beta
    s, F = np.exp(ls), np.exp(lf)
    if not (0.05 < s < 3.0 and 0.01 < F < 3.0):
        return 1e30
    return float(-np.sum(np.log(per_burst_likelihood(data, mu, s, F, beta))))


def fit(data: DMData, *, beta_free: bool = True, start: dict[str, float] | None = None) -> dict[str, Any]:
    st = {"mu_host": np.log(150.0), "sigma_host": 0.8, "F": 0.32, "beta_v": 0.0, **(start or {})}
    x0 = [st["mu_host"], np.log(st["sigma_host"]), np.log(st["F"])]
    if beta_free:
        x0.append(st["beta_v"])
        res = optimize.minimize(neg_loglike, x0, args=(data,), method="Nelder-Mead",
                                options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 4000, "maxfev": 8000})
        mu, ls, lf, beta = res.x
    else:
        res = optimize.minimize(neg_loglike, x0, args=(data, 0.0), method="Nelder-Mead",
                                options={"xatol": 1e-4, "fatol": 1e-4, "maxiter": 4000, "maxfev": 8000})
        mu, ls, lf = res.x
        beta = 0.0
    return {"mu_host": float(mu), "sigma_host": float(np.exp(ls)), "F": float(np.exp(lf)),
            "beta_v": float(beta), "nll": float(res.fun), "converged": bool(res.success),
            "median_host_dm": float(np.exp(mu))}


def profile_beta(data: DMData, best: dict[str, Any], grid: np.ndarray) -> dict[str, Any]:
    """Profile -log L over beta_v (host/F nuisances re-optimised), 68% interval from delta(nll) = 0.5."""
    prof = []
    for b in grid:
        x0 = [best["mu_host"], np.log(best["sigma_host"]), np.log(best["F"])]
        r = optimize.minimize(neg_loglike, x0, args=(data, float(b)), method="Nelder-Mead",
                              options={"xatol": 1e-3, "fatol": 1e-3, "maxiter": 1500})
        prof.append(r.fun)
    prof = np.asarray(prof)
    d = prof - min(prof.min(), best["nll"])
    inside = grid[d <= 0.5]
    lo, hi = (float(inside.min()), float(inside.max())) if inside.size else (float("nan"), float("nan"))
    return {"grid": grid.tolist(), "delta_nll": d.tolist(), "ci68": [lo, hi]}


def beta_significance(best_free: dict[str, Any], best_null: dict[str, Any]) -> dict[str, float]:
    dchi2 = max(0.0, 2.0 * (best_null["nll"] - best_free["nll"]))
    p = float(stats.chi2.sf(dchi2, 1))
    return {"delta_chi2": dchi2, "p_value": p, "sigma": float(stats.norm.isf(p / 2.0)) if p > 0 else float("inf")}


# ----------------------------------------------------------------------------- posterior predictive checks
def predictive_draws(data: DMData, pars: dict[str, Any], n: int = 4000, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pdel = delta_pdf(pars["F"] / np.sqrt(data.z))
    cdf = np.cumsum(0.5 * (pdel[:, 1:] + pdel[:, :-1]) * np.diff(_DELTA)[None, :], axis=1)
    cdf = np.concatenate([np.zeros((cdf.shape[0], 1)), cdf], axis=1)
    cdf /= cdf[:, -1:]
    out = np.empty((data.z.size, n))
    for i in range(data.z.size):
        delta = np.interp(rng.random(n), cdf[i], _DELTA)
        host = rng.lognormal(pars["mu_host"], pars["sigma_host"], n) / (1 + data.z[i])
        halo = rng.normal(data.halo[i], _mw_sigma(data)[i], n)
        out[i] = data.mean_cosmic[i] * delta + halo + host + pars["beta_v"] * data.l_void_mpc[i]
    return out


def goodness_of_fit(data: DMData, pars: dict[str, Any], draws: np.ndarray | None = None) -> dict[str, Any]:
    """PIT-based checks: z-scores Phi^-1(PIT) should be ~N(0,1); residual vs predictive median."""
    draws = predictive_draws(data, pars) if draws is None else draws
    pit = (np.sum(draws < data.dm_exc[:, None], axis=1) + 0.5) / (draws.shape[1] + 1.0)
    zsc = stats.norm.ppf(pit)
    med = np.median(draws, axis=1)
    ks = stats.kstest(pit, "uniform")
    return {
        "pit": pit.tolist(),
        "z_scores": zsc.tolist(),
        "chi2_pit_per_N": float(np.mean(zsc**2)),
        "ks_uniform_p": float(ks.pvalue),
        "frac_outside_95": float(np.mean((pit < 0.025) | (pit > 0.975))),
        "resid_vs_median": (data.dm_exc - med).tolist(),
        "median_resid_vs_median": float(np.median(data.dm_exc - med)),
        "mean_resid_vs_median": float(np.mean(data.dm_exc - med)),
    }
