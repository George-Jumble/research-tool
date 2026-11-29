"""
DESI DR2 BAO full-vector scoring and the joint DESI + Pantheon+ + Planck-compressed fit.

Template E (observational residual). Strictly 3+1D background cosmology; the seventh phase is
written only as Phi7. Nothing here is canon: every fitted number is an [estimate].

Data vector and baseline
------------------------
  D      13-point DESI DR2 BAO vector (D_V/r_d, D_M/r_d, D_H/r_d), CobayaSampler/bao_data
         ``desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_{mean,cov}.txt`` with its full covariance C.
  B      flat LCDM prediction at the Planck 2018 baseline (TT,TE,EE+lowE+lensing, arXiv:1807.06209
         Table 2: h = 0.6736, omega_b = 0.02237, omega_c = 0.1200, sum m_nu = 0.06 eV, r_d = 147.09 Mpc).
  chi2   (D - B)^T C^-1 (D - B)  (full covariance, never the diagonal).

Likelihoods
-----------
  BAO       full-covariance Gaussian on the 13 DESI DR2 points.
  SN        Pantheon+ (PantheonPlusSH0ES/DataRelease, STAT+SYS covariance, z_HD > 0.01, 1590 SNe),
            absolute magnitude M_B marginalised analytically (flat prior):
            chi2 = r^T C^-1 r - (1^T C^-1 r)^2 / (1^T C^-1 1),  r = m_b,corr - 5 log10 d_L.
  CMB       Planck 2018 distance priors (Chen, Huang & Wang 2019, arXiv:1808.05724, Table 1 base LCDM,
            TT,TE,EE+lowE): (R, l_A, omega_b) with the published inverse covariance (their App. A).
            Cross-check option: the DESI DR2 (theta*, omega_b, omega_bc) prior (arXiv:2503.14738 eqs 35-36)
            used by the 2026-11-17 DESI DR2 ledger fit.

Neutrino convention (this scratch copy)
--------------------------------------
  CLASS counting: N_ur = 2.0328 massless + one massive ncdm (0.06 eV, T_ncdm = 0.71611).
  The massive species is evolved with the Fermi-Dirac integral (radiation-like early,
  matter-like late) and is not also booked as N_eff radiation.  The previous engine
  booked N_eff = 3.044 as radiation at all z AND 0.06/93.14 as matter at all z.

Localized L(a) smoothing (this scratch copy)
-------------------------------------------
  L(a) saturates at z_coll = 0.6 (L(a) = L(min(a, a_coll))), which puts a kink in
  dL/d ln a and therefore in the eta and L^2 a^{-4} brake shapes.  A Gaussian in
  ln a of width sigma = 0.02 is applied only inside a window of half-width 0.10
  (5 sigma) around ln a_coll.  Outside that window the shapes are exact.  This
  replaces the previous global table-only smoothing, which biased H(z) away from
  the kink and left a 9.4e-4 engine-vs-CLASS residual at z = 0.6.

Early tanh-taper smoothing (this scratch copy)
---------------------------------------------
  The CLASS table multiplies the non-floor eta and brake pieces by
  S(a) = 1/2 [1 + tanh(ln(a/a_on)/w_on)] with a_on = 3e-3, w_on = 0.3.
  Two further compact Gaussians (the same sigma = 0.02 kernel) act only
  in the early-time sector of that table: one around the L(a) onset at
  a = 1e-3 (which sat on the old table edge and produced a dp spike),
  and one around a_on (the tanh mid-point), wide enough to cover the
  spurious (rho+p)=0 crossing at z ~ 260.  The table itself now starts
  at a = 5e-4, so recombination lies inside it and the first row is
  Lambda-like (p = -rho), matching CLASS's pre-table freeze.

Crossing-free early table taper (adopted 2026-11-28 as the scratch default)
--------------------------------------------------------------------------
  apply_am02_nonfluid is the default early continuation of the tabulated
  non-fluid piece (eta - brake), switched at a_m = 0.02.  For a >= a_m the
  untapered piece is kept; for a < a_m it is replaced by the C^1
  fourth-power continuation so (rho+p) has no early zero (the z ~ 260
  tanh artefact is gone).  The tanh path remains available as an option.
  Engine E2 is unchanged (no early taper in H(z)).  Scratch only; not written
  to /workspace/research-tool or canon.

  Author ruling 2026-11-28: the net SB budget may go negative.  At z > 5.74,
  orbital friction outweighing the DE ledger is a net deceleration
  contribution, and is accepted, not a tension.

Models (fitted parameters are listed per model; nothing in the SB rows is a zero-parameter prediction)
------
  LCDM                 w = -1.
  CPL w0wa             rho_DE ∝ a^{-3(1+w0+wa)} exp[-3 wa (1-a)]   (reference evolving DE).
  SB ledger rows       DE(z) = Omega_DE [ (1 - F_Q - F_eta) + F_Q s_Q(z) + F_eta e_eta(z) ]  (lid floor +
                       gradual Q release + eta spin-down, Run 13 shapes, z_coll = 0.6), plus the
                       angular-momentum friction brake (standing rule 12f) in one of three open forms:
                         a3_minus  : -omega_fr (1+z)^3, non-clustering (2026-11-17 fit form; amplitude fitted)
                         a3_plus   : +Omega_orb (1+z)^3, Sep-20 corpus positive dust (locked beta_i)
                         L2a4_minus: -Omega_orb (L/L0)^2 a^-4, ruling-12 / Run 10-11 form (z_coll = 0.6)
                       The fixed-budget rows hold Omega_orb = 0.02 (envelope-orbit budget, central 0.01906,
                       range 0.0182-0.0199 [estimate]). The brake form is an open author flag.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import math

import numpy as np

C_KMS = 299792.458
T_CMB = 2.7255
# CLASS v3.4.1 neutrino / photon convention (adopted in this scratch copy, 2026-11-27).
# Photons: CLASS Stefan-Boltzmann formula at T_CMB (replaces the rounded 2.4728e-5).
# Massless neutrinos: N_ur = 2.0328, always radiation.
# One massive ncdm: m = 0.06 eV, T_ncdm = 0.71611, density from the Fermi-Dirac
# integral (radiation-like early, Delta N_eff = 1.0132; matter-like late).
# The massive species is NOT also booked in N_eff radiation (no double-counting).
N_UR = 2.0328
M_NCDM_EV = 0.06
T_NCDM = 0.71611
_PI_C = 3.1415926535897932384626433832795
_kB_C = 1.3806504e-23
_hP_C = 6.62606896e-34
_c_C = 2.99792458e8
_G_C = 6.67428e-11
_Mpc_C = 3.085677581282e22
_sigmaB_C = 2.0 * _PI_C ** 5 * _kB_C ** 4 / 15.0 / _hP_C ** 3 / _c_C ** 2
_NU_TO_G = 7.0 / 8.0 * (4.0 / 11.0) ** (4.0 / 3.0)   # 7/8 (4/11)^{4/3} = 0.227107...
OM_G = (4.0 * _sigmaB_C / _c_C * T_CMB ** 4) / (3.0 * _c_C * _c_C * 1.0e10 / _Mpc_C / _Mpc_C / 8.0 / _PI_C / _G_C)
OM_UR = N_UR * _NU_TO_G * OM_G
OM_NCDM0 = M_NCDM_EV / 93.13858       # CLASS default T_ncdm: m / omega = 93.13858 eV
OM_R = OM_G + OM_UR                   # massless radiation only (photons + N_ur)
OM_NU = OM_NCDM0                      # today's ncdm physical density; use omega_ncdm(z) for evolution
N_EFF = N_UR + 1.0132                 # early-time effective number (informational; not used as all-z radiation)
_M_NCDM = M_NCDM_EV / _kB_C * 1.602176487e-19 / (T_NCDM * T_CMB)  # CLASS M = m / (T_ncdm T_cmb)

PLANCK18 = {"h": 0.6736, "omega_b": 0.02237, "omega_c": 0.1200, "rd": 147.09, "theta100": 1.04110,
            "source": "Planck 2018 TT,TE,EE+lowE+lensing (arXiv:1807.06209 Table 2)"}
# Chen, Huang & Wang 2019 used Planck 2018 TT,TE,EE+lowE; their base-LCDM best fit (Planck 2018 Table 2)
PLANCK18_TTTEEE = {"h": 0.6727, "omega_b": 0.02236, "omega_c": 0.1202}

CHEN2019_MEAN = np.array([1.750235, 301.4707, 0.02235976])           # (R, l_A, omega_b), arXiv:1808.05724 App. A
CHEN2019_INVCOV = np.array([
    [94392.3971, -1360.4913, 1664517.2916],
    [-1360.4913, 161.4349, 3671.6180],
    [1664517.2916, 3671.6180, 79719182.5162],
])
CHEN2019_SIGMA = np.array([0.0046, 0.0895, 0.00015])                 # Table 1 (l_A: +0.089/-0.090)
CHEN2019_CORR = np.array([[1.0, 0.46, -0.66], [0.46, 1.0, -0.33], [-0.66, -0.33, 1.0]])
CHEN2019_SOURCE = "Chen, Huang & Wang 2019 (arXiv:1808.05724) Planck 2018 TT,TE,EE+lowE distance priors, base LCDM"

DESI_THETA_MEAN = np.array([0.010411, 0.02223, 0.14208])             # (theta*, omega_b, omega_bc)
DESI_THETA_COV = 1e-9 * np.array([[0.006621, 0.12444, -1.1929], [0.12444, 21.344, -94.001], [-1.1929, -94.001, 1488.4]])
DESI_THETA_SOURCE = "DESI DR2 (arXiv:2503.14738) eqs 35-36 compressed CMB prior; 100 theta* = 1.04110 for the 5th digit"

OMEGA_ORB_BUDGET = 0.02               # envelope-orbit budget (standing rule 12f); central 0.01906 [estimate]
OMEGA_ORB_RANGE = (0.0182, 0.0199)
Z_COLL = 0.6                          # eta / L(a) saturation epoch (Run 13, fixed, not fitted)
# Localized ln-a smoothing around L(a) saturation (replaces the previous *global*
# table-only Gaussian at sigma=0.02).  The same kernel is used in the engine H(z)
# and, via the imported shapes, in the scratch CLASS table, so they agree.
# Outside |ln a - ln a_coll| > LNA_SMOOTH_HALFWIDTH the shapes are exactly unsmoothed.
LNA_SMOOTH_SIGMA = 0.02               # Gaussian kernel width in ln a (same as the old global sigma)
LNA_SMOOTH_HALFWIDTH = 0.10           # 5 * sigma; compact support of the smoother, in ln a
# Early CLASS-table taper (not used in engine E2; shared with sb_table.py)
A_ON = 3e-3                           # tanh switch-on scale of the non-floor SB term
W_ON = 0.3                            # tanh width in ln a
A_START_TABLE = 5e-4                  # written table starts here (recombination is inside)
LNA_LONSET = math.log(1e-3)            # L_ttt table starts at a=1e-3 (kink)
LONSET_SMOOTH_SIGMA = 0.02
LONSET_SMOOTH_HALFWIDTH = 0.10        # 5 * sigma around the L onset
TAPER_SMOOTH_SIGMA = 0.02
TAPER_SMOOTH_HALFWIDTH = 0.40         # covers a_on and the z~260 crossing (Delta ln a = 0.245)
# Adopted 2026-11-28 as the scratch default table path (not used in E2).
# For a >= a_m the untapered non-fluid piece f = eta - brake is kept; for a < a_m it is
# replaced by the C^1 continuation f = f_m - (f'_m / p) [1 - (a/a_m)^p] with p = 4, so
# (rho+p) ∝ a^4 -> 0 at early times.
A_M = 0.02
P_MONO = 4.0
A_M_TEST = A_M          # alias kept for earlier test scripts
P_MONO_TEST = P_MONO
EARLY_TAPER_DEFAULT = "am02"   # scratch table default; "tanh" remains available
Q_P_FIXED = 2.75                      # Q release index fixed at the 2026-11-17 'Full, p = 2.75' row
SH0ES_H0 = (73.04, 1.04)              # Riess et al. 2022 (ApJL 934 L7), for the tension note only
SOUND_HORIZON_NOTE = ("standard sound horizon; hidden radiation carries no L_res; hidden baryons cold "
                      "(>= 50x out of thermal step). gamma = 10.74 retired (N6).")


# ---------------------------------------------------------------------------------------------
# numerics
# ---------------------------------------------------------------------------------------------
def cumtrapz0(f: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Cumulative trapezoid integral starting at 0."""
    return np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(x))])


ZGRID = np.concatenate([np.linspace(0.0, 3.0, 3001)[:-1], np.geomspace(3.0, 1e7, 4000)])


def _ncdm_I_ratio_table():
    """I(z)/I(0) for one Fermi-Dirac ncdm species, CLASS kinematics.

    I(z) = (1+z)^4 ∫ q² √(q² + M²/(1+z)²) / (e^q+1) dq.  Then
    omega_ncdm(z) = OM_NCDM0 * I(z)/I(0).  Early: ∝ (1+z)^4 (ΔN_eff = 1.0132).
    Late: ∝ (1+z)^3.
    """
    q = np.linspace(0.0, 80.0, 8001)[1:]
    f = 1.0 / (np.exp(q) + 1.0)
    q2f = q * q * f

    def I_of(z):
        zp = 1.0 + z
        eps = np.sqrt(q * q + (_M_NCDM / zp) ** 2)
        return zp ** 4 * np.trapezoid(q2f * eps, q)

    # evaluate on ZGRID plus a few deep-radiation anchors
    zg = np.unique(np.concatenate([ZGRID, np.array([0.0, 1e5, 1e7])]))
    ratio = np.array([I_of(z) for z in zg])
    ratio /= ratio[0]
    return zg, ratio


_NCDM_Z, _NCDM_R = _ncdm_I_ratio_table()


def omega_ncdm(z) -> np.ndarray:
    """Physical density omega_ncdm(z) = ρ_ncdm(z)/ρ_crit(h=1): radiation-like early, matter-like late."""
    z = np.asarray(z, dtype=float)
    return OM_NCDM0 * np.interp(z, _NCDM_Z, _NCDM_R)


def zstar_hu_sugiyama(ob: float, om: float) -> float:
    """Photon decoupling redshift, Hu & Sugiyama 1996 (also Chen+2019 eq 8-10)."""
    g1 = 0.0783 * ob ** -0.238 / (1 + 39.5 * ob ** 0.763)
    g2 = 0.560 / (1 + 21.1 * ob ** 1.81)
    return 1048 * (1 + 0.00124 * ob ** -0.738) * (1 + g1 * om ** g2)


def zdrag_eisenstein_hu(ob: float, om: float) -> float:
    """Baryon drag redshift, Eisenstein & Hu 1998."""
    b1 = 0.313 * om ** -0.419 * (1 + 0.607 * om ** 0.674)
    b2 = 0.238 * om ** 0.223
    return 1291 * om ** 0.251 / (1 + 0.659 * om ** 0.828) * (1 + b1 * ob ** b2)


# ---------------------------------------------------------------------------------------------
# Run 13 shapes on a fixed Planck-2018 LCDM reference background (as in the 2026-11-17 fit)
# ---------------------------------------------------------------------------------------------
@dataclass
class _Shapes:
    lnA: np.ndarray
    L_ttt: np.ndarray
    g_pot: np.ndarray
    lg13: np.ndarray
    a13: np.ndarray
    e13: np.ndarray
    cache: dict = field(default_factory=dict)


@lru_cache(maxsize=1)
def _shapes() -> _Shapes:
    from scipy.integrate import solve_ivp

    hP = PLANCK18["h"]
    omm = PLANCK18["omega_b"] + PLANCK18["omega_c"] + OM_NU
    oml = hP ** 2 - omm - OM_R

    def e_ref(a):
        return np.sqrt(omm * a ** -3 + OM_R * a ** -4 + oml) / hP

    lnA = np.linspace(np.log(1e-3), 0.0, 3000)
    aG = np.exp(lnA)

    def rhs(l, y):
        a = np.exp(l)
        de = 1e-4
        dlnE = (np.log(e_ref(a * np.exp(de))) - np.log(e_ref(a * np.exp(-de)))) / (2 * de)
        om_a = omm * a ** -3 / hP ** 2 / e_ref(a) ** 2
        return [y[1], -(2 + dlnE) * y[1] + 1.5 * om_a * y[0]]

    s = solve_ivp(rhs, [lnA[0], 0.0], [aG[0], aG[0]], t_eval=lnA, rtol=1e-9, atol=1e-12)
    Dg, Ddot = s.y[0], s.y[1] * e_ref(aG)
    L_ttt = aG ** 2 * Ddot                 # linear tidal-torque angular momentum, L ∝ a^2 dD/dt
    L_ttt = L_ttt / L_ttt[-1]
    z_eq = omm / OM_R - 1
    lg13 = np.linspace(np.log(1 / (1 + z_eq)) - 0.01, 0.0, 30001)
    a13 = np.exp(lg13)
    return _Shapes(lnA=lnA, L_ttt=L_ttt, g_pot=Dg / aG, lg13=lg13, a13=a13, e13=e_ref(a13))


def _L_of(a, a_c: float) -> np.ndarray:
    sh = _shapes()
    return np.interp(np.log(np.minimum(a, a_c)), sh.lnA, sh.L_ttt, left=0.0)


def eta_shape_raw(z, z_coll: float = Z_COLL) -> np.ndarray:
    """Unsmoothed e_eta(z) = (L/L0)^2 a^-2.  L saturates with a kink at a_coll."""
    a = 1.0 / (1.0 + np.asarray(z, dtype=float))
    ac = 1.0 / (1.0 + z_coll)
    return (_L_of(a, ac) / _L_of(1.0, ac)) ** 2 * a ** -2


def brake_L2a4_shape_raw(z, z_coll: float = Z_COLL) -> np.ndarray:
    """Unsmoothed ruling-12 brake (L/L0)^2 a^-4, equal to 1 today."""
    a = 1.0 / (1.0 + np.asarray(z, dtype=float))
    ac = 1.0 / (1.0 + z_coll)
    return (_L_of(a, ac) / _L_of(1.0, ac)) ** 2 * a ** -4


def _smoothstep_Cinf(u: np.ndarray) -> np.ndarray:
    """C^∞ step: 0 for u<=0, 1 for u>=1."""
    u = np.asarray(u, dtype=float)
    s = np.zeros_like(u)
    mid = (u > 0.0) & (u < 1.0)
    t = np.clip(u[mid], 1e-16, 1.0 - 1e-16)
    hu = np.exp(-1.0 / t)
    h1 = np.exp(-1.0 / (1.0 - t))
    s[mid] = hu / (hu + h1)
    s[u >= 1.0] = 1.0
    return s


def localized_lna_smooth(lna: np.ndarray, y: np.ndarray, lna_c: float,
                         sigma: float = LNA_SMOOTH_SIGMA,
                         halfwidth: float = LNA_SMOOTH_HALFWIDTH) -> np.ndarray:
    """Gaussian-smooth y(ln a) only inside |ln a - lna_c| < halfwidth.

    On a uniform ln-a grid.  Outside the window, y is returned unchanged.
    A C^∞ blend strip at the window edge removes a hard cutoff.
    """
    y = np.asarray(y, dtype=float)
    if sigma <= 0.0 or halfwidth <= 0.0:
        return y.copy()
    d = float(lna[1] - lna[0])
    n = int(max(1, round(5.0 * sigma / d)))
    x = np.arange(-n, n + 1) * d
    g = np.exp(-0.5 * (x / sigma) ** 2)
    g /= g.sum()
    ys = np.convolve(y, g, mode="same")
    dist = np.abs(lna - lna_c)
    edge = max(4.0 * d, 0.05 * halfwidth)
    u = (dist - (halfwidth - edge)) / edge
    w = 1.0 - _smoothstep_Cinf(u)          # 1 inside the window, 0 outside
    return y + w * (ys - y)


def apply_early_taper_smoothing(lna: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Apply the two early compact Gaussians: L-onset at a=1e-3, then the tanh taper at a_on.

    Used by the CLASS table builder on the already-tapered (eta-brake) and eta
    ledgers.  Engine E2 does not apply the tanh taper (it is a table start-up
    regularizer); H(z) at z < 50 is unchanged.
    """
    y = localized_lna_smooth(lna, y, LNA_LONSET, LONSET_SMOOTH_SIGMA, LONSET_SMOOTH_HALFWIDTH)
    y = localized_lna_smooth(lna, y, math.log(A_ON), TAPER_SMOOTH_SIGMA, TAPER_SMOOTH_HALFWIDTH)
    return y


def apply_am02_nonfluid(lna: np.ndarray, f: np.ndarray,
                        a_m: float = A_M, pexp: float = P_MONO):
    """Adopted scratch default (2026-11-28): C^1 fourth-power early continuation of f.

    For ln a >= ln a_m, f is unchanged (the untapered non-fluid piece).
    For ln a <  ln a_m,
        f(a) = f_m - (f'_m / p) [1 - (a/a_m)^p],
    with p = pexp (default 4).  This is C^1 at a_m; the jump in f'' is then
    handled by the compact early-window Gaussians if they cover a_m (they
    do not: a_m = 0.02 sits well after the a_on window).  Requires f'(a_m) > 0
    so that rho' >= 0 and (rho+p) <= 0 on the continuation.

    Returns (f_new, info).  Engine E2 does not call this.
    """
    from scipy.interpolate import CubicSpline
    lna = np.asarray(lna, dtype=float)
    f = np.asarray(f, dtype=float)
    lm = math.log(a_m)
    if not (float(lna[0]) < lm < float(lna[-1])):
        raise ValueError(f"a_m={a_m} is outside the ln-a grid [{lna[0]}, {lna[-1]}]")
    cs = CubicSpline(lna, f)
    f0 = float(cs(lm))
    f1 = float(cs(lm, 1))
    f2 = float(cs(lm, 2))
    if not f1 > 0:
        raise RuntimeError(f"am02 mono taper needs f'>0 (rho+p<0) at a_m: {f1}")
    f_lo = f0 - f1 / pexp * (1.0 - np.exp(pexp * (lna - lm)))
    out = np.where(lna >= lm, f, f_lo)
    info = {
        "construction": "crossing-free a_m=0.02 taper, adopted scratch default 2026-11-28",
        "a_m": float(a_m),
        "pexp": float(pexp),
        "f(a_m)": f0,
        "f'(a_m)": f1,
        "f''(a_m)_untapered": f2,
        "f(a->0)": f0 - f1 / pexp,
        "adopted": True,
    }
    return out, info


@lru_cache(maxsize=8)
def _smoothed_shape_tables(z_coll: float, sigma: float, halfwidth: float):
    """Uniform ln-a tables of localized-smoothed eta and L^2 a^{-4} shapes."""
    d = math.log(1e3) / 6000.0
    lna = np.arange(math.log(1e-4), 0.08 + 0.5 * d, d)
    z = 1.0 / np.exp(lna) - 1.0
    lna_c = math.log(1.0 / (1.0 + z_coll))
    eta = localized_lna_smooth(lna, eta_shape_raw(z, z_coll), lna_c, sigma, halfwidth)
    br = localized_lna_smooth(lna, brake_L2a4_shape_raw(z, z_coll), lna_c, sigma, halfwidth)
    return lna, eta, br


def _shape_localized(z, z_coll: float, raw_fn, column: int) -> np.ndarray:
    z_arr = np.asarray(z, dtype=float)
    scalar = np.ndim(z_arr) == 0
    z_arr = np.atleast_1d(z_arr)
    raw = raw_fn(z_arr, z_coll)
    if LNA_SMOOTH_SIGMA <= 0.0:
        return raw[0] if scalar else raw
    lna_t, eta_t, br_t = _smoothed_shape_tables(float(z_coll), float(LNA_SMOOTH_SIGMA),
                                                float(LNA_SMOOTH_HALFWIDTH))
    tab = eta_t if column == 0 else br_t
    lna = np.log(1.0 / (1.0 + z_arr))
    lna_c = math.log(1.0 / (1.0 + z_coll))
    out = np.array(raw, dtype=float, copy=True)
    # interpolate the smoothed table only inside the window; outside, keep the exact raw shape
    m = (np.abs(lna - lna_c) <= float(LNA_SMOOTH_HALFWIDTH) + 1e-14)
    m &= (lna >= lna_t[0]) & (lna <= lna_t[-1])
    out[m] = np.interp(lna[m], lna_t, tab)
    return float(out[0]) if scalar else out


def eta_shape(z, z_coll: float = Z_COLL, smooth: bool = True) -> np.ndarray:
    """e_eta(z) = (L/L0)^2 a^-2, the eta spin-down rotational-energy shape (Run 13), e_eta(0) = 1.

    Default: localized ln-a smoothing around z_coll (see LNA_SMOOTH_*).  Pass
    smooth=False for the raw kinked shape.
    """
    if not smooth:
        return eta_shape_raw(z, z_coll)
    return _shape_localized(z, z_coll, eta_shape_raw, 0)


def brake_L2a4_shape(z, z_coll: float = Z_COLL, smooth: bool = True) -> np.ndarray:
    """Ruling-12 brake shape (L/L0)^2 a^-4 (omega ∝ a^-2 after collapse), equal to 1 today.

    Default: localized ln-a smoothing around z_coll (see LNA_SMOOTH_*).
    """
    if not smooth:
        return brake_L2a4_shape_raw(z, z_coll)
    return _shape_localized(z, z_coll, brake_L2a4_shape_raw, 1)


def q_shape(p: float = Q_P_FIXED) -> Callable[[np.ndarray], np.ndarray]:
    """Gradual (R2) Q-release shape s_Q(z; p) (Run 13), store from recombination, released after z = 2."""
    sh = _shapes()
    key = round(float(p), 4)
    if key not in sh.cache:
        a_gate, a_rec = 1 / 3.0, 1 / (1 + 1089.92)
        gg_gate = np.interp(np.log(a_gate), sh.lnA, sh.g_pot)
        g0 = sh.g_pot[-1]
        gg = np.interp(np.log(np.clip(sh.a13, np.exp(sh.lnA[0]), 1)), sh.lnA, sh.g_pot)
        w_isw = np.where(sh.a13 >= a_gate, (1 - gg / gg_gate) / (1 - g0 / gg_gate), 0.0)
        f = sh.a13 ** (key - 3) / sh.e13 * (sh.a13 >= a_rec)
        cum = cumtrapz0(f, sh.lg13)
        s_gate = float(np.interp(np.log(a_gate), sh.lg13, cum))
        dl = np.where(sh.a13 >= a_gate, cum - s_gate, 0.0)
        rho = s_gate * w_isw + dl
        sh.cache[key] = rho / rho[-1]
    s = sh.cache[key]
    return lambda z: np.interp(np.log(1 / (1 + np.asarray(z, dtype=float))), sh.lg13, s, left=0.0, right=1.0)


def cpl_shape(w0: float, wa: float) -> Callable[[np.ndarray], np.ndarray]:
    def f(z):
        a = 1.0 / (1.0 + np.asarray(z, dtype=float))
        return a ** (-3 * (1 + w0 + wa)) * np.exp(-3 * wa * (1 - a))
    return f


def ledger_shape(F_Q: float, F_eta: float, p: float = Q_P_FIXED) -> Callable[[np.ndarray], np.ndarray]:
    sq = q_shape(p) if F_Q > 0 else None

    def f(z):
        out = (1 - F_Q - F_eta) + F_eta * eta_shape(z)
        if sq is not None:
            out = out + F_Q * sq(z)
        return out
    return f


# ---------------------------------------------------------------------------------------------
# background
# ---------------------------------------------------------------------------------------------
@dataclass
class Cosmo:
    """Physical-density background. ``extra`` is a list of (sign, omega_today, shape) terms in h^2 E^2."""
    h: float
    omega_b: float
    omega_cb: float
    de_shape: Callable[[np.ndarray], np.ndarray] | None = None
    extra: tuple = ()
    omega_r: float = OM_R

    @property
    def omega_m_clust(self) -> float:
        return self.omega_cb + OM_NCDM0

    @property
    def omega_extra0(self) -> float:
        return float(sum(s * w for s, w, _ in self.extra))

    @property
    def omega_de0(self) -> float:
        # Closure: h^2 = omega_cb + omega_g + omega_ur + omega_ncdm0 + omega_de0 + extras(today)
        return self.h ** 2 - self.omega_m_clust - self.omega_r - self.omega_extra0

    def E2(self, z) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        zp = 1.0 + z
        de = self.omega_de0 * (self.de_shape(np.minimum(z, 50.0)) if self.de_shape is not None else 1.0)
        # Clustering matter is baryons+CDM only here; the massive neutrino is omega_ncdm(z),
        # not a (1+z)^3 term (that would be wrong in the radiation era).
        out = self.omega_cb * zp ** 3 + self.omega_r * zp ** 4 + omega_ncdm(z) + de
        for s, w, shape in self.extra:
            out = out + s * w * shape(z)
        return out / self.h ** 2

    def E(self, z) -> np.ndarray:
        return np.sqrt(self.E2(z))


@dataclass
class Background:
    cosmo: Cosmo
    z: np.ndarray
    E: np.ndarray
    DM: np.ndarray       # comoving transverse distance [Mpc] (flat)
    rs: np.ndarray       # comoving sound horizon r_s(z) [Mpc] (uncalibrated integral)


def background(cosmo: Cosmo) -> Background | None:
    z = ZGRID
    E2 = cosmo.E2(z)
    if not np.all(np.isfinite(E2)) or np.any(E2 <= 0) or cosmo.omega_de0 <= 0:
        return None
    E = np.sqrt(E2)
    DM = C_KMS / (100 * cosmo.h) * cumtrapz0(1 / E, z)
    zp = 1.0 + z
    Rb = 3 * cosmo.omega_b / (4 * OM_G) / zp
    integ = C_KMS / np.sqrt(3 * (1 + Rb)) / (100 * cosmo.h * E)
    cum = cumtrapz0(integ, z)
    rs = cum[-1] - cum
    return Background(cosmo=cosmo, z=z, E=E, DM=DM, rs=rs)


def _rs_at(bg: Background, zz: float) -> float:
    return float(np.interp(zz, bg.z, bg.rs))


def _dm_at(bg: Background, zz) -> np.ndarray:
    return np.interp(zz, bg.z, bg.DM)


@lru_cache(maxsize=1)
def calibration() -> dict[str, float]:
    """One-time constants that make the simple integrals reproduce published fiducial values.

    CAL_D: r_d(Planck 2018 fiducial) = 147.09 Mpc.   CAL_S: 100 theta*(fiducial) = 1.04110 (both as 2026-11-17).
    CAL_LA: l_A at the Planck 2018 TT,TE,EE+lowE best fit = 301.4707 (Chen+2019 mean), Hu-Sugiyama z*.
    """
    P = PLANCK18
    bg = background(Cosmo(P["h"], P["omega_b"], P["omega_b"] + P["omega_c"]))
    om = P["omega_b"] + P["omega_c"] + OM_NCDM0
    zs, zd = zstar_hu_sugiyama(P["omega_b"], om), zdrag_eisenstein_hu(P["omega_b"], om)
    cal_s = (P["theta100"] / 100.0) * float(_dm_at(bg, zs)) / _rs_at(bg, zs)
    cal_d = P["rd"] / _rs_at(bg, zd)
    T = PLANCK18_TTTEEE
    bg2 = background(Cosmo(T["h"], T["omega_b"], T["omega_b"] + T["omega_c"]))
    om2 = T["omega_b"] + T["omega_c"] + OM_NCDM0
    zs2 = zstar_hu_sugiyama(T["omega_b"], om2)
    la_raw = np.pi * float(_dm_at(bg2, zs2)) / _rs_at(bg2, zs2)
    return {"CAL_S": float(cal_s), "CAL_D": float(cal_d), "CAL_LA": float(CHEN2019_MEAN[1] / la_raw),
            "l_A_uncalibrated_at_TTTEEE_bestfit": float(la_raw)}


def derived(bg: Background) -> dict[str, float]:
    """r_d, theta*, R, l_A for a background (z*, z_d from fitting formulae, constants from ``calibration``)."""
    cal = calibration()
    c = bg.cosmo
    om = c.omega_m_clust
    zs, zd = zstar_hu_sugiyama(c.omega_b, om), zdrag_eisenstein_hu(c.omega_b, om)
    rs_star = _rs_at(bg, zs)
    dm_star = float(_dm_at(bg, zs))
    return {
        "z_star": float(zs), "z_drag": float(zd),
        "rd": cal["CAL_D"] * _rs_at(bg, zd),
        "theta_star": cal["CAL_S"] * rs_star / dm_star,
        "R": float(np.sqrt(om) * 100.0 * dm_star / C_KMS),
        "l_A": cal["CAL_LA"] * np.pi * dm_star / rs_star,
    }


# ---------------------------------------------------------------------------------------------
# data containers and likelihood pieces
# ---------------------------------------------------------------------------------------------
@dataclass
class BAOData:
    z: np.ndarray
    value: np.ndarray
    quantity: list
    cov: np.ndarray
    source: str = ""

    def __post_init__(self):
        self.z = np.asarray(self.z, dtype=float)
        self.value = np.asarray(self.value, dtype=float)
        self.cov = np.asarray(self.cov, dtype=float)
        self.cinv = np.linalg.inv(self.cov)

    @property
    def n(self) -> int:
        return int(self.value.size)

    @property
    def sigma(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov))


@dataclass
class SNData:
    z: np.ndarray        # z_HD
    zhel: np.ndarray
    mb: np.ndarray       # m_b_corr
    cov: np.ndarray
    source: str = ""

    def __post_init__(self):
        self.cinv = np.linalg.inv(np.asarray(self.cov, dtype=float))
        self.cinv_1 = self.cinv.sum(axis=1)
        self.S = float(self.cinv_1.sum())

    @property
    def n(self) -> int:
        return int(self.z.size)


def chi2_full_cov(resid: np.ndarray, cinv: np.ndarray) -> float:
    r = np.asarray(resid, dtype=float)
    return float(r @ cinv @ r)


def bao_predict(z: np.ndarray, quantity: list, DM: np.ndarray, DH: np.ndarray, rd: float) -> np.ndarray:
    """D_M/r_d, D_H/r_d, D_V/r_d with D_V = (z D_M^2 D_H)^(1/3)."""
    DV = (z * DM ** 2 * DH) ** (1.0 / 3.0)
    q = np.asarray(quantity)
    return np.where(q == "DM_over_rs", DM / rd, np.where(q == "DH_over_rs", DH / rd, DV / rd))


def bao_theory(bg: Background, bao: BAOData, rd: float, hrd_scale: float = 1.0) -> np.ndarray:
    DM = _dm_at(bg, bao.z)
    DH = C_KMS / (100 * bg.cosmo.h * np.interp(bao.z, bg.z, bg.E))
    return bao_predict(bao.z, bao.quantity, DM, DH, rd) * hrd_scale


def lcdm_planck_baseline(bao: BAOData) -> tuple[np.ndarray, dict]:
    """B: flat LCDM at the Planck 2018 baseline with the published r_d = 147.09 Mpc (zero fitted parameters)."""
    P = PLANCK18
    bg = background(Cosmo(P["h"], P["omega_b"], P["omega_b"] + P["omega_c"]))
    B = bao_theory(bg, bao, P["rd"])
    om = (P["omega_b"] + P["omega_c"] + OM_NU) / P["h"] ** 2
    return B, {"h": P["h"], "omega_b": P["omega_b"], "omega_c": P["omega_c"], "Omega_m": om,
               "rd_Mpc": P["rd"], "H0_rd_km_s": 100 * P["h"] * P["rd"], "source": P["source"]}


def sn_chi2_marg(bg: Background, sn: SNData) -> float:
    """Pantheon+ chi2 with M_B marginalised analytically (flat prior; constant log term dropped)."""
    dl = (1 + sn.zhel) * np.interp(sn.z, bg.z, bg.DM)
    r = sn.mb - 5 * np.log10(dl)
    b = sn.cinv @ r
    return float(r @ b - b.sum() ** 2 / sn.S)


def sn_chi2_marg_from_mu(mu_model: np.ndarray, sn: SNData) -> float:
    r = sn.mb - np.asarray(mu_model, dtype=float)
    b = sn.cinv @ r
    return float(r @ b - b.sum() ** 2 / sn.S)


def chen2019_chi2(R: float, l_A: float, omega_b: float) -> float:
    d = np.array([R, l_A, omega_b]) - CHEN2019_MEAN
    return float(d @ CHEN2019_INVCOV @ d)


@lru_cache(maxsize=1)
def _desi_theta_cinv() -> np.ndarray:
    return np.linalg.inv(DESI_THETA_COV)


def desi_theta_chi2(theta_star: float, omega_b: float, omega_bc: float) -> float:
    d = np.array([theta_star, omega_b, omega_bc]) - DESI_THETA_MEAN
    return float(d @ _desi_theta_cinv() @ d)


# ---------------------------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelSpec:
    name: str
    family: str                     # LCDM | CPL | SB
    names: tuple                    # extra fitted parameters (beyond the base set)
    bounds: tuple
    starts: tuple
    brake: str = "none"             # none | a3_minus_fitted | a3_minus_fixed | a3_plus_fixed | L2a4_minus_fixed
    q: bool = False
    note: str = ""


MODELS: dict[str, ModelSpec] = {m.name: m for m in [
    ModelSpec("LCDM", "LCDM", (), (), ((),), note="flat LCDM"),
    ModelSpec("CPL w0wa", "CPL", ("w0", "wa"), ((-3, 1), (-5, 3)), ((-0.8, -0.7), (-1.0, 0.0), (-0.5, -1.5)),
              note="reference evolving DE"),
    ModelSpec("SB lid+eta (no direct brake)", "SB", ("F_eta",), ((0, 1),), ((0.1,), (0.3,)),
              note="eta spin-down = friction acting on DE efficiency; direct brake off"),
    ModelSpec("SB lid+eta+brake (fitted, -a^-3)", "SB", ("F_eta", "omega_fr"), ((0, 1), (0, 0.05)),
              ((0.1, 0.0), (0.2, 0.004), (0.3, 0.01)), brake="a3_minus_fitted",
              note="2026-11-17 minimal ledger (ruling candidate A); brake amplitude fitted"),
    ModelSpec("SB lid+Q(R2,p=2.75)+eta+brake (fitted)", "SB", ("F_Q", "F_eta", "omega_fr"), ((0, 1), (0, 1), (0, 0.05)),
              ((0.2, 0.3, 0.0), (0.4, 0.3, 0.002), (0.05, 0.15, 0.004), (0.6, 0.35, 0.001)), brake="a3_minus_fitted", q=True,
              note="2026-11-17 'Full, p = 2.75 fixed' row"),
    ModelSpec("SB lid+eta + Omega_orb=0.02 brake (-L^2 a^-4, ruling 12)", "SB", ("F_eta",), ((0, 1),), ((0.1,), (0.3,)),
              brake="L2a4_minus_fixed", note="fixed envelope-orbit budget, Run 10-11 form"),
    ModelSpec("SB lid+eta + Omega_orb=0.02 brake (+a^-3 dust, Sep-20 corpus)", "SB", ("F_eta",), ((0, 1),), ((0.1,), (0.3,)),
              brake="a3_plus_fixed", note="fixed budget, corpus positive-dust sign; non-clustering"),
    ModelSpec("SB lid+eta + Omega_orb=0.02 brake (-a^-3, 11-17 form)", "SB", ("F_eta",), ((0, 1),), ((0.1,), (0.3,)),
              brake="a3_minus_fixed", note="fixed budget in the 2026-11-17 brake form"),
]}
HEADLINE_SB = "SB lid+eta+brake (fitted, -a^-3)"


def _a3(z):
    return (1.0 + np.asarray(z, dtype=float)) ** 3


def build_cosmo(spec: ModelSpec, h: float, omega_b: float, omega_cb: float, p: dict) -> Cosmo | None:
    """Model background. Fixed-budget brakes use Omega_orb = 0.02, i.e. omega_orb = 0.02 h^2."""
    if spec.family == "LCDM":
        shape = None
    elif spec.family == "CPL":
        shape = cpl_shape(p["w0"], p["wa"])
    else:
        FQ, Fe = p.get("F_Q", 0.0), p.get("F_eta", 0.0)
        if FQ + Fe > 1:
            return None
        shape = ledger_shape(FQ, Fe)
    extra: tuple = ()
    w_orb = OMEGA_ORB_BUDGET * h ** 2
    if spec.brake == "a3_minus_fitted":
        extra = ((-1.0, float(p["omega_fr"]), _a3),)
    elif spec.brake == "a3_minus_fixed":
        extra = ((-1.0, w_orb, _a3),)
    elif spec.brake == "a3_plus_fixed":
        extra = ((+1.0, w_orb, _a3),)
    elif spec.brake == "L2a4_minus_fixed":
        extra = ((-1.0, w_orb, brake_L2a4_shape),)
    return Cosmo(h=h, omega_b=omega_b, omega_cb=omega_cb, de_shape=shape, extra=extra)


@dataclass
class Likelihood:
    """mode='bao': DESI DR2 alone, free (Omega_m, H0 r_d); mode='joint': BAO + SN + CMB, free (h, omega_b, omega_cb)."""
    bao: BAOData
    mode: str = "bao"
    sn: SNData | None = None
    cmb: str = "chen2019"           # chen2019 | desi_theta | none
    h_ref: float = PLANCK18["h"]

    @property
    def base_names(self) -> tuple:
        return ("Omega_m", "H0rd_100") if self.mode == "bao" else ("h", "omega_b", "omega_cb")

    @property
    def base_start(self) -> list:
        return [0.30, 0.6736 * 147.09] if self.mode == "bao" else [0.68, 0.02236, 0.1420]

    @property
    def n_data(self) -> int:
        n = self.bao.n
        if self.mode == "joint":
            n += (self.sn.n if self.sn is not None else 0) + (3 if self.cmb != "none" else 0)
        return n

    def cosmo_for(self, spec: ModelSpec, x) -> tuple[Cosmo | None, dict, float | None]:
        p = dict(zip(spec.names, x[len(self.base_names):]))
        if self.mode == "bao":
            Om, hrd = float(x[0]), float(x[1])
            h = self.h_ref
            ocb = Om * h ** 2 - OM_NCDM0
            # dimensionless brake amplitude in BAO mode: omega_fr carries Omega_fr h_ref^2
            cosmo = build_cosmo(spec, h, 0.02237, ocb, p)
            return cosmo, p, hrd
        h, ob, ocb = (float(v) for v in x[:3])
        return build_cosmo(spec, h, ob, ocb, p), p, None

    def evaluate(self, spec: ModelSpec, x) -> tuple[float, dict]:
        for v, (lo, hi) in zip(x[len(self.base_names):], spec.bounds):
            if not lo <= v <= hi:
                return 1e12, {}
        if self.mode == "bao" and not (0.05 < x[0] < 0.7 and 50 < x[1] < 150):
            return 1e12, {}
        if self.mode == "joint" and not (0.4 < x[0] < 1.0 and 0.005 < x[1] < 0.05 and 0.05 < x[2] < 0.3):
            return 1e12, {}
        cosmo, p, hrd = self.cosmo_for(spec, x)
        if cosmo is None:
            return 1e12, {}
        bg = background(cosmo)
        if bg is None:
            return 1e12, {}
        parts: dict[str, float] = {}
        if self.mode == "bao":
            # D/r_d = (c / (H0 r_d)) * dimensionless distance: rescale a unit-r_d prediction
            pred = bao_theory(bg, self.bao, rd=1.0) * (100 * cosmo.h) / (100 * hrd)
            parts["bao"] = chi2_full_cov(pred - self.bao.value, self.bao.cinv)
            parts["pred"] = pred
            return parts["bao"], parts
        der = derived(bg)
        pred = bao_theory(bg, self.bao, der["rd"])
        parts["bao"] = chi2_full_cov(pred - self.bao.value, self.bao.cinv)
        parts["sn"] = sn_chi2_marg(bg, self.sn) if self.sn is not None else 0.0
        if self.cmb == "chen2019":
            parts["cmb"] = chen2019_chi2(der["R"], der["l_A"], cosmo.omega_b)
        elif self.cmb == "desi_theta":
            parts["cmb"] = desi_theta_chi2(der["theta_star"], cosmo.omega_b, cosmo.omega_cb)
        else:
            parts["cmb"] = 0.0
        parts.update({k: der[k] for k in ("rd", "R", "l_A", "theta_star", "z_star", "z_drag")})
        parts["pred"] = pred
        return parts["bao"] + parts["sn"] + parts["cmb"], parts


def fit_model(lk: Likelihood, spec: ModelSpec, x0_base: list | None = None, maxfev: int = 20000):
    from scipy.optimize import minimize

    base = list(x0_base) if x0_base is not None else lk.base_start
    best = None
    for st in spec.starts:
        x0 = base + list(st)
        f = lambda q: lk.evaluate(spec, q)[0]  # noqa: E731
        r = minimize(f, x0, method="Nelder-Mead",
                     options=dict(xatol=1e-8, fatol=1e-7, maxiter=maxfev, maxfev=maxfev, adaptive=True))
        r = minimize(f, r.x, method="Nelder-Mead",
                     options=dict(xatol=1e-9, fatol=1e-8, maxiter=maxfev, maxfev=maxfev, adaptive=True))
        if best is None or r.fun < best.fun:
            best = r
    return best


# ---------------------------------------------------------------------------------------------
# diagnostics: growth / S8 proxy, CPL projection
# ---------------------------------------------------------------------------------------------
def growth_D0(cosmo: Cosmo) -> float:
    """Linear growth D(a=1) with D = a deep in matter era; only clustering matter sources growth."""
    from scipy.integrate import solve_ivp

    h, ocl = cosmo.h, cosmo.omega_m_clust

    def rr(l, y):
        a = np.exp(l)
        z = 1 / a - 1
        de = 1e-4
        dlnE = (np.log(cosmo.E(1 / (a * np.exp(de)) - 1)) - np.log(cosmo.E(1 / (a * np.exp(-de)) - 1))) / (2 * de)
        om_a = ocl * a ** -3 / h ** 2 / cosmo.E(z) ** 2
        return [y[1], -(2 + dlnE) * y[1] + 1.5 * om_a * y[0]]

    a0 = 1e-2
    s = solve_ivp(rr, [np.log(a0), 0], [a0, a0], rtol=1e-8, atol=1e-12)
    return float(s.y[0, -1])


def cpl_project(cosmo: Cosmo, omega_m_fit: float) -> tuple[float, float]:
    """Fit (h, w0, wa) CPL to the model's H(z) and D_M(z) for 0.02 < z < 2.4 at fixed omega_m."""
    from scipy.optimize import minimize

    zz = np.linspace(0.02, 2.4, 120)
    zf = np.linspace(0.0, 2.4, 2401)
    Hm = cosmo.E(zz) * cosmo.h
    Dm = cumtrapz0(1 / cosmo.E(zf), zf) / cosmo.h

    def res(q):
        h2, w0, wa = q
        a = 1 / (1 + zf)
        ol = h2 ** 2 - omega_m_fit - OM_R
        E2 = (omega_m_fit * (1 + zf) ** 3 + OM_R * (1 + zf) ** 4 + ol * a ** (-3 * (1 + w0 + wa)) * np.exp(-3 * wa * (1 - a))) / h2 ** 2
        if np.any(E2 <= 0):
            return 1e9
        Ec = np.sqrt(E2)
        Dc = cumtrapz0(1 / Ec, zf) / h2
        return (np.sum((np.interp(zz, zf, Ec) * h2 / Hm - 1) ** 2)
                + np.sum((np.interp(zz, zf, Dc) / np.interp(zz, zf, Dm) - 1) ** 2))

    q = minimize(res, [cosmo.h, -1.0, 0.0], method="Nelder-Mead",
                 options=dict(xatol=1e-10, fatol=1e-15, maxiter=40000)).x
    return float(q[1]), float(q[2])


def w_eff(shape: Callable, zz) -> list[float]:
    zz = np.asarray(zz, dtype=float)
    d = 1e-3
    r1, r0 = shape(zz + d), shape(np.maximum(zz - d, 0))
    x1, x0 = np.log(1 + zz + d), np.log(1 + np.maximum(zz - d, 0))
    return (-1 + (np.log(r1) - np.log(r0)) / (3 * (x1 - x0))).tolist()


# ---------------------------------------------------------------------------------------------
# model comparison driver
# ---------------------------------------------------------------------------------------------
def _ic(chi2: float, k: int, n: int) -> tuple[float, float]:
    return chi2 + 2 * k, chi2 + k * np.log(n)


def summarize_fit(lk: Likelihood, spec: ModelSpec, res, ref: dict | None) -> dict[str, Any]:
    from scipy.stats import chi2 as chi2_dist, norm

    chi2, parts = lk.evaluate(spec, res.x)
    cosmo, p, hrd = lk.cosmo_for(spec, res.x)
    k_base = len(lk.base_names)
    k_extra = len(spec.names)
    k_tot = k_base + k_extra
    aic, bic = _ic(chi2, k_tot, lk.n_data)
    out: dict[str, Any] = {
        "model": spec.name, "family": spec.family, "note": spec.note, "brake_form": spec.brake,
        "fitted_parameters": list(lk.base_names) + list(spec.names), "k_total": k_tot, "k_extra_vs_LCDM": k_extra,
        "params": {**dict(zip(lk.base_names, map(float, res.x[:k_base]))), **{k: float(v) for k, v in p.items()}},
        "chi2": float(chi2), "chi2_bao": float(parts["bao"]), "AIC": float(aic), "BIC": float(bic),
        "pred_bao": [float(v) for v in parts["pred"]],
    }
    if spec.brake.endswith("_fixed"):
        out["fixed_canon_inputs"] = {"Omega_orb": OMEGA_ORB_BUDGET, "Omega_orb_range": list(OMEGA_ORB_RANGE),
                                     "z_coll": Z_COLL}
    if spec.family == "SB":
        out.setdefault("fixed_canon_inputs", {})["z_coll"] = Z_COLL
        if spec.q:
            out["fixed_canon_inputs"]["Q_p"] = Q_P_FIXED
    if lk.mode == "bao":
        out["Omega_m"] = float(res.x[0])
        out["H0rd_km_s"] = float(100 * res.x[1])
        out["H0_note"] = "DESI BAO alone fixes only H0*r_d; H0 needs r_d from the CMB or BBN."
    else:
        out.update({"H0": 100 * cosmo.h, "omega_b": cosmo.omega_b, "omega_cb": cosmo.omega_cb,
                    "Omega_m_clust": cosmo.omega_m_clust / cosmo.h ** 2,
                    "Omega_m_bg": (cosmo.omega_m_clust + sum(s * w for s, w, sh in cosmo.extra if sh is _a3)) / cosmo.h ** 2,
                    "Omega_DE": cosmo.omega_de0 / cosmo.h ** 2,
                    "chi2_sn": float(parts["sn"]), "chi2_cmb": float(parts["cmb"]), "rd_Mpc": float(parts["rd"]),
                    "R": float(parts["R"]), "l_A": float(parts["l_A"]), "theta100": 100 * float(parts["theta_star"])})
        out["H0_tension_SH0ES_sigma"] = float((SH0ES_H0[0] - out["H0"]) / SH0ES_H0[1])
    if spec.family != "LCDM":
        shape = cosmo.de_shape
        out["w_eff_DE"] = dict(zip(["0", "0.5", "1", "2"], w_eff(shape, [0.0, 0.5, 1.0, 2.0])))
    if spec.family == "SB":
        brake_dm = sum(s * w for s, w, sh in cosmo.extra if sh is _a3)
        w0d, wad = cpl_project(cosmo, cosmo.omega_m_clust)                      # brake booked in DE (DESI+CMB view)
        w0m, wam = cpl_project(cosmo, cosmo.omega_m_clust + brake_dm)          # brake booked as matter
        out["CPL_projection_brake_in_DE"] = {"w0": w0d, "wa": wad}
        out["CPL_projection_brake_as_matter"] = {"w0": w0m, "wa": wam}
        out["brake"] = {"form": spec.brake,
                        "omega_today": float(sum(w for _, w, _ in cosmo.extra)),
                        "Omega_today": float(sum(w for _, w, _ in cosmo.extra)) / cosmo.h ** 2,
                        "sign": [s for s, _, _ in cosmo.extra]}
    out["D0_growth"] = growth_D0(cosmo)
    if ref is not None:
        d = chi2 - ref["chi2"]
        out["dchi2_vs_LCDM"] = float(d)
        out["dAIC_vs_LCDM"] = float(aic - ref["AIC"])
        out["dBIC_vs_LCDM"] = float(bic - ref["BIC"])
        if k_extra > 0:
            pv = float(chi2_dist.sf(max(-d, 0.0), k_extra))
            out["p_value_vs_LCDM"] = pv
            out["sigma_equiv_vs_LCDM"] = float(norm.isf(pv / 2)) if pv < 1 else 0.0
        out["S8_ratio_vs_LCDM"] = float(out["D0_growth"] / ref["D0_growth"]
                                        * np.sqrt(cosmo.omega_m_clust / cosmo.h ** 2 / ref["_Om_clust"]))
        if lk.mode == "joint":
            out["dH0_vs_LCDM"] = float(out["H0"] - ref["H0"])
    out["_Om_clust"] = cosmo.omega_m_clust / cosmo.h ** 2
    return out


def compare_models(lk: Likelihood, names: list[str] | None = None, log: Callable[[str], None] | None = None) -> dict[str, Any]:
    names = names or list(MODELS)
    rows: list[dict] = []
    ref = None
    lcdm_x = None
    for name in ["LCDM"] + [n for n in names if n != "LCDM"]:
        spec = MODELS[name]
        base = None if lcdm_x is None else list(lcdm_x[:len(lk.base_names)])
        res = fit_model(lk, spec, base)
        row = summarize_fit(lk, spec, res, ref)
        if name == "LCDM":
            ref, lcdm_x = row, res.x
        rows.append(row)
        if log:
            msg = f"{name}: chi2={row['chi2']:.2f}"
            if "dchi2_vs_LCDM" in row:
                msg += f" dchi2={row['dchi2_vs_LCDM']:+.2f} dAIC={row['dAIC_vs_LCDM']:+.2f} dBIC={row['dBIC_vs_LCDM']:+.2f}"
            log(msg)
    for r in rows:
        r.pop("_Om_clust", None)
    return {"mode": lk.mode, "cmb_prior": lk.cmb if lk.mode == "joint" else None, "n_data": lk.n_data,
            "n_bao": lk.bao.n, "n_sn": lk.sn.n if (lk.sn is not None and lk.mode == "joint") else 0,
            "n_cmb": 3 if (lk.mode == "joint" and lk.cmb != "none") else 0, "models": rows}


# ---------------------------------------------------------------------------------------------
# file parsers (offline)
# ---------------------------------------------------------------------------------------------
def parse_bao_mean(path: Path) -> tuple[np.ndarray, np.ndarray, list]:
    z, v, q = [], [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        z.append(float(parts[0]))
        v.append(float(parts[1]))
        q.append(parts[2])
    return np.array(z), np.array(v), q


def parse_bao_cov(path: Path) -> np.ndarray:
    return np.loadtxt(path, ndmin=2)


def load_bao(mean_path: Path, cov_path: Path) -> BAOData:
    z, v, q = parse_bao_mean(mean_path)
    cov = parse_bao_cov(cov_path)
    if cov.shape != (v.size, v.size):
        raise ValueError(f"DESI covariance {cov.shape} does not match {v.size} points")
    return BAOData(z=z, value=v, quantity=q, cov=cov, source=str(mean_path))


def load_pantheon(dat_path: Path, cov_path: Path, zmin: float = 0.01) -> SNData:
    """Pantheon+SH0ES.dat + STAT+SYS covariance (first line N, then N*N values). Keeps z_HD > zmin."""
    import pandas as pd

    frame = pd.read_csv(dat_path, sep=r"\s+")
    raw = np.loadtxt(cov_path)
    n = int(raw[0])
    cov = raw[1:].reshape(n, n)
    if n != len(frame):
        raise ValueError(f"Pantheon+ covariance N={n} but table has {len(frame)} rows")
    keep = frame["zHD"].to_numpy() > zmin
    return SNData(z=frame["zHD"].to_numpy()[keep], zhel=frame["zHEL"].to_numpy()[keep],
                  mb=frame["m_b_corr"].to_numpy()[keep], cov=cov[np.ix_(keep, keep)],
                  source=f"{Path(dat_path).name} (z_HD > {zmin})")
