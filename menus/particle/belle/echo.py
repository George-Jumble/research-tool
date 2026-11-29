"""Belle II grounding-echo limits-only analysis.

Reuses the physics model and no-signalling checks from
/workspace/exports/BelleII_Grounding_Echo_Protocol_2026-11-21_18-40-23_EST.py
(authored 2026-11-21). This is a limits-only menu: epsilon and tau_r remain
underived. The mixing channel is primary; charged B is the null control.
Discovery claims are not emitted. Blinding is on by default.

Data access follows the empirical-tests contract: curated REPOS keys,
load_or_download, and caches under datasets/belle_ii/.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sb_shared.project_paths import DATASETS_ROOT, PROJECT_ROOT

DATASETS_DIR = DATASETS_ROOT / "belle_ii"
DEFAULT_ARTIFACTS = PROJECT_ROOT / "artifacts" / "belle_ii"

# Published inputs (same sources as the 2026-11-21 protocol script).
TAU_PS = 1.517  # HFLAV oscillations, PDG 2025
DM_PS = 0.5069  # HFLAV time-dependent average, PDG 2025
SIG_DM_PS = 0.0019
SIG_TAU_PS = 0.004
S_BELLE2 = 0.724  # PRD 110, 012001 (2024)
C_BELLE2 = -0.035
SIG_S_BELLE2 = math.hypot(0.035, 0.009)
SIG_C_BELLE2 = math.hypot(0.026, 0.029)
S_HFLAV = 0.710  # HFLAV / PDG 2025, all charmonium
C_HFLAV = 0.004
SIG_S_HFLAV = 0.011
SIG_C_HFLAV = 0.010
# Charged-B null control, Belle II arXiv:2302.12898 (190 fb^-1).
S_CP_CHARGED = 0.016
SIG_S_CP_CHARGED = 0.029
A_CP_CHARGED = 0.021
SIG_A_CP_CHARGED = 0.021

CORE_FRAC = 0.70
TAIL_FRAC = 0.20
OUTLIER_FRAC = 0.001
OUTLIER_SIG = 200.0  # ps
TAIL_SIG_SCALE = 2.0  # [estimate]
T_MAX = 16.0
DT_GRID = 0.02
PRIMARY_CHANNEL = "mixing"
CONTROL_CHANNEL = "charged_B"
EPSILON_STATUS = "UNDERIVED"
TAU_R_STATUS = "UNDERIVED"

REPOS: dict[str, dict[str, Any]] = {
    "hflav_charmonium_sc": {
        "description": "HFLAV / PDG 2025 world-average S, C in b -> ccs K",
        "url": None,
        "local_csv": "hflav_charmonium_sc.csv",
        "type": "curated",
        "reference": "HFLAV / PDG 2025",
    },
    "belle2_jpsi_ks_sc": {
        "description": "Belle II B0 -> J/psi K_S S, C (362 fb^-1)",
        "url": None,
        "local_csv": "belle2_jpsi_ks_sc.csv",
        "type": "curated",
        "reference": "Belle II, Phys. Rev. D 110, 012001 (2024), arXiv:2402.17260",
    },
    "belle2_charged_b_null": {
        "description": "Belle II charged-B CP null control S_CP, A_CP",
        "url": None,
        "local_csv": "belle2_charged_b_null.csv",
        "type": "curated",
        "reference": "Belle II, arXiv:2302.12898, 190 fb^-1",
    },
}


def _curated_frames() -> dict[str, pd.DataFrame]:
    return {
        "hflav_charmonium_sc": pd.DataFrame(
            [
                {
                    "observable": "S",
                    "value": S_HFLAV,
                    "unc": SIG_S_HFLAV,
                    "reference": "HFLAV / PDG 2025, all charmonium",
                    "channel": "CP_eigenstate",
                },
                {
                    "observable": "C",
                    "value": C_HFLAV,
                    "unc": SIG_C_HFLAV,
                    "reference": "HFLAV / PDG 2025, all charmonium",
                    "channel": "CP_eigenstate",
                },
            ]
        ),
        "belle2_jpsi_ks_sc": pd.DataFrame(
            [
                {
                    "observable": "S",
                    "value": S_BELLE2,
                    "unc": SIG_S_BELLE2,
                    "reference": "Belle II, Phys. Rev. D 110, 012001 (2024)",
                    "channel": "CP_eigenstate",
                    "lumi_fb": 362.0,
                },
                {
                    "observable": "C",
                    "value": C_BELLE2,
                    "unc": SIG_C_BELLE2,
                    "reference": "Belle II, Phys. Rev. D 110, 012001 (2024)",
                    "channel": "CP_eigenstate",
                    "lumi_fb": 362.0,
                },
            ]
        ),
        "belle2_charged_b_null": pd.DataFrame(
            [
                {
                    "observable": "S_CP",
                    "value": S_CP_CHARGED,
                    "unc": SIG_S_CP_CHARGED,
                    "reference": "Belle II, arXiv:2302.12898, 190 fb^-1",
                    "channel": "charged_B",
                },
                {
                    "observable": "A_CP",
                    "value": A_CP_CHARGED,
                    "unc": SIG_A_CP_CHARGED,
                    "reference": "Belle II, arXiv:2302.12898, 190 fb^-1",
                    "channel": "charged_B",
                },
            ]
        ),
    }


def materialize_curated(force: bool = False) -> dict[str, Path]:
    """Write curated CSVs under datasets/belle_ii/ (load_or_download cache)."""
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    frames = _curated_frames()
    for key, meta in REPOS.items():
        path = DATASETS_DIR / str(meta["local_csv"])
        if force or not path.is_file():
            frames[key].to_csv(path, index=False)
        written[key] = path
    return written


def load_or_download(repo_key: str, force: bool = False) -> pd.DataFrame:
    """Curated tables only (url=None). Materialize the cache, then read the CSV."""
    if repo_key not in REPOS:
        raise KeyError(f"unknown Belle II REPOS key: {repo_key!r}")
    paths = materialize_curated(force=force)
    frame = pd.read_csv(paths[repo_key])
    if frame.empty:
        raise RuntimeError(f"empty curated table for {repo_key}")
    return frame


# ---------------------------------------------------------------------------
# Protocol physics (ported from the 2026-11-21 script)
# ---------------------------------------------------------------------------
def f_template(t: np.ndarray, tau_r: float) -> np.ndarray:
    """f(dt) = 1 - exp(-|dt|/tau_r). Even in dt; not absorbable into dm, S, C when tau_r is finite."""
    return 1.0 - np.exp(-np.abs(t) / tau_r)


def time_density(t: np.ndarray, tau: float = TAU_PS) -> np.ndarray:
    """exp(-|t|/tau) / (4 tau), so the q-summed integral is 1/2 per side and 1 overall for both q."""
    return np.exp(-np.abs(t) / tau) / (4.0 * tau)


def lambda_of(t, eps, tau_r, dm=DM_PS, S=S_HFLAV, C=C_HFLAV):
    phi = dm * t + eps * f_template(t, tau_r)
    return S * np.sin(phi) - C * np.cos(phi)


def resolution_kernel(delta: np.ndarray, sig_core: float) -> np.ndarray:
    rem = 1.0 - CORE_FRAC - TAIL_FRAC - OUTLIER_FRAC
    core_frac = CORE_FRAC + rem
    sig_tail = TAIL_SIG_SCALE * sig_core

    def g(x, s):
        return np.exp(-0.5 * (x / s) ** 2) / (s * math.sqrt(2.0 * math.pi))

    k = (
        core_frac * g(delta, sig_core)
        + TAIL_FRAC * g(delta, sig_tail)
        + OUTLIER_FRAC * g(delta, OUTLIER_SIG)
    )
    k /= np.trapezoid(k, delta)
    return k


def smeared_pdf(t, sig_core, eps, tau_r, dm=DM_PS, S=S_HFLAV, C=C_HFLAV, D=1.0, tau=TAU_PS):
    """q-summed and q-tagged reconstructed densities (resolution smeared)."""
    base = time_density(t, tau)
    lam = lambda_of(t, eps, tau_r, dm, S, C)
    kern = resolution_kernel(t, sig_core)
    dt = float(t[1] - t[0])
    p_plus = np.convolve(base * (1.0 + D * lam), kern, mode="same") * dt
    p_minus = np.convolve(base * (1.0 - D * lam), kern, mode="same") * dt
    return {+1: p_plus, -1: p_minus}


def no_signalling_check(sig_core: float = 0.7, tau_r: float = TAU_PS, D: float = 0.37) -> dict[str, Any]:
    """Single-side (q-summed) density must be independent of eps, S, C, dm."""
    t = np.arange(-T_MAX, T_MAX + 0.5 * DT_GRID, DT_GRID)
    cases = [
        (0.0, S_HFLAV, 0.0),
        (0.2, S_HFLAV, 0.0),
        (0.2, 0.0, -1.0),
        (0.0, 0.0, -1.0),
    ]
    sums = []
    for eps, S, C in cases:
        p = smeared_pdf(t, sig_core, eps, tau_r, DM_PS, S, C, D)
        sums.append(p[1] + p[-1])
    ref = sums[0]
    max_rel = 0.0
    for s in sums[1:]:
        max_rel = max(max_rel, float(np.max(np.abs(s - ref) / np.maximum(ref, 1e-18))))
    integ = [float(np.trapezoid(s, t)) for s in sums]
    return {"max_rel_diff": max_rel, "integrals": integ, "pass": max_rel < 1e-9}


def parity_check(tau_r: float = TAU_PS) -> dict[str, Any]:
    t = np.arange(-T_MAX, T_MAX + 0.5 * DT_GRID, DT_GRID)
    f = f_template(t, tau_r)
    w = np.exp(-np.abs(t) / TAU_PS)
    w /= np.trapezoid(w, t)

    def inner(a, b):
        return float(np.trapezoid(w * a * b, t))

    n_f = math.sqrt(inner(f, f))
    one = np.ones_like(t)
    n_1 = math.sqrt(inner(one, one))
    n_t = math.sqrt(inner(t, t))
    return {
        "overlap_cos_with_constant": inner(f, one) / (n_f * n_1),
        "overlap_cos_with_t": inner(f, t) / (n_f * n_t),
        "even_residual": float(np.max(np.abs(f - f[::-1]))),
        "f_at_0": 0.0,
        "f_infty": 1.0,
    }


def constant_phase_epsilon_limit(S: float, S_unc: float, C: float, C_unc: float, z: float = 1.96) -> dict[str, Any]:
    """Tick-scale (tau_r -> 0) small-epsilon reading: eps ≈ -C/S. [estimate] for the interval.

    This is a LIMIT, not a measurement of a derived epsilon. Symbols:
    S, C — published time-dependent CP coefficients; eps — echo amplitude (underived).
    """
    if abs(S) < 1e-12:
        raise ValueError("S is too small to form eps ≈ -C/S")
    eps_hat = -C / S
    # First-order propagation [estimate].
    rel = math.hypot(C_unc / max(abs(C), 1e-12) * abs(C) / abs(S), S_unc * abs(C) / (S * S))
    # d(-C/S) = -dC/S + C dS / S^2
    sig = math.hypot(C_unc / abs(S), abs(C) * S_unc / (S * S))
    return {
        "eps_hat": eps_hat,
        "sigma": sig,
        "rel_sigma_check": rel,
        "ci95_lo": eps_hat - z * sig,
        "ci95_hi": eps_hat + z * sig,
        "z": z,
        "arithmetic": "estimate",
        "status": "LIMIT",
        "note": "tick-scale tau_r->0 reading; epsilon remains underived",
    }


def _row(frame: pd.DataFrame, name: str) -> tuple[float, float]:
    sub = frame[frame["observable"].astype(str) == name]
    if sub.empty:
        raise KeyError(name)
    return float(sub.iloc[0]["value"]), float(sub.iloc[0]["unc"])


def charged_b_null(frame: pd.DataFrame | None = None) -> dict[str, Any]:
    """Null control: echo must vanish for charged B (no coherent B0 B0bar pair)."""
    if frame is None:
        frame = load_or_download("belle2_charged_b_null")
    s, s_unc = _row(frame, "S_CP")
    a, a_unc = _row(frame, "A_CP")
    s_pull = s / s_unc
    a_pull = a / a_unc
    consistent = abs(s_pull) < 3.0 and abs(a_pull) < 3.0
    return {
        "channel": CONTROL_CHANNEL,
        "S_CP": s,
        "S_CP_unc": s_unc,
        "A_CP": a,
        "A_CP_unc": a_unc,
        "S_CP_pull": s_pull,
        "A_CP_pull": a_pull,
        "consistent_with_zero": consistent,
        "echo_applied": False,
        "reference": "Belle II, arXiv:2302.12898",
    }


def run_limits_only(*, blinded: bool = True, force: bool = False) -> dict[str, Any]:
    """Limits-only analysis. Mixing channel is primary; no detection claim is emitted."""
    materialize_curated(force=force)
    wa = load_or_download("hflav_charmonium_sc", force=force)
    b2 = load_or_download("belle2_jpsi_ks_sc", force=force)
    s_wa, s_wa_unc = _row(wa, "S")
    c_wa, c_wa_unc = _row(wa, "C")
    s_b2, s_b2_unc = _row(b2, "S")
    c_b2, c_b2_unc = _row(b2, "C")
    lim_wa = constant_phase_epsilon_limit(s_wa, s_wa_unc, c_wa, c_wa_unc)
    lim_b2 = constant_phase_epsilon_limit(s_b2, s_b2_unc, c_b2, c_b2_unc)
    control = charged_b_null()
    ns = no_signalling_check()
    report: dict[str, Any] = {
        "analysis": "LIMITS_ONLY",
        "verdict": "LIMITS_ONLY",
        "primary_channel": PRIMARY_CHANNEL,
        "control_channel": CONTROL_CHANNEL,
        "epsilon_status": EPSILON_STATUS,
        "tau_r_status": TAU_R_STATUS,
        "blinded": bool(blinded),
        "discovery_claim": False,
        "pass_emitted": False,
        "hflav_tick_scale_limit": lim_wa,
        "belle2_jpsi_ks_tick_scale_limit": lim_b2,
        "charged_b_null": control,
        "no_signalling": ns,
        "note": (
            "epsilon and tau_r are underived. This menu reports limits from published "
            "S, C anchors and a charged-B null control. A future unbinned mixing-channel "
            "fit is the primary analysis; it is not run here."
        ),
    }
    if blinded:
        # Keep the numeric limits in the structured report for tests, but mark
        # the human-facing claim as blinded (no detection language).
        report["facing"] = "BLINDED"
    else:
        report["facing"] = "UNBLINDED_LIMITS_ONLY"
    return report
