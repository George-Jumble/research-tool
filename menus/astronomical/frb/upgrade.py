"""
FRB_DM upgraded analysis (2026-11-27): continuous L_void across void maps + Macquart+2020 / James+2022-style
likelihood with a void-path term, conflict sensitivity and the angular-momentum friction check.

Model (per burst i):
    DM_exc,i = <DM_cosmic>(z_i) * Delta + DM_MW,halo,i + DM_host,i / (1 + z_i) + beta_v * L_void,i
    Delta ~ p(Delta | sigma = F / sqrt(z_i))  (Macquart+2020 eq. 4, alpha = beta = 3, <Delta> = 1)
    DM_host ~ LogNormal(mu_host, sigma_host)  (rest frame)
    DM_MW,halo ~ Normal(halo_i, sqrt(15^2 + (0.2 DM_ISM,i)^2))  (halo_i: per-burst YT2020 where published, else 50)
beta_v is the extra DM per comoving Mpc of void path beyond the cosmic mean (beta_v < 0 means voids are
electron-poor). Only spectroscopic host redshifts enter; z < 0.01 is excluded (the Macquart PDF is not a
model of peculiar-velocity / Local Group distances).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from menus.astronomical.frb import likelihood as lk
from menus.astronomical.frb.catalog import VOID_CATALOG_H
from menus.astronomical.frb.voidpath import sightline_void_lengths

Z_MIN_FIT = 0.01
FRICTION_BRAKE = 0.02  # Omega_orb added to E^2(z) (friction check, [estimate] scale)
CROSS_THRESHOLD = 0.5  # a sightline "crosses" a catalog when >= half its realizations give L > 0


def crossing_summary(pl, names: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cat, lens in pl.per_catalog_hmpc.items():
        cross = pl.cross_fraction[cat] >= CROSS_THRESHOLD
        out[cat] = {
            "n_in_footprint": int(np.sum(pl.in_footprint[cat])),
            "n_crossing": int(np.sum(cross)),
            "mean_L_void_mpc_crossing": float(np.mean(lens[cross]) / VOID_CATALOG_H) if cross.any() else 0.0,
            "max_L_void_mpc": float(np.max(lens) / VOID_CATALOG_H) if lens.size else 0.0,
        }
    comb = pl.cross_fraction["combined"] >= CROSS_THRESHOLD
    out["combined"] = {
        "n_crossing": int(np.sum(comb)),
        "n_crossing_survey_maps": int(np.sum(np.any([pl.per_catalog_hmpc[c] > 0 for c in pl.per_catalog_hmpc
                                                     if c != "2mpp_vide"], axis=0)))
        if any(c != "2mpp_vide" for c in pl.per_catalog_hmpc) else 0,
        "mean_L_void_mpc_crossing": float(np.mean(pl.l_void_hmpc[comb]) / VOID_CATALOG_H) if comb.any() else 0.0,
        "median_L_void_mpc_all": float(np.median(pl.l_void_hmpc) / VOID_CATALOG_H),
    }
    return out


def _data(frame: pd.DataFrame, l_mpc: np.ndarray, brake: float = 0.0) -> lk.DMData:
    halo = pd.to_numeric(frame.get("dm_halo", pd.Series(np.nan, index=frame.index)), errors="coerce")
    halo = halo.fillna(lk.HALO_DEFAULT).to_numpy(float)
    return lk.make_data(frame["DM"].to_numpy(float), frame["z_host"].to_numpy(float), halo, l_mpc,
                        frame["name"].astype(str).tolist(), brake=brake, dm_ism=frame["dm_mw_ism"].to_numpy(float))


def fit_pair(frame: pd.DataFrame, l_mpc: np.ndarray, *, brake: float = 0.0, profile: bool = False) -> dict[str, Any]:
    data = _data(frame, l_mpc, brake)
    null = lk.fit(data, beta_free=False)
    free = lk.fit(data, start={k: null[k] for k in ("mu_host", "sigma_host", "F")})
    sig = lk.beta_significance(free, null)
    out = {"n": int(data.z.size), "null": null, "free": free, "significance": sig}
    if profile:
        grid = free["beta_v"] + np.linspace(-0.4, 0.4, 17)
        prof = lk.profile_beta(data, free, grid)
        g, d = np.asarray(prof["grid"]), np.asarray(prof["delta_nll"])
        a, b, _c = np.polyfit(g - free["beta_v"], d, 2)
        prof["beta_sigma_curvature"] = float(1.0 / np.sqrt(2.0 * a)) if a > 0 else float("nan")
        prof["ci68_interp"] = _interp_ci(g, d)
        out["profile"] = prof
    return out, data


def _interp_ci(g: np.ndarray, d: np.ndarray, level: float = 0.5) -> list[float]:
    j = int(np.argmin(d))
    lo = hi = float("nan")
    for k in range(j, 0, -1):
        if d[k - 1] > level >= d[k]:
            lo = float(np.interp(level, [d[k], d[k - 1]], [g[k], g[k - 1]]))
            break
    for k in range(j, g.size - 1):
        if d[k + 1] > level >= d[k]:
            hi = float(np.interp(level, [d[k], d[k + 1]], [g[k], g[k + 1]]))
            break
    return [lo, hi]


def gaussian_baseline_gof(r: np.ndarray, sigma: np.ndarray) -> dict[str, Any]:
    zs = r / sigma
    return {
        "model": "Gaussian 855 z + 50, sigma = macquart_sigma (pre-upgrade convention)",
        "chi2_per_N": float(np.mean(zs**2)),
        "mean_resid": float(np.mean(r)),
        "median_resid": float(np.median(r)),
        "ks_uniform_p": float(stats.kstest(stats.norm.cdf(zs), "uniform").pvalue),
        "frac_outside_95": float(np.mean(np.abs(zs) > 1.96)),
    }


def path_table(labels: np.ndarray, r_old: np.ndarray, r_new: np.ndarray, zsc: np.ndarray) -> dict[str, Any]:
    out = {}
    for lab in np.unique(labels):
        m = labels == lab
        out[str(lab)] = {
            "n": int(m.sum()),
            "before_mean_resid": float(np.mean(r_old[m])),
            "before_median_resid": float(np.median(r_old[m])),
            "after_median_resid_vs_predictive_median": float(np.median(r_new[m])),
            "after_mean_pit_z": float(np.mean(zsc[m])),
            "after_pit_z_sem": float(np.std(zsc[m], ddof=1) / np.sqrt(m.sum())) if m.sum() > 1 else None,
        }
    return out


def run_upgrade(frame: pd.DataFrame, void_sets: list, labels: np.ndarray, r_old: np.ndarray,
                sigma_old: np.ndarray, *, sensitivity_frame: pd.DataFrame | None = None,
                friction: bool = True, profile: bool = True) -> dict[str, Any]:
    """``frame`` = analysed sample (load_localized_frb_catalog output); returns a JSON-safe dict."""
    rep: dict[str, Any] = {}
    pl = sightline_void_lengths(frame["ra"].to_numpy(), frame["dec"].to_numpy(), frame["z_host"].to_numpy(),
                                void_sets)
    names = frame["name"].astype(str).tolist()
    rep["void_maps"] = [s.name for s in void_sets]
    rep["crossings"] = crossing_summary(pl, names)
    l_mpc = pl.l_void_mpc()
    fit_m = frame["z_host"].to_numpy(float) >= Z_MIN_FIT
    rep["n_fit"] = int(fit_m.sum())
    rep["n_excluded_z_lt_0p01"] = int((~fit_m).sum())
    rep["excluded_z_lt_0p01"] = [n for n, k in zip(names, fit_m) if not k]
    fr = frame[fit_m].reset_index(drop=True)
    res, data = fit_pair(fr, l_mpc[fit_m], profile=profile)
    rep["fit"] = res
    gof_free = lk.goodness_of_fit(data, res["free"])
    gof_null = lk.goodness_of_fit(data, res["null"])
    rep["gof_before"] = gaussian_baseline_gof(r_old[fit_m], sigma_old[fit_m])
    rep["gof_after_null"] = {k: v for k, v in gof_null.items() if not isinstance(v, list)}
    rep["gof_after_free"] = {k: v for k, v in gof_free.items() if not isinstance(v, list)}
    zsc = np.asarray(gof_free["z_scores"])
    rnew = np.asarray(gof_free["resid_vs_median"])
    rep["path_table"] = path_table(np.asarray(labels)[fit_m], r_old[fit_m], rnew, zsc)
    rho, p = stats.spearmanr(l_mpc[fit_m], np.asarray(gof_null["z_scores"]))
    rep["spearman_Lvoid_vs_null_pit_z"] = {"rho": float(rho), "p": float(p)}
    rep["per_burst"] = [
        {"name": n, "z_host": float(z), "DM_exc": float(d), "halo": float(h), "L_void_mpc": float(lv),
         **{f"L_{c}_mpc": float(pl.per_catalog_hmpc[c][i] / VOID_CATALOG_H) for c in pl.per_catalog_hmpc},
         "in_fit": bool(fit_m[i])}
        for i, (n, z, d, h, lv) in enumerate(zip(names, frame["z_host"], frame["DM"],
                                                 _data(frame, l_mpc).halo, l_mpc))
    ]
    for i, row in enumerate(rep["per_burst"]):
        row["pit_z_after"] = None
    for j, i in enumerate(np.flatnonzero(fit_m)):
        rep["per_burst"][i]["pit_z_after"] = float(zsc[j])
        rep["per_burst"][i]["resid_vs_pred_median"] = float(rnew[j])
    # expected beta_v if voids carry (1 + delta_e) of the mean electron density, delta_e = -0.8 [estimate]
    k_per_mpc = lk.dm_cosmic_coefficient() / (299792.458 / lk.H0_KM_S_MPC)
    rep["beta_benchmark"] = {"dDM_dchi_z0_pc_cm3_per_Mpc": float(k_per_mpc), "delta_e": -0.8,
                             "beta_expected": float(-0.8 * k_per_mpc), "label": "[estimate]"}
    if friction:
        fres, _ = fit_pair(fr, l_mpc[fit_m], brake=FRICTION_BRAKE)
        zs = np.array([0.1, 0.5, 1.0])
        rep["friction"] = {
            "brake_Omega_orb": FRICTION_BRAKE,
            "mean_dm_cosmic_no_brake": lk.mean_dm_cosmic(zs).tolist(),
            "mean_dm_cosmic_brake": lk.mean_dm_cosmic(zs, brake=FRICTION_BRAKE).tolist(),
            "z": zs.tolist(),
            "beta_v": fres["free"]["beta_v"],
            "delta_beta_v": fres["free"]["beta_v"] - res["free"]["beta_v"],
            "F": fres["free"]["F"],
            "median_host_dm": fres["free"]["median_host_dm"],
            "significance": fres["significance"],
            "delta_nll_vs_no_brake": fres["free"]["nll"] - res["free"]["nll"],
            "label": "[estimate]",
        }
    if sensitivity_frame is not None:
        rep["conflict_sensitivity"] = conflict_sensitivity(sensitivity_frame, void_sets)
    return rep


def conflict_sensitivity(full: pd.DataFrame, void_sets: list) -> list[dict[str, Any]]:
    """Refit with each documented conflict swapped / included / excluded."""
    from menus.astronomical.frb.merge import REDSHIFT_RULINGS

    base = full[full["use_in_fit"].astype(bool)]
    variants = [("baseline (rulings as documented)", base)]
    for name, rule in REDSHIFT_RULINGS.items():
        row = full[full["name"] == name]
        if row.empty:
            continue
        others = base[base["name"] != name]
        if rule["use_in_fit"]:
            variants.append((f"{name} excluded", others))
        else:
            variants.append((f"{name} included at z={rule['z']}", pd.concat([others, row.assign(z_host=rule["z"])])))
        for zalt in rule["alt"]:
            variants.append((f"{name} at z={zalt}", pd.concat([others, row.assign(z_host=zalt)])))
    out = []
    for label, fr in variants:
        fr = fr[fr["z_host"] >= Z_MIN_FIT].reset_index(drop=True)
        pl = sightline_void_lengths(fr["ra"].to_numpy(), fr["dec"].to_numpy(), fr["z_host"].to_numpy(), void_sets)
        res, data = fit_pair(fr, pl.l_void_mpc())
        g = lk.goodness_of_fit(data, res["free"])
        out.append({"variant": label, "n": res["n"], "beta_v": res["free"]["beta_v"],
                    "delta_chi2": res["significance"]["delta_chi2"], "p": res["significance"]["p_value"],
                    "F": res["free"]["F"], "median_host_dm": res["free"]["median_host_dm"],
                    "chi2_pit_per_N": g["chi2_pit_per_N"]})
    return out
