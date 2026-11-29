"""
DESI_BAO residual-engine driver: data acquisition (REPOS / load_or_download convention) and scoring.

Every DESI action scores the full 13-point DESI DR2 BAO vector against the Planck 2018 flat-LCDM
baseline with the full covariance, then compares LCDM, CPL w0wa and the Superblock ledger rows
(lid + eta spin-down + angular-momentum-friction brake) on DESI alone. ``Joint DESI+SN+Planck Fit``
adds Pantheon+ (M_B marginalised) and the Planck 2018 compressed distance priors.

Template E stays an observational residual: chi2_SB is not evaluated, and every SB row is a fit with
its free parameters listed (2026-11-25 DE audit: w0/wa, F_eta, F_Q and the brake amplitude are fitted).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Callable

import numpy as np

from menus.astronomical.desi import cosmo_fit as cf
from menus.astronomical.desi.fetcher import DATASETS_DIR, DEFAULT_COBAYA_ROOT

JOINT_ACTION = "Joint DESI+SN+Planck Fit"
TRACER_ALL = "ALL_GCcomb"
DESI_RAW_DIR = DATASETS_DIR / "dr2_raw"            # REPOS fallback when the Cobaya git clone is absent
PANTHEON_DIR = DATASETS_DIR / "pantheonplus"
DESI_REPO_KEYS = ("desi_dr2_bao_mean", "desi_dr2_bao_cov")
PANTHEON_REPO_KEYS = ("pantheonplus_sh0es_dat", "pantheonplus_sh0es_cov")
CORE_MODELS = ["LCDM", "CPL w0wa", "SB lid+eta (no direct brake)", cf.HEADLINE_SB,
               "SB lid+eta + Omega_orb=0.02 brake (-L^2 a^-4, ruling 12)",
               "SB lid+eta + Omega_orb=0.02 brake (+a^-3 dust, Sep-20 corpus)",
               "SB lid+eta + Omega_orb=0.02 brake (-a^-3, 11-17 form)"]


def _flag(options: dict | None, key: str, default: bool) -> bool:
    if not options or key not in options or options[key] in (None, ""):
        return default
    return str(options[key]).strip().lower() in {"1", "y", "yes", "true", "on"}


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch_repo_asset(key: str, dest_dir: Path, *, auto_fetch: bool = True) -> Path:
    """Fetch one REPOS DESI asset (asset_url, filename, md5) into ``dest_dir`` with the shared download_file."""
    from menus.empirical_tests import tests as empirical

    repo = empirical.REPOS[key]
    dest = dest_dir / repo["filename"]
    if not dest.is_file():
        if not auto_fetch:
            raise FileNotFoundError(f"{dest} missing (REPOS['{key}']; auto_fetch disabled)")
        dest_dir.mkdir(parents=True, exist_ok=True)
        print(f"[DESI FETCH] Downloading {key}: {repo['asset_url']}")
        tmp = dest.with_suffix(dest.suffix + ".part")
        if tmp.exists():
            tmp.unlink()
        if not empirical.download_file(repo["asset_url"], tmp) or not tmp.is_file():
            raise FileNotFoundError(f"download failed for REPOS['{key}'] ({repo['asset_url']})")
        tmp.replace(dest)
    want = repo.get("md5")
    if want and _md5(dest) != want:
        raise ValueError(f"{dest.name}: md5 {_md5(dest)} != pinned {want} (REPOS['{key}'])")
    return dest


def resolve_desi_tables(*, auto_fetch: bool = True) -> tuple[Path, Path, str]:
    """Cobaya bao_data clone first (existing DESI convention), then the pinned REPOS raw files."""
    mean = DEFAULT_COBAYA_ROOT / f"desi_gaussian_bao_{TRACER_ALL}_mean.txt"
    cov = DEFAULT_COBAYA_ROOT / f"desi_gaussian_bao_{TRACER_ALL}_cov.txt"
    if mean.is_file() and cov.is_file():
        return mean, cov, "cobaya_clone"
    if auto_fetch:
        try:
            from menus.astronomical.desi.fetcher import ensure_desi_bao_data

            ensure_desi_bao_data(auto_fetch=True)
            if mean.is_file() and cov.is_file():
                return mean, cov, "cobaya_clone_fetched"
        except Exception as exc:  # git missing / offline: fall through to pinned raw URLs
            print(f"[DESI FETCH] Cobaya clone unavailable ({exc}); using pinned REPOS raw files.")
    m = _fetch_repo_asset(DESI_REPO_KEYS[0], DESI_RAW_DIR, auto_fetch=auto_fetch)
    c = _fetch_repo_asset(DESI_REPO_KEYS[1], DESI_RAW_DIR, auto_fetch=auto_fetch)
    return m, c, "repos_raw_pinned"


def resolve_pantheon(*, auto_fetch: bool = True) -> tuple[Path, Path]:
    d = _fetch_repo_asset(PANTHEON_REPO_KEYS[0], PANTHEON_DIR, auto_fetch=auto_fetch)
    c = _fetch_repo_asset(PANTHEON_REPO_KEYS[1], PANTHEON_DIR, auto_fetch=auto_fetch)
    return d, c


def bin_table(bao: cf.BAOData, B: np.ndarray) -> list[dict[str, Any]]:
    rows = []
    for zi, q, d, b, s in zip(bao.z, bao.quantity, bao.value, B, bao.sigma):
        rows.append({"z_eff": float(zi), "quantity": q, "D": float(d), "B_planck18_LCDM": float(b),
                     "r": float(d - b), "sigma": float(s), "pull": float((d - b) / s)})
    return rows


def _fmt_row(r: dict, joint: bool) -> str:
    s = f"{r['model']}: chi2={r['chi2']:.2f} k={r['k_total']}"
    if "dchi2_vs_LCDM" in r:
        s += f" dchi2={r['dchi2_vs_LCDM']:+.2f} dAIC={r['dAIC_vs_LCDM']:+.2f} dBIC={r['dBIC_vs_LCDM']:+.2f}"
    if joint:
        s += f" H0={r['H0']:.2f} Om_clust={r['Omega_m_clust']:.4f}"
    else:
        s += f" Om_clust={r['Omega_m']:.4f} h*r_d={r['H0rd_km_s'] / 100:.2f}Mpc"
    p = {k: v for k, v in r["params"].items() if k not in ("h", "omega_b", "omega_cb", "Omega_m", "H0rd_100")}
    if p:
        s += " " + " ".join(f"{k}={v:.4g}" for k, v in p.items())
    if "brake" in r:
        s += f" brake[{r['brake_form']}] Omega={r['brake']['Omega_today']:.4f}"
    if "CPL_projection_brake_in_DE" in r:
        c = r["CPL_projection_brake_in_DE"]
        s += f" CPLproj=({c['w0']:.3f},{c['wa']:.3f})"
    if "S8_ratio_vs_LCDM" in r and r["family"] != "LCDM":
        s += f" S8proxy/LCDM={r['S8_ratio_vs_LCDM']:.3f}"
    return s


def score_desi(action: str | None, options: dict | None = None,
               log: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Load data, build D/B/sigma/z and the model comparison. Returns a dict for the residual engine."""
    options = options or {}
    auto = _flag(options, "desi_auto_fetch", True)
    joint = (action or "").strip() == JOINT_ACTION
    mean_p, cov_p, desi_src = resolve_desi_tables(auto_fetch=auto)
    bao = cf.load_bao(mean_p, cov_p)
    B, base_info = cf.lcdm_planck_baseline(bao)
    chi2_full = cf.chi2_full_cov(bao.value - B, bao.cinv)
    names = list(cf.MODELS) if _flag(options, "desi_all_models", True) else CORE_MODELS
    notes = [
        f"DESI DR2 BAO: {bao.n} points (D_V/r_d BGS; D_M/r_d + D_H/r_d LRG1-3, LRG3+ELG1, ELG2, QSO, Lya) "
        f"with the full {bao.n}x{bao.n} covariance; file={mean_p.name} source={desi_src}.",
        "Step 1 baseline B: flat LCDM at Planck 2018 TT,TE,EE+lowE+lensing (h=0.6736, omega_b=0.02237, "
        "omega_c=0.1200, sum m_nu=0.06 eV, r_d=147.09 Mpc); zero fitted parameters.",
        f"chi2_Lambda = (D-B)^T C^-1 (D-B) = {chi2_full:.2f} for N={bao.n} (full covariance).",
    ]
    for r in bin_table(bao, B):
        notes.append(f"bin z={r['z_eff']:.3f} {r['quantity']}: D={r['D']:.4f} B={r['B_planck18_LCDM']:.4f} "
                     f"r={r['r']:+.4f} pull={r['pull']:+.2f}σ")
    say = log or (lambda m: None)
    lk_bao = cf.Likelihood(bao, "bao")
    desi_only = cf.compare_models(lk_bao, names)
    notes.append("DESI DR2 alone (free Omega_m, H0 r_d; brake amplitudes in Omega units):")
    notes.extend("  " + _fmt_row(r, False) for r in desi_only["models"])
    out: dict[str, Any] = {
        "D": bao.value, "B": B, "sigma": bao.sigma, "z": bao.z, "notes": notes,
        "extra": {
            "desi_source": {"mean": str(mean_p), "cov": str(cov_p), "how": desi_src,
                            "cobaya_bao_data_commit": "bb0c1c9009dc76d1391300e169e8df38fd1096db"},
            "chi2_Lambda_full_cov": chi2_full,
            "chi2_Lambda_diag": float(np.sum(((bao.value - B) / bao.sigma) ** 2)),
            "baseline": base_info, "bins": bin_table(bao, B),
            "calibration": cf.calibration(), "desi_only": desi_only,
        },
    }
    if joint:
        sn_name = str(options.get("desi_sn", "pantheonplus")).strip().lower()
        cmb = str(options.get("desi_cmb_prior", "chen2019")).strip().lower()
        if cmb not in {"chen2019", "desi_theta", "none"}:
            raise ValueError(f"desi_cmb_prior must be chen2019, desi_theta or none (got {cmb!r})")
        sn = None
        if sn_name != "none":
            dat, covsn = resolve_pantheon(auto_fetch=auto)
            sn = cf.load_pantheon(dat, covsn)
        lk = cf.Likelihood(bao, "joint", sn=sn, cmb=cmb)
        res = cf.compare_models(lk, names, log=say)
        notes.append(
            f"Joint DESI+SN+Planck likelihood: DESI DR2 BAO {bao.n} + Pantheon+ {sn.n if sn else 0} SNe (z_HD>0.01, STAT+SYS, M_B marginalised) + "
            f"CMB {3 if cmb != 'none' else 0} ({cf.CHEN2019_SOURCE if cmb == 'chen2019' else cf.DESI_THETA_SOURCE if cmb == 'desi_theta' else 'none'}); N={lk.n_data}."
        )
        notes.extend("  " + _fmt_row(r, True) for r in res["models"])
        out["extra"]["joint"] = res
        if cmb == "chen2019" and _flag(options, "desi_theta_crosscheck", True):
            lk2 = cf.Likelihood(bao, "joint", sn=sn, cmb="desi_theta")
            res2 = cf.compare_models(lk2, ["LCDM", "CPL w0wa", cf.HEADLINE_SB, "SB lid+Q(R2,p=2.75)+eta+brake (fitted)"])
            out["extra"]["joint_desi_theta_crosscheck"] = res2
            notes.append("Cross-check with the DESI DR2 (theta*, omega_b, omega_bc) prior used on 2026-11-17:")
            notes.extend("  " + _fmt_row(r, True) for r in res2["models"])
        if sn is not None:
            out["extra"]["pantheon_source"] = {"file": sn.source, "n": sn.n,
                                               "repo_commit": "c447f0fea703fcd0fff57de5000947b5ca81286b"}
    notes.append(
        "Template E: chi2_SB not evaluated. SB rows are fits, not zero-parameter predictions; fitted = "
        "F_eta, F_Q, omega_fr (and w0, wa for CPL); fixed canon inputs = Omega_orb 0.02 budget, z_coll 0.6, Q p 2.75."
    )
    notes.append("Brake form is an open author flag (Sep-20 +a^-3 dust vs ruling-12 -L^2 a^-4 vs 11-17 -a^-3). "
                 "On DESI alone the a^-3 forms are degenerate with Omega_m; in the joint DESI+SN+Planck likelihood the CMB prior pins the "
                 "clustering omega_m, so an a^-3 brake is visible there and in S8. The compressed CMB assumes standard "
                 "early-universe physics, so brake chi2 shifts are not certified without a Boltzmann-code run.")
    notes.append("Tensions flagged, not resolved: H0 vs SH0ES 73.04 ± 1.04, S8 vs weak lensing (S8 here is a growth proxy "
                 "at fixed primordial amplitude), brake form/amplitude, eta six-wall tension.")
    if (action or "").strip() not in {JOINT_ACTION, "Real DESI DR2 Scan (Cobaya)"}:
        notes.append(f"Action '{action}' has no action-specific analysis yet; it receives the standard DESI DR2 scoring.")
    return out
