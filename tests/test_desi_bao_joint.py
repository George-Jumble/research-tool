"""Offline tests for the DESI_BAO full-vector + joint DESI+SN+Planck patch (2026-11-27).

The 13-point DESI DR2 vector and covariance are embedded (CobayaSampler/bao_data @ bb0c1c9,
desi_bao_dr2/desi_gaussian_bao_ALL_GCcomb_{mean,cov}.txt) so nothing here needs the network.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import minimize_scalar

from menus.astronomical.desi import cosmo_fit as cf

DESI_MEAN_TXT = """# [z] [value at z] [quantity]
0.29500000 7.94167639 DV_over_rs
0.51000000 13.58758434 DM_over_rs
0.51000000 21.86294686 DH_over_rs
0.70600000 17.35069094 DM_over_rs
0.70600000 19.45534918 DH_over_rs
0.93400000 21.57563956 DM_over_rs
0.93400000 17.64149464 DH_over_rs
1.32100000 27.60085612 DM_over_rs
1.32100000 14.17602155 DH_over_rs
1.48400000 30.51190063 DM_over_rs
1.48400000 12.81699964 DH_over_rs
2.33 8.631545674846294 DH_over_rs
2.33 38.988973961958784 DM_over_rs
"""
DESI_COV_TXT = """\
5.78998687e-03 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00
0.00000000e+00 2.83473742e-02 -3.26062007e-02 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00
0.00000000e+00 -3.26062007e-02 1.83928040e-01 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00
0.00000000e+00 0.00000000e+00 0.00000000e+00 3.23752442e-02 -2.37445646e-02 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00
0.00000000e+00 0.00000000e+00 0.00000000e+00 -2.37445646e-02 1.11469198e-01 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00
0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 2.61732816e-02 -1.12938006e-02 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00
0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 -1.12938006e-02 4.04183878e-02 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00
0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 1.05336516e-01 -2.90308418e-02 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00
0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 -2.90308418e-02 5.04233092e-02 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00
0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 5.83020277e-01 -1.95215562e-01 0.00000000e+00 0.00000000e+00
0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 -1.95215562e-01 2.68336193e-01 0.00000000e+00 0.00000000e+00
0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 1.02136194e-02 -2.31395216e-02
0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 0.00000000e+00 -2.31395216e-02 2.82685779e-01
"""


@pytest.fixture()
def desi_files(tmp_path):
    m = tmp_path / "desi_gaussian_bao_ALL_GCcomb_mean.txt"
    c = tmp_path / "desi_gaussian_bao_ALL_GCcomb_cov.txt"
    m.write_text(DESI_MEAN_TXT, encoding="utf-8")
    c.write_text(DESI_COV_TXT, encoding="utf-8")
    return m, c


@pytest.fixture()
def bao(desi_files):
    return cf.load_bao(*desi_files)


# ---------------------------------------------------------------- DESI DR2 loading
def test_desi_dr2_vector_has_13_points_and_full_covariance(bao):
    assert bao.n == 13
    assert bao.cov.shape == (13, 13)
    assert np.allclose(bao.cov, bao.cov.T)
    assert np.all(np.linalg.eigvalsh(bao.cov) > 0)
    assert bao.quantity.count("DM_over_rs") == 6
    assert bao.quantity.count("DH_over_rs") == 6
    assert bao.quantity.count("DV_over_rs") == 1
    assert bao.z[0] == pytest.approx(0.295) and bao.quantity[0] == "DV_over_rs"
    # LRG1 D_M/D_H pair is correlated (off-diagonal kept, never diagonalised)
    assert bao.cov[1, 2] == pytest.approx(-3.26062007e-02)


def test_load_bao_rejects_mismatched_covariance(tmp_path, desi_files):
    bad = tmp_path / "bad_cov.txt"
    bad.write_text("1 0\n0 1\n", encoding="utf-8")
    with pytest.raises(ValueError):
        cf.load_bao(desi_files[0], bad)


# ---------------------------------------------------------------- full-covariance chi2
def test_chi2_full_cov_matches_solve_and_differs_from_diagonal(bao):
    rng = np.random.default_rng(1)
    r = rng.normal(size=13) * bao.sigma
    full = cf.chi2_full_cov(r, bao.cinv)
    assert full == pytest.approx(float(r @ np.linalg.solve(bao.cov, r)), rel=1e-10)
    diag = float(np.sum((r / bao.sigma) ** 2))
    assert full != pytest.approx(diag, rel=1e-3)
    d = np.diag([4.0, 9.0])
    assert cf.chi2_full_cov(np.array([2.0, 3.0]), np.linalg.inv(d)) == pytest.approx(2.0)


def test_planck18_lcdm_baseline_chi2_is_full_covariance(bao):
    B, info = cf.lcdm_planck_baseline(bao)
    assert B.shape == (13,)
    assert info["rd_Mpc"] == 147.09 and info["h"] == 0.6736
    chi2 = cf.chi2_full_cov(bao.value - B, bao.cinv)
    assert chi2 == pytest.approx(30.05, abs=0.05)                 # [estimate] recorded 2026-11-27
    assert np.sum(((bao.value - B) / bao.sigma) ** 2) == pytest.approx(24.72, abs=0.05)


# ---------------------------------------------------------------- distance integrals
def test_flat_lcdm_comoving_distance_matches_quadrature():
    h, ob, oc = 0.6736, 0.02237, 0.1200
    cosmo = cf.Cosmo(h, ob, ob + oc)
    bg = cf.background(cosmo)
    om, orr = (ob + oc + cf.OM_NU) / h ** 2, cf.OM_R / h ** 2
    for z in (0.1, 0.51, 1.321, 2.33):
        ref = cf.C_KMS / (100 * h) * quad(lambda x: 1 / np.sqrt(om * (1 + x) ** 3 + orr * (1 + x) ** 4 + 1 - om - orr), 0, z)[0]
        assert float(np.interp(z, bg.z, bg.DM)) == pytest.approx(ref, rel=2e-6)
    assert cosmo.E(0.0) == pytest.approx(1.0)


def test_bao_predict_dv_definition_and_low_z_limit():
    z = np.array([0.3, 0.3, 0.3])
    DM, DH = np.array([1200.0] * 3), np.array([3500.0] * 3)
    out = cf.bao_predict(z, ["DM_over_rs", "DH_over_rs", "DV_over_rs"], DM, DH, 150.0)
    assert out[0] == pytest.approx(8.0) and out[1] == pytest.approx(3500 / 150)
    assert out[2] == pytest.approx((0.3 * 1200 ** 2 * 3500) ** (1 / 3) / 150)
    bg = cf.background(cf.Cosmo(0.7, 0.0224, 0.14))
    zz = 1e-3
    dv = (zz * np.interp(zz, bg.z, bg.DM) ** 2 * cf.C_KMS / 70.0) ** (1 / 3)
    assert dv == pytest.approx(cf.C_KMS * zz / 70.0, rel=2e-3)


def test_sound_horizon_calibration_reproduces_published_fiducials():
    cal = cf.calibration()
    P = cf.PLANCK18
    bg = cf.background(cf.Cosmo(P["h"], P["omega_b"], P["omega_b"] + P["omega_c"]))
    d = cf.derived(bg)
    assert d["rd"] == pytest.approx(147.09, rel=1e-9)
    assert 100 * d["theta_star"] == pytest.approx(1.04110, rel=1e-9)
    # Scale factors are derived from the raw integrals against the published
    # fiducials (CLASS neutrino counting, ruling 2026-11-27), not the
    # 2026-11-17 pre-neutrino constants 0.97695 / 1.00211.
    om = P["omega_b"] + P["omega_c"] + cf.OM_NCDM0
    zs = cf.zstar_hu_sugiyama(P["omega_b"], om)
    zd = cf.zdrag_eisenstein_hu(P["omega_b"], om)
    rs_d = float(np.interp(zd, bg.z, bg.rs))
    rs_s = float(np.interp(zs, bg.z, bg.rs))
    dm_s = float(np.interp(zs, bg.z, bg.DM))
    cal_d = P["rd"] / rs_d
    cal_s = (P["theta100"] / 100.0) * dm_s / rs_s
    assert cal["CAL_D"] == pytest.approx(cal_d, rel=1e-15)
    assert cal["CAL_S"] == pytest.approx(cal_s, rel=1e-15)
    # Post-ruling pins (same values recorded in the 2026-11-28 port review)
    assert cal["CAL_D"] == pytest.approx(0.9759641791939736, rel=1e-15)
    assert cal["CAL_S"] == pytest.approx(1.001387244194215, rel=1e-15)
    T = cf.PLANCK18_TTTEEE
    d2 = cf.derived(cf.background(cf.Cosmo(T["h"], T["omega_b"], T["omega_b"] + T["omega_c"])))
    assert d2["l_A"] == pytest.approx(301.4707, rel=1e-9)
    # R is not calibrated: the plain integral already lands on the Chen+2019 mean (well inside 1 sigma)
    assert abs(d2["R"] - cf.CHEN2019_MEAN[0]) < 0.2 * cf.CHEN2019_SIGMA[0]
    assert "gamma = 10.74 retired (N6)" in cf.SOUND_HORIZON_NOTE


# ---------------------------------------------------------------- Planck compressed priors
def test_chen2019_prior_zero_at_mean_and_consistent_with_table():
    assert cf.chen2019_chi2(*cf.CHEN2019_MEAN) == pytest.approx(0.0, abs=1e-12)
    cov = np.linalg.inv(cf.CHEN2019_INVCOV)
    sig = np.sqrt(np.diag(cov))
    assert np.allclose(sig, cf.CHEN2019_SIGMA, rtol=0.03)
    corr = cov / np.outer(sig, sig)
    assert np.allclose(corr, cf.CHEN2019_CORR, atol=0.02)
    one_sigma_R = cf.CHEN2019_MEAN + np.array([sig[0], 0, 0])
    # a marginal 1-sigma shift in R alone costs sigma_R^2 (C^-1)_RR > 1 because R is correlated with l_A, omega_b
    assert cf.chen2019_chi2(*one_sigma_R) == pytest.approx(sig[0] ** 2 * cf.CHEN2019_INVCOV[0, 0], rel=1e-10)
    assert cf.chen2019_chi2(*one_sigma_R) > 1.0


def test_desi_theta_prior_zero_at_mean():
    assert cf.desi_theta_chi2(*cf.DESI_THETA_MEAN) == pytest.approx(0.0, abs=1e-12)
    assert cf.desi_theta_chi2(cf.DESI_THETA_MEAN[0], cf.DESI_THETA_MEAN[1] + np.sqrt(21.344e-9), cf.DESI_THETA_MEAN[2]) > 1.0


# ---------------------------------------------------------------- Pantheon+ M_B marginalisation
def _toy_sn(n=40, seed=3):
    rng = np.random.default_rng(seed)
    z = np.sort(rng.uniform(0.02, 1.5, n))
    a = rng.normal(size=(n, n)) * 0.02
    cov = a @ a.T + np.diag(np.full(n, 0.01))
    return z, cov, rng


def test_pantheon_analytic_marginalisation_equals_profile_over_M():
    z, cov, rng = _toy_sn()
    bg = cf.background(cf.Cosmo(0.68, 0.0224, 0.142))
    mu = 5 * np.log10((1 + z) * np.interp(z, bg.z, bg.DM))
    mb = mu - 19.25 + rng.multivariate_normal(np.zeros(z.size), cov)
    sn = cf.SNData(z=z, zhel=z, mb=mb, cov=cov)
    ana = cf.sn_chi2_marg(bg, sn)
    ci = np.linalg.inv(cov)
    prof = minimize_scalar(lambda M: float((mb - mu - M) @ ci @ (mb - mu - M)), bounds=(-25, -15), method="bounded")
    assert ana == pytest.approx(prof.fun, rel=1e-7)
    shifted = cf.SNData(z=z, zhel=z, mb=mb + 0.7, cov=cov)       # absolute magnitude offset is invisible
    assert cf.sn_chi2_marg(bg, shifted) == pytest.approx(ana, rel=1e-9)
    assert cf.sn_chi2_marg_from_mu(mu, sn) == pytest.approx(ana, rel=1e-9)


def test_load_pantheon_reads_table_and_flat_covariance_with_z_cut(tmp_path):
    rows = ["CID zHD zHEL m_b_corr IS_CALIBRATOR", "a 0.005 0.005 13.0 1", "b 0.02 0.021 15.0 0",
            "c 0.10 0.101 18.7 0", "d 0.50 0.501 22.3 0"]
    dat = tmp_path / "PantheonPlusSH0ES.dat"
    dat.write_text("\n".join(rows) + "\n", encoding="utf-8")
    cov = np.diag([0.04, 0.01, 0.02, 0.03])
    cv = tmp_path / "PantheonPlusSH0ES_STAT+SYS.cov"
    cv.write_text("4\n" + "\n".join(f"{v:.6e}" for v in cov.ravel()) + "\n", encoding="utf-8")
    sn = cf.load_pantheon(dat, cv)
    assert sn.n == 3
    assert np.allclose(sn.cov, np.diag([0.01, 0.02, 0.03]))
    assert np.allclose(sn.zhel, [0.021, 0.101, 0.501])


# ---------------------------------------------------------------- SB evolving-DE + friction
def test_shapes_are_normalised_today():
    for f in (cf.eta_shape, cf.brake_L2a4_shape, cf.q_shape(2.75)):
        assert float(np.asarray(f(np.array([0.0])))[0]) == pytest.approx(1.0, rel=1e-6)
    # L is frozen for z < z_coll, so unsmoothed e_eta = (1+z)^2.  Outside the
    # local z_coll window (ruling 2026-11-27) the default shape is exactly that.
    zz_out = np.array([0.0, 0.3])
    assert np.allclose(cf.eta_shape(zz_out), (1 + zz_out) ** 2, rtol=1e-6)
    assert np.allclose(cf.eta_shape(zz_out), cf.eta_shape(zz_out, smooth=False), rtol=1e-12)
    # At z = z_coll the local smoother applies; the raw kink remains (1+z)^2 = 2.56.
    z_c = np.array([cf.Z_COLL])
    eta_c = float(np.asarray(cf.eta_shape(z_c))[0])
    eta_raw = float(np.asarray(cf.eta_shape(z_c, smooth=False))[0])
    assert eta_raw == pytest.approx((1.0 + cf.Z_COLL) ** 2, rel=1e-6)
    assert eta_c == pytest.approx(2.51019, abs=1e-5)
    assert eta_c < eta_raw
    # Well after collapse, still outside the window: default equals the raw shape.
    z_hi = np.array([3.0])
    assert np.allclose(cf.eta_shape(z_hi), cf.eta_shape(z_hi, smooth=False), rtol=1e-12)
    assert cf.eta_shape(z_hi)[0] < cf.eta_shape(z_c)[0]
    assert np.allclose(cf.ledger_shape(0.0, 0.0)(np.linspace(0, 3, 7)), 1.0)


@pytest.mark.parametrize("name", list(cf.MODELS))
def test_every_model_is_flat_today(name):
    spec = cf.MODELS[name]
    p = {"w0": -0.8, "wa": -0.5, "F_Q": 0.3, "F_eta": 0.2, "omega_fr": 0.003}
    cosmo = cf.build_cosmo(spec, 0.675, 0.0223, 0.142, {k: p[k] for k in spec.names})
    assert cosmo.E(0.0) == pytest.approx(1.0, rel=1e-12)


def test_fixed_brake_uses_omega_orb_budget_and_sign():
    h = 0.67
    plus = cf.build_cosmo(cf.MODELS["SB lid+eta + Omega_orb=0.02 brake (+a^-3 dust, Sep-20 corpus)"], h, 0.0224, 0.14, {"F_eta": 0.1})
    minus = cf.build_cosmo(cf.MODELS["SB lid+eta + Omega_orb=0.02 brake (-L^2 a^-4, ruling 12)"], h, 0.0224, 0.14, {"F_eta": 0.1})
    assert plus.extra[0][0] == +1.0 and plus.extra[0][1] == pytest.approx(0.02 * h ** 2)
    assert minus.extra[0][0] == -1.0 and minus.extra[0][1] == pytest.approx(0.02 * h ** 2)
    assert plus.omega_de0 == pytest.approx(h ** 2 - 0.14 - cf.OM_NU - cf.OM_R - 0.02 * h ** 2)
    assert cf.OMEGA_ORB_RANGE[0] < 0.01906 < cf.OMEGA_ORB_RANGE[1]


def test_nested_models_reduce_to_lcdm(bao):
    lk = cf.Likelihood(bao, "bao")
    x = [0.30, 100.0]
    c0, _ = lk.evaluate(cf.MODELS["LCDM"], x)
    assert lk.evaluate(cf.MODELS["CPL w0wa"], x + [-1.0, 0.0])[0] == pytest.approx(c0, rel=1e-6)
    assert lk.evaluate(cf.MODELS["SB lid+eta (no direct brake)"], x + [0.0])[0] == pytest.approx(c0, rel=1e-9)
    assert lk.evaluate(cf.MODELS[cf.HEADLINE_SB], x + [0.0, 0.0])[0] == pytest.approx(c0, rel=1e-9)
    assert lk.evaluate(cf.MODELS["SB lid+eta (no direct brake)"], x + [1.5])[0] >= 1e12   # bounds enforced


def test_desi_only_lcdm_fit_reproduces_desi_dr2_published(bao):
    lk = cf.Likelihood(bao, "bao")
    r = cf.fit_model(lk, cf.MODELS["LCDM"])
    assert r.x[0] == pytest.approx(0.2975, abs=0.004)      # DESI DR2: Omega_m = 0.2975 +- 0.0086
    assert r.x[1] == pytest.approx(101.54, abs=0.3)        # DESI DR2: h r_d = 101.54 +- 0.73 Mpc
    assert r.fun == pytest.approx(10.28, abs=0.05)


def test_synthetic_lcdm_data_give_no_spurious_sb_preference(bao):
    lk0 = cf.Likelihood(bao, "bao")
    _, parts = lk0.evaluate(cf.MODELS["LCDM"], [0.31, 99.5])
    fake = cf.BAOData(z=bao.z, value=parts["pred"], quantity=bao.quantity, cov=bao.cov)
    lk = cf.Likelihood(fake, "bao")
    out = cf.compare_models(lk, ["LCDM", "SB lid+eta (no direct brake)"])
    lcdm, sb = out["models"]
    assert lcdm["chi2"] < 1e-6 and lcdm["Omega_m"] == pytest.approx(0.31, abs=1e-4)
    assert sb["dchi2_vs_LCDM"] <= 1e-6 and sb["dchi2_vs_LCDM"] > -1e-3
    assert sb["dAIC_vs_LCDM"] == pytest.approx(sb["dchi2_vs_LCDM"] + 2, abs=1e-9)
    assert sb["dBIC_vs_LCDM"] == pytest.approx(sb["dchi2_vs_LCDM"] + np.log(13), abs=1e-9)
    assert sb["fitted_parameters"] == ["Omega_m", "H0rd_100", "F_eta"]


def test_joint_likelihood_combines_bao_sn_cmb(bao):
    z, cov, rng = _toy_sn(30)
    T = cf.PLANCK18_TTTEEE
    cosmo = cf.Cosmo(T["h"], T["omega_b"], T["omega_b"] + T["omega_c"])
    bg = cf.background(cosmo)
    mu = 5 * np.log10((1 + z) * np.interp(z, bg.z, bg.DM))
    sn = cf.SNData(z=z, zhel=z, mb=mu - 19.3, cov=cov)
    lk = cf.Likelihood(bao, "joint", sn=sn, cmb="chen2019")
    assert lk.n_data == 13 + 30 + 3
    chi2, parts = lk.evaluate(cf.MODELS["LCDM"], [T["h"], T["omega_b"], T["omega_b"] + T["omega_c"]])
    assert parts["sn"] == pytest.approx(0.0, abs=1e-8)
    assert parts["cmb"] < 1.0                                  # Planck TT,TE,EE+lowE best fit sits on the prior mean
    assert chi2 == pytest.approx(parts["bao"] + parts["sn"] + parts["cmb"])
    lk_none = cf.Likelihood(bao, "joint", sn=None, cmb="none")
    assert lk_none.n_data == 13


# ---------------------------------------------------------------- engine / REPOS / UI wiring
def test_repos_entries_are_pinned_desi_assets():
    from menus.empirical_tests import tests as empirical

    for key in ("desi_dr2_bao_mean", "desi_dr2_bao_cov", "pantheonplus_sh0es_dat", "pantheonplus_sh0es_cov"):
        repo = empirical.REPOS[key]
        assert repo["type"] == "desi_asset" and len(repo["md5"]) == 32 and repo["filename"]
        assert repo["url"] is None                                # keeps the CSV cache / registry from downloading it
        assert ("bb0c1c9009dc76d1391300e169e8df38fd1096db" in repo["asset_url"]
                or "c447f0fea703fcd0fff57de5000947b5ca81286b" in repo["asset_url"])
        assert empirical.load_or_download(key) is None            # never parsed as CSV, never downloaded here


def test_fetch_repo_asset_checks_md5(tmp_path):
    from menus.astronomical.desi import joint

    (tmp_path / "desi_gaussian_bao_ALL_GCcomb_mean.txt").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="md5"):
        joint._fetch_repo_asset("desi_dr2_bao_mean", tmp_path, auto_fetch=False)
    with pytest.raises(FileNotFoundError):
        joint._fetch_repo_asset("desi_dr2_bao_cov", tmp_path, auto_fetch=False)
    good = tmp_path / "good"
    good.mkdir()
    (good / "desi_gaussian_bao_ALL_GCcomb_mean.txt").write_text(DESI_MEAN_TXT, encoding="utf-8")
    assert joint._fetch_repo_asset("desi_dr2_bao_mean", good, auto_fetch=False).is_file()


def test_extension_joint_form_fields():
    from menus.astronomical.desi import extension

    keys = [f["key"] for f in extension.entry_fields("Joint DESI+SN+Planck Fit")]
    assert {"desi_cmb_prior", "desi_sn", "desi_theta_crosscheck"} <= set(keys)
    assert "desi_cmb_prior" not in [f["key"] for f in extension.entry_fields("Real DESI DR2 Scan (Cobaya)")]
    assert "Joint DESI+SN+Planck Fit" in extension.MENU_ACTIONS


def test_residual_engine_reports_full_cov_chi2_and_keeps_template_e(monkeypatch, tmp_path, desi_files):
    import superblock_residual as sr
    from menus.astronomical.desi import joint

    monkeypatch.setattr(joint, "DEFAULT_COBAYA_ROOT", desi_files[0].parent)
    monkeypatch.setattr(sr, "_ARTIFACTS", tmp_path / "artifacts")
    rep = sr.run_superblock_residual("DESI_BAO", "Real DESI DR2 Scan (Cobaya)",
                                     {"desi_all_models": "no", "desi_auto_fetch": "no"})
    assert rep["load_error"] is None
    assert rep["N"] == 13 and rep["template"] == "E"
    assert rep["chi2_SB"] is None and rep["verdict"] == "inconclusive"
    assert rep["chi2_Lambda"] == pytest.approx(30.05, abs=0.05)
    assert rep["chi2_Lambda_diag"] == pytest.approx(24.72, abs=0.05)
    assert rep["residual_amplitude"] is not None
    assert rep["template_E_honesty"]["chi2_SB"] is None
    rows = {r["model"]: r for r in rep["model_comparison"]["desi_only"]["models"]}
    assert set(joint.CORE_MODELS) == set(rows)
    assert rows["LCDM"]["Omega_m"] == pytest.approx(0.2975, abs=0.004)
    assert "joint" not in rep["model_comparison"]
    assert any("gamma = 10.74 retired (N6)" in n for n in rep["notes"])
    assert len(rep["desi_bao"]["bins"]) == 13
