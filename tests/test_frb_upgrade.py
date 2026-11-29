"""FRB_DM upgrade: merged catalog, 3D void path length, survey masks, Macquart likelihood (offline)."""

import io
import os
import pickle

import numpy as np
import pandas as pd
import pytest

from menus.astronomical.frb import likelihood as lk
from menus.astronomical.frb import merge as mg
from menus.astronomical.frb import upgrade as up
from menus.astronomical.frb import voidpath as vp


# ----------------------------------------------------------------------------- merge / dedup / conflicts
def _frbs():
    return pd.DataFrame({
        "name": ["FRB20190303A", "FRB20231120A", "FRB20221027A", "FRB20240310A", "FRB20200101A"],
        "ra": [207.99, 143.0, 130.0, 17.622, 10.0], "dec": [48.12, 70.0, 49.0, -44.439, 10.0],
        "dm_obs": [222.0, 438.9, 452.5, 601.8, 300.0], "dm_err": [0.1] * 5,
        "dm_mw_ism": [29.0, 50.0, 40.0, 37.0, 30.0], "dm_mw_model": ["NE2001"] * 5,
        "z_host": [0.0644, 0.0368, 0.5422, 0.127, 0.2], "z_type": ["spec"] * 5,
        "telescope": ["CHIME"] * 5, "refs": ["x"] * 5, "catalog_source": ["FRBs/FRB"] * 5,
    })


def _sharma():
    return pd.DataFrame({
        "FRB": ["FRB 20231120A", "FRB 20221027A", "FRB 20240310A", "FRB 20240119A", "FRB 20230101A",
                "FRB 20230202A", "FRB 20230303A"],
        "ra[deg]": [143.0, 130.0, 166.786, 1.0, 50.0, 60.0, 70.0],
        "dec[deg]": [70.0, 49.0, 72.281, 1.0, 20.0, 20.0, 20.0],
        "p_host": [0.99, 0.616, 0.98, 0.95, 0.97, 0.5, 0.99],
        "DMobs": [438.9, 452.5, 601.8, 400.0, 350.0, 360.0, 370.0], "DM_MW": [50.0, 40.0, 39.0, 30, 30, 30, 30],
        "z_sample": [0.07, 0.229, 0.127, 0.37, 0.3, 0.31, 0.32],
        "redshift_type": ["spec"] * 7, "survey": ["DSA-110"] * 7, "Reference": ["r"] * 7,
        "sharma_reason_for_excluding/notes": ["", "Insecure host association", "", "", "", "",
                                              "Arcmin-localization"],
    })


def _outr():
    return pd.DataFrame({
        "tns_name": ["FRB20231204A", "FRB20240505A", "FRB20240606A"],
        "ra": [207.999, 80.0, 90.0], "dec": [48.116, 30.0, 30.0], "dm": [221.0, 250.0, 260.0],
        "dm_ne2001": [29.0, 40.0, 40.0], "dm_halo_yt20": [33.0, 31.0, 32.0],
        "host_z_spec": [0.0644, 0.05, 0.06], "host_class": ["Gold", "Gold", "Silver"],
        "host_p_ox": [0.97, 0.95, 0.7],
    })


def test_merge_dedup_conflicts_and_quality_cuts():
    df, log = mg.merge_catalogs(_frbs(), _sharma(), _outr())
    names = set(df["name"])
    assert "FRB20231204A" not in names  # repeat of FRB20190303A (position + z match)
    assert any("FRB20231204A ~ FRB20190303A" in d for d in log["duplicates"])
    assert "FRB20240119A" not in names  # Connor+2025 photometric
    assert "FRB20230202A" not in names  # p_host < 0.9
    assert "FRB20230303A" not in names  # arcmin localisation
    assert "FRB20240606A" not in names  # Silver host
    assert {"FRB20230101A", "FRB20240505A"} <= names
    r = df.set_index("name")
    assert r.loc["FRB20231120A", "z_host"] == pytest.approx(0.0368)
    assert bool(r.loc["FRB20231120A", "z_conflict"]) and bool(r.loc["FRB20231120A", "use_in_fit"])
    assert not bool(r.loc["FRB20221027A", "use_in_fit"])  # ambiguous host
    assert r.loc["FRB20190303A", "dm_halo"] == pytest.approx(33.0)  # per-burst halo carried over
    assert r.loc["FRB20200101A", "dm_halo_source"].startswith("default")
    # Sharma's FRB20240310A row carries another burst's coordinates: name wins, position conflict logged
    assert r.loc["FRB20240310A", "ra"] == pytest.approx(17.622)
    assert log["position_conflicts"]
    assert (df["z_type"] == "spec").all()


def test_unresolved_conflict_is_excluded():
    f = _frbs().iloc[[4]].copy()
    s = _sharma().iloc[[4]].copy()
    s["FRB"] = "FRB 20200101A"
    s["ra[deg]"], s["dec[deg]"], s["z_sample"] = 10.0, 10.0, 0.25
    df, log = mg.merge_catalogs(f, s, _outr().iloc[[]])
    row = df.iloc[0]
    assert bool(row["z_conflict"]) and not bool(row["use_in_fit"])
    assert "unresolved" in row["ruling"]


# ----------------------------------------------------------------------------- ray-sphere geometry
def test_chord_length_matches_analytic():
    n = vp.unit_vectors(np.array([0.0]), np.array([0.0]))[0]
    c = np.array([[100.0, 6.0, 0.0]])
    iv = vp.ray_sphere_intervals(n, c, np.array([10.0]), d_max=1000.0)
    assert vp.union_length(iv) == pytest.approx(2 * np.sqrt(100 - 36))
    # host inside the void: chord stops at the host
    iv2 = vp.ray_sphere_intervals(n, c, np.array([10.0]), d_max=100.0)
    assert vp.union_length(iv2) == pytest.approx(np.sqrt(64))
    assert vp.ray_sphere_intervals(n, np.array([[100.0, 20.0, 0.0]]), np.array([10.0]), 1000.0).size == 0


def test_union_counts_overlap_once():
    assert vp.union_length(np.array([[0, 10], [5, 15], [20, 25]])) == pytest.approx(20.0)
    assert vp.union_length([np.array([[0, 10]]), np.array([[8, 12]]), np.empty((0, 2))]) == pytest.approx(12.0)


def test_multicatalog_union_masks_and_realizations():
    ra, dec, z = np.array([0.0, 90.0]), np.array([0.0, 0.0]), np.array([0.2, 0.2])
    mask = vp.SurveyMask(np.zeros((360, 180), bool), 1, 0.0, 500.0)
    mask.mask[0, 90] = True  # only ra 0-1, dec 0-1 surveyed
    a = vp.VoidSpheres("A", np.array([[100.0, 0.0, 0.0], [0.0, 100.0, 0.0]]), np.array([10.0, 10.0]), mask, 0, 500)
    b = vp.VoidSpheres("B", np.array([[105.0, 0.0, 0.0], [105.0, 0.0, 0.0]]), np.array([10.0, 5.0]),
                       None, 0, 155, realization=np.array([0, 1]))
    pl = vp.sightline_void_lengths(ra, dec, z, [a, b])
    assert pl.per_catalog_hmpc["A"][0] == pytest.approx(20.0)
    # second sightline is outside A's angular mask: not surveyed, but a published hole it really pierces
    # still counts (holes lie inside the mask volume; the mask only says where *absence* is meaningful)
    assert not pl.in_footprint["A"][1] and pl.surveyed_hmpc["A"][1] == 0.0
    assert pl.per_catalog_hmpc["A"][1] == pytest.approx(20.0)
    assert pl.per_catalog_hmpc["B"][0] == pytest.approx(15.0)  # mean of 20 and 10
    # union per realization: [90,110]u[95,115] = 25 ; [90,110]u[100,110] = 20 -> mean 22.5
    assert pl.l_void_hmpc[0] == pytest.approx(22.5)
    assert pl.cross_fraction["B"][0] == 1.0 and pl.cross_fraction["B"][1] == 0.0
    assert pl.cross_fraction["combined"][1] == 1.0


# ----------------------------------------------------------------------------- masks
class _Evil:
    def __reduce__(self):
        return (os.system, ("echo should-not-run",))


def test_pickle_scan_refuses_code_and_loads_numpy_mask(tmp_path):
    with pytest.raises(pickle.UnpicklingError):
        vp.vast_mask_from_pickle(pickle.dumps(_Evil()))
    m = np.zeros((360, 180), bool)
    m[10:20, 100:110] = True
    data = pickle.dumps((m, 1, np.array([0.0, 300.0])))
    assert vp.pickle_globals(data) <= vp._NumpyOnlyUnpickler._ALLOWED
    sm = vp.vast_mask_from_pickle(data)
    assert sm.contains(np.array([15.5]), np.array([15.0]))[0]
    assert not sm.contains(np.array([25.0]), np.array([15.0]))[0]
    sm.save_npz(tmp_path / "m.npz")
    back = vp.SurveyMask.load_npz(tmp_path / "m.npz")
    assert np.array_equal(back.mask, sm.mask) and back.d_max == 300.0


def test_occupancy_and_reconstructed_mask():
    occ = vp.occupancy_mask(np.array([10.2, 10.7]), np.array([5.1, 5.2]), 2, 0, 100)
    assert occ.mask.sum() == 2 and occ.contains(np.array([10.3]), np.array([5.3]))[0]
    full = vp.SurveyMask(np.ones((360, 180), bool), 1, 0, 1)
    assert full.sky_fraction() == pytest.approx(1.0)
    c = vp.unit_vectors(np.array([50.0]), np.array([10.0])) * 200.0
    rec = vp.reconstruct_vast_mask(c, 1, 0, 300, dilate_deg=1.0)
    assert rec.mask.sum() == 5  # centre cell + 1-cell 4-connected dilation


# ----------------------------------------------------------------------------- likelihood
def test_delta_pdf_normalised_with_unit_mean():
    sig = np.array([0.02, 0.1, 0.4, 1.0, 3.0, 10.0])
    p = lk.delta_pdf(sig)
    assert np.allclose(np.trapezoid(p, lk._DELTA, axis=1), 1.0, atol=1e-9)
    assert np.allclose(np.trapezoid(p * lk._DELTA, lk._DELTA, axis=1), 1.0, atol=1e-3)


def test_mean_dm_cosmic_and_friction_brake():
    assert lk.dm_cosmic_coefficient() == pytest.approx(825.7, rel=2e-3)
    m = lk.mean_dm_cosmic(np.array([0.1, 1.0]))
    assert m[0] == pytest.approx(84.6, rel=5e-3) and m[1] == pytest.approx(916.2, rel=5e-3)
    assert np.all(lk.mean_dm_cosmic(np.array([0.1, 1.0]), brake=0.02) < m)


def test_beta_recovery_on_synthetic_bursts():
    rng = np.random.default_rng(5)
    n = 120
    z = rng.uniform(0.05, 0.8, n)
    lv = np.where(rng.random(n) < 0.5, rng.uniform(50, 300, n), 0.0)
    pd_ = lk.delta_pdf(0.3 / np.sqrt(z))
    cdf = np.cumsum(pd_ * np.gradient(lk._DELTA)[None, :], axis=1)
    cdf /= cdf[:, -1:]
    delta = np.array([np.interp(rng.random(), cdf[i], lk._DELTA) for i in range(n)])
    dm = (lk.mean_dm_cosmic(z) * delta + rng.normal(50, 15, n)
          + rng.lognormal(np.log(120), 0.5, n) / (1 + z) - 0.4 * lv)
    data = lk.make_data(dm, z, np.full(n, 50.0), lv)
    null = lk.fit(data, beta_free=False)
    free = lk.fit(data, start={k: null[k] for k in ("mu_host", "sigma_host", "F")})
    sig = lk.beta_significance(free, null)
    assert free["beta_v"] == pytest.approx(-0.4, abs=0.12)
    assert sig["delta_chi2"] > 9.0
    g = lk.goodness_of_fit(data, free, lk.predictive_draws(data, free, n=1500))
    assert 0.5 < g["chi2_pit_per_N"] < 1.6


def test_interp_ci_and_gaussian_baseline():
    g = np.linspace(-1, 1, 21)
    lo, hi = up._interp_ci(g, 0.5 * g**2 / 0.25)  # sigma = 0.5
    assert lo == pytest.approx(-0.5, abs=0.02) and hi == pytest.approx(0.5, abs=0.02)
    b = up.gaussian_baseline_gof(np.array([1.0, -1.0, 2.0]), np.array([1.0, 1.0, 1.0]))
    assert b["chi2_per_N"] == pytest.approx(2.0)


# ----------------------------------------------------------------------------- REPOS guard
def test_binary_assets_are_not_parsed_as_csv():
    from menus.empirical_tests import tests as empirical

    keys = [k for k, r in empirical.REPOS.items() if r.get("type") == "binary_asset"]
    assert len(keys) == 7 and all(len(empirical.REPOS[k]["md5"]) == 32 for k in keys)
    assert empirical.load_or_download(keys[0]) is None
