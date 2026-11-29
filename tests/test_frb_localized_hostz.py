"""FRB_DM with localized FRBs and independent spectroscopic host redshifts.

Synthetic inputs are written to tmp_path (never into datasets/); the real-data check skips when
datasets/frb/frb_localized_hostz.csv has not been built. No network access in this file.
"""

import re

import numpy as np
import pandas as pd
import pytest

import superblock_residual as sr
from menus.astronomical.frb import catalog as cat
from menus.astronomical.frb import fetcher


@pytest.fixture(autouse=True)
def _tmp_reports(tmp_path, monkeypatch):
    monkeypatch.setattr(sr, "_ARTIFACTS", tmp_path / "reports")


def _voids(tmp_path):
    # Three voids at z ~ 0.05-0.10 around (180, 30); radius 20 Mpc -> ~4-8 deg on the sky.
    path = tmp_path / "sdss_void_catalog.csv"
    pd.DataFrame(
        {
            "cosmo": ["Planck2018"] * 3,
            "prune": ["VIDE"] * 3,
            "ra": [180.0, 186.0, 174.0],
            "dec": [30.0, 30.0, 30.0],
            "z_void": [0.05, 0.08, 0.10],
            "reff_mpc": [20.0, 20.0, 20.0],
        }
    ).to_csv(path, index=False)
    return path


def _localized(tmp_path, n=12):
    rng = np.random.default_rng(3)
    z = np.linspace(0.06, 0.6, n)
    ra = np.r_[np.full(4, 180.0), np.full(4, 180.0) + 2.0, np.full(n - 8, 20.0)]
    dec = np.r_[np.full(4, 30.0), np.full(4, 30.0), np.full(n - 8, -40.0)]
    ism = np.full(n, 40.0)
    dm = 855.0 * z + 50.0 + ism + rng.normal(0.0, 30.0, n)
    path = tmp_path / "frb_localized_hostz.csv"
    pd.DataFrame(
        {
            "name": [f"FRB{i:03d}" for i in range(n)],
            "ra": ra,
            "dec": dec,
            "dm_obs": dm,
            "dm_err": 0.5,
            "dm_mw_ism": ism,
            "dm_mw_model": "NE2001 (test)",
            "z_host": z,
            "z_type": "spec",
            "telescope": "TEST",
            "refs": "test",
            "catalog_source": "synthetic",
        }
    ).to_csv(path, index=False)
    return path


# --- catalog build -----------------------------------------------------------------------
def test_build_keeps_only_spectroscopic_hosts():
    base = pd.DataFrame(
        {
            "Name": ["FRB20000001A", "FRB20000002A", "FRB20000003A", "FRB20000004A", "FRB20000005A", "FRB20000006A"],
            "ra": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "dec": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            "DM": [300.0, 400.0, 500.0, 600.0, 700.0, 800.0],
            "DM_err": [0.1] * 6,
            "z": [0.1, 0.2, 0.3, np.nan, 0.5, 0.6],
            "telescope": ["ASKAP"] * 6,
            "refs": ["x"] * 6,
        }
    )
    hosts = {
        "FRB20000001A": {"redshift": {"z": 0.1, "z_spec": 0.1}},
        "FRB20000002A": {"redshift": {"z": 0.2, "z_phot": 0.2}},  # photometric only -> drop
        "FRB20000003A": {"redshift": {"z": 0.3, "z_spec": 0.35}},  # disagrees with base z -> drop
        "FRB20000005A": {"redshift": {"z": 0.5, "z_spec": 0.5}},  # no DMISM -> drop
        # FRB20000006A: no host JSON -> drop
    }

    def fake(url):
        m = re.search(r"(FRB\d{8}[A-Z])(_host)?\.json$", url)
        name, is_host = m.group(1), bool(m.group(2))
        if is_host:
            return hosts.get(name)
        return {"DMISM": {"value": 35.0}} if name == "FRB20000001A" else {}

    frame, stats = fetcher.build_localized_frbs_frame(base, fetch_json=fake)
    assert list(frame["name"]) == ["FRB20000001A"]
    assert frame["z_type"].tolist() == ["spec"] and frame["dm_mw_ism"].tolist() == [35.0]
    assert stats == {"base_rows": 6, "with_z": 5, "no_host_json": 1, "no_z_spec": 1,
                     "z_mismatch": 1, "no_dm_ism": 1, "kept": 1}


def test_sharma_builder_rejects_non_spec():
    base = pd.DataFrame(
        {
            "FRB": ["FRB 1", "FRB 2"],
            "ra[deg]": [1.0, 2.0],
            "dec[deg]": [3.0, 4.0],
            "DMobs": [300.0, 400.0],
            "DM_MW": [30.0, 40.0],
            "z_sample": [0.1, 0.2],
            "survey": ["DSA-110", "CHIME"],
            "Reference": ["a", "b"],
            "redshift_type": ["spec", "phot"],
        }
    )
    frame, stats = fetcher.build_localized_sharma_frame(base)
    assert frame["name"].tolist() == ["FRB1"] and stats["not_spec"] == 1


def test_localized_loader_rejects_dm_inferred_and_subtracts_ism(tmp_path):
    path = tmp_path / "frb_localized_hostz.csv"
    pd.DataFrame(
        {
            "ra": [1.0, 2.0, 3.0, 4.0],
            "dec": [0.0, 0.0, 0.0, 0.0],
            "dm_obs": [500.0, 600.0, 700.0, 800.0],
            "dm_mw_ism": [50.0, 50.0, 50.0, np.nan],
            "z_host": [0.3, 0.4, 0.0, 0.5],
            "z_type": ["spec", "dm", "spec", "spec"],
        }
    ).to_csv(path, index=False)
    frame = cat.load_localized_frb_catalog(path)
    assert len(frame) == 1 and frame.attrs["n_rejected"] == 3
    assert frame["DM"].iloc[0] == pytest.approx(450.0)


def test_localized_loader_refuses_chime_table(tmp_path):
    path = tmp_path / "chime_frb_catalog.csv"
    pd.DataFrame({"ra": [1.0], "dec": [2.0], "dm_fitb": [300.0]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="not a localized host-z catalog"):
        cat.load_localized_frb_catalog(path)


def test_macquart_sigma_budget():
    s = cat.macquart_sigma(np.array([0.25]), np.array([50.0]), np.array([0.0]))
    expect = np.sqrt((0.2 * 855 * 0.5) ** 2 + (0.2 * 50) ** 2 + (50 / 1.25) ** 2)
    assert s[0] == pytest.approx(expect)


# --- path classification -----------------------------------------------------------------
def test_classify_default_behaviour_unchanged(tmp_path):
    voids = cat.load_void_catalog(_voids(tmp_path))
    labels, _ = cat.classify_paths(np.array([180.0, 20.0]), np.array([30.0, -40.0]), voids)
    assert labels.tolist() == ["void_center", "filament"]  # no footprint label without the new kwargs


def test_classify_foreground_and_footprint(tmp_path):
    voids = cat.load_void_catalog(_voids(tmp_path))
    ra = np.array([180.0, 180.0, 20.0])
    dec = np.array([30.0, 30.0, -40.0])
    z = np.array([0.30, 0.03, 0.30])  # second host sits in front of every void
    labels, _ = cat.classify_paths(ra, dec, voids, frb_z=z, footprint_sep_deg=6.0)
    assert labels.tolist() == ["void_center", "filament", "outside_footprint"]


def test_zenodo_void_parser():
    text = (
        "# x y z redshift ra dec radius x1\n"
        "1 2 3 0.10 148.8 58.6 23.9 0\n"
        "4 5 6 0.09 193.5 18.0 24.2 0\n"
    )
    frame = fetcher._parse_void_zobovoids(text)
    assert frame["z_void"].tolist() == [0.10, 0.09] and frame["reff_mpc"].tolist() == [23.9, 24.2]


# --- residual engine ---------------------------------------------------------------------
def test_frb_dm_localized_residuals_by_path(tmp_path, monkeypatch):
    loc = _localized(tmp_path)
    void = _voids(tmp_path)
    monkeypatch.setattr(fetcher, "ensure_localized_hostz_catalog", lambda **kw: (loc, "synthetic"))
    monkeypatch.setattr(fetcher, "DEFAULT_VOID_CSV", void)
    rep = sr.run_superblock_residual(
        "FRB_DM", "Analyze DM Residuals by Path", {"frb_catalog": "frbs_repo", "frb_void_maps": "no"}
    )
    assert rep["N"] == 12 and rep["independent_host_z"] is True
    assert rep["chi2_Lambda"] is not None and rep["chi2_SB"] is None
    assert rep["score"]["kernel"] == "observational_residual_no_S_k"
    assert rep["verdict"] == "inconclusive" and rep["template"] == "E"
    mix = rep["frb_localized"]["path_mix"]
    assert sum(mix.values()) == 12 and mix.get("outside_footprint") == 4
    assert rep["frb_localized"]["path_stats"]["outside_footprint"]["n"] == 4
    assert len(rep["rows"]) == 12
    assert any(n.startswith("independent_host_z=true") for n in rep["notes"])


def test_frb_dm_falls_back_to_chime_guard(tmp_path, monkeypatch):
    def boom(**kw):
        raise FileNotFoundError("offline")

    chime = tmp_path / "chime_frb_catalog.csv"
    pd.DataFrame(
        {"ra": np.linspace(170, 190, 10), "dec": np.full(10, 30.0), "dm_fitb": np.linspace(300, 900, 10)}
    ).to_csv(chime, index=False)
    void = _voids(tmp_path)
    monkeypatch.setattr(fetcher, "ensure_localized_hostz_catalog", boom)
    monkeypatch.setattr(fetcher, "ensure_merged_hostz_catalog", boom)
    monkeypatch.setattr(fetcher, "resolve_dataset_paths", lambda **kw: (chime, void))
    rep = sr.run_superblock_residual("FRB_DM", "Analyze DM Residuals by Path", {})
    assert rep["chi2_Lambda"] is None and rep["residual_amplitude"] is None
    assert any("independent_host_z=false" in n for n in rep["notes"])
    assert any(n.startswith("localized_hostz_unavailable=offline") for n in rep["notes"])


def test_chime_option_skips_localized(tmp_path, monkeypatch):
    called = []
    monkeypatch.setattr(fetcher, "ensure_localized_hostz_catalog", lambda **kw: called.append(1))
    monkeypatch.setattr(sr, "_load_frb_chime", lambda: (None, None, None, None, ["chime"]))
    sr._load_frb({"frb_catalog": "chime"})
    assert called == []


def test_resolver_never_hands_localized_file_to_chime_loader(tmp_path, monkeypatch):
    (tmp_path / "frb_localized_hostz.csv").write_text("x\n" * 200)
    monkeypatch.setattr(fetcher, "list_dataset_files", lambda directory=None: [tmp_path / "frb_localized_hostz.csv"])
    assert not [p for p in fetcher.list_dataset_files() if fetcher._looks_like_frb(p) and not fetcher._is_localized_hostz(p)]


# --- REPOS contract ----------------------------------------------------------------------
@pytest.mark.parametrize("key", ["frb_localized_hostz", "frb_localized_hostz_sharma2026"])
def test_repos_entries_are_pinned_csv(key):
    from menus.empirical_tests import tests as empirical

    repo = empirical.REPOS[key]
    assert {"description", "url", "local_csv", "type", "parser"} <= set(repo)
    assert repo["type"] == "csv" and repo["parser"] == "parse_generic_csv"
    assert re.search(r"/[0-9a-f]{40}/", repo["url"]), "URL must pin a commit"


def test_real_localized_catalog_if_built():
    if not fetcher.LOCALIZED_FRB_CSV.is_file():
        pytest.skip("datasets/frb/frb_localized_hostz.csv not built")
    frame = cat.load_localized_frb_catalog(fetcher.LOCALIZED_FRB_CSV)
    assert len(frame) >= 50 and (frame["z_type"] == "spec").all() and (frame["z_host"] > 0).all()


# --- void radius units (Douglass+ 2023 radii are comoving h^-1 Mpc) --------------------------
def test_hinv_mpc_conversion():
    assert cat.hinv_mpc_to_mpc(np.array([67.36]), h=0.6736)[0] == pytest.approx(100.0)
    assert cat.VOID_CATALOG_H == pytest.approx(0.6736) and cat.VOID_CATALOG_OMEGA_M == pytest.approx(0.315)


def test_comoving_distance_matches_douglass_coordinates():
    # First V2/VIDE Planck2018 void in zobovoids.dat: (x, y, z) in h^-1 Mpc at redshift 0.1026062817805176.
    r_hinv = np.sqrt(133.84523607340807**2 + 80.94761509328801**2 + 256.0188733511453**2)
    dc_hinv = cat.comoving_distance_mpc(np.array([0.1026062817805176]), h=1.0)[0]
    assert dc_hinv == pytest.approx(r_hinv, rel=1e-4)


def test_void_angular_radius_is_h_independent_and_larger_than_old():
    r, z = np.array([20.0]), np.array([0.1])
    t1 = cat.void_angular_radius_deg(r, z, h=0.6736)[0]
    t2 = cat.void_angular_radius_deg(r, z, h=1.0)[0]
    assert t1 == pytest.approx(t2, rel=1e-9)  # R and D_C both scale as 1/h
    old = np.degrees(np.arctan2(20.0, cat._angular_diameter_distance_mpc(z)[0]))
    assert 1.3 < t1 / old < 1.4  # old code treated h^-1 Mpc as Mpc and used D_A(H0=70)


def test_default_catalog_is_merged_and_aliases(tmp_path, monkeypatch):
    seen = []
    loc = _localized(tmp_path)
    monkeypatch.setattr(fetcher, "ensure_merged_hostz_catalog", lambda **kw: seen.append("merged") or (loc, "m", {}))
    monkeypatch.setattr(
        fetcher, "ensure_localized_hostz_catalog", lambda **kw: seen.append(kw.get("source")) or (loc, "s")
    )
    monkeypatch.setattr(fetcher, "DEFAULT_VOID_CSV", _voids(tmp_path))
    for opt in ({}, {"frb_catalog": "frbs_repo"}, {"frb_catalog": "localized"}, {"frb_catalog": "sharma"},
                {"frb_catalog": "sharma2026"}):
        sr._load_frb({**opt, "frb_void_maps": "no"})
    assert seen == ["merged", "frbs", "frbs", "sharma2026", "sharma2026"]
