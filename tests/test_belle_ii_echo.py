"""Belle II grounding-echo menu: limits-only, mixing primary, charged-B null, blinding."""

from __future__ import annotations

from superblock_mode import classify_action
from sb_research.menu_tree import build_menu_tree
from sb_research import registry
from sb_shared.dataset_registry import get_provider


def test_belle_ii_is_on_the_particle_menu():
    import menus.particle.belle.extension as belle

    domains, repos, submenus, action_map = build_menu_tree()
    assert belle.SUBMENU_TITLE in repos["Particle (Dynamic Refresh)"]
    assert belle.SUBMENU_TITLE in submenus
    for action in belle.MENU_ACTIONS:
        assert action in submenus[belle.SUBMENU_TITLE]
        assert action_map[action] == belle.MODULE_TAG
    assert "BELLE_II" in registry.MODULE_EXTENSIONS
    assert classify_action("BELLE_II", belle.DOWNLOAD_ACTION) == "loader"
    assert classify_action("BELLE_II", belle.LIMITS_ACTION) == "keep"
    assert classify_action("BELLE_II", belle.NULL_ACTION) == "keep"
    # Not a Template C residual path.
    assert classify_action("BELLE_II", belle.LIMITS_ACTION) != "residual"


def test_belle_ii_repos_load_or_download_curated(tmp_path, monkeypatch):
    from menus.particle.belle import echo

    monkeypatch.setattr(echo, "DATASETS_DIR", tmp_path)
    written = echo.materialize_curated(force=True)
    assert set(written) == set(echo.REPOS)
    for key, meta in echo.REPOS.items():
        assert meta["url"] is None
        assert meta["type"] == "curated"
        frame = echo.load_or_download(key, force=True)
        assert "observable" in frame.columns
        assert "value" in frame.columns
        assert "unc" in frame.columns
        assert "reference" in frame.columns
        assert not frame.empty


def test_belle_ii_limits_only_is_blinded_and_underived(tmp_path, monkeypatch):
    from menus.particle.belle import echo

    monkeypatch.setattr(echo, "DATASETS_DIR", tmp_path)
    report = echo.run_limits_only(blinded=True, force=True)
    assert report["analysis"] == "LIMITS_ONLY"
    assert report["verdict"] == "LIMITS_ONLY"
    assert report["primary_channel"] == "mixing"
    assert report["control_channel"] == "charged_B"
    assert report["epsilon_status"] == "UNDERIVED"
    assert report["tau_r_status"] == "UNDERIVED"
    assert report["blinded"] is True
    assert report["discovery_claim"] is False
    assert report["pass_emitted"] is False
    assert report["facing"] == "BLINDED"
    lim = report["hflav_tick_scale_limit"]
    assert lim["status"] == "LIMIT"
    assert lim["arithmetic"] == "estimate"
    assert lim["ci95_lo"] < lim["ci95_hi"]
    assert report["no_signalling"]["pass"] is True
    ctrl = report["charged_b_null"]
    assert ctrl["echo_applied"] is False
    assert ctrl["consistent_with_zero"] is True


def test_belle_ii_no_signalling_and_even_template():
    from menus.particle.belle.echo import f_template, no_signalling_check, parity_check
    import numpy as np

    ns = no_signalling_check()
    assert ns["pass"] is True
    par = parity_check()
    assert par["even_residual"] < 1e-12
    assert abs(par["overlap_cos_with_t"]) < 1e-8
    t = np.array([-2.0, 0.0, 2.0])
    f = f_template(t, 1.517)
    assert f[0] == f[-1]
    assert f[1] == 0.0


def test_belle_ii_dataset_provider_lists_repos():
    provider = get_provider("BELLE_II")
    assert provider is not None
    assert provider.module_tag == "BELLE_II"
    ids = {t.id for t in provider.list_fetchable()}
    assert "belle_ii:hflav_charmonium_sc" in ids
    assert "belle_ii:belle2_charged_b_null" in ids


def test_belle_ii_run_action_writes_report(tmp_path, monkeypatch):
    import menus.particle.belle.echo as echo
    import menus.particle.belle.extension as ext

    monkeypatch.setattr(echo, "DATASETS_DIR", tmp_path / "data")
    monkeypatch.setattr(echo, "DEFAULT_ARTIFACTS", tmp_path / "art")
    monkeypatch.setattr(ext, "DEFAULT_ARTIFACTS", tmp_path / "art")
    path = ext.run_action(
        ext.LIMITS_ACTION,
        show_plots=False,
        options={"blinded": "yes", "output_name": "echo_test.json"},
    )
    assert path is not None
    text = (tmp_path / "art" / "echo_test.json").read_text(encoding="utf-8")
    assert "LIMITS_ONLY" in text
    assert "UNDERIVED" in text
    assert "discovery_claim" in text
