"""LHCb menu actions: routing, config and residual-engine loading (v5 follow-up)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib
matplotlib.use("Agg")

from superblock_mode import classify_action
from menus.particle.lhcb import extension as lhcb


def test_lhcb_menu_actions_route_and_have_config():
    for action in lhcb.MENU_ACTIONS:
        route = classify_action(lhcb.MODULE_TAG, action)
        if action == lhcb.DOWNLOAD_ACTION:
            assert route == "loader"
            continue
        assert route == "residual", action
        assert action in lhcb._ACTION_CONFIG, action


def test_lhcb_plot_flags():
    assert lhcb._ACTION_CONFIG["Score Flavor Residuals"]["plot"] is False
    assert lhcb._ACTION_CONFIG["Plot Flavor Residuals"]["plot"] is True
    assert lhcb._ACTION_CONFIG["Full Flavor Residual Report"]["plot"] is True


def test_lhcb_graphics_default_is_popup():
    fields = {field["key"]: field for field in lhcb.entry_fields("Score Flavor Residuals")}
    assert fields["show_graphics"]["default"] == "popup"
    assert fields["show_graphics"]["choices"][0] == "popup"


def test_score_opens_plot_only_for_popup(monkeypatch):
    monkeypatch.setattr(
        "superblock_mode.begin_live_action",
        lambda *args, **kwargs: {"report_path": "r.json", "N": 8},
    )
    seen = []
    monkeypatch.setattr(
        lhcb,
        "_plot_residual_report",
        lambda report, options, show_popup: seen.append(show_popup) or "plot.png",
    )

    lhcb.run_action("Score Flavor Residuals", options={"show_graphics": "artifacts"})
    assert seen == []

    lhcb.run_action("Score Flavor Residuals", options={"show_graphics": "popup"})
    assert seen == [True]

    lhcb.run_action("Plot Flavor Residuals", options={"show_graphics": "artifacts"})
    assert seen == [True, False]


def test_lhcb_old_action_names_removed():
    for old in ("Run Tav-Echo Correlation", "Plot Residuals vs Kernel", "Full Analysis (Stats + Plot)"):
        assert old not in lhcb.MENU_ACTIONS
        assert old not in lhcb._ACTION_CONFIG


def test_residual_engine_loads_lhcb(tmp_path):
    from menus.particle.lhcb.flavor import save_default_dataset
    from superblock_residual import _load_lhcb

    path = tmp_path / "lhcb.npy"
    save_default_dataset(path, n_bins=12)
    D, B, sigma, q2, notes = _load_lhcb({"data_file": str(path)})
    assert D is not None and B is not None and sigma is not None
    assert D.size == B.size == sigma.size == q2.size >= 6


def test_runner_selects_tkagg_before_pyplot():
    import subprocess

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = os.environ.copy()
    env["PYTHONPATH"] = root + os.pathsep + env.get("PYTHONPATH", "")
    env.pop("MPLBACKEND", None)
    code = (
        "import matplotlib\n"
        "import sb_research.runner\n"
        "assert matplotlib.get_backend().lower() == 'tkagg', matplotlib.get_backend()\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        cwd=root,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_full_report_writes_plot(tmp_path, monkeypatch):
    from menus.particle.lhcb import flavor
    from menus.particle.lhcb.flavor import save_default_dataset

    monkeypatch.setattr(flavor, "ARTIFACTS_DIR", tmp_path)
    path = tmp_path / "lhcb.npy"
    save_default_dataset(path, n_bins=12)
    report = {"verdict": "x", "N": 12}
    out = lhcb._plot_residual_report(report, {"data_file": str(path)}, show_popup=False)
    assert out and os.path.isfile(out)
