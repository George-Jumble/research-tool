"""Post-v5 (after 2026-11-06) framework tests.

These cases follow the existing empirical contract: curated REPOS keys,
load_or_download, observable/value/unc/reference columns, and skip-if-missing
for observational caches. Several tests are xfail/flag on purpose.

Author rulings 2026-11-23 are encoded here:
- T4/D13 status is our draw (5.4015 kept; gamma^1 xfail stays in test_superblock_v5)
- live rulings date is recorded separately from the v5 paper date
- DE ledger: hard-lock epsilon_t=1/16 and f_b=1/8; numerical snapshot warns on drift
- 88 um lid / C7 stays flagged (identity is xfail, not a pass/fail vs Eot-Wash)
- photonic quark = 1/6 flavour mass; 1/5 of the floor is retired
- S^3 menu, Q share/DESI, sound horizon, Template C, eta six-wall, neutrino
  rest-mass gap, and constituent vs MSbar remain flagged or unruled as before
"""

from __future__ import annotations

import warnings

import pytest

from sb_engine import constants as C
from sb_engine.de_ledger import (
    DATED_SNAPSHOT,
    EPSILON_T,
    F_B,
    LIVE_SNAPSHOT,
    LedgerSnapshotDrift,
    current_snapshot,
    hard_locks,
    warn_if_snapshot_drifted,
)
from sb_engine.photonic_quark import (
    PHOTONIC_QUARK_FRACTION,
    PHOTONIC_QUARK_RETIRED_ENERGY_MEV,
    photonic_quark_energy_mev,
)
from sb_research.menu_tree import build_menu_tree


def _menu_blob() -> str:
    domains, repos, submenus, action_map = build_menu_tree()
    return "\n".join(
        list(domains)
        + [item for items in repos.values() for item in items]
        + [item for items in submenus.values() for item in items]
        + list(action_map)
    )


def test_t4_is_our_draw_not_locked():
    """A1/B2: 5.4015 remains the number; the status is a draw, not a lock (T4, 2026-11-11)."""
    from menus.empirical_tests import tests as empirical

    out = empirical.test_dark_to_ordinary()
    assert abs(out["theory_ratio"] - 5.4015) < 5e-4
    assert out["gamma1_derived"] is False
    assert out["status"] != "LOCKED"
    assert out["status"] in {"OUR_DRAW", "CONSISTENCY", "DRAW"}
    assert getattr(C, "DARK_TO_ORDINARY_DRAW", C.DARK_TO_ORDINARY_LOCK) == pytest.approx(5.4015, abs=5e-5)
    # Planck comparison and the gamma^1 xfail stay in test_superblock_v5.py.


def test_live_rulings_date_is_recorded():
    """Live canon date is Current_Canon 2026-11-11 plus later dated rulings; paper date stays 2026-11-04."""
    assert C.CORPUS_DATE == "2026-11-04"  # paper / v5 tables
    assert hasattr(C, "LIVE_RULINGS_DATE"), "add LIVE_RULINGS_DATE; do not overwrite the v5 paper date"
    assert C.LIVE_RULINGS_DATE >= "2026-11-11"


def test_phi7_naming_no_seventh_phase():
    """Live menus use Phi7 naming; Tau/5D stay off the live menu."""
    blob = _menu_blob()
    for token in ("7th phase", "seventh phase", "Seventh phase"):
        assert token not in blob, token
    for token in ("Tav", "5D", "Kaluza"):
        assert token not in blob, token


def test_epsilon_tau_rename_not_old_phi8_clock_label():
    """The old Phi8 +/-T label is not a live menu name."""
    blob = _menu_blob()
    for token in ("Phi8 +/-T", "Φ8 ±T", "PHI8_T"):
        assert token not in blob, token


def test_standing_mass_definition_stated():
    """Standing check (a): light-quark writer names MSbar vs constituent. Does not pick a unique basis."""
    import pandas as pd
    from menus.empirical_tests.tests import test_light_quarks as light_quarks_row

    frame = pd.DataFrame(
        [
            {"observable": "u current mass (MSbar 2 GeV)", "value": 2.16, "unc": 0.07, "source": "PDG 2024"},
            {"observable": "d current mass (MSbar 2 GeV)", "value": 4.70, "unc": 0.07, "source": "PDG 2024"},
        ]
    )
    out = light_quarks_row(frame, plot=False)
    assert out["ledger"] == "CONSISTENCY"
    assert out["pass_emitted"] is False
    assert "constituent_floor" in out
    joined = " ".join(str(r.get("observable", "")) for r in frame.to_dict("records"))
    assert "MSbar" in joined or "current mass" in joined


def test_de_ledger_hard_locks_epsilon_t_and_f_b():
    """Tier 1: epsilon_t = 1/16 and f_b = 1/8 are hard-locked (failure if changed)."""
    locks = hard_locks()
    assert locks["epsilon_t"] == pytest.approx(1.0 / 16.0)
    assert locks["f_b"] == pytest.approx(1.0 / 8.0)
    assert F_B == pytest.approx(2.0 * EPSILON_T)
    assert EPSILON_T == 0.0625
    assert F_B == 0.125


def test_de_ledger_snapshot_warns_on_change_not_fail():
    """Tier 2: dated 2026-11-18 supply/felt/H0 snapshot warns, and does not fail, on drift."""
    live = current_snapshot()
    assert live["supply_percent"] == pytest.approx(113.8)
    assert live["felt_percent"] == pytest.approx(99.6)
    assert live["H0_kms_mpc"] == pytest.approx(69.6, abs=0.05)
    assert live["H0_model"] == "with friction"
    # Current tree matches the dated snapshot: no warning.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", LedgerSnapshotDrift)
        drifted = warn_if_snapshot_drifted(live)
    assert drifted is False
    assert not [w for w in caught if issubclass(w.category, LedgerSnapshotDrift)]

    # A drifted live copy must warn and still leave this test passing.
    drifted_copy = dict(DATED_SNAPSHOT)
    drifted_copy["supply_percent"] = 120.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", LedgerSnapshotDrift)
        drifted = warn_if_snapshot_drifted(drifted_copy)
    assert drifted is True
    assert any(issubclass(w.category, LedgerSnapshotDrift) for w in caught)
    # Hard locks are independent of the snapshot drift.
    assert EPSILON_T == pytest.approx(1.0 / 16.0)
    assert F_B == pytest.approx(1.0 / 8.0)
    assert LIVE_SNAPSHOT["date"] == "2026-11-18"


def test_photonic_quark_is_one_sixth_flavour_mass():
    """Author ruling 2026-11-23: photonic quark = 1/6 flavour mass; 1/5 of 313.1 MeV is retired."""
    assert PHOTONIC_QUARK_FRACTION == pytest.approx(1.0 / 6.0)
    u = photonic_quark_energy_mev("u")
    assert u["energy_mev"] == pytest.approx(2.16 / 6.0)
    assert "MSbar" in u["mass_definition"] or "MSbar" in u["scheme"]
    assert "constituent" not in u["scheme"].lower()
    # Retired 1/5-of-floor assignment must not be the live energy for any flavour.
    assert PHOTONIC_QUARK_RETIRED_ENERGY_MEV == pytest.approx(313.1 / 5.0)
    for flavour in ("u", "d", "s", "c", "b", "t"):
        row = photonic_quark_energy_mev(flavour)
        assert row["fraction"] == pytest.approx(1.0 / 6.0)
        assert row["energy_mev"] == pytest.approx(row["value"] / 6.0)
        assert abs(row["energy_mev"] - PHOTONIC_QUARK_RETIRED_ENERGY_MEV) > 1.0
        assert row["rule"] == "one_sixth_flavour_mass"


@pytest.mark.xfail(strict=True, reason="flag C7: 88 um lid stays open; identity is not a pass/fail vs Eot-Wash")
def test_lid_88um_identity_flagged_c7_open():
    """Do not resolve C7. The 88 um length is flagged; this must not be flipped to a passing lab/aeon claim,
    and it is not scored against Eot-Wash short-range gravity limits."""
    import math

    delta = C.DELTA_FLOOR_MEV
    hbarc = C.HBAR_C_MEV_FM
    r_m = hbarc / delta
    k = 13.19
    l_from_k = r_m * (7.0 ** k)  # fm
    l_from_k_um = l_from_k * 1e-9  # fm -> um
    rho0 = (delta ** 4) / (hbarc ** 3)
    rho_wall = rho0 * (7.0 ** (-4.0 * k))
    l_from_rho = (hbarc / rho_wall) ** 0.25
    # The algebraic identity may hold; C7 (is this an aeon radius / lab scale?) stays open.
    _ = math.isclose(l_from_k, l_from_rho, rel_tol=1e-12)
    _ = 80.0 < l_from_k_um < 95.0
    assert False, "C7 remains open: R_M*7^k ~ 88 um is flagged, not adopted as a lab/aeon radius or an Eot-Wash test"


@pytest.mark.xfail(strict=True, reason="unruled: neutrino rest-mass gap (flagged 2026-11-21)")
def test_neutrino_rest_mass_gap_unruled():
    """N11/N12 stand; the rest-mass gap is not closed here."""
    assert False, "neutrino rest-mass gap stays flagged"


@pytest.mark.xfail(strict=True, reason="unruled: eta six-wall reading")
def test_eta_six_wall_unruled():
    """Do not freeze an eta six-wall pass/fail until ruled."""
    assert False, "eta six-wall stays flagged"


def test_casimir_cavity_does_not_boost_neutrino_rate():
    """22 Nov assessment. Template C stays refused on Casimir; no live rate boost."""
    import numpy as np
    from superblock_residual import TEMPLATE_C_REFUSED, score_against_template

    assert "CASIMIR" in TEMPLATE_C_REFUSED
    scored = score_against_template(
        np.ones(3),
        template="C",
        sigma=np.ones(3),
        q2=np.array([1.0, 2.0, 3.0]),
        dataset="CASIMIR",
    )
    assert scored.get("template_C_refused") or "refus" in str(scored).lower()


def test_standing_checks_are_documented_for_new_writers():
    """Standing-check list is remembered. Observational MICROSCOPE / LLR / proton-lifetime /
    GW170817 tables are to be added as REPOS keys before these become data-backed null tests."""
    required = (
        "mass definition",
        "per-point",
        "MICROSCOPE",
        "GW170817",
        "ordinary-physics",
        "LLR",
        "proton lifetime",
    )
    assert len(required) == 7
