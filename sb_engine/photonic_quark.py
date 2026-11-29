"""Photonic-quark energy rule (author ruling 2026-11-23).

Live assignment: one-sixth of the flavour's measured mass.
Mass definition is stated on every entry (standing check (a)).
This module does not choose a unique basis for the constituent vs MSbar flag;
the live photonic-quark inputs below are PDG running / MSbar (light: 2 GeV)
or the standard PDG running / pole labels given in the table.

The earlier 1/5-of-313.1-MeV (= 62.62 MeV) assignment is retired.
"""

from __future__ import annotations

from typing import Any

from sb_engine.constants import DELTA_FLOOR_MEV

PHOTONIC_QUARK_FRACTION = 1.0 / 6.0
PHOTONIC_QUARK_FRACTION_RETIRED = 1.0 / 5.0
PHOTONIC_QUARK_RETIRED_ENERGY_MEV = DELTA_FLOOR_MEV * PHOTONIC_QUARK_FRACTION_RETIRED  # 62.62
MASS_DEFINITION_NOTE = (
    "flavour mass, PDG 2024: light quarks are MSbar at 2 GeV (current masses); "
    "c and b are PDG running masses; t is the PDG pole mass. Not a constituent mass."
)

# Values already used in the research-tool light-quark table (u, d, s) plus
# the PDG running / pole figures used in the 2026-11-18 ledger notes (c, b, t).
PDG_FLAVOUR_MASS_MEV: dict[str, dict[str, Any]] = {
    "u": {"value": 2.16, "unc": 0.07, "scheme": "MSbar 2 GeV", "source": "PDG 2024"},
    "d": {"value": 4.70, "unc": 0.07, "scheme": "MSbar 2 GeV", "source": "PDG 2024"},
    "s": {"value": 93.5, "unc": 0.8, "scheme": "MSbar 2 GeV", "source": "PDG 2024"},
    "c": {"value": 1273.0, "unc": None, "scheme": "running (PDG)", "source": "PDG 2024"},
    "b": {"value": 4183.0, "unc": None, "scheme": "running (PDG)", "source": "PDG 2024"},
    "t": {"value": 172570.0, "unc": None, "scheme": "pole (PDG)", "source": "PDG 2024"},
}


def flavour_mass_mev(flavour: str) -> dict[str, Any]:
    key = flavour.strip().lower()
    if key not in PDG_FLAVOUR_MASS_MEV:
        raise KeyError(f"unknown flavour {flavour!r}")
    row = dict(PDG_FLAVOUR_MASS_MEV[key])
    row["flavour"] = key
    row["mass_definition"] = f"{row['scheme']}; {MASS_DEFINITION_NOTE}"
    return row


def photonic_quark_energy_mev(flavour: str) -> dict[str, Any]:
    """Live energy: (1/6) * flavour mass, with the mass definition named."""
    row = flavour_mass_mev(flavour)
    out = dict(row)
    out["fraction"] = PHOTONIC_QUARK_FRACTION
    out["energy_mev"] = float(row["value"]) * PHOTONIC_QUARK_FRACTION
    out["rule"] = "one_sixth_flavour_mass"
    out["retired_one_fifth_of_floor_mev"] = PHOTONIC_QUARK_RETIRED_ENERGY_MEV
    return out


def all_photonic_energies() -> dict[str, dict[str, Any]]:
    return {fl: photonic_quark_energy_mev(fl) for fl in PDG_FLAVOUR_MASS_MEV}
