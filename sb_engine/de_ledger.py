"""Dark-energy ledger locks and a dated numerical snapshot.

Two tiers (author ruling 2026-11-23):

1. Hard lock (test failure if changed): epsilon_t = 1/16, f_b = 1/8.
2. Dated numerical snapshot (2026-11-18 ledger paper / 18 Nov rulings):
   supply 113.8%, felt 99.6%, H0 ≈ 69.6 with friction.
   A later edit of the live snapshot must WARN, not fail the suite.

This module does not close open items (Q share / DESI, sound horizon, eta six-wall).
"""

from __future__ import annotations

import warnings
from typing import Any

# ---------------------------------------------------------------------------
# Tier 1 — hard locks (author ruling; failure if changed)
# ---------------------------------------------------------------------------
EPSILON_T = 1.0 / 16.0  # 3 gluon-exchange half-bounces: 1/2 * (1/2)^3
F_B = 2.0 * EPSILON_T  # 1/8 drain fraction stored in Phi7

# ---------------------------------------------------------------------------
# Tier 2 — dated snapshot (warn, do not fail, if the live copy drifts)
# ---------------------------------------------------------------------------
SNAPSHOT_DATE = "2026-11-18"
SNAPSHOT_SOURCE = (
    "2026-11-18 Zenodo ledger paper / profile-memory rulings 2026-11-18; "
    "author snapshot-warning rule 2026-11-23"
)

# Frozen comparison copy. Do not "update" this dict to silence a warning;
# a changed live snapshot is supposed to warn.
DATED_SNAPSHOT: dict[str, Any] = {
    "date": SNAPSHOT_DATE,
    "supply_percent": 113.8,
    "felt_percent": 99.6,
    "H0_kms_mpc": 69.6,
    "H0_model": "with friction",
}

# Live copy used by the engine. Editing these numbers should warn in tests,
# not fail, as long as EPSILON_T and F_B stay locked.
LIVE_SNAPSHOT: dict[str, Any] = {
    "date": SNAPSHOT_DATE,
    "supply_percent": 113.8,
    "felt_percent": 99.6,
    "H0_kms_mpc": 69.6,
    "H0_model": "with friction",
}


class LedgerSnapshotDrift(UserWarning):
    """Live DE numerical snapshot differs from the dated 2026-11-18 copy."""


def hard_locks() -> dict[str, float]:
    return {"epsilon_t": EPSILON_T, "f_b": F_B}


def current_snapshot() -> dict[str, Any]:
    return dict(LIVE_SNAPSHOT)


def snapshot_drift_message(live: dict[str, Any] | None = None) -> str | None:
    """Return a warning message if the live snapshot drifted, else None."""
    live = current_snapshot() if live is None else dict(live)
    # Hard locks are not part of the warn-only comparison.
    if live == DATED_SNAPSHOT:
        return None
    return (
        f"DE ledger numerical snapshot differs from the dated {SNAPSHOT_DATE} "
        f"copy ({SNAPSHOT_SOURCE}). Live={live!r}; dated={DATED_SNAPSHOT!r}. "
        "This is a warning, not a test failure. epsilon_t=1/16 and f_b=1/8 stay hard-locked."
    )


def warn_if_snapshot_drifted(live: dict[str, Any] | None = None) -> bool:
    """Emit LedgerSnapshotDrift if live numbers changed. Always returns whether a drift was seen."""
    msg = snapshot_drift_message(live)
    if msg is None:
        return False
    warnings.warn(msg, LedgerSnapshotDrift, stacklevel=2)
    return True
