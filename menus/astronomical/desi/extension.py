"""
DESI DR2 BAO residuals ↔ research_tool.py

Every live DESI action is scored by the Superblock residual engine
(``superblock_residual._load_desi`` → ``menus.astronomical.desi.joint.score_desi``; DESI DR2 tables cached
under datasets/desi/, Pantheon+ under datasets/desi/pantheonplus/ for the Joint DESI+SN+Planck Fit).
"""

from __future__ import annotations

from menus.astronomical.desi.fetcher import DEFAULT_COBAYA_ROOT
from menus.astronomical.desi.joint import JOINT_ACTION
from menus.astronomical.desi.loader import TRACER

MODULE_TAG = "DESI_BAO"
SUBMENU_TITLE = "DESI DR2 BAO Residuals"

MENU_ACTIONS = [
    "Real DESI DR2 Scan (Cobaya)",
    "Healpy Dipole Fit",
    "Change-Point Detection",
    "Joint DESI+SN+Planck Fit",
    "DESI Catalog → LSS Grid",
]

_TRACER_CHOICES = [
    "ALL_GCcomb",
    "BGS_BRIGHT-21.35_GCcomb",
    "LRG_GCcomb_z0.4-0.6",
    "LRG_GCcomb_z0.6-0.8",
    "ELG_LOPnotqso_GCcomb_z1.1-1.6",
    "QSO_GCcomb",
    "Lya_GCcomb",
]


def is_module_selection(repo: str | None) -> bool:
    return repo == MODULE_TAG


def entry_fields(action: str) -> list[dict]:
    """Form fields for DESI residual actions."""
    fields = [
        {
            "key": "tracer",
            "label": "DESI DR2 tracer",
            "default": TRACER,
            "required": False,
            "hint": "Live DR2 tables from datasets/desi/bao_data/desi_bao_dr2 (scoring always uses the 13-point ALL_GCcomb vector)",
            "choices": _TRACER_CHOICES,
        },
        {
            "key": "desi_all_models",
            "label": "Fit every model row (incl. lid+Q+eta+brake)",
            "default": "yes",
            "required": False,
            "hint": "no = LCDM, CPL, SB lid+eta, fitted brake and the three fixed Omega_orb=0.02 brake forms",
            "choices": ["yes", "no"],
        },
    ]
    if action == JOINT_ACTION:
        fields += [
            {
                "key": "desi_cmb_prior",
                "label": "Planck compressed prior",
                "default": "chen2019",
                "required": False,
                "hint": "chen2019 = (R, l_A, omega_b) Chen+2019; desi_theta = DESI DR2 (theta*, omega_b, omega_bc)",
                "choices": ["chen2019", "desi_theta", "none"],
            },
            {
                "key": "desi_sn",
                "label": "Supernovae",
                "default": "pantheonplus",
                "required": False,
                "hint": "Pantheon+SH0ES STAT+SYS, z_HD > 0.01, M_B marginalised analytically",
                "choices": ["pantheonplus", "none"],
            },
            {
                "key": "desi_theta_crosscheck",
                "label": "Also run the 2026-11-17 DESI theta* prior cross-check",
                "default": "yes",
                "required": False,
                "hint": "Repeats LCDM / CPL / SB fits with the DESI DR2 compressed CMB prior",
                "choices": ["yes", "no"],
            },
        ]
    return fields


def entry_instructions(action: str) -> list[str]:
    """Short help bullets shown above the DESI BAO entry form."""
    lines = [
        "Live DR2 only: clone Cobaya bao_data → datasets/desi/bao_data (desi_bao_dr2/); pinned raw files are the fallback.",
        f"Default Cobaya path: {DEFAULT_COBAYA_ROOT}",
        "Scores the full 13-point DESI DR2 vector against the Planck 2018 flat-LCDM baseline (full covariance),",
        "then compares LCDM, CPL w0wa and the SB ledger + angular-momentum-friction rows on DESI alone.",
        "Reports: artifacts/superblock_residuals/DESI_BAO_*.json",
    ]
    if action == JOINT_ACTION:
        lines.insert(4, "Joint: + Pantheon+ (datasets/desi/pantheonplus, 33 MB, M_B marginalised) + Planck 2018 distance priors.")
    return lines


def run_action(selection: str, show_plots: bool = True, options: dict | None = None) -> str | None:
    """Run a DESI action through the Superblock residual engine."""
    from superblock_mode import CONTINUE, begin_live_action

    _ = show_plots
    routed = begin_live_action(MODULE_TAG, selection, options)
    if routed is CONTINUE:
        print(f"[Superblock Residual Engine] Unknown DESI action: {selection}")
        return None
    if isinstance(routed, dict):
        return routed.get("report_path")
    return routed
