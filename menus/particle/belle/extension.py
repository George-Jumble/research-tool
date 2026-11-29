"""Belle II grounding-echo submenu (limits-only).

Download caches curated HFLAV / Belle II anchors under datasets/belle_ii/.
Analysis actions stay limits-only: epsilon and tau_r remain underived,
the mixing channel is primary, charged B is the null control, and blinding
is on by default. These actions are not scored by Template C.
"""

from __future__ import annotations

import json
from pathlib import Path

from menus.particle.belle.echo import DEFAULT_ARTIFACTS, run_limits_only
from menus.particle.belle.fetcher import DOWNLOAD_ACTION, download_belle_ii_anchors

MODULE_TAG = "BELLE_II"
SUBMENU_TITLE = "Belle II (Meson Oscillation)"

LIMITS_ACTION = "Run Limits-Only Echo Analysis"
NULL_ACTION = "Charged-B Null Control"

MENU_ACTIONS = [
    DOWNLOAD_ACTION,
    LIMITS_ACTION,
    NULL_ACTION,
]


def is_module_selection(repo: str | None) -> bool:
    return repo == MODULE_TAG


def _yes(value: str) -> bool:
    return str(value or "").strip().lower() in {"yes", "y", "true", "1"}


def _no(value: str) -> bool:
    return str(value or "").strip().lower() in {"no", "n", "false", "0"}


def entry_fields(action: str) -> list[dict]:
    if action == DOWNLOAD_ACTION:
        return [
            {
                "key": "force_refresh",
                "label": "Force refresh",
                "default": "no",
                "required": False,
                "hint": "yes = rewrite datasets/belle_ii/ curated CSVs",
                "choices": ["no", "yes"],
            }
        ]
    fields = [
        {
            "key": "blinded",
            "label": "Blinded analysis",
            "default": "yes",
            "required": False,
            "hint": "yes (default) = limits only, no detection claim",
            "choices": ["yes", "no"],
        },
        {
            "key": "output_name",
            "label": "JSON report name (optional)",
            "default": "belle_ii_echo_limits.json",
            "required": False,
            "hint": "Saved under artifacts/belle_ii/",
        },
    ]
    return fields


def entry_instructions(action: str) -> list[str]:
    if action == DOWNLOAD_ACTION:
        return [
            "Writes curated HFLAV / Belle II S, C and charged-B anchors into datasets/belle_ii/.",
            "Sources are published averages (url=None curated tables); no live HEPData fetch is required.",
            "Run the limits-only analysis after the cache exists.",
        ]
    if action == NULL_ACTION:
        return [
            "Charged B is the pre-registered null control: no coherent B0-B0bar pair, so the echo must vanish.",
            "Published S_CP and A_CP are compared with zero. The echo template is not applied.",
        ]
    return [
        "Limits-only analysis of the grounding echo. epsilon and the onset time remain underived.",
        "Primary channel: flavour-specific mixing. Charged B is the null control. Blinding is on by default.",
        "Tick-scale limits are formed from published S, C anchors. This is not a detection.",
        "Template C is not used. Ordinary control is standard QM (epsilon = 0) C=-1 correlations.",
    ]


def _write_report(report: dict, output_name: str) -> str:
    DEFAULT_ARTIFACTS.mkdir(parents=True, exist_ok=True)
    name = Path(output_name or "belle_ii_echo_limits.json").name
    if not name.endswith(".json"):
        name += ".json"
    path = DEFAULT_ARTIFACTS / name
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"[Superblock Residual Engine] Report saved: {path}")
    return str(path)


def _print_limits(report: dict) -> None:
    print(f"[Superblock Residual Engine] Belle II grounding echo — {report['analysis']}")
    print(f"  primary channel: {report['primary_channel']}")
    print(f"  control channel: {report['control_channel']}")
    print(f"  epsilon: {report['epsilon_status']}; onset time: {report['tau_r_status']}")
    print(f"  blinded: {report['blinded']}; facing: {report['facing']}")
    print(f"  discovery claim: {report['discovery_claim']}")
    ns = report.get("no_signalling") or {}
    print(f"  no-signalling max rel. diff: {ns.get('max_rel_diff')}  pass={ns.get('pass')}")
    ctrl = report.get("charged_b_null") or {}
    print(
        "  charged-B null: "
        f"S_CP pull={ctrl.get('S_CP_pull')}, A_CP pull={ctrl.get('A_CP_pull')}, "
        f"consistent_with_zero={ctrl.get('consistent_with_zero')}"
    )
    if report.get("blinded"):
        print("  numeric tick-scale intervals are stored in the JSON report; the facing view is blinded.")
    else:
        lim = report.get("hflav_tick_scale_limit") or {}
        print(
            "  HFLAV tick-scale limit [estimate]: "
            f"eps in [{lim.get('ci95_lo')}, {lim.get('ci95_hi')}] (95%)"
        )
    print(f"  note: {report.get('note')}")


def run_action(selection: str, show_plots: bool = True, options: dict | None = None) -> str | None:
    from superblock_mode import CONTINUE, begin_live_action

    _ = show_plots
    routed = begin_live_action(MODULE_TAG, selection, options)
    if routed is not CONTINUE:
        # Should not happen: BELLE_II analysis is a keeper, not Template C residual.
        if isinstance(routed, dict):
            return routed.get("report_path")
        return routed

    options = options or {}
    if selection == DOWNLOAD_ACTION:
        download_belle_ii_anchors(force_refresh=_yes(options.get("force_refresh", "no")))
        print("[Superblock Residual Engine] Next: Run Limits-Only Echo Analysis or Charged-B Null Control.")
        return None

    blinded = not _no(options.get("blinded", "yes"))
    report = run_limits_only(blinded=blinded, force=_yes(options.get("force_refresh", "no")))
    if selection == NULL_ACTION:
        # Still compute the full limits report so the control sits in the same ledger,
        # but the printed facing view emphasises the null control.
        report = dict(report)
        report["facing_action"] = NULL_ACTION
    _print_limits(report)
    return _write_report(report, options.get("output_name") or "belle_ii_echo_limits.json")
