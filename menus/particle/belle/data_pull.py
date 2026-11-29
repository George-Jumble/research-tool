"""Belle II (Meson Oscillation) — local / HEPData placeholder."""

from __future__ import annotations

from sb_research.data_pull_common import COMMON_BATCH_HINT, standard_entry_fields

MENU_LABEL = "Belle II (Meson Oscillation)"


def entry_instructions() -> list[str]:
    return [
        "Live path: use the Belle II (Meson Oscillation) submenu (limits-only grounding echo).",
        "Curated HFLAV / Belle II anchors are cached under datasets/belle_ii/.",
        "Legacy local .root / .csv pull remains a placeholder; prefer the submenu Cache action.",
        COMMON_BATCH_HINT,
    ]


def entry_fields() -> list[dict]:
    return standard_entry_fields(MENU_LABEL)


def fetch_and_graph(query: str, params: dict | None = None) -> None:
    print(f"[Superblock Residual Engine] {MENU_LABEL}: local fetch not fully wired for {query!r}")