"""Materialize curated Belle II / HFLAV anchors under datasets/belle_ii/."""

from __future__ import annotations

from pathlib import Path

from menus.particle.belle.echo import DATASETS_DIR, REPOS, materialize_curated

DOWNLOAD_ACTION = "Cache Belle II / HFLAV Anchors"


def download_belle_ii_anchors(*, force_refresh: bool = False, dest_dir: Path | None = None) -> dict[str, Path]:
    """Write the curated CSVs. dest_dir is accepted for symmetry with other fetchers."""
    _ = dest_dir
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    written = materialize_curated(force=force_refresh)
    print(f"[Superblock Residual Engine] Belle II curated anchors in {DATASETS_DIR}:")
    for key, path in written.items():
        print(f"  {key}: {path}  ({REPOS[key]['reference']})")
    return written
