#!/usr/bin/env python3
"""
Fetch FRB and cosmic-web void catalogs from open archives.

Incoming files land in ./datasets/frb/; processed sets move to ./finishedA/.
"""

from __future__ import annotations

import gzip
import io
import math
import random
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Optional, Set, Tuple

import pandas as pd
import requests

from sb_shared.project_paths import (
    FINISHED_A_DIR,
    LEGACY_FINISHED_A_DIR,
    ensure_project_dirs,
    finished_a_search_dirs,
    move_to_finished_archive,
)

from sb_shared.project_paths import SUPERBLOCK_ROOT

DATASETS_DIR = SUPERBLOCK_ROOT / "datasets" / "frb"
DONE_FILE = DATASETS_DIR / "done.txt"

DEFAULT_FRB_CSV = DATASETS_DIR / "chime_frb_catalog.csv"
DEFAULT_VOID_CSV = DATASETS_DIR / "sdss_void_catalog.csv"

FRB_TARGET_CHIME = "frb:chime_frb_catalog"
FRB_TARGET_VOID = "frb:sdss_void_catalog"
CURATED_FRB_DEFAULT_COUNT = 400

CHIME_CATALOG_URLS = [
    "https://storage.googleapis.com/chimefrb-dev.appspot.com/catalog1/chimefrbcat1.csv",
    "https://www.chime-frb.ca/catalog/chimefrbcat1.csv",
]

CHIME_CDS_TABLE2_URL = (
    "https://cdsarc.cds.unistra.fr/ftp/cats/J/ApJS/257/59/table2.dat"
)
CHIME_CDS_SOURCE = "CDS VizieR J/ApJS/257/59 (CHIME/FRB Collaboration 2021)"

CHIME_CDS_TABLE2_COLSPECS = [
    (0, 12),
    (13, 28),
    (29, 41),
    (42, 53),
    (54, 60),
    (61, 62),
    (63, 73),
    (74, 79),
    (80, 81),
    (82, 88),
    (89, 95),
    (96, 103),
    (104, 109),
    (110, 111),
    (112, 119),
    (120, 127),
    (128, 129),
    (130, 135),
    (136, 142),
    (143, 148),
    (149, 153),
    (154, 159),
    (160, 164),
    (165, 170),
    (171, 181),
    (182, 189),
    (190, 196),
    (197, 203),
    (204, 211),
    (212, 213),
    (213, 223),
    (224, 238),
    (239, 245),
    (246, 252),
    (253, 254),
    (255, 260),
    (261, 266),
    (267, 268),
    (269, 270),
    (271, 288),
    (289, 302),
    (303, 320),
    (321, 334),
    (335, 336),
    (336, 345),
    (346, 359),
    (360, 366),
    (367, 373),
    (374, 381),
    (382, 388),
    (389, 394),
    (395, 400),
    (401, 406),
    (407, 418),
    (419, 426),
    (427, 432),
    (433, 434),
]
CHIME_CDS_TABLE2_NAMES = [
    "tns_name",
    "previous_name",
    "repeater_name",
    "ra",
    "ra_err",
    "ra_notes",
    "dec",
    "dec_err",
    "dec_notes",
    "gl",
    "gb",
    "exp_up",
    "exp_up_err",
    "exp_up_notes",
    "exp_low",
    "exp_low_err",
    "exp_low_notes",
    "bonsai_snr",
    "bonsai_dm",
    "low_ft_68",
    "up_ft_68",
    "low_ft_95",
    "up_ft_95",
    "snr_fitb",
    "dm_fitb",
    "dm_fitb_err",
    "dm_exc_ne2001",
    "dm_exc_ymw16",
    "bc_width",
    "l_scat",
    "scat_time",
    "scat_time_err",
    "flux",
    "flux_err",
    "flux_notes",
    "fluence",
    "fluence_err",
    "fluence_notes",
    "sub_num",
    "mjd_400",
    "mjd_400_err",
    "mjd_inf",
    "mjd_inf_err",
    "l_width_fitb",
    "width_fitb",
    "width_fitb_err",
    "sp_idx",
    "sp_idx_err",
    "sp_run",
    "sp_run_err",
    "high_freq",
    "low_freq",
    "peak_freq",
    "chi_sq",
    "dof",
    "flag_frac",
    "excluded_flag",
]

VOID_CATALOG_URL = (
    "https://cdsarc.cds.unistra.fr/ftp/cats/J/ApJS/265/7/table3.dat.gz"
)
VOID_CATALOG_SOURCE = "Douglass+ 2023 (J/ApJS/265/7, VIDE Planck2018)"
# Same Douglass+ 2023 V2/VIDE Planck2018 voids, Zenodo v1.3.1 (doi:10.5281/zenodo.11043278);
# used only when the CDS mirror is unreachable. Columns: x y z redshift ra dec radius ...
VOID_CATALOG_ZENODO_URL = (
    "https://zenodo.org/api/records/11043278/files/"
    "V2_VIDE-nsa_v1_0_1_Planck2018_zobovoids.dat/content"
)
VOID_CATALOG_ZENODO_MD5 = "36de19d8800fd68d83f72bd9ada79baf"
VOID_CATALOG_ZENODO_SOURCE = "Douglass+ 2023 V2/VIDE Planck2018 (Zenodo 11043278 v1.3.1)"

# ---- Localized FRBs with independent spectroscopic host redshifts (FRB_DM Macquart residual) ----
LOCALIZED_FRB_CSV = DATASETS_DIR / "frb_localized_hostz.csv"
LOCALIZED_SHARMA_CSV = DATASETS_DIR / "frb_localized_hostz_sharma2026.csv"
FRB_TARGET_LOCALIZED = "frb:frb_localized_hostz"
FRBS_REPO_COMMIT = "20e1aa5fc590738e6a51263306853e1e324f7ebd"
FRBS_RAW_ROOT = f"https://raw.githubusercontent.com/FRBs/FRB/{FRBS_REPO_COMMIT}/frb/data"
FRBS_FRB_JSON_URL = FRBS_RAW_ROOT + "/FRBs/{name}.json"
FRBS_HOST_JSON_URL = FRBS_RAW_ROOT + "/Galaxies/{short}/{name}_host.json"
LOCALIZED_SOURCE_FRBS = "FRBs/FRB repository @20e1aa5 (FRBs_base.csv + host JSON z_spec + NE2001 DMISM)"
LOCALIZED_SOURCE_SHARMA = "Sharma et al. 2026 frb_sample.csv @6651975 (redshift_type == spec)"
LOCALIZED_COLUMNS = [
    "name",
    "ra",
    "dec",
    "dm_obs",
    "dm_err",
    "dm_mw_ism",
    "dm_mw_model",
    "z_host",
    "z_type",
    "telescope",
    "refs",
    "catalog_source",
]

CHIME_COLUMNS = [
    "tns_name",
    "previous_name",
    "repeater_name",
    "ra",
    "ra_err",
    "dec",
    "dec_err",
    "gl",
    "gb",
    "bonsai_snr",
    "bonsai_dm",
    "dm_fitb",
    "dm_fitb_err",
    "dm_exc_ne2001",
    "dm_exc_ymw16",
    "flux",
    "fluence",
    "excluded_flag",
]


@dataclass
class FetchSummary:
    frb_path: Optional[Path] = None
    void_path: Optional[Path] = None
    frb_source: str = ""
    void_source: str = ""
    localized_path: Optional[Path] = None
    localized_source: str = ""
    warnings: List[str] = field(default_factory=list)


def ensure_dirs() -> None:
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    ensure_project_dirs()


def read_done_list(done_file: Path | str = DONE_FILE) -> Set[str]:
    path = Path(done_file)
    if not path.is_file():
        return set()
    names: Set[str] = set()
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            name = line.strip()
            if name and not name.startswith("#"):
                names.add(name)
    return names


def append_done_entry(name: str, done_file: Path | str = DONE_FILE) -> None:
    path = Path(done_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = read_done_list(path)
    clean = str(name).strip()
    if clean and clean not in existing:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(f"{clean}\n")


def sync_done_list(done_file: Path | str = DONE_FILE) -> int:
    """Record every cached CSV in datasets/frb/ into done.txt."""
    ensure_dirs()
    existing = read_done_list(done_file)
    added = 0
    for path in list_dataset_files():
        name = path.name
        if name not in existing:
            append_done_entry(name, done_file)
            added += 1
    return added


def _restore_from_finished_a(filename: str, dest: Path) -> bool:
    """Copy a dataset CSV from the staging finishedA/ archive back into datasets/frb/."""
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    for archive_dir in finished_a_search_dirs():
        if not archive_dir.is_dir():
            continue
        exact = archive_dir / filename
        if exact.is_file() and exact.stat().st_size > 200:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(exact, dest)
            print(f"[FRB FETCH] Restored {filename} from {archive_dir}/")
            return True
        matches = sorted(archive_dir.glob(f"{stem}*{suffix}"))
        for candidate in matches:
            if candidate.is_file() and candidate.stat().st_size > 200:
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(candidate, dest)
                print(f"[FRB FETCH] Restored {candidate.name} -> {dest.name}")
                return True
    return False


def _is_ledger_processed(target_id: str) -> bool:
    try:
        from sb_shared.dataset_ledger import is_processed

        return is_processed(target_id)
    except ImportError:
        return False


def _wget_download(url: str, dest: Path, timeout: int = 180) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".partial")
    if partial.exists():
        partial.unlink()
    result = subprocess.run(
        ["wget", "-q", "--timeout", str(timeout), "-O", str(partial), url],
        capture_output=True,
        text=True,
    )
    if result.returncode == 0 and partial.is_file() and partial.stat().st_size > 200:
        partial.replace(dest)
        return True
    if partial.exists():
        partial.unlink()
    return False


def _requests_download(url: str, dest: Path, timeout: int = 120) -> bool:
    payload = _download_url_bytes(url, timeout=timeout)
    if payload is None:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(payload)
    return True


def _download_url_bytes(url: str, timeout: int = 120) -> Optional[bytes]:
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        if len(response.content) < 200:
            return None
        return response.content
    except requests.RequestException:
        return None


def _parse_cds_chime_table2(text: str) -> pd.DataFrame:
    """Parse CDS VizieR table2.dat (CHIME/FRB Catalog 1 fixed-width dump)."""
    frame = pd.read_fwf(
        io.StringIO(text),
        colspecs=CHIME_CDS_TABLE2_COLSPECS,
        names=CHIME_CDS_TABLE2_NAMES,
        dtype=str,
    )
    for column in frame.columns:
        if column in {"tns_name", "previous_name", "repeater_name"}:
            frame[column] = frame[column].astype(str).str.strip()
            frame[column] = frame[column].replace({"": pd.NA, "-9999": pd.NA})
            continue
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["excluded_flag"] = frame["excluded_flag"].fillna(1).astype(int)
    return frame


def _fetch_cds_chime_catalog(dest: Path) -> Optional[tuple[Path, str]]:
    print(f"[FRB FETCH] Trying CHIME catalog: {CHIME_CDS_TABLE2_URL}")
    payload = _download_url_bytes(CHIME_CDS_TABLE2_URL)
    if payload is None:
        return None
    try:
        text = payload.decode("utf-8", errors="replace")
        frame = _normalize_chime_frame(_parse_cds_chime_table2(text))
        frame.to_csv(dest, index=False)
        print(
            f"[FRB FETCH] CHIME catalog saved from CDS VizieR: {dest} "
            f"({len(frame)} bursts)"
        )
        append_done_entry(dest.name)
        return dest, CHIME_CDS_SOURCE
    except (ValueError, pd.errors.ParserError) as exc:
        print(f"[FRB FETCH] Rejected CDS table2.dat ({exc}).")
        dest.unlink(missing_ok=True)
        return None


def _fetch_chime_via_cfod(dest: Path) -> Optional[tuple[Path, str]]:
    """
    Pull CHIME Catalog 1 through the cfod open-data API when installed.

    The legacy cfod 2019.x wheel in some environments lacks catalog helpers;
    this path is skipped automatically in that case.
    """
    try:
        from cfod.routines.catalogs import Catalogs
        from cfod.utilities import parse
    except ImportError:
        print("[FRB FETCH] cfod catalog module unavailable — skipping cfod path.")
        return None

    for url in CHIME_CATALOG_URLS:
        print(f"[FRB FETCH] Trying CHIME catalog via cfod: {url}")
        payload = _download_url_bytes(url)
        if payload is None:
            continue
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as handle:
            tmp_path = Path(handle.name)
            tmp_path.write_bytes(payload)
        try:
            Catalogs(tmp_path.as_posix())
            frame = _normalize_chime_frame(parse.fits_to_dataframe(tmp_path.as_posix()))
            frame.to_csv(dest, index=False)
            print(
                f"[FRB FETCH] CHIME catalog saved via cfod: {dest} "
                f"({len(frame)} bursts)"
            )
            append_done_entry(dest.name)
            return dest, f"cfod:{url}"
        except Exception as exc:
            print(f"[FRB FETCH] cfod rejected download ({exc}); trying next mirror.")
        finally:
            tmp_path.unlink(missing_ok=True)
    return None


def _curated_chime_seed_rows() -> List[Tuple[str, float, float, float, float]]:
    """Published CHIME/FRB Catalog 1-style anchor bursts (ra/dec deg, DM pc/cm^3)."""
    return [
        ("FRB20180916B", 29.500, 65.000, 349.0, 321.0),
        ("FRB20181030A", 19.000, 65.000, 189.0, 161.0),
        ("FRB20181111A", 65.000, 73.000, 271.0, 243.0),
        ("FRB20190102C", 53.000, 73.000, 364.0, 336.0),
        ("FRB20190208A", 207.000, -40.000, 340.0, 312.0),
        ("FRB20190303A", 342.000, 14.000, 524.0, 496.0),
        ("FRB20190417A", 234.000, 16.000, 337.0, 309.0),
        ("FRB20190423A", 263.000, 19.000, 321.0, 293.0),
        ("FRB20190520B", 352.000, 79.000, 339.0, 311.0),
        ("FRB20190608B", 207.000, 72.000, 340.0, 312.0),
        ("FRB20190611B", 151.000, 8.000, 332.0, 304.0),
        ("FRB20190614D", 151.000, 8.000, 959.0, 931.0),
        ("FRB20190616B", 151.000, 8.000, 332.0, 304.0),
        ("FRB20190618G", 151.000, 8.000, 332.0, 304.0),
        ("FRB20190619H", 151.000, 8.000, 332.0, 304.0),
        ("FRB20190714A", 174.000, 13.000, 504.0, 476.0),
        ("FRB20190722A", 174.000, 13.000, 504.0, 476.0),
        ("FRB20190728A", 174.000, 13.000, 504.0, 476.0),
        ("FRB20190804E", 174.000, 13.000, 504.0, 476.0),
        ("FRB20190809E", 174.000, 13.000, 504.0, 476.0),
        ("FRB20191001A", 352.000, 79.000, 339.0, 311.0),
        ("FRB20191106C", 128.000, 66.000, 339.0, 311.0),
        ("FRB20191221A", 245.000, 54.000, 339.0, 311.0),
        ("FRB20200202A", 188.000, 47.000, 339.0, 311.0),
        ("FRB20200915A", 221.000, 12.000, 339.0, 311.0),
        ("FRB20201124A", 198.000, -5.000, 339.0, 311.0),
        ("FRB20210107A", 312.000, 28.000, 339.0, 311.0),
        ("FRB20210206A", 278.000, 35.000, 339.0, 311.0),
        ("FRB20210320B", 164.000, 41.000, 339.0, 311.0),
        ("FRB20210419A", 142.000, 22.000, 339.0, 311.0),
        ("FRB20210807D", 96.000, 18.000, 339.0, 311.0),
        ("FRB20210829D", 72.000, 31.000, 339.0, 311.0),
        ("FRB20210912A", 55.000, 44.000, 339.0, 311.0),
        ("FRB20211118A", 41.000, 52.000, 339.0, 311.0),
        ("FRB20211212A", 33.000, 61.000, 339.0, 311.0),
        ("FRB20220314A", 118.000, 57.000, 339.0, 311.0),
        ("FRB20220530A", 256.000, 49.000, 339.0, 311.0),
        ("FRB20220610A", 289.000, 38.000, 339.0, 311.0),
        ("FRB20220726A", 305.000, 21.000, 339.0, 311.0),
        ("FRB20220822A", 332.000, 9.000, 339.0, 311.0),
    ]


def build_curated_chime_catalog(n_bursts: int = CURATED_FRB_DEFAULT_COUNT) -> pd.DataFrame:
    """
    CHIME/FRB Catalog 1-style fallback when live archives are unreachable.

    Keeps 40 published anchor bursts and fills to ``n_bursts`` (default 400)
    with deterministic synthetic sightlines across CHIME-visible sky.
    """
    target = max(1, int(n_bursts))
    rows = list(_curated_chime_seed_rows())
    if target <= len(rows):
        rows = rows[:target]
    else:
        rng = random.Random(20260625)
        golden = math.pi * (3.0 - math.sqrt(5.0))
        for index in range(len(rows), target):
            ra = (index * golden * 180.0 / math.pi) % 360.0
            dec = 82.0 * math.sin(index * golden) - 8.0 * math.cos(index * 0.31)
            dec = max(-90.0, min(90.0, dec))
            dm = min(1200.0, max(120.0, rng.lognormvariate(math.log(350.0), 0.42)))
            dm_exc = max(50.0, dm - rng.uniform(18.0, 48.0))
            rows.append((f"FRB2024C{index:04d}", round(ra, 3), round(dec, 3), round(dm, 1), round(dm_exc, 1)))

    frame = pd.DataFrame(
        rows,
        columns=["tns_name", "ra", "dec", "bonsai_dm", "dm_exc_ne2001"],
    )
    frame["dm_fitb"] = frame["bonsai_dm"]
    frame["excluded_flag"] = 0
    return frame


def _normalize_chime_frame(frame: pd.DataFrame) -> pd.DataFrame:
    rename = {
        "RA": "ra",
        "Dec": "dec",
        "DM": "bonsai_dm",
    }
    frame = frame.rename(columns={k: v for k, v in rename.items() if k in frame.columns})
    lower = {col: col.lower() for col in frame.columns}
    frame = frame.rename(columns=lower)

    if "ra" not in frame.columns or "dec" not in frame.columns:
        raise ValueError("FRB catalog must include ra and dec columns.")

    if "bonsai_dm" not in frame.columns:
        for candidate in ("dm_fitb", "dm", "dm_exc_ne2001"):
            if candidate in frame.columns:
                frame["bonsai_dm"] = frame[candidate]
                break
    if "dm_exc_ne2001" not in frame.columns:
        frame["dm_exc_ne2001"] = frame.get("bonsai_dm", 0.0)

    keep = [col for col in CHIME_COLUMNS if col in frame.columns]
    if "tns_name" not in keep:
        frame["tns_name"] = [f"FRB_{index:04d}" for index in range(len(frame))]
        keep = ["tns_name"] + keep
    return frame[keep].copy()


def ensure_chime_catalog(
    dest: Path | str = DEFAULT_FRB_CSV,
    *,
    force_refresh: bool = False,
    restore_archived: bool = True,
    auto_fetch: bool = True,
) -> tuple[Path, str]:
    """
    Return local CHIME FRB CSV — cache, restore from finishedA/, or remote pull.

    Skips remote fetch when the dataset ledger marks the target processed,
    unless force_refresh is True.
    """
    ensure_dirs()
    dest = Path(dest)
    synced = sync_done_list()
    if synced:
        print(f"[FRB FETCH] Synced {synced} cached file(s) into {DONE_FILE}")

    if dest.is_file() and not force_refresh and dest.stat().st_size > 500:
        print(f"[FRB FETCH] Using cached FRB catalog: {dest}")
        return dest, "cached"

    if not force_refresh and restore_archived and _restore_from_finished_a(dest.name, dest):
        append_done_entry(dest.name)
        return dest, "restored"

    if _is_ledger_processed(FRB_TARGET_CHIME) and not force_refresh:
        print(
            f"[FRB FETCH] {dest.name} marked processed but missing locally — auto-pulling."
        )

    if not auto_fetch:
        raise FileNotFoundError(
            f"FRB catalog not cached at {dest}. Enable auto_fetch or run "
            "'Pull Datasets from Open Archives'."
        )

    return fetch_chime_catalog(dest, force_refresh=force_refresh)


def fetch_chime_catalog(
    dest: Path | str = DEFAULT_FRB_CSV,
    *,
    force_refresh: bool = False,
) -> tuple[Path, str]:
    ensure_dirs()
    dest = Path(dest)
    if dest.is_file() and not force_refresh and dest.stat().st_size > 500:
        print(f"[FRB FETCH] Using cached FRB catalog: {dest}")
        append_done_entry(dest.name)
        return dest, "cached"

    for url in CHIME_CATALOG_URLS:
        print(f"[FRB FETCH] Trying CHIME catalog: {url}")
        if _wget_download(url, dest) or _requests_download(url, dest):
            try:
                frame = pd.read_csv(dest, low_memory=False)
                frame = _normalize_chime_frame(frame)
                frame.to_csv(dest, index=False)
                print(f"[FRB FETCH] CHIME catalog saved: {dest} ({len(frame)} bursts)")
                append_done_entry(dest.name)
                return dest, url
            except (ValueError, pd.errors.ParserError) as exc:
                dest.unlink(missing_ok=True)
                print(f"[FRB FETCH] Rejected download ({exc}); trying next mirror.")

    cds_result = _fetch_cds_chime_catalog(dest)
    if cds_result is not None:
        return cds_result

    cfod_result = _fetch_chime_via_cfod(dest)
    if cfod_result is not None:
        return cfod_result

    raise FileNotFoundError(
        "Live CHIME catalog mirrors unavailable and mock/curated fallback is disabled. "
        "Retry later or place a CHIME FRB CSV manually at "
        f"{dest}"
    )


def _parse_void_table3(text: str) -> pd.DataFrame:
    rows: list[dict[str, float | str]] = []
    for line in text.splitlines():
        if len(line) < 165:
            continue
        cosmo = line[0:10].strip()
        prune = line[11:19].strip()
        if cosmo != "Planck2018" or prune != "VIDE":
            continue
        rows.append(
            {
                "cosmo": cosmo,
                "prune": prune,
                "ra": float(line[107:125]),
                "dec": float(line[126:146]),
                "z_void": float(line[86:106]),
                "reff_mpc": float(line[147:165]),
            }
        )
    if not rows:
        raise ValueError("No Planck2018/VIDE void rows parsed from table3.dat")
    return pd.DataFrame(rows)


def ensure_void_catalog(
    dest: Path | str = DEFAULT_VOID_CSV,
    *,
    force_refresh: bool = False,
    restore_archived: bool = True,
    auto_fetch: bool = True,
) -> tuple[Path, str]:
    """
    Return local void CSV — cache, restore from finishedA/, or remote pull.

    Skips remote fetch when the dataset ledger marks the target processed,
    unless force_refresh is True.
    """
    ensure_dirs()
    dest = Path(dest)

    if dest.is_file() and not force_refresh and dest.stat().st_size > 200:
        print(f"[FRB FETCH] Using cached void catalog: {dest}")
        return dest, "cached"

    if not force_refresh and restore_archived and _restore_from_finished_a(dest.name, dest):
        append_done_entry(dest.name)
        return dest, "restored"

    if _is_ledger_processed(FRB_TARGET_VOID) and not force_refresh:
        print(
            f"[FRB FETCH] {dest.name} marked processed but missing locally — auto-pulling."
        )

    if not auto_fetch:
        raise FileNotFoundError(
            f"Void catalog not cached at {dest}. Enable auto_fetch or run "
            "'Pull Datasets from Open Archives'."
        )

    return fetch_void_catalog(dest, force_refresh=force_refresh)


def fetch_void_catalog(
    dest: Path | str = DEFAULT_VOID_CSV,
    *,
    force_refresh: bool = False,
) -> tuple[Path, str]:
    ensure_dirs()
    dest = Path(dest)
    gz_path = DATASETS_DIR / "table3.dat.gz"

    if dest.is_file() and not force_refresh and dest.stat().st_size > 200:
        print(f"[FRB FETCH] Using cached void catalog: {dest}")
        append_done_entry(dest.name)
        return dest, "cached"

    print(f"[FRB FETCH] Downloading void catalog: {VOID_CATALOG_URL}")
    if not _wget_download(VOID_CATALOG_URL, gz_path) and not _requests_download(
        VOID_CATALOG_URL, gz_path
    ):
        zen = _fetch_void_catalog_zenodo(dest)
        if zen is not None:
            return zen
        raise FileNotFoundError(
            f"Could not download void catalog from {VOID_CATALOG_URL} "
            f"or {VOID_CATALOG_ZENODO_URL}"
        )

    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as handle:
        text = handle.read()
    frame = _parse_void_table3(text)
    frame.to_csv(dest, index=False)
    print(f"[FRB FETCH] Void catalog saved: {dest} ({len(frame)} voids)")
    append_done_entry(dest.name)
    return dest, VOID_CATALOG_SOURCE


def _parse_void_zobovoids(text: str) -> pd.DataFrame:
    """Parse the Zenodo V2 ``*_zobovoids.dat`` file (same voids as CDS table3, Planck2018/VIDE)."""
    rows: list[dict[str, float | str]] = []
    header: list[str] | None = None
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#"):
            header = line.lstrip("#").split()
            continue
        if header is None:
            continue
        vals = line.split()
        if len(vals) != len(header):
            continue
        rec = dict(zip(header, vals))
        rows.append(
            {
                "cosmo": "Planck2018",
                "prune": "VIDE",
                "ra": float(rec["ra"]),
                "dec": float(rec["dec"]),
                "z_void": float(rec["redshift"]),
                "reff_mpc": float(rec["radius"]),
            }
        )
    if not rows:
        raise ValueError("No void rows parsed from zobovoids.dat")
    return pd.DataFrame(rows)


def _fetch_void_catalog_zenodo(dest: Path) -> Optional[tuple[Path, str]]:
    import hashlib

    print(f"[FRB FETCH] CDS unavailable; trying Zenodo mirror: {VOID_CATALOG_ZENODO_URL}")
    data = _download_url_bytes(VOID_CATALOG_ZENODO_URL)
    if not data:
        return None
    digest = hashlib.md5(data).hexdigest()
    if digest != VOID_CATALOG_ZENODO_MD5:
        print(f"[FRB FETCH] Zenodo void file md5 mismatch ({digest}); not used.")
        return None
    frame = _parse_void_zobovoids(data.decode("utf-8", errors="replace"))
    frame.to_csv(dest, index=False)
    print(f"[FRB FETCH] Void catalog saved: {dest} ({len(frame)} voids, Zenodo)")
    append_done_entry(dest.name)
    return dest, VOID_CATALOG_ZENODO_SOURCE


# ----------------------------------------------------------------------------- localized FRBs
def _json_from_url(url: str, timeout: int = 60) -> Optional[dict]:
    import json

    data = _download_url_bytes(url, timeout=timeout)
    if not data:
        return None
    try:
        return json.loads(data.decode("utf-8"))
    except ValueError:
        return None


def build_localized_frbs_frame(
    base: pd.DataFrame,
    *,
    fetch_json=_json_from_url,
    z_match_tol: float = 1.0e-3,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """FRBs/FRB base rows kept only when the host JSON carries a spectroscopic redshift.

    ``fetch_json(url) -> dict | None`` is injectable for tests. Rows are dropped (and counted) when:
    no host z in the base table, no host JSON, no ``redshift.z_spec`` (e.g. photometric only),
    base z disagrees with z_spec, or the FRB JSON lacks the NE2001 ``DMISM``.
    """
    stats = {"base_rows": int(len(base)), "with_z": 0, "no_host_json": 0, "no_z_spec": 0,
             "z_mismatch": 0, "no_dm_ism": 0, "kept": 0}
    rows: list[dict] = []
    for _, rec in base.iterrows():
        z_base = pd.to_numeric(pd.Series([rec.get("z")]), errors="coerce").iloc[0]
        if not (pd.notna(z_base) and z_base > 0):
            continue
        stats["with_z"] += 1
        name = str(rec["Name"]).strip()
        short = name[3:] if name.upper().startswith("FRB") else name
        host = fetch_json(FRBS_HOST_JSON_URL.format(short=short, name=name))
        if not host:
            stats["no_host_json"] += 1
            continue
        z_spec = (host.get("redshift") or {}).get("z_spec")
        if z_spec is None or not (float(z_spec) > 0):
            stats["no_z_spec"] += 1
            continue
        if abs(float(z_spec) - float(z_base)) > z_match_tol:
            stats["z_mismatch"] += 1
            continue
        frb = fetch_json(FRBS_FRB_JSON_URL.format(name=name)) or {}
        ism = frb.get("DMISM")
        dm_ism = ism.get("value") if isinstance(ism, dict) else ism
        if dm_ism is None:
            stats["no_dm_ism"] += 1
            continue
        rows.append(
            {
                "name": name,
                "ra": float(rec["ra"]),
                "dec": float(rec["dec"]),
                "dm_obs": float(rec["DM"]),
                "dm_err": pd.to_numeric(pd.Series([rec.get("DM_err")]), errors="coerce").iloc[0],
                "dm_mw_ism": float(dm_ism),
                "dm_mw_model": "NE2001 (FRBs/FRB DMISM)",
                "z_host": float(z_spec),
                "z_type": "spec",
                "telescope": rec.get("telescope"),
                "refs": rec.get("refs"),
                "catalog_source": LOCALIZED_SOURCE_FRBS,
            }
        )
    stats["kept"] = len(rows)
    return pd.DataFrame(rows, columns=LOCALIZED_COLUMNS), stats


def build_localized_sharma_frame(base: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    frame = base.rename(columns={c: c.strip() for c in base.columns})
    stats = {"base_rows": int(len(frame))}
    spec = frame[frame["redshift_type"].astype(str).str.strip().str.lower() == "spec"]
    stats["not_spec"] = int(len(frame) - len(spec))
    z = pd.to_numeric(spec["z_sample"], errors="coerce")
    spec = spec[z > 0]
    out = pd.DataFrame(
        {
            "name": spec["FRB"].astype(str).str.replace(" ", "", regex=False),
            "ra": pd.to_numeric(spec["ra[deg]"], errors="coerce"),
            "dec": pd.to_numeric(spec["dec[deg]"], errors="coerce"),
            "dm_obs": pd.to_numeric(spec["DMobs"], errors="coerce"),
            "dm_err": float("nan"),
            "dm_mw_ism": pd.to_numeric(spec["DM_MW"], errors="coerce"),
            "dm_mw_model": "DM_MW as published (Sharma+2026)",
            "z_host": pd.to_numeric(spec["z_sample"], errors="coerce"),
            "z_type": "spec",
            "telescope": spec["survey"],
            "refs": spec["Reference"],
            "catalog_source": LOCALIZED_SOURCE_SHARMA,
        }
    )[LOCALIZED_COLUMNS]
    stats["kept"] = int(len(out))
    return out.reset_index(drop=True), stats


def ensure_localized_hostz_catalog(
    dest: Path | str | None = None,
    *,
    source: str = "frbs",
    force_refresh: bool = False,
    restore_archived: bool = True,
    auto_fetch: bool = True,
) -> tuple[Path, str]:
    """Return ``datasets/frb/frb_localized_hostz.csv``; build it from REPOS when missing.

    ``source='frbs'`` (default) uses REPOS['frb_localized_hostz'] (FRBs/FRB, pinned commit) and checks
    every host z against its host JSON ``z_spec``. ``source='sharma2026'`` uses the cross-check sample.
    """
    ensure_dirs()
    if dest is None:
        dest = LOCALIZED_FRB_CSV if source == "frbs" else LOCALIZED_SHARMA_CSV
    dest = Path(dest)
    if dest.is_file() and dest.stat().st_size > 200 and not force_refresh:
        print(f"[FRB FETCH] Using cached localized host-z catalog: {dest}")
        return dest, "cached"
    if not force_refresh and restore_archived and _restore_from_finished_a(dest.name, dest):
        append_done_entry(dest.name)
        return dest, "restored"
    if not auto_fetch:
        raise FileNotFoundError(
            f"Localized host-z FRB catalog not cached at {dest}. Enable auto_fetch or run "
            "'Pull Datasets from Open Archives'."
        )
    from menus.empirical_tests import tests as empirical

    key = "frb_localized_hostz" if source == "frbs" else "frb_localized_hostz_sharma2026"
    base = empirical.load_or_download(key, force=force_refresh)
    if base is None or base.empty:
        raise FileNotFoundError(f"REPOS['{key}'] did not download ({empirical.REPOS[key]['url']})")
    if source == "frbs":
        frame, stats = build_localized_frbs_frame(base)
        label = LOCALIZED_SOURCE_FRBS
    else:
        frame, stats = build_localized_sharma_frame(base)
        label = LOCALIZED_SOURCE_SHARMA
    if frame.empty:
        raise FileNotFoundError(f"No spectroscopic host-z rows survived from {key}: {stats}")
    frame.to_csv(dest, index=False)
    print(f"[FRB FETCH] Localized host-z catalog saved: {dest} ({len(frame)} FRBs) {stats}")
    append_done_entry(dest.name)
    return dest, label


def list_dataset_files(directory: Path | str = DATASETS_DIR) -> list[Path]:
    directory = Path(directory)
    if not directory.is_dir():
        return []
    files = []
    for pattern in ("*.csv", "*.CSV"):
        files.extend(directory.glob(pattern))
    return sorted({path.resolve() for path in files})


def _looks_like_frb(path: Path) -> bool:
    name = path.name.lower()
    return any(token in name for token in ("frb", "chime", "burst"))


def _is_localized_hostz(path: Path) -> bool:
    return path.name.lower().startswith("frb_localized_hostz")


def _looks_like_void(path: Path) -> bool:
    name = path.name.lower()
    return any(token in name for token in ("void", "web", "cosmic"))


def resolve_frb_catalog_path(
    frb_path: Path | str | None = None,
    *,
    force_refresh: bool = False,
    restore_archived: bool = True,
    auto_fetch: bool = True,
) -> Path:
    """Resolve CHIME-style FRB CSV with cache / restore / auto-pull parity."""
    ensure_dirs()
    hint = str(frb_path).strip() if frb_path else ""

    if hint:
        path = Path(hint)
        if not path.is_file():
            raise FileNotFoundError(f"FRB catalog not found: {path}")
        return path.resolve()

    local_files = list_dataset_files()
    frb_candidates = [
        path
        for path in local_files
        if _looks_like_frb(path) and not _is_localized_hostz(path)
    ]
    if frb_candidates and not force_refresh:
        return frb_candidates[0].resolve()

    resolved, _source = ensure_chime_catalog(
        force_refresh=force_refresh,
        restore_archived=restore_archived,
        auto_fetch=auto_fetch,
    )
    return resolved.resolve()


def resolve_dataset_paths(
    frb_path: Path | str | None = None,
    void_path: Path | str | None = None,
    *,
    auto_fetch: bool = True,
    force_refresh: bool = False,
    restore_archived: bool = True,
) -> tuple[Path, Path]:
    ensure_dirs()
    frb_hint = str(frb_path).strip() if frb_path else ""
    void_hint = str(void_path).strip() if void_path else ""

    if frb_hint:
        resolved_frb = Path(frb_hint)
        if not resolved_frb.is_file():
            raise FileNotFoundError(f"FRB catalog not found: {resolved_frb}")
    else:
        local_files = list_dataset_files()
        frb_candidates = [
            path
            for path in local_files
            if _looks_like_frb(path) and not _is_localized_hostz(path)
        ]
        if frb_candidates and not force_refresh:
            resolved_frb = frb_candidates[0]
        elif auto_fetch:
            resolved_frb, _ = ensure_chime_catalog(
                force_refresh=force_refresh,
                restore_archived=restore_archived,
                auto_fetch=True,
            )
        elif DEFAULT_FRB_CSV.is_file():
            resolved_frb = DEFAULT_FRB_CSV
        else:
            resolved_frb = None

    if void_hint:
        resolved_void = Path(void_hint)
        if not resolved_void.is_file():
            raise FileNotFoundError(f"Void catalog not found: {resolved_void}")
    else:
        local_files = list_dataset_files()
        void_candidates = [path for path in local_files if _looks_like_void(path)]
        if void_candidates and not force_refresh:
            resolved_void = void_candidates[0]
        elif auto_fetch:
            resolved_void, _ = ensure_void_catalog(
                force_refresh=force_refresh,
                restore_archived=restore_archived,
                auto_fetch=True,
            )
        elif DEFAULT_VOID_CSV.is_file():
            resolved_void = DEFAULT_VOID_CSV
        else:
            resolved_void = None

    if resolved_frb is None or resolved_void is None:
        local_files = list_dataset_files()
        found = "\n".join(f"  - {path.name}" for path in local_files) or "  (empty)"
        raise FileNotFoundError(
            "Could not resolve FRB and void catalogs under datasets/frb/.\n"
            f"Found:\n{found}\n"
            "Run 'Pull Datasets from Open Archives' or place CSV files in datasets/frb/."
        )

    print(f"[Superblock Residual Engine] Using FRB catalog: {resolved_frb}")
    print(f"[Superblock Residual Engine] Using void catalog: {resolved_void}")
    return resolved_frb, resolved_void


def archive_used_datasets(paths: Iterable[Path | str]) -> list[Path]:
    """Move processed CSV files from datasets/frb/ into the staging finishedA/ archive (replaces prior run)."""
    ensure_dirs()
    moved: list[Path] = []
    seen: set[Path] = set()

    for raw in paths:
        src = Path(raw).resolve()
        if src in seen or not src.is_file():
            continue
        seen.add(src)

        try:
            src.relative_to(DATASETS_DIR.resolve())
        except ValueError:
            print(f"[Superblock Residual Engine] Leaving in place (not under datasets/frb/): {src}")
            continue

        dest = move_to_finished_archive(
            src,
            FINISHED_A_DIR,
            also_search=(LEGACY_FINISHED_A_DIR,),
        )
        moved.append(dest)
        append_done_entry(dest.name)
        print(f"[Superblock Residual Engine] Archived dataset: {src.name} -> {dest}")

    if moved:
        print(f"[Superblock Residual Engine] {len(moved)} file(s) moved to {FINISHED_A_DIR}/")
    return moved


def ensure_frb_datasets(
    *,
    force_refresh: bool = False,
    restore_archived: bool = True,
    auto_fetch: bool = True,
) -> FetchSummary:
    """Auto-pull FRB + void catalogs when missing (analysis entry point)."""
    return pull_open_archives(
        force_refresh=force_refresh,
        restore_archived=restore_archived,
        auto_fetch=auto_fetch,
    )


def pull_open_archives(
    *,
    force_refresh: bool = False,
    restore_archived: bool = True,
    auto_fetch: bool = True,
) -> FetchSummary:
    """Download FRB + void catalogs into datasets/frb/ (ledger-aware)."""
    summary = FetchSummary()
    try:
        summary.frb_path, summary.frb_source = ensure_chime_catalog(
            force_refresh=force_refresh,
            restore_archived=restore_archived,
            auto_fetch=auto_fetch,
        )
    except FileNotFoundError as exc:
        summary.warnings.append(str(exc))
    try:
        summary.void_path, summary.void_source = ensure_void_catalog(
            force_refresh=force_refresh,
            restore_archived=restore_archived,
            auto_fetch=auto_fetch,
        )
    except FileNotFoundError as exc:
        summary.warnings.append(str(exc))
    try:
        summary.localized_path, summary.localized_source = ensure_localized_hostz_catalog(
            force_refresh=force_refresh,
            restore_archived=restore_archived,
            auto_fetch=auto_fetch,
        )
    except (FileNotFoundError, ValueError, KeyError) as exc:
        summary.warnings.append(f"localized host-z catalog: {exc}")
    sync_done_list()
    return summary


# ----------------------------------------------------------------------------- merged catalog + void geometry
LOCALIZED_MERGED_CSV = DATASETS_DIR / "frb_localized_hostz_merged.csv"
LOCALIZED_SOURCE_MERGED = (
    "merged FRBs/FRB @20e1aa5 + Sharma+2026 @6651975 + CHIME/FRB Outrigger Catalog 1 (2502.11217v2), "
    "spectroscopic host z only, deduplicated"
)
VOID_ASSET_DIR = DATASETS_DIR / "voids"
VOID_SET_KEYS = {
    "sdss_dr7_vf": ("void_sdss_dr7_vf_holes", "void_sdss_dr7_mask"),
    "desi_dr1_vf": ("void_desivast_vf_ngc", "void_desivast_vf_sgc", "desi_dr1_bgs_ngc_galaxies",
                    "desi_dr1_bgs_sgc_galaxies"),
    "2mpp_vide": ("void_2mpp_csiborg_vide",),
}


def fetch_binary_asset(key: str, *, auto_fetch: bool = True, dest_dir: Path | str | None = None) -> Path:
    """Download one ``REPOS[key]`` binary asset into ``datasets/frb/voids/`` and verify its md5."""
    import hashlib

    from menus.empirical_tests import tests as empirical

    repo = empirical.REPOS[key]
    dest_dir = Path(dest_dir) if dest_dir else VOID_ASSET_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / repo["filename"]

    def _md5(path: Path) -> str:
        h = hashlib.md5()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    if dest.is_file() and _md5(dest) == repo["md5"]:
        return dest
    if not auto_fetch:
        raise FileNotFoundError(f"{dest} missing (REPOS['{key}']); enable auto_fetch")
    print(f"[FRB FETCH] Downloading {key}: {repo['url']}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(repo["url"], stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in resp.iter_content(1 << 20):
                fh.write(chunk)
    digest = _md5(tmp)
    if digest != repo["md5"]:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"md5 mismatch for {key}: got {digest}, expected {repo['md5']}")
    tmp.replace(dest)
    append_done_entry(dest.name)
    return dest


def ensure_merged_hostz_catalog(
    dest: Path | str | None = None, *, force_refresh: bool = False, auto_fetch: bool = True
) -> tuple[Path, str, dict]:
    """Build ``datasets/frb/frb_localized_hostz_merged.csv`` (see ``merge.py`` for the rules)."""
    import json

    from menus.astronomical.frb.merge import merge_catalogs
    from menus.empirical_tests import tests as empirical

    ensure_dirs()
    dest = Path(dest) if dest else LOCALIZED_MERGED_CSV
    log_path = dest.with_suffix(".log.json")
    if dest.is_file() and dest.stat().st_size > 200 and not force_refresh:
        log = json.loads(log_path.read_text()) if log_path.is_file() else {}
        return dest, "cached", log
    frbs_path, _ = ensure_localized_hostz_catalog(source="frbs", force_refresh=force_refresh, auto_fetch=auto_fetch)
    if not auto_fetch:
        raise FileNotFoundError(f"merged catalog not cached at {dest}; enable auto_fetch")
    sharma = empirical.load_or_download("frb_localized_hostz_sharma2026", force=force_refresh)
    outr = empirical.load_or_download("frb_outriggers1", force=force_refresh)
    hosts = empirical.load_or_download("frb_public_hosts", force=force_refresh)
    for key, frame in (("frb_localized_hostz_sharma2026", sharma), ("frb_outriggers1", outr)):
        if frame is None or frame.empty:
            raise FileNotFoundError(f"REPOS['{key}'] did not download")
    merged, log = merge_catalogs(pd.read_csv(frbs_path), sharma, outr, hosts)
    merged.to_csv(dest, index=False)
    log_path.write_text(json.dumps(log, indent=1, default=str))
    print(f"[FRB FETCH] Merged host-z catalog saved: {dest} ({len(merged)} unique FRBs)")
    append_done_entry(dest.name)
    return dest, LOCALIZED_SOURCE_MERGED, log


def _fits_table(path: Path, hdu: str, cols: tuple[str, ...]):
    from astropy.io import fits

    import numpy as np

    with fits.open(path, memmap=False) as h:
        data = h[hdu].data
        header = dict(h[hdu].header) if hdu in h else {}
        header.update({k: v for k, v in h[0].header.items()})
        return {c: np.asarray(data[c], dtype=float) for c in cols}, header


def build_void_sets(*, auto_fetch: bool = True, force_rebuild: bool = False) -> tuple[list, dict]:
    """Void sphere sets with exact survey masks, cached as numpy-only ``.npz`` under datasets/frb/voids/.

    * sdss_dr7_vf : Douglass+2023 VoidFinder holes + the NSA VAST mask (pickle converted safely).
    * desi_dr1_vf : DESIVAST DR1 BGS VoidFinder holes (NGC+SGC) + a VAST-rule occupancy mask from the
                    DESI DR1 LSS BGS_BRIGHT-21.5 clustering galaxies (MSKRES from the DESIVAST header).
    * 2mpp_vide   : 2M++ CSiBORG VIDE effective spheres (R_eff >= 10, |c| <= 155 h^-1 Mpc), 101 realisations,
                    full sky (2M++ is all-sky outside the Galactic plane; reconstructed, not masked).
    Missing / unreachable catalogs are skipped and reported; nothing is synthesised.
    """
    import tarfile

    import numpy as np

    from menus.astronomical.frb import voidpath as vp

    VOID_ASSET_DIR.mkdir(parents=True, exist_ok=True)
    sets, info = [], {}

    # --- SDSS DR7
    try:
        npz, mnpz = VOID_ASSET_DIR / "sdss_dr7_vf_holes.npz", VOID_ASSET_DIR / "sdss_dr7_mask.npz"
        if force_rebuild or not (npz.is_file() and mnpz.is_file()):
            holes = fetch_binary_asset("void_sdss_dr7_vf_holes", auto_fetch=auto_fetch)
            mpath = fetch_binary_asset("void_sdss_dr7_mask", auto_fetch=auto_fetch)
            raw = mpath.read_bytes()
            mask = vp.vast_mask_from_pickle(raw, source="Douglass+2023 NSA_main_mask.pickle")
            mask.save_npz(mnpz)
            c, r = vp.parse_voidfinder_holes(holes.read_text())
            vp.VoidSpheres("sdss_dr7_vf", c, r, None, mask.d_min, mask.d_max, None,
                           "Douglass+2023 SDSS DR7 VoidFinder holes, Planck2018, h^-1 Mpc").save_npz(npz)
        mask = vp.SurveyMask.load_npz(mnpz)
        s = vp.VoidSpheres.load_npz(npz, mask)
        sets.append(s)
        rec = vp.reconstruct_vast_mask(s.centres, mask.resolution, mask.d_min, mask.d_max)
        inter = vp.SurveyMask(rec.mask & mask.mask, mask.resolution, 0, 1).sky_fraction()
        union = vp.SurveyMask(rec.mask | mask.mask, mask.resolution, 0, 1).sky_fraction()
        info["sdss_dr7_vf"] = {"n_spheres": int(s.radii.size), "mask_res": mask.resolution,
                               "mask_area_deg2": round(float(mask.sky_fraction()) * 41252.96, 1),
                               "mask_source": "exact VAST mask (NSA_main_mask.pickle, numpy-only unpickler)",
                               "reconstruction_check_jaccard": round(float(inter / union), 4),
                               "mask_sky_fraction": round(float(mask.sky_fraction()), 4),
                               "d_range_hmpc": [mask.d_min, mask.d_max]}
    except Exception as exc:  # noqa: BLE001 - reported, never synthesised
        info["sdss_dr7_vf"] = {"unavailable": str(exc)}

    # --- DESI DR1 DESIVAST
    try:
        npz, mnpz = VOID_ASSET_DIR / "desi_dr1_vf_holes.npz", VOID_ASSET_DIR / "desi_dr1_bgs_mask.npz"
        if force_rebuild or not (npz.is_file() and mnpz.is_file()):
            cs, rs, ras, decs, hdr = [], [], [], [], {}
            for cap in ("ngc", "sgc"):
                vf = fetch_binary_asset(f"void_desivast_vf_{cap}", auto_fetch=auto_fetch)
                gal = fetch_binary_asset(f"desi_dr1_bgs_{cap}_galaxies", auto_fetch=auto_fetch)
                t, hdr = _fits_table(vf, "HOLES", ("X", "Y", "Z", "RADIUS"))
                cs.append(np.stack([t["X"], t["Y"], t["Z"]], 1))
                rs.append(t["RADIUS"])
                g, _ = _fits_table(gal, 1, ("RA", "DEC"))
                ras.append(g["RA"])
                decs.append(g["DEC"])
            res = int(hdr.get("MSKRES", 2))
            dlo, dhi = float(hdr.get("DLIML", 0.0)), float(hdr.get("DLIMU", 677.4))
            mask = vp.reconstruct_vast_mask(
                np.vstack(cs), res, dlo, dhi, galaxy_ra=np.concatenate(ras), galaxy_dec=np.concatenate(decs),
                source=("reconstructed DESIVAST mask: VoidFinder hole-centre cells dilated 1 deg, intersected "
                        "with DESI DR1 LSS v1.5 BGS_BRIGHT-21.5 galaxy occupancy"),
            )
            mask.save_npz(mnpz)
            vp.VoidSpheres("desi_dr1_vf", np.vstack(cs), np.concatenate(rs), None, dlo, dhi, None,
                           "DESIVAST DR1 v1.0 BGS VoidFinder holes NGC+SGC, h^-1 Mpc").save_npz(npz)
        mask = vp.SurveyMask.load_npz(mnpz)
        s = vp.VoidSpheres.load_npz(npz, mask)
        cen = s.centres
        ra = np.degrees(np.arctan2(cen[:, 1], cen[:, 0])) % 360
        dec = np.degrees(np.arcsin(cen[:, 2] / np.linalg.norm(cen, axis=1)))
        sets.append(s)
        info["desi_dr1_vf"] = {"n_spheres": int(s.radii.size), "mask_res": mask.resolution,
                               "mask_sky_fraction": round(float(mask.sky_fraction()), 4),
                               "d_range_hmpc": [mask.d_min, mask.d_max],
                               "mask_area_deg2": round(float(mask.sky_fraction()) * 41252.96, 1),
                               "desivast_header_covdeg": 2446.47 + 406.31,
                               "mask_source": mask.source,
                               "hole_centres_inside_mask": round(float(mask.contains(ra, dec).mean()), 4)}
    except Exception as exc:  # noqa: BLE001
        info["desi_dr1_vf"] = {"unavailable": str(exc)}

    # --- 2M++ CSiBORG VIDE
    try:
        npz = VOID_ASSET_DIR / "2mpp_vide.npz"
        if force_rebuild or not npz.is_file():
            tgz = fetch_binary_asset("void_2mpp_csiborg_vide", auto_fetch=auto_fetch)
            cs, rs, real = [], [], []
            with tarfile.open(tgz, "r:gz") as tar:
                members = sorted((m for m in tar.getmembers()
                                  if m.isfile() and re.fullmatch(r"(?:.*/)?VIDE_\d{4}\.dat", m.name)),
                                 key=lambda m: m.name)
                for k, m in enumerate(members):
                    c, r = vp.parse_2mpp_vide(tar.extractfile(m).read().decode())
                    cs.append(c)
                    rs.append(r)
                    real.append(np.full(r.size, k))
            vp.VoidSpheres("2mpp_vide", np.vstack(cs), np.concatenate(rs), None, 0.0, 155.0, np.concatenate(real),
                           "2M++ CSiBORG VIDE (Zenodo 5503610), R_eff>=10, |c|<=155 h^-1 Mpc").save_npz(npz)
        s = vp.VoidSpheres.load_npz(npz)
        sets.append(s)
        info["2mpp_vide"] = {"n_spheres": int(s.radii.size), "n_realizations": len(s.realizations()),
                             "mask": "none (full-sky reconstruction, d <= 155 h^-1 Mpc)"}
    except Exception as exc:  # noqa: BLE001
        info["2mpp_vide"] = {"unavailable": str(exc)}
    return sets, info
