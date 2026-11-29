"""
Merged spectroscopic localized-FRB catalog (FRBs/FRB + Sharma+2026 + CHIME/FRB Outrigger Catalog 1).

Priority and quality rules (documented in the FRB_DM notes, 2026-11-27):
  1. FRBs/FRB rows (already verified: host JSON ``redshift.z_spec`` present and equal to the base ``z``).
     Host association P_Ox from frb/data/Galaxies/public_hosts.csv where present.
  2. Sharma+2026 rows not in (1): redshift_type == 'spec', p_host >= 0.9, and no
     'Insecure host association' or 'Arcmin-localization' note.
  3. Outrigger Catalog 1 rows not in (1)-(2): host_z_spec present and host_class == 'Gold' (P_Ox > 0.9).
  Rows whose redshift a primary paper marks photometric are rejected (KNOWN_PHOTOMETRIC).
  Duplicate sources (same name, or < 60 arcsec apart with |dz| < 0.005, e.g. repeat bursts) keep the
  highest-priority row. Redshift disagreements > 0.005 between sources are flagged per burst and resolved
  by REDSHIFT_RULINGS (each with its evidence); ambiguous hosts are excluded from the fit by default.
DM-inferred redshifts never enter: every kept row carries z_type == 'spec'.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MERGED_COLUMNS = [
    "name", "ra", "dec", "dm_obs", "dm_err", "dm_mw_ism", "dm_mw_model", "dm_halo", "dm_halo_source",
    "z_host", "z_type", "p_host", "telescope", "refs", "catalog_source", "sources", "z_alt", "z_conflict",
    "ruling", "use_in_fit",
]

# Connor+2025 (Nat. Astron. 9, 1226; arXiv:2409.16952) Table 1: dagger = photometric redshift.
KNOWN_PHOTOMETRIC = {"FRB20240119A", "FRB20240229A"}

REDSHIFT_RULINGS: dict[str, dict] = {
    "FRB20231120A": {
        "z": 0.0368,
        "use_in_fit": True,
        "alt": [0.0700],
        "ruling": (
            "keep z=0.0368: Sharma+2024 (Nature, arXiv:2409.16964) Keck/LRIS spectrum (2023 Dec 17), "
            "z=0.0368±0.0001, P_host=0.99, r=15.4 spiral; FRBs/FRB host JSON z_spec agrees. Connor+2025 "
            "Table 1 lists 0.0700 with no separate spectrum (treated as a transcription discrepancy)."
        ),
    },
    "FRB20231201A": {
        "z": 0.1119,
        "use_in_fit": True,
        "alt": [0.119],
        "ruling": (
            "keep z=0.1119: Leung+2025 (arXiv:2502.11217v2) spectroscopy table lists Gemini-N z=0.1119 "
            "(2024-08-01); FRBs/FRB agrees. The Outrigger CSV value 0.119 is a truncated transcription."
        ),
    },
    "FRB20221027A": {
        "z": 0.5422,
        "use_in_fit": False,
        "alt": [0.2290],
        "ruling": (
            "excluded from the fit: ambiguous host. Sharma+2024 PATH P_host=0.62 favours z=0.5422, but "
            "Connor+2025 explicitly excludes it because galaxies at z=0.5422 and z=0.2290 could each be "
            "the host; Sharma+2026 flags 'Insecure host association'."
        ),
    },
}


def _norm_name(name) -> str:
    s = str(name).strip().replace(" ", "").upper()
    return s if s.startswith("FRB") else "FRB" + s


def _sep_arcsec(ra1, dec1, ra2, dec2) -> float:
    r1, d1, r2, d2 = map(np.radians, (ra1, dec1, ra2, dec2))
    c = np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(r1 - r2)
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))) * 3600.0)


def frbs_rows(frbs: pd.DataFrame, public_hosts: pd.DataFrame | None) -> pd.DataFrame:
    df = frbs.copy()
    df["name"] = df["name"].map(_norm_name)
    pox = {}
    if public_hosts is not None and len(public_hosts):
        for _, r in public_hosts.iterrows():
            v = pd.to_numeric(pd.Series([r.get("P_Ox")]), errors="coerce").iloc[0]
            if pd.notna(v):
                pox[_norm_name(r["FRB"])] = float(v)
    df["p_host"] = df["name"].map(pox)
    df["dm_halo"] = np.nan
    df["dm_halo_source"] = ""
    df["sources"] = "frbs"
    return df


def sharma_rows(sharma: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    s = sharma.rename(columns={c: c.strip() for c in sharma.columns})
    notes = s.get("sharma_reason_for_excluding/notes", pd.Series([""] * len(s))).fillna("").astype(str)
    p = pd.to_numeric(s["p_host"], errors="coerce")
    spec = s["redshift_type"].astype(str).str.strip().str.lower() == "spec"
    names = s["FRB"].map(_norm_name)
    bad_note = notes.str.contains("Insecure host association|Arcmin-localization", regex=True)
    photo = names.isin(KNOWN_PHOTOMETRIC)
    keep = spec & (p >= 0.9) & ~bad_note & ~photo
    stats = {"rows": int(len(s)), "not_spec": int((~spec).sum()), "p_host_lt_0.9": int((p < 0.9).sum()),
             "insecure_or_arcmin": int(bad_note.sum()), "known_photometric": int(photo.sum()),
             "kept": int(keep.sum())}
    k = s[keep]
    out = pd.DataFrame({
        "name": names[keep],
        "ra": pd.to_numeric(k["ra[deg]"], errors="coerce"),
        "dec": pd.to_numeric(k["dec[deg]"], errors="coerce"),
        "dm_obs": pd.to_numeric(k["DMobs"], errors="coerce"),
        "dm_err": np.nan,
        "dm_mw_ism": pd.to_numeric(k["DM_MW"], errors="coerce"),
        "dm_mw_model": "DM_MW as published (Sharma+2026; disk)",
        "dm_halo": np.nan,
        "dm_halo_source": "",
        "z_host": pd.to_numeric(k["z_sample"], errors="coerce"),
        "z_type": "spec",
        "p_host": p[keep],
        "telescope": k["survey"],
        "refs": k["Reference"],
        "catalog_source": "Sharma+2026",
        "sources": "sharma",
    })
    return out.reset_index(drop=True), stats


def outrigger_rows(outr: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    z = pd.to_numeric(outr["host_z_spec"], errors="coerce")
    gold = outr["host_class"].astype(str).str.strip().str.lower() == "gold"
    keep = z.notna() & (z > 0) & gold
    stats = {"rows": int(len(outr)), "with_z_spec": int(z.notna().sum()), "gold_with_z_spec": int(keep.sum())}
    k = outr[keep]
    out = pd.DataFrame({
        "name": k["tns_name"].map(_norm_name),
        "ra": pd.to_numeric(k["ra"], errors="coerce"),
        "dec": pd.to_numeric(k["dec"], errors="coerce"),
        "dm_obs": pd.to_numeric(k["dm"], errors="coerce"),
        "dm_err": np.nan,
        "dm_mw_ism": pd.to_numeric(k["dm_ne2001"], errors="coerce"),
        "dm_mw_model": "NE2001 (CHIME Outriggers dm_ne2001)",
        "dm_halo": pd.to_numeric(k["dm_halo_yt20"], errors="coerce"),
        "dm_halo_source": "YT2020 (CHIME Outriggers dm_halo_yt20)",
        "z_host": z[keep],
        "z_type": "spec",
        "p_host": pd.to_numeric(k["host_p_ox"], errors="coerce"),
        "telescope": "CHIME+KKO",
        "refs": "CHIME/FRB Outriggers 2025 (arXiv:2502.11217)",
        "catalog_source": "CHIME/FRB Outrigger Catalog 1",
        "sources": "outriggers",
    })
    return out.reset_index(drop=True), stats


def merge_catalogs(frbs: pd.DataFrame, sharma: pd.DataFrame, outr: pd.DataFrame,
                   public_hosts: pd.DataFrame | None = None, *, dup_arcsec: float = 60.0,
                   dz_dup: float = 0.005) -> tuple[pd.DataFrame, dict]:
    a = frbs_rows(frbs, public_hosts)
    b, sb = sharma_rows(sharma)
    c, sc = outrigger_rows(outr)
    merged: list[dict] = []
    log = {"sharma": sb, "outriggers": sc, "duplicates": [], "conflicts": [], "position_conflicts": [],
           "halo_from_outriggers": 0}
    for frame in (a, b, c):
        for _, r in frame.iterrows():
            rec = {col: r.get(col) for col in MERGED_COLUMNS if col in r.index}
            match = next((m for m in merged if m["name"] == rec["name"]), None)
            if match is None:
                for m in merged:
                    close = _sep_arcsec(m["ra"], m["dec"], rec["ra"], rec["dec"]) < dup_arcsec
                    if close and abs(float(m["z_host"]) - float(rec["z_host"])) < dz_dup:
                        match = m
                        break
            elif _sep_arcsec(match["ra"], match["dec"], rec["ra"], rec["dec"]) > dup_arcsec:
                log["position_conflicts"].append(
                    f"{rec['name']}: {rec['sources']} position ({float(rec['ra']):.3f}, {float(rec['dec']):.3f}) "
                    f"disagrees with kept {match['sources']} ({float(match['ra']):.3f}, {float(match['dec']):.3f})"
                )
            if match is None:
                rec.setdefault("z_alt", "")
                merged.append(rec)
                continue
            # duplicate: keep higher-priority row, record provenance, conflicts and extra fields
            match["sources"] = f"{match['sources']}+{rec['sources']}"
            if match["name"] != rec["name"] and f"{rec['name']} ~ {match['name']}" not in " ".join(log["duplicates"]):
                log["duplicates"].append(f"{rec['name']} ~ {match['name']} (same source, kept {match['name']})")
            dz = abs(float(match["z_host"]) - float(rec["z_host"]))
            if dz > dz_dup:
                match["z_alt"] = ";".join(x for x in [str(match.get("z_alt") or ""), f"{float(rec['z_host']):.4f}"] if x)
                log["conflicts"].append({"name": match["name"], "kept_source": match["sources"].split("+")[0],
                                         "z_kept": float(match["z_host"]), "z_other": float(rec["z_host"]),
                                         "other_source": rec["sources"]})
            if pd.isna(match.get("dm_halo")) and pd.notna(rec.get("dm_halo")):
                match["dm_halo"] = rec["dm_halo"]
                match["dm_halo_source"] = rec["dm_halo_source"]
            if pd.isna(match.get("p_host")) and pd.notna(rec.get("p_host")):
                match["p_host"] = rec["p_host"]
    df = pd.DataFrame(merged)
    df["z_conflict"] = df["z_alt"].fillna("").astype(str).str.len() > 0
    df["ruling"] = ""
    df["use_in_fit"] = True
    for name, rule in REDSHIFT_RULINGS.items():
        m = df["name"] == name
        if m.any():
            df.loc[m, "z_host"] = rule["z"]
            df.loc[m, "use_in_fit"] = rule["use_in_fit"]
            df.loc[m, "ruling"] = rule["ruling"]
            df.loc[m, "z_alt"] = ";".join(f"{x:.4f}" for x in rule["alt"])
            df.loc[m, "z_conflict"] = True
    unresolved = df["z_conflict"] & (df["ruling"] == "")
    df.loc[unresolved, "use_in_fit"] = False
    df.loc[unresolved, "ruling"] = "unresolved redshift conflict between sources; excluded from fit"
    insecure = pd.to_numeric(df["p_host"], errors="coerce") < 0.9
    df.loc[insecure & df["use_in_fit"], "ruling"] = "P_host < 0.9; excluded from fit"
    df.loc[insecure, "use_in_fit"] = False
    log["halo_from_outriggers"] = int(df["dm_halo"].notna().sum())
    df["dm_halo_source"] = np.where(df["dm_halo"].notna(), df["dm_halo_source"], "default 50 pc cm^-3")
    df["z_type"] = "spec"
    for col in MERGED_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    log["n_merged"] = int(len(df))
    log["n_use_in_fit"] = int(df["use_in_fit"].sum())
    return df[MERGED_COLUMNS].reset_index(drop=True), log
