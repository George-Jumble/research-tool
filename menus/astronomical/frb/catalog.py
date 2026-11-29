"""
FRB and cosmic-void catalog loaders (CHIME-style FRB table + void catalog under datasets/frb/).

Step 0 loader helpers for the Superblock residual engine: catalog I/O, Macquart IGM DM
baseline, and void/filament path classification.
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from astropy import units as u
from astropy.coordinates import SkyCoord
from scipy.spatial import cKDTree


IGM_DM_PER_Z = 855.0  # pc/cm^3 per unit z (Macquart-style mean relation)
IGM_DM_OFFSET = 50.0  # pc/cm^3 lumped Milky-Way halo + host offset in the existing baseline

# Scatter budget for the localized Macquart residual (conventions, not fits; see notes in _load_frb):
#   sigma_IGM(z) = F * 855 z / sqrt(z)   (Macquart+2020-style sightline variance, F = 0.2)
#   sigma_ISM    = 0.2 * DM_ISM          (NE2001 model error, ~20 %)
#   sigma_off    = 50 / (1 + z)          (host + halo spread, same size as the lumped offset)
MACQUART_F = 0.2
ISM_FRACTION_ERR = 0.2
OFFSET_SCATTER = 50.0

PATH_LABELS = ("void_center", "boundary_cross", "filament", "outside_footprint")


def load_frb_catalog(path: Path | str) -> pd.DataFrame:
    frame = pd.read_csv(path, low_memory=False)
    lower = {col: col.lower() for col in frame.columns}
    frame = frame.rename(columns=lower)

    if "ra" not in frame.columns or "dec" not in frame.columns:
        raise ValueError(f"{path} must contain ra and dec columns.")

    dm_col = None
    for candidate in ("dm_exc_ne2001", "bonsai_dm", "dm_fitb", "dm"):
        if candidate in frame.columns:
            dm_col = candidate
            break
    if dm_col is None:
        raise ValueError(f"{path} must contain a DM column.")

    frame = frame.copy()
    frame["DM"] = pd.to_numeric(frame[dm_col], errors="coerce")
    frame["ra"] = pd.to_numeric(frame["ra"], errors="coerce")
    frame["dec"] = pd.to_numeric(frame["dec"], errors="coerce")

    if "excluded_flag" in frame.columns:
        flag = pd.to_numeric(frame["excluded_flag"], errors="coerce").fillna(0)
        frame = frame[flag == 0]

    frame = frame.dropna(subset=["ra", "dec", "DM"])
    frame = frame[(frame["DM"] > 0) & (frame["DM"] < 5000)]
    frame = frame[(frame["dec"] >= -90.0) & (frame["dec"] <= 90.0)]
    frame["ra"] = frame["ra"] % 360.0
    return frame.reset_index(drop=True)


def load_void_catalog(path: Path | str) -> pd.DataFrame:
    frame = pd.read_csv(path, low_memory=False)
    lower = {col: col.lower() for col in frame.columns}
    frame = frame.rename(columns=lower)

    ra_col = "ra" if "ra" in frame.columns else "radeg"
    dec_col = "dec" if "dec" in frame.columns else "dedeg"
    if ra_col not in frame.columns or dec_col not in frame.columns:
        raise ValueError(f"{path} must contain RA/Dec columns.")

    radius_col = None
    for candidate in ("reff_mpc", "reff", "radius_mpc", "radius"):
        if candidate in frame.columns:
            radius_col = candidate
            break
    if radius_col is None:
        frame["reff_mpc"] = 15.0
        radius_col = "reff_mpc"

    z_col = "z_void" if "z_void" in frame.columns else "z"
    if z_col not in frame.columns:
        frame["z_void"] = 0.05

    frame = frame.copy()
    frame["ra"] = pd.to_numeric(frame[ra_col], errors="coerce")
    frame["dec"] = pd.to_numeric(frame[dec_col], errors="coerce")
    frame["reff_mpc"] = pd.to_numeric(frame[radius_col], errors="coerce")
    frame["z_void"] = pd.to_numeric(frame[z_col], errors="coerce")
    frame = frame.dropna(subset=["ra", "dec", "reff_mpc"])
    frame = frame[frame["reff_mpc"] > 0]
    return frame.reset_index(drop=True)


def expected_dm_igm(z: np.ndarray) -> np.ndarray:
    return IGM_DM_PER_Z * np.asarray(z, dtype=float) + IGM_DM_OFFSET


def load_localized_frb_catalog(path: Path | str) -> pd.DataFrame:
    """Localized FRBs with an independent spectroscopic host redshift (datasets/frb/frb_localized_hostz.csv).

    Rows are rejected unless ``z_type == 'spec'`` and ``z_host > 0``; a DM-inferred redshift column
    (``z_dm`` / ``z_from_dm`` / ``z_type == 'dm'``) never enters. ``DM`` is the extragalactic excess
    ``dm_obs - dm_mw_ism`` (Milky-Way disk only; the halo stays in the 50 pc cm^-3 offset).
    """
    frame = pd.read_csv(path, low_memory=False)
    frame = frame.rename(columns={col: col.lower() for col in frame.columns})
    need = {"ra", "dec", "dm_obs", "dm_mw_ism", "z_host", "z_type"}
    missing = need - set(frame.columns)
    if missing:
        raise ValueError(f"{path} is not a localized host-z catalog (missing {sorted(missing)})")
    frame = frame.copy()
    for col in ("ra", "dec", "dm_obs", "dm_mw_ism", "z_host", "dm_err"):
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors="coerce")
    n0 = len(frame)
    spec = frame["z_type"].astype(str).str.strip().str.lower() == "spec"
    frame = frame[spec]
    frame = frame.dropna(subset=["ra", "dec", "dm_obs", "dm_mw_ism", "z_host"])
    frame = frame[(frame["z_host"] > 0) & (frame["dm_obs"] > 0)]
    frame = frame[(frame["dec"] >= -90.0) & (frame["dec"] <= 90.0)]
    frame["ra"] = frame["ra"] % 360.0
    frame["DM"] = frame["dm_obs"] - frame["dm_mw_ism"]
    frame.attrs["n_rejected"] = int(n0 - len(frame))
    return frame.reset_index(drop=True)


def macquart_sigma(z: np.ndarray, dm_ism: np.ndarray, dm_err: np.ndarray | None = None) -> np.ndarray:
    """Per-burst scatter for DM_exc - (855 z + 50); quadrature of the conventions above."""
    z = np.asarray(z, dtype=float)
    ism = np.abs(np.asarray(dm_ism, dtype=float))
    var = (
        np.square(MACQUART_F * IGM_DM_PER_Z * np.sqrt(z))
        + np.square(ISM_FRACTION_ERR * ism)
        + np.square(OFFSET_SCATTER / (1.0 + z))
    )
    if dm_err is not None:
        err = np.nan_to_num(np.asarray(dm_err, dtype=float), nan=0.0)
        var = var + np.square(err)
    return np.sqrt(var)


def _cartesian_unit_vectors(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    return coord.cartesian.xyz.value.T


def _angular_diameter_distance_mpc(z: np.ndarray) -> np.ndarray:
    """Low-z analytic approximation (flat LambdaCDM, H0=70). Retained for reference; not used by
    classify_paths since 2026-11-27 (see void_angular_radius_deg)."""
    z = np.asarray(z, dtype=float)
    h0 = 70.0
    c_km_s = 299792.458
    return (c_km_s / h0) * z / (1.0 + z)


# Douglass+ 2023 (ApJS 265, 7) void catalogs: flat LCDM with Omega_M = 0.315 (Planck 2018) and
# H0 = 100 h km/s/Mpc, so void centres and effective radii are comoving h^-1 Mpc. (Checked: the
# zobovoids.dat x,y,z of each void reproduce D_C(z_void) for Omega_M = 0.315 in h^-1 Mpc.)
VOID_CATALOG_OMEGA_M = 0.315
VOID_CATALOG_H = 0.6736  # Planck 2018 VI (TT,TE,EE+lowE+lensing) H0 = 67.36 km/s/Mpc
C_KM_S = 299792.458


def comoving_distance_mpc(
    z: np.ndarray, *, h: float = VOID_CATALOG_H, omega_m: float = VOID_CATALOG_OMEGA_M
) -> np.ndarray:
    """Line-of-sight comoving distance in Mpc for flat LCDM (trapezoid on a fine grid)."""
    z = np.atleast_1d(np.asarray(z, dtype=float))
    zmax = float(np.nanmax(z)) if z.size else 0.0
    grid = np.linspace(0.0, max(zmax, 1e-6), 4001)
    inv_e = 1.0 / np.sqrt(omega_m * (1.0 + grid) ** 3 + (1.0 - omega_m))
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (inv_e[1:] + inv_e[:-1]) * np.diff(grid))])
    return (C_KM_S / (100.0 * h)) * np.interp(z, grid, cum)


def hinv_mpc_to_mpc(value_hinv_mpc: np.ndarray, h: float = VOID_CATALOG_H) -> np.ndarray:
    """Convert a length in h^-1 Mpc to Mpc: L[Mpc] = L[h^-1 Mpc] / h."""
    return np.asarray(value_hinv_mpc, dtype=float) / h


def void_angular_radius_deg(
    reff_hinv_mpc: np.ndarray, z_void: np.ndarray, *, h: float = VOID_CATALOG_H
) -> np.ndarray:
    """Angular radius of a void: comoving R_eff over comoving distance, both in Mpc.

    theta = arctan(R_eff / D_C) with R_eff[Mpc] = R_eff[h^-1 Mpc] / h and D_C in Mpc at the same h,
    so h cancels (equivalently R_com / D_C = R_phys / D_A).
    """
    r_mpc = hinv_mpc_to_mpc(reff_hinv_mpc, h)
    dc_mpc = comoving_distance_mpc(z_void, h=h)
    return np.degrees(np.arctan2(r_mpc, dc_mpc))


def classify_paths(
    frb_ra: np.ndarray,
    frb_dec: np.ndarray,
    voids: pd.DataFrame,
    *,
    void_center_fraction: float = 0.35,
    boundary_shell_fraction: float = 0.25,
    frb_z: np.ndarray | None = None,
    footprint_sep_deg: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Classify each FRB sightline relative to the nearest cosmic void.

    Returns path_type labels and angular separation to nearest void (deg).

    Without ``frb_z`` / ``footprint_sep_deg`` this is the original CHIME behaviour. With a host redshift
    per burst, only voids in front of the host (``z_void < z_host``) can be crossed, so the search uses
    the angularly nearest *foreground* void (``filament`` when none is in front). With
    ``footprint_sep_deg``, a burst whose nearest void centre of any redshift lies farther than that is
    ``outside_footprint`` (the void catalog says nothing about that sightline).
    """
    if frb_z is not None or footprint_sep_deg is not None:
        return _classify_paths_localized(
            np.asarray(frb_ra, dtype=float),
            np.asarray(frb_dec, dtype=float),
            voids,
            void_center_fraction=void_center_fraction,
            boundary_shell_fraction=boundary_shell_fraction,
            frb_z=None if frb_z is None else np.asarray(frb_z, dtype=float),
            footprint_sep_deg=footprint_sep_deg,
        )
    void_coords = SkyCoord(
        ra=voids["ra"].to_numpy() * u.deg,
        dec=voids["dec"].to_numpy() * u.deg,
    )
    frb_coords = SkyCoord(ra=frb_ra * u.deg, dec=frb_dec * u.deg)

    void_xyz = _cartesian_unit_vectors(voids["ra"].to_numpy(), voids["dec"].to_numpy())
    frb_xyz = _cartesian_unit_vectors(frb_ra, frb_dec)
    tree = cKDTree(void_xyz)
    dist, idx = tree.query(frb_xyz, k=1)

    sep = frb_coords.separation(void_coords[idx]).deg
    z_void = voids["z_void"].to_numpy()[idx]
    reff_hinv = voids["reff_mpc"].to_numpy()[idx]  # Douglass+ 2023 radii are h^-1 Mpc
    theta_void_deg = void_angular_radius_deg(reff_hinv, z_void)

    labels = np.full(len(frb_ra), "filament", dtype=object)
    center_mask = sep <= void_center_fraction * theta_void_deg
    boundary_mask = (~center_mask) & (
        sep <= (1.0 + boundary_shell_fraction) * theta_void_deg
    )
    labels[center_mask] = "void_center"
    labels[boundary_mask] = "boundary_cross"
    return labels, sep


def _classify_paths_localized(
    frb_ra: np.ndarray,
    frb_dec: np.ndarray,
    voids: pd.DataFrame,
    *,
    void_center_fraction: float,
    boundary_shell_fraction: float,
    frb_z: np.ndarray | None,
    footprint_sep_deg: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    void_xyz = _cartesian_unit_vectors(voids["ra"].to_numpy(), voids["dec"].to_numpy())
    frb_xyz = _cartesian_unit_vectors(frb_ra, frb_dec)
    cosang = np.clip(frb_xyz @ void_xyz.T, -1.0, 1.0)
    sep_all = np.degrees(np.arccos(cosang))  # (n_frb, n_void)
    z_void = voids["z_void"].to_numpy(dtype=float)
    reff_hinv = voids["reff_mpc"].to_numpy(dtype=float)  # h^-1 Mpc (column name kept for compatibility)
    theta_void = void_angular_radius_deg(reff_hinv, z_void)
    n = len(frb_ra)
    labels = np.full(n, "filament", dtype=object)
    sep_out = np.full(n, np.nan)
    nearest_any = sep_all.min(axis=1) if sep_all.size else np.full(n, np.inf)
    for i in range(n):
        if footprint_sep_deg is not None and nearest_any[i] > footprint_sep_deg:
            labels[i] = "outside_footprint"
            sep_out[i] = nearest_any[i]
            continue
        ok = np.ones(z_void.size, dtype=bool) if frb_z is None else (z_void < frb_z[i])
        if not np.any(ok):
            sep_out[i] = nearest_any[i]
            continue
        # scaled separation: the void whose own angular radius the sightline sits deepest inside
        scaled = np.where(ok, sep_all[i] / theta_void, np.inf)
        j = int(np.argmin(scaled))
        sep_out[i] = sep_all[i, j]
        if scaled[j] <= void_center_fraction:
            labels[i] = "void_center"
        elif scaled[j] <= 1.0 + boundary_shell_fraction:
            labels[i] = "boundary_cross"
    return labels, sep_out
