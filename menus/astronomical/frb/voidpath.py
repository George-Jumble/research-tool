"""
Continuous 3D void path length L_void for localized FRB sightlines (FRB_DM upgrade, 2026-11-27).

Geometry: every sightline is the ray r(chi) = chi * n_hat from the observer, 0 <= chi <= D_C(z_host).
Each void sphere (centre c, radius R) contributes the chord interval
    chi in [t - sqrt(R^2 - p^2), t + sqrt(R^2 - p^2)],  t = c . n_hat,  p^2 = |c|^2 - t^2,
clipped to [0, D_C(z_host)] and to the catalog's surveyed distance range. Overlapping spheres (VoidFinder
holes overlap by construction) and overlapping catalogs are merged by a 1D interval union, so no path is
counted twice. All lengths are comoving h^-1 Mpc internally (the units every void catalog publishes);
reported lengths are converted to Mpc with h = VOID_CATALOG_H.

Survey masks follow the VAST convention: a boolean array mask[ra_index, dec_index] with
ra_index = int(ra * res), dec_index = int((dec + 90) * res), plus a comoving distance range [d_min, d_max].
"""

from __future__ import annotations

import io
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from menus.astronomical.frb.catalog import VOID_CATALOG_H, comoving_distance_mpc


# ----------------------------------------------------------------------------- geometry
def unit_vectors(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra = np.radians(np.asarray(ra_deg, dtype=float))
    dec = np.radians(np.asarray(dec_deg, dtype=float))
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=-1)


def ray_sphere_intervals(
    n_hat: np.ndarray, centres: np.ndarray, radii: np.ndarray, d_max: float, d_min: float = 0.0
) -> np.ndarray:
    """Chord intervals (k, 2) of the ray chi*n_hat (d_min <= chi <= d_max) through each sphere it hits."""
    if centres.size == 0 or d_max <= d_min:
        return np.empty((0, 2))
    t = centres @ n_hat
    p2 = np.einsum("ij,ij->i", centres, centres) - t * t
    hit = p2 < radii * radii
    if not np.any(hit):
        return np.empty((0, 2))
    half = np.sqrt(radii[hit] ** 2 - p2[hit])
    a = np.clip(t[hit] - half, d_min, d_max)
    b = np.clip(t[hit] + half, d_min, d_max)
    keep = b > a
    return np.stack([a[keep], b[keep]], axis=1)


def union_length(intervals: np.ndarray | Sequence[np.ndarray]) -> float:
    """Total length of the union of 1D intervals (overlaps counted once)."""
    if isinstance(intervals, (list, tuple)):
        parts = [np.asarray(iv).reshape(-1, 2) for iv in intervals if np.asarray(iv).size]
        intervals = np.vstack(parts) if parts else np.empty((0, 2))
    iv = np.asarray(intervals, dtype=float).reshape(-1, 2)
    if iv.shape[0] == 0:
        return 0.0
    iv = iv[np.argsort(iv[:, 0])]
    total = 0.0
    lo, hi = iv[0]
    for a, b in iv[1:]:
        if a <= hi:
            hi = max(hi, b)
        else:
            total += hi - lo
            lo, hi = a, b
    return float(total + (hi - lo))


# ----------------------------------------------------------------------------- masks
@dataclass
class SurveyMask:
    """VAST-style angular mask plus comoving distance limits (h^-1 Mpc)."""

    mask: np.ndarray
    resolution: int
    d_min: float
    d_max: float
    source: str = ""

    def sky_fraction(self) -> float:
        """Solid-angle fraction of the sky inside the mask (cells weighted by cos dec)."""
        dec_c = (np.arange(self.mask.shape[1]) + 0.5) / self.resolution - 90.0
        w = np.cos(np.radians(dec_c))[None, :] * np.ones(self.mask.shape[0])[:, None]
        return float((w * self.mask).sum() / w.sum())

    def contains(self, ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
        ra = np.asarray(ra_deg, dtype=float) % 360.0
        dec = np.clip(np.asarray(dec_deg, dtype=float), -90.0, 89.999999)
        i = np.floor(ra * self.resolution).astype(int) % self.mask.shape[0]
        j = np.clip(np.floor((dec + 90.0) * self.resolution).astype(int), 0, self.mask.shape[1] - 1)
        return self.mask[i, j]

    def save_npz(self, path: Path | str) -> None:
        np.savez_compressed(
            path, mask=self.mask, resolution=self.resolution, d_min=self.d_min, d_max=self.d_max,
            source=np.array(self.source),
        )

    @classmethod
    def load_npz(cls, path: Path | str) -> "SurveyMask":
        with np.load(path, allow_pickle=False) as z:
            return cls(z["mask"].astype(bool), int(z["resolution"]), float(z["d_min"]), float(z["d_max"]),
                       str(z["source"]))


class _NumpyOnlyUnpickler(pickle.Unpickler):
    """Refuses every global except the three numpy constructors a plain ndarray pickle needs."""

    _ALLOWED = {
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"),
        ("numpy", "ndarray"),
        ("numpy", "dtype"),
    }

    def find_class(self, module: str, name: str):
        if (module, name) not in self._ALLOWED:
            raise pickle.UnpicklingError(f"refused global {module}.{name}")
        import importlib

        if module == "numpy.core.multiarray":
            try:
                return getattr(importlib.import_module("numpy._core.multiarray"), name)
            except ImportError:
                pass
        return getattr(importlib.import_module(module), name)


def pickle_globals(data: bytes) -> set[tuple[str, str]]:
    """Static scan (pickletools, nothing executed) of the globals a pickle would import.

    Tracks the memo so STACK_GLOBAL operands fetched with BINGET/LONG_BINGET are resolved.
    """
    import pickletools

    found: set[tuple[str, str]] = set()
    recent: list[object] = []  # last pushed operands (str or None for non-strings)
    memo: dict[int, object] = {}
    for op, arg, _pos in pickletools.genops(io.BytesIO(data)):
        name = op.name
        if name in {"SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "BINUNICODE8", "SHORT_BINSTRING",
                    "BINSTRING", "STRING"}:
            recent.append(str(arg))
        elif name in {"BINGET", "LONG_BINGET", "GET"}:
            recent.append(memo.get(int(arg)))
        elif name == "MEMOIZE":
            memo[len(memo)] = recent[-1] if recent else None
        elif name in {"BINPUT", "LONG_BINPUT", "PUT"}:
            memo[int(arg)] = recent[-1] if recent else None
        elif name == "STACK_GLOBAL":
            mod = recent[-2] if len(recent) >= 2 else None
            nm = recent[-1] if recent else None
            found.add((str(mod), str(nm)))
            recent.append(None)
        elif name in {"GLOBAL", "INST"}:
            mod, _, nm = str(arg).partition(" ")
            found.add((mod, nm))
            recent.append(None)
        elif name not in {"PROTO", "FRAME", "STOP"}:
            recent.append(None)
    return found


def vast_mask_from_pickle(data: bytes, source: str = "") -> SurveyMask:
    """Convert the VAST ``(mask, resolution, dist_limits)`` pickle without running arbitrary code."""
    bad = pickle_globals(data) - _NumpyOnlyUnpickler._ALLOWED
    if bad:
        raise pickle.UnpicklingError(f"mask pickle imports non-numpy globals {sorted(bad)}")
    obj = _NumpyOnlyUnpickler(io.BytesIO(data)).load()
    mask, res, dist = obj
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (360 * int(res), 180 * int(res)):
        raise ValueError(f"unexpected mask shape {mask.shape} for resolution {res}")
    dist = np.asarray(dist, dtype=float)
    return SurveyMask(mask, int(res), float(dist[0]), float(dist[1]), source)


def occupancy_mask(ra_deg: np.ndarray, dec_deg: np.ndarray, resolution: int, d_min: float, d_max: float,
                   source: str = "", min_count: int = 1) -> SurveyMask:
    """VAST-style mask from galaxy positions (a cell is in the survey if it holds >= min_count galaxies)."""
    m = np.zeros((360 * resolution, 180 * resolution), dtype=np.int32)
    ra = np.asarray(ra_deg, dtype=float) % 360.0
    dec = np.clip(np.asarray(dec_deg, dtype=float), -90.0, 89.999999)
    i = np.floor(ra * resolution).astype(int) % m.shape[0]
    j = np.floor((dec + 90.0) * resolution).astype(int)
    np.add.at(m, (i, j), 1)
    return SurveyMask(m >= min_count, resolution, d_min, d_max, source)


def reconstruct_vast_mask(centres: np.ndarray, resolution: int, d_min: float, d_max: float, *,
                          dilate_deg: float = 1.0, galaxy_ra: np.ndarray | None = None,
                          galaxy_dec: np.ndarray | None = None, source: str = "") -> SurveyMask:
    """Footprint from a VoidFinder hole list when the survey's own mask is not published.

    VoidFinder only places hole centres inside its mask, so the cells holding hole centres trace the mask from
    the inside; a ``dilate_deg`` dilation restores the edge band that holes (which must lie inside the mask)
    cannot reach, and an optional galaxy-occupancy cut keeps it within the observed sky. Validated on SDSS DR7
    against the exact NSA mask (Jaccard index reported by the fetcher).
    """
    from scipy import ndimage

    d = np.linalg.norm(centres, axis=1)
    ra = np.degrees(np.arctan2(centres[:, 1], centres[:, 0])) % 360.0
    dec = np.degrees(np.arcsin(np.clip(centres[:, 2] / d, -1, 1)))
    m = occupancy_mask(ra, dec, resolution, d_min, d_max).mask
    k = int(round(dilate_deg * resolution))
    if k:
        m = ndimage.binary_dilation(m, iterations=k)
    if galaxy_ra is not None and galaxy_dec is not None:
        m &= occupancy_mask(galaxy_ra, galaxy_dec, resolution, d_min, d_max).mask
    return SurveyMask(m, resolution, d_min, d_max, source)


# ----------------------------------------------------------------------------- void sphere sets
@dataclass
class VoidSpheres:
    """One void catalog as spheres (comoving h^-1 Mpc). ``realization`` groups posterior samples."""

    name: str
    centres: np.ndarray
    radii: np.ndarray
    mask: SurveyMask | None = None
    d_min: float = 0.0
    d_max: float = np.inf
    realization: np.ndarray | None = None
    note: str = ""

    def realizations(self) -> list[np.ndarray]:
        if self.realization is None:
            return [np.ones(self.radii.size, dtype=bool)]
        return [self.realization == r for r in np.unique(self.realization)]

    def save_npz(self, path: Path | str) -> None:
        np.savez_compressed(
            path, centres=self.centres, radii=self.radii, d_min=self.d_min, d_max=self.d_max,
            realization=self.realization if self.realization is not None else np.array([], dtype=int),
            name=np.array(self.name), note=np.array(self.note),
        )

    @classmethod
    def load_npz(cls, path: Path | str, mask: SurveyMask | None = None) -> "VoidSpheres":
        with np.load(path, allow_pickle=False) as z:
            real = z["realization"]
            return cls(str(z["name"]), z["centres"], z["radii"], mask, float(z["d_min"]), float(z["d_max"]),
                       real if real.size else None, str(z["note"]))


def parse_voidfinder_holes(text: str) -> tuple[np.ndarray, np.ndarray]:
    """VoidFinder ``*_comoving_holes.txt``: columns x y z radius void (h^-1 Mpc)."""
    arr = np.loadtxt(io.StringIO(text), comments="#", ndmin=2)
    return arr[:, :3].astype(float), arr[:, 3].astype(float)


def parse_2mpp_vide(text: str, *, r_min: float = 10.0, d_max: float = 155.0) -> tuple[np.ndarray, np.ndarray]:
    """Desmond+2022 ``VIDE_####.dat``: M, vol[(Mpc/h)^3], x, y, z [Mpc/h], ... -> effective spheres.

    R_eff = (3 vol / 4 pi)^(1/3); keep R_eff >= r_min (matching the SDSS catalogs' >10 h^-1 Mpc) and
    centres inside the 155 h^-1 Mpc high-resolution region (the README's recommendation).
    """
    arr = np.loadtxt(io.StringIO(text), comments="#", ndmin=2)
    vol = arr[:, 1]
    c = arr[:, 2:5]
    r = np.cbrt(3.0 * vol / (4.0 * np.pi))
    keep = (r >= r_min) & (np.linalg.norm(c, axis=1) <= d_max)
    return c[keep].astype(float), r[keep].astype(float)


# ----------------------------------------------------------------------------- per-burst path lengths
@dataclass
class PathLengths:
    l_void_hmpc: np.ndarray  # combined union, h^-1 Mpc (posterior mean over 2M++ realizations)
    per_catalog_hmpc: dict[str, np.ndarray] = field(default_factory=dict)
    surveyed_hmpc: dict[str, np.ndarray] = field(default_factory=dict)
    in_footprint: dict[str, np.ndarray] = field(default_factory=dict)
    cross_fraction: dict[str, np.ndarray] = field(default_factory=dict)  # fraction of realizations crossing

    def l_void_mpc(self, h: float = VOID_CATALOG_H) -> np.ndarray:
        return self.l_void_hmpc / h


def sightline_void_lengths(
    ra_deg: np.ndarray, dec_deg: np.ndarray, z_host: np.ndarray, catalogs: Iterable[VoidSpheres]
) -> PathLengths:
    """Exact union-of-spheres path length per sightline, per catalog and combined across catalogs.

    Chords through published spheres always count (the spheres lie inside the survey volume). The mask sets
    ``in_footprint`` / ``surveyed_hmpc``: outside it, L_void is a lower bound because voids there were never
    searched (2M++ has no mask: full sky to 155 h^-1 Mpc).
    """
    catalogs = list(catalogs)
    n_hat = unit_vectors(ra_deg, dec_deg)
    d_host = comoving_distance_mpc(np.asarray(z_host, dtype=float), h=1.0)  # h^-1 Mpc
    n = len(d_host)
    out = PathLengths(np.zeros(n))
    per_iv: dict[str, list[list[np.ndarray]]] = {}
    for cat in catalogs:
        inside = np.ones(n, dtype=bool) if cat.mask is None else cat.mask.contains(ra_deg, dec_deg)
        out.in_footprint[cat.name] = inside
        lo = cat.d_min if cat.mask is None else max(cat.d_min, cat.mask.d_min)
        hi = cat.d_max if cat.mask is None else min(cat.d_max, cat.mask.d_max)
        out.surveyed_hmpc[cat.name] = np.where(inside, np.clip(np.minimum(d_host, hi) - lo, 0.0, None), 0.0)
        reals = cat.realizations()
        ivs: list[list[np.ndarray]] = [[None] * len(reals) for _ in range(n)]  # type: ignore[list-item]
        lens = np.zeros((len(reals), n))
        for k, sel in enumerate(reals):
            c, r = cat.centres[sel], cat.radii[sel]
            for i in range(n):
                iv = ray_sphere_intervals(n_hat[i], c, r, float(min(d_host[i], hi)), float(lo))
                ivs[i][k] = iv
                lens[k, i] = union_length(iv)
        out.per_catalog_hmpc[cat.name] = lens.mean(axis=0)
        out.cross_fraction[cat.name] = (lens > 0).mean(axis=0)
        per_iv[cat.name] = ivs
    # combined union: deterministic catalogs share every realization of a multi-realization catalog
    n_real = max([len(c.realizations()) for c in catalogs] or [1])
    comb = np.zeros((n_real, n))
    for k in range(n_real):
        for i in range(n):
            pieces = []
            for cat in catalogs:
                ivk = per_iv[cat.name][i]
                pieces.append(ivk[k % len(ivk)])
            comb[k, i] = union_length(pieces)
    out.l_void_hmpc = comb.mean(axis=0)
    out.cross_fraction["combined"] = (comb > 0).mean(axis=0)
    return out
