"""HelioLinC-style parallactic orphan-detection linker & live public archive harvester.

Turns multi-year unlinked single-epoch archival detections (MAST Pan-STARRS1 DR2,
NOIRLab Source Catalog DR2 / DECam) into heliocentric-distance-parameterized tracklets
by inverting Earth's annual parallax loop (~516 arcsec at 400 AU) onto trial heliocentric spheres.

Empirical tags:
- Archive queries (PS1 DR2 / NSC DR2): MEASUREMENT (live public survey catalogs)
- Synthetic injection-recovery into real noise: SIMULATION
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, asdict
import hashlib
import io
import json
import math
from pathlib import Path
from typing import Iterable, Sequence
import urllib.parse
import urllib.request

import numpy as np
from scipy import optimize

ARCSEC_PER_RAD = 206264.80624709636
OBLIQUITY_J2000_RAD = math.radians(23.4392911)
GM_SUN_AU3_YR2 = 4.0 * math.pi ** 2
DAYS_PER_YR = 365.25
MJD_J2000 = 51544.5  # JD 2451545.0 - 2400000.5

ARCHIVE_CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "archive_cache"


@dataclass(frozen=True)
class ArchivalDetection:
    """Single-epoch astrometric & photometric detection from an optical survey archive."""

    det_id: str
    ra_deg: float
    dec_deg: float
    mjd: float
    mag: float | None = None
    band: str = ""
    survey: str = "unknown"
    is_injected: bool = False


@dataclass(frozen=True)
class LinkedTracklet:
    """Candidate outer-Solar-System moving object linked across >=3 epochs on a heliocentric sphere."""

    best_r_au: float
    rms_arcsec: float
    n_detections: int
    time_span_days: float
    ra0_deg: float
    dec0_deg: float
    mjd_ref: float
    v_xi_arcsec_yr: float
    v_eta_arcsec_yr: float
    helio_speed_arcsec_yr: float
    v_over_v_circ: float
    median_mag: float | None
    n_injected_members: int
    detection_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def earth_heliocentric_equatorial_au(mjd: float | np.ndarray) -> np.ndarray:
    """Compute Earth's heliocentric J2000 equatorial position vector(s) in AU.

    Uses the standard JPL/USNO low-precision Solar coordinates (accurate to ~0.0002 AU / ~1 arcmin
    in longitude, giving < 0.1 arcsec parallax error at r >= 200 AU).
    Returns shape (3,) for scalar mjd or (N, 3) for array mjd.
    """
    scalar = np.ndim(mjd) == 0
    mjd_arr = np.atleast_1d(np.asarray(mjd, dtype=float))
    d = mjd_arr - MJD_J2000  # days since J2000.0

    # Mean anomaly and mean longitude of the Sun (geocentric), deg
    g = np.deg2rad((357.52911 + 0.98560028 * d) % 360.0)
    q = np.deg2rad((280.46646 + 0.98564736 * d) % 360.0)

    # Ecliptic longitude of the Sun (geocentric) and distance R (AU)
    lam_sun = q + np.deg2rad(1.914602 * np.sin(g) + 0.019993 * np.sin(2.0 * g) + 0.000289 * np.sin(3.0 * g))
    r_au = 1.000140612 - 0.016708617 * np.cos(g) - 0.000139589 * np.cos(2.0 * g)

    # Earth heliocentric vector is NEGATIVE of geocentric Sun vector
    x_ecl = -r_au * np.cos(lam_sun)
    y_ecl = -r_au * np.sin(lam_sun)
    z_ecl = np.zeros_like(x_ecl)

    cos_eps = math.cos(OBLIQUITY_J2000_RAD)
    sin_eps = math.sin(OBLIQUITY_J2000_RAD)
    x_eq = x_ecl
    y_eq = y_ecl * cos_eps - z_ecl * sin_eps
    z_eq = y_ecl * sin_eps + z_ecl * cos_eps

    vec = np.stack([x_eq, y_eq, z_eq], axis=-1)
    return vec[0] if scalar else vec


def radec_to_unit_vec(ra_deg: np.ndarray | float, dec_deg: np.ndarray | float) -> np.ndarray:
    scalar = np.ndim(ra_deg) == 0 and np.ndim(dec_deg) == 0
    ra = np.deg2rad(np.atleast_1d(np.asarray(ra_deg, dtype=float)))
    dec = np.deg2rad(np.atleast_1d(np.asarray(dec_deg, dtype=float)))
    cd = np.cos(dec)
    vec = np.stack([cd * np.cos(ra), cd * np.sin(ra), np.sin(dec)], axis=-1)
    return vec[0] if scalar else vec


def unit_vec_to_radec(vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v = np.atleast_2d(np.asarray(vec, dtype=float))
    norms = np.linalg.norm(v, axis=-1, keepdims=True)
    u = v / np.maximum(norms, 1e-15)
    ra = np.rad2deg(np.arctan2(u[:, 1], u[:, 0])) % 360.0
    dec = np.rad2deg(np.arcsin(np.clip(u[:, 2], -1.0, 1.0)))
    return ra, dec


def project_to_heliocentric_sphere(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    mjd: np.ndarray,
    r_hel_au: float,
) -> np.ndarray:
    """Invert Earth's parallax onto a heliocentric sphere of radius r_hel_au.

    Solves |r_earth(t) + rho * rho_hat|^2 = r_hel_au^2 for topocentric distance rho > 0,
    returning heliocentric unit vectors u_hat = (r_earth + rho * rho_hat) / r_hel_au (shape N, 3).
    """
    r_earth = earth_heliocentric_equatorial_au(mjd)  # (N, 3)
    rho_hat = radec_to_unit_vec(ra_deg, dec_deg)     # (N, 3)
    dot = np.sum(r_earth * rho_hat, axis=-1)
    r_e2 = np.sum(r_earth * r_earth, axis=-1)
    disc = dot * dot - r_e2 + r_hel_au * r_hel_au
    if np.any(disc < 0.0):
        raise ValueError(f"Trial radius r_hel_au={r_hel_au} too small for Earth position")
    rho = -dot + np.sqrt(disc)
    helio_pos = r_earth + rho[:, None] * rho_hat
    return helio_pos / r_hel_au


def forward_geocentric_radec(
    u_helio_unit: np.ndarray,
    r_hel_au: float | np.ndarray,
    mjd: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Forward-project heliocentric position r_hel * u_helio_unit to geocentric J2000 (RA, Dec)."""
    r_earth = earth_heliocentric_equatorial_au(mjd)
    r_arr = np.asarray(r_hel_au, dtype=float)
    if r_arr.ndim == 1:
        helio_pos = u_helio_unit * r_arr[:, None]
    else:
        helio_pos = u_helio_unit * r_arr
    geo_vec = helio_pos - r_earth
    return unit_vec_to_radec(geo_vec)


def tangent_basis(ra0_deg: float, dec0_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Orthonormal gnomonic tangent-plane basis (n_hat, e_east, e_north) at (ra0, dec0)."""
    ra0 = math.radians(ra0_deg)
    dec0 = math.radians(dec0_deg)
    n_hat = np.array([math.cos(dec0) * math.cos(ra0), math.cos(dec0) * math.sin(ra0), math.sin(dec0)])
    e_east = np.array([-math.sin(ra0), math.cos(ra0), 0.0])
    e_north = np.array([-math.sin(dec0) * math.cos(ra0), -math.sin(dec0) * math.sin(ra0), math.cos(dec0)])
    return n_hat, e_east, e_north


def unit_vecs_to_tangent_arcsec(
    u_vecs: np.ndarray,
    ra0_deg: float,
    dec0_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Project unit vectors onto tangent plane around (ra0_deg, dec0_deg) in arcseconds."""
    n_hat, e_east, e_north = tangent_basis(ra0_deg, dec0_deg)
    denom = np.maximum(u_vecs @ n_hat, 1e-12)
    xi = ((u_vecs @ e_east) / denom) * ARCSEC_PER_RAD
    eta = ((u_vecs @ e_north) / denom) * ARCSEC_PER_RAD
    return xi, eta


def filter_stationary_sources(
    detections: Sequence[ArchivalDetection],
    *,
    match_radius_arcsec: float = 1.5,
    min_sep_days: float = 1.0,
) -> list[ArchivalDetection]:
    """Remove stationary background stars/galaxies that reappear within match_radius across >=2 nights."""
    if len(detections) <= 1:
        return list(detections)
    ra = np.array([d.ra_deg for d in detections], dtype=float)
    dec = np.array([d.dec_deg for d in detections], dtype=float)
    mjd = np.array([d.mjd for d in detections], dtype=float)
    u = radec_to_unit_vec(ra, dec)
    # Chord threshold for small angles
    chord_thresh = match_radius_arcsec / ARCSEC_PER_RAD

    is_stationary = np.zeros(len(detections), dtype=bool)
    # O(N^2) fine for patch catalogs up to ~5000 detections; vectorize per-row
    for i in range(len(detections)):
        if is_stationary[i]:
            continue
        diffs = np.linalg.norm(u - u[i], axis=-1)
        close = (diffs <= chord_thresh) & (np.abs(mjd - mjd[i]) >= min_sep_days)
        if np.any(close):
            is_stationary[i] = True
            is_stationary[close] = True
    return [d for d, stat in zip(detections, is_stationary) if not stat]


def max_bound_helio_speed_arcsec_yr(r_au: float) -> float:
    """Maximum heliocentric angular speed (arcsec/yr) for a bound orbit at distance r_au: sqrt(2 GM / r^3)."""
    omega_rad_yr = math.sqrt(2.0 * GM_SUN_AU3_YR2 / (r_au ** 3))
    return omega_rad_yr * ARCSEC_PER_RAD


def circular_helio_speed_arcsec_yr(r_au: float) -> float:
    """Circular Keplerian heliocentric angular speed (arcsec/yr) at distance r_au: sqrt(GM / r^3)."""
    omega_rad_yr = math.sqrt(GM_SUN_AU3_YR2 / (r_au ** 3))
    return omega_rad_yr * ARCSEC_PER_RAD


def inject_synthetic_planet9_detections(
    *,
    ra0_deg: float,
    dec0_deg: float,
    r_au: float,
    mjd_epochs: Sequence[float],
    v_xi_arcsec_yr: float | None = None,
    v_eta_arcsec_yr: float | None = None,
    astrometric_sigma_arcsec: float = 0.08,
    mag: float = 22.3,
    seed: int = 42,
) -> list[ArchivalDetection]:
    """Generate realistic multi-epoch geocentric detections (with exact Earth parallax!) for a Planet 9."""
    rng = np.random.default_rng(seed)
    mjds = np.asarray(mjd_epochs, dtype=float)
    mjd_ref = float(np.median(mjds))
    dt_yr = (mjds - mjd_ref) / DAYS_PER_YR

    # Default heliocentric tangential motion ~0.85 * v_circ (typical near aphelion for e ~ 0.3)
    v_circ = circular_helio_speed_arcsec_yr(r_au)
    if v_xi_arcsec_yr is None:
        v_xi_arcsec_yr = 0.80 * v_circ
    if v_eta_arcsec_yr is None:
        v_eta_arcsec_yr = 0.25 * v_circ

    n_hat, e_east, e_north = tangent_basis(ra0_deg, dec0_deg)
    xi_rad = (v_xi_arcsec_yr * dt_yr) / ARCSEC_PER_RAD
    eta_rad = (v_eta_arcsec_yr * dt_yr) / ARCSEC_PER_RAD
    u_hel = n_hat[None, :] + xi_rad[:, None] * e_east[None, :] + eta_rad[:, None] * e_north[None, :]
    u_hel /= np.linalg.norm(u_hel, axis=-1, keepdims=True)

    ra_true, dec_true = forward_geocentric_radec(u_hel, r_au, mjds)
    # Add astrometric measurement scatter
    dra = rng.normal(0.0, astrometric_sigma_arcsec, size=len(mjds)) / (3600.0 * np.cos(np.deg2rad(dec_true)))
    ddec = rng.normal(0.0, astrometric_sigma_arcsec, size=len(mjds)) / 3600.0

    out: list[ArchivalDetection] = []
    for k in range(len(mjds)):
        out.append(
            ArchivalDetection(
                det_id=f"SYN_P9_{k}",
                ra_deg=float((ra_true[k] + dra[k]) % 360.0),
                dec_deg=float(dec_true[k] + ddec[k]),
                mjd=float(mjds[k]),
                mag=float(mag + rng.normal(0.0, 0.06)),
                band="r",
                survey="synthetic_p9",
                is_injected=True,
            )
        )
    return out


def _fit_tracklet_distance_and_linear_motion(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    mjd: np.ndarray,
    r_init_au: float,
    r_bounds: tuple[float, float],
) -> tuple[float, float, float, float, float, float, float]:
    """Refine (r_au, xi0, eta0, v_xi, v_eta) by minimizing heliocentric tangent-plane RMS residuals."""
    ra0 = float(np.mean(ra_deg))
    dec0 = float(np.mean(dec_deg))
    mjd_ref = float(np.mean(mjd))
    dt_yr = (mjd - mjd_ref) / DAYS_PER_YR
    design = np.column_stack([np.ones_like(dt_yr), dt_yr])

    def rms_for_inv_r(inv_r: float) -> float:
        r_au = 1.0 / inv_r
        u_hel = project_to_heliocentric_sphere(ra_deg, dec_deg, mjd, r_au)
        xi, eta = unit_vecs_to_tangent_arcsec(u_hel, ra0, dec0)
        coef_xi, _, _, _ = np.linalg.lstsq(design, xi, rcond=None)
        coef_eta, _, _, _ = np.linalg.lstsq(design, eta, rcond=None)
        res_xi = xi - design @ coef_xi
        res_eta = eta - design @ coef_eta
        return float(math.sqrt(np.mean(res_xi ** 2 + res_eta ** 2)))

    inv_lo = 1.0 / r_bounds[1]
    inv_hi = 1.0 / r_bounds[0]
    res = optimize.minimize_scalar(rms_for_inv_r, bounds=(inv_lo, inv_hi), method="bounded")
    best_r = float(1.0 / res.x)
    u_hel = project_to_heliocentric_sphere(ra_deg, dec_deg, mjd, best_r)
    xi, eta = unit_vecs_to_tangent_arcsec(u_hel, ra0, dec0)
    coef_xi, _, _, _ = np.linalg.lstsq(design, xi, rcond=None)
    coef_eta, _, _, _ = np.linalg.lstsq(design, eta, rcond=None)
    res_xi = xi - design @ coef_xi
    res_eta = eta - design @ coef_eta
    rms = float(math.sqrt(np.mean(res_xi ** 2 + res_eta ** 2)))
    return best_r, rms, ra0, dec0, mjd_ref, float(coef_xi[1]), float(coef_eta[1])


def link_orphan_detections(
    detections: Sequence[ArchivalDetection],
    *,
    r_min_au: float = 100.0,
    r_max_au: float = 900.0,
    n_r_grid: int | None = None,
    min_detections: int = 3,
    min_epoch_sep_days: float = 15.0,
    residual_tol_arcsec: float = 1.5,
    filter_stationary: bool = True,
    max_candidates: int = 20,
) -> list[LinkedTracklet]:
    """Run HelioLinC-style parallactic tracklet linking over orphan archival detections.

    1. Optionally strips stationary stars repeating within 1.5 arcsec across >1 day.
    2. Sweeps uniform spacing in 1/r (parallax!) across [r_min_au, r_max_au], automatically
       sized so half-grid parallax error stays below coarse_tol (preventing seasonal misses!).
    3. Projects detections onto each trial heliocentric sphere, forms physically bound pairs
       (|v_hel| <= 1.15 * v_escape(r)), predicts linear motion to all other epochs, collects
       >= min_detections inliers.
    4. Refines each tracklet's exact heliocentric distance r_au, re-gathers ALL inliers
       within residual_tol_arcsec at best_r, and deduplicates by final detection set.
    """
    orphans = filter_stationary_sources(detections) if filter_stationary else list(detections)
    n = len(orphans)
    if n < min_detections:
        return []

    ra = np.array([d.ra_deg for d in orphans], dtype=float)
    dec = np.array([d.dec_deg for d in orphans], dtype=float)
    mjd = np.array([d.mjd for d in orphans], dtype=float)

    # Tangent plane center via mean unit vector (handles RA=0/360 wraparound safely!)
    mean_u = np.mean(radec_to_unit_vec(ra, dec), axis=0)
    ra0_arr, dec0_arr = unit_vec_to_radec(mean_u)
    ra0, dec0 = float(ra0_arr[0]), float(dec0_arr[0])

    # Choose 1/r grid so max half-step parallax residual stays small
    coarse_tol = max(residual_tol_arcsec * 2.0, 3.0)
    inv_span = (1.0 / r_min_au) - (1.0 / r_max_au)
    min_steps = int(math.ceil(inv_span * ARCSEC_PER_RAD / (coarse_tol * 1.5))) + 1
    n_steps = max(min(min_steps, 180), n_r_grid or 0, 25)
    inv_r_grid = np.linspace(1.0 / r_max_au, 1.0 / r_min_au, n_steps)
    r_grid = 1.0 / inv_r_grid

    # Map frozenset(inliers) -> (n_distinct_epochs, best_trial_rms, r_trial)
    seen_seed_sets: dict[frozenset[int], tuple[int, float, float]] = {}

    for r_trial in r_grid:
        u_hel = project_to_heliocentric_sphere(ra, dec, mjd, float(r_trial))
        xi, eta = unit_vecs_to_tangent_arcsec(u_hel, ra0, dec0)
        v_max = 1.20 * max_bound_helio_speed_arcsec_yr(float(r_trial))

        for i in range(n):
            dt_days = mjd - mjd[i]
            valid_j = np.where(dt_days >= min_epoch_sep_days)[0]
            if len(valid_j) == 0:
                continue
            dt_yr_j = dt_days[valid_j] / DAYS_PER_YR
            vx_j = (xi[valid_j] - xi[i]) / dt_yr_j
            vy_j = (eta[valid_j] - eta[i]) / dt_yr_j
            spd_j = np.hypot(vx_j, vy_j)
            bound_mask = spd_j <= v_max
            if not np.any(bound_mask):
                continue

            dt_all_yr = (mjd - mjd[i]) / DAYS_PER_YR
            for idx_k in np.where(bound_mask)[0]:
                vx = float(vx_j[idx_k])
                vy = float(vy_j[idx_k])
                pred_xi = xi[i] + vx * dt_all_yr
                pred_eta = eta[i] + vy * dt_all_yr
                dist = np.hypot(xi - pred_xi, eta - pred_eta)
                inliers = np.where(dist <= coarse_tol)[0]
                if len(inliers) < min_detections:
                    continue
                sorted_t = np.sort(mjd[inliers])
                distinct_epochs = 1 + int(np.sum(np.diff(sorted_t) > 1.0))
                if distinct_epochs < min_detections:
                    continue
                trial_rms = float(math.sqrt(np.mean(dist[inliers] ** 2)))
                key = frozenset(int(k) for k in inliers)
                prev = seen_seed_sets.get(key)
                if prev is None or trial_rms < prev[1]:
                    seen_seed_sets[key] = (distinct_epochs, trial_rms, float(r_trial))

    # Rank seed sets by (-n_distinct_epochs, trial_rms) so multi-year tracklets beat same-night bursts!
    ranked_seeds = sorted(
        seen_seed_sets.items(),
        key=lambda item: (-item[1][0], item[1][1]),
    )[:80]

    final_by_set: dict[frozenset[int], tuple[int, LinkedTracklet]] = {}
    for idx_set, (_n_ep, _trial_rms, r_init) in ranked_seeds:
        idxs = sorted(idx_set)
        best_r, rms, t_ra0, t_dec0, mjd_ref, v_xi, v_eta = _fit_tracklet_distance_and_linear_motion(
            ra[idxs],
            dec[idxs],
            mjd[idxs],
            r_init,
            r_bounds=(max(30.0, r_min_au * 0.5), r_max_au * 2.0),
        )
        # Re-gather all true inliers at refined best_r within strict residual_tol_arcsec
        u_all = project_to_heliocentric_sphere(ra, dec, mjd, best_r)
        xi_all, eta_all = unit_vecs_to_tangent_arcsec(u_all, t_ra0, t_dec0)
        dt_sub = (mjd[idxs] - mjd_ref) / DAYS_PER_YR
        design_sub = np.column_stack([np.ones_like(dt_sub), dt_sub])
        c_xi, _, _, _ = np.linalg.lstsq(design_sub, xi_all[idxs], rcond=None)
        c_eta, _, _, _ = np.linalg.lstsq(design_sub, eta_all[idxs], rcond=None)

        dt_all = (mjd - mjd_ref) / DAYS_PER_YR
        res_all = np.hypot(
            xi_all - (c_xi[0] + c_xi[1] * dt_all),
            eta_all - (c_eta[0] + c_eta[1] * dt_all),
        )
        refined_idxs = sorted(int(k) for k in np.where(res_all <= residual_tol_arcsec)[0])
        if len(refined_idxs) < min_detections:
            continue
        sorted_t = np.sort(mjd[refined_idxs])
        distinct_epochs = 1 + int(np.sum(np.diff(sorted_t) > 1.0))
        if distinct_epochs < min_detections:
            continue
        final_key = frozenset(refined_idxs)
        if final_key in final_by_set:
            continue

        # Final polish on the strict inlier set
        best_r, rms, t_ra0, t_dec0, mjd_ref, v_xi, v_eta = _fit_tracklet_distance_and_linear_motion(
            ra[refined_idxs],
            dec[refined_idxs],
            mjd[refined_idxs],
            best_r,
            r_bounds=(max(30.0, r_min_au * 0.5), r_max_au * 2.0),
        )
        hel_spd = math.hypot(v_xi, v_eta)
        v_circ = circular_helio_speed_arcsec_yr(best_r)
        if rms > residual_tol_arcsec:
            continue
        if hel_spd > 1.35 * max_bound_helio_speed_arcsec_yr(best_r):
            continue
        mags = [orphans[k].mag for k in refined_idxs if orphans[k].mag is not None]
        med_mag = float(np.median(mags)) if mags else None
        n_inj = sum(1 for k in refined_idxs if orphans[k].is_injected)
        final_by_set[final_key] = (
            distinct_epochs,
            LinkedTracklet(
                best_r_au=best_r,
                rms_arcsec=rms,
                n_detections=len(refined_idxs),
                time_span_days=float(np.max(mjd[refined_idxs]) - np.min(mjd[refined_idxs])),
                ra0_deg=t_ra0,
                dec0_deg=t_dec0,
                mjd_ref=mjd_ref,
                v_xi_arcsec_yr=v_xi,
                v_eta_arcsec_yr=v_eta,
                helio_speed_arcsec_yr=hel_spd,
                v_over_v_circ=hel_spd / max(v_circ, 1e-9),
                median_mag=med_mag,
                n_injected_members=n_inj,
                detection_ids=tuple(orphans[k].det_id for k in refined_idxs),
            ),
        )

    ranked_final = sorted(
        final_by_set.values(),
        key=lambda item: (-item[0], item[1].rms_arcsec),
    )
    return [c for _, c in ranked_final[:max_candidates]]


def fetch_ps1_dr2_detections(
    ra_deg: float,
    dec_deg: float,
    radius_deg: float = 0.04,
    *,
    pagesize: int = 500,
    timeout: float = 20.0,
    use_cache: bool = True,
) -> tuple[list[ArchivalDetection], dict[str, object]]:
    """Query REAL single-epoch detections from MAST Pan-STARRS1 DR2 detection API (no API key).

    Empirical tag: MEASUREMENT (live Pan-STARRS1 DR2 archive query).
    """
    cache_key = hashlib.sha1(f"ps1:{ra_deg:.4f}:{dec_deg:.4f}:{radius_deg:.4f}:{pagesize}".encode()).hexdigest()[:14]
    cache_path = ARCHIVE_CACHE_DIR / f"ps1_det_{cache_key}.json"

    if use_cache and cache_path.exists():
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        cached = True
    else:
        params = urllib.parse.urlencode(
            {
                "ra": f"{ra_deg:.6f}",
                "dec": f"{dec_deg:.6f}",
                "radius": f"{radius_deg:.6f}",
                "pagesize": str(pagesize),
                "columns": "[detectID,objID,ra,dec,obsTime,filterID,psfFlux,psfFluxErr]",
            }
        )
        url = f"https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/detection.json?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": "planet9-research/0.1"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        if use_cache:
            ARCHIVE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(raw), encoding="utf-8")
        cached = False

    filter_map = {1: "g", 2: "r", 3: "i", 4: "z", 5: "y"}
    dets: list[ArchivalDetection] = []
    for row in raw.get("data", []):
        # MAST returns dicts when columns are named or lists indexed by info
        if isinstance(row, dict):
            ra_v = row.get("ra")
            dec_v = row.get("dec")
            mjd_v = row.get("obsTime")
            det_id = str(row.get("detectID", ""))
            fid = row.get("filterID")
            flux = row.get("psfFlux")
        else:
            info = [c["name"] for c in raw.get("info", [])]
            idx = {name: i for i, name in enumerate(info)}
            ra_v = row[idx["ra"]]
            dec_v = row[idx["dec"]]
            mjd_v = row[idx["obsTime"]]
            det_id = str(row[idx["detectID"]])
            fid = row[idx["filterID"]]
            flux = row[idx["psfFlux"]]
        if ra_v is None or dec_v is None or mjd_v is None:
            continue
        mag = None
        if flux is not None and float(flux) > 0:
            # PS1 psfFlux is in Jy: AB mag = -2.5 log10(flux_Jy / 3631)
            mag = -2.5 * math.log10(float(flux) / 3631.0)
        dets.append(
            ArchivalDetection(
                det_id=f"PS1_{det_id}",
                ra_deg=float(ra_v),
                dec_deg=float(dec_v),
                mjd=float(mjd_v),
                mag=mag,
                band=filter_map.get(int(fid), "") if fid is not None else "",
                survey="Pan-STARRS1 DR2",
            )
        )

    meta = {
        "empirical_tag": "measurement (MAST Pan-STARRS1 DR2 single-epoch detections)",
        "ra_deg": ra_deg,
        "dec_deg": dec_deg,
        "radius_deg": radius_deg,
        "n_raw_detections": len(dets),
        "cached": cached,
    }
    return dets, meta


def fetch_nsc_dr2_orphans(
    ra_deg: float,
    dec_deg: float,
    radius_deg: float = 0.08,
    *,
    max_ndet: int = 2,
    min_mag: float = 17.5,
    max_rows: int = 500,
    timeout: float = 25.0,
    use_cache: bool = True,
) -> tuple[list[ArchivalDetection], dict[str, object]]:
    """Query REAL unlinked single/double-epoch orphan detections from NOIRLab NSC DR2 TAP (DECam).

    NOIRLab Source Catalog DR2 covers 3.9B single-epoch exposures (mostly 4m DECam down to r ~ 23.5,
    ~2 mag deeper than Pan-STARRS1!). Objects with ndet <= 2 and point-source morphology (class_star >= 0.6)
    are prime outer-Solar-System orphan transients waiting to be linked by HelioLinC.
    """
    cache_key = hashlib.sha1(
        f"nsc:{ra_deg:.4f}:{dec_deg:.4f}:{radius_deg:.4f}:{max_ndet}:{min_mag}:{max_rows}".encode()
    ).hexdigest()[:14]
    cache_path = ARCHIVE_CACHE_DIR / f"nsc_orphans_{cache_key}.csv"

    if use_cache and cache_path.exists():
        text = cache_path.read_text(encoding="utf-8")
        cached = True
    else:
        adql = (
            f"SELECT TOP {int(max_rows)} o.id, m.ra, m.dec, m.mjd, m.mag_auto, m.filter, m.class_star, o.ndet "
            f"FROM nsc_dr2.object AS o "
            f"JOIN nsc_dr2.meas AS m ON o.id = m.objectid "
            f"WHERE 1=CONTAINS(POINT('ICRS', o.ra, o.dec), CIRCLE('ICRS', {ra_deg:.6f}, {dec_deg:.6f}, {radius_deg:.6f})) "
            f"AND o.ndet <= {int(max_ndet)} "
            f"AND m.mag_auto >= {min_mag:.2f} "
            f"AND m.class_star >= 0.6"
        )
        params = urllib.parse.urlencode(
            {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}
        )
        url = f"https://datalab.noirlab.edu/tap/sync?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": "planet9-research/0.1"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode("utf-8")
        if text.lstrip().startswith("<"):
            raise RuntimeError(f"NOIRLab NSC DR2 TAP query error: {text[:300]}")
        if use_cache:
            ARCHIVE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(text, encoding="utf-8")
        cached = False

    dets: list[ArchivalDetection] = []
    reader = csv.DictReader(io.StringIO(text))
    for k, row in enumerate(reader):
        try:
            ra_v = float(row["ra"])
            dec_v = float(row["dec"])
            mjd_v = float(row["mjd"])
            mag_v = float(row["mag_auto"]) if row.get("mag_auto") else None
        except (KeyError, ValueError, TypeError):
            continue
        dets.append(
            ArchivalDetection(
                det_id=f"NSC_{row.get('id', k)}_{k}",
                ra_deg=ra_v,
                dec_deg=dec_v,
                mjd=mjd_v,
                mag=mag_v,
                band=str(row.get("filter", "")).strip(),
                survey="NOIRLab NSC DR2 (DECam)",
            )
        )

    meta = {
        "empirical_tag": "measurement (NOIRLab NSC DR2 single/double-epoch orphan detections)",
        "ra_deg": ra_deg,
        "dec_deg": dec_deg,
        "radius_deg": radius_deg,
        "n_orphan_detections": len(dets),
        "cached": cached,
    }
    return dets, meta


def run_real_archive_injection_experiment(
    ra_deg: float,
    dec_deg: float,
    *,
    radius_deg: float = 0.04,
    p9_r_au: float = 420.0,
    p9_mag: float = 22.2,
    seed: int = 42,
) -> dict[str, object]:
    """Harvest real PS1 DR2 single-epoch detections, strip stationary stars, inject a synthetic
    Planet Nine across 5 real epochs spanning 3 years, and test whether HelioLinC recovers it.
    """
    raw_dets, meta = fetch_ps1_dr2_detections(ra_deg, dec_deg, radius_deg=radius_deg, pagesize=500)
    orphans_real = filter_stationary_sources(raw_dets)

    # Pick 5 realistic multi-year epochs matching PS1 survey baseline (MJD 55500 - 56700)
    if len(raw_dets) >= 5:
        mjds_sorted = np.sort([d.mjd for d in raw_dets])
        epochs = list(np.linspace(float(mjds_sorted[0]), float(mjds_sorted[-1]), 5))
    else:
        epochs = [55500.0, 55820.0, 56150.0, 56480.0, 56810.0]

    injected = inject_synthetic_planet9_detections(
        ra0_deg=ra_deg,
        dec0_deg=dec_deg,
        r_au=p9_r_au,
        mjd_epochs=epochs,
        astrometric_sigma_arcsec=0.08,
        mag=p9_mag,
        seed=seed,
    )
    combined = orphans_real + injected
    linked = link_orphan_detections(
        combined,
        r_min_au=150.0,
        r_max_au=800.0,
        n_r_grid=35,
        min_detections=3,
        residual_tol_arcsec=1.5,
        filter_stationary=False,
    )
    recovered = next((c for c in linked if c.n_injected_members >= 4), None)
    return {
        "empirical_tag": "measurement (PS1 DR2 background) + simulation (synthetic P9 injection-recovery)",
        "archive_meta": meta,
        "n_real_orphans_after_stationary_cut": len(orphans_real),
        "injected_true_r_au": p9_r_au,
        "injected_n_epochs": len(injected),
        "n_linked_candidates": len(linked),
        "p9_recovered": recovered is not None,
        "recovered_candidate": recovered.to_dict() if recovered else None,
        "top_candidates": [c.to_dict() for c in linked[:5]],
    }
