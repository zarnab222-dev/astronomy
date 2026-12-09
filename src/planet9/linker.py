"""Scalable HelioLinC-style linker for slow, distant Solar System bodies in ``DetectionTable`` data.

Pipeline (all vectorised numpy / scipy KD-trees, one core):

1. ``prepare_observations``: collapse same-night repeats of one source into a single
   night-detection (so a burst within one night can never count as several nights), then
   remove stationary sources (a night-detection with a counterpart within
   ``stationary_radius_arcsec`` on another night >= ``stationary_min_sep_days`` away).
2. ``link``: barycentric-distance hypotheses on a grid uniform in gamma = 1/r. For each gamma,
   every night-detection is mapped to its barycentric direction on the sphere |X| = r and
   projected onto one gnomonic plane. Within each observing *season window* (where the residual
   parallax error of a coarse gamma grid is small) seed pairs are found with per-night KD-trees
   inside the bound-orbit cone |dp| <= v_max * dt, mapped to (position, velocity) at the window
   epoch and clustered in 4-D with a KD-tree. Clusters spanning >= ``seed_min_nights`` nights
   are extended over the whole baseline with a batched linear model that also fits
   d(gamma) and d(gamma)/dt (so the grid step and rdot are absorbed). Survivors are
   de-duplicated and refit with a full two-body barycentric orbit (Bernstein & Khushalani
   parameters, light-time and topocentric observer included).
3. ``false_alarm_null``: the same search on the same data with the observer vector negated
   (no real Solar System body can link; chance alignments keep their statistics) or with
   night labels shuffled; ``NullResult`` turns that into false links per deg^2 vs n_nights, RMS.
4. ``inject_synthetic_objects`` / ``injection_recovery``: synthetic bound orbits observed at
   the real epochs and footprints of an ``ExposureTable``, logistic detection probability vs
   per-exposure ``maglim``, SNR-dependent astrometric scatter. Every injected row carries
   ``extra["injected"] = True``.

Earth: barycentric (SSB) ICRF positions interpolated from a JPL Horizons DE441 table committed
in ``planet9/data``. Barycentric, not heliocentric, because a body at r >> 5 AU orbits the
barycentre; the Sun's ~0.01 AU reflex wobble would otherwise appear as tens of arcsec of
spurious motion at 40 AU.

Empirical tags: everything produced by the synthetic helpers is SIMULATION.
"""
from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy import optimize
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .detections import DetectionTable, ExposureTable

ARCSEC_PER_RAD = 206264.80624709636
DAYS_PER_YR = 365.25
GAUSS_K = 0.01720209895
GM_SUN = (GAUSS_K * DAYS_PER_YR) ** 2  # AU^3 / yr^2
# Sun + all planets (IAU 2015 nominal mass ratios): a body at r >> 30 AU orbits the barycentre
# under (to first order) the total mass.
GM_BARY = GM_SUN * (1.0 + 1.0 / 6023600 + 1.0 / 408523.71 + 1.0 / 328900.56 + 1.0 / 3098708
                    + 1.0 / 1047.3486 + 1.0 / 3497.898 + 1.0 / 22902.98 + 1.0 / 19412.24)
C_AU_PER_YR = 173.144632674 * DAYS_PER_YR

_DATA_DIR = Path(__file__).resolve().parent / "data"
_EPHEM_FILE = _DATA_DIR / "earth_ssb_icrf_1998_2031.npz"

# (MJD UTC from which it applies, TAI-UTC seconds)
_LEAP_SECONDS = np.array([
    (50630.0, 31.0), (51179.0, 32.0), (53736.0, 33.0), (54832.0, 34.0),
    (56109.0, 35.0), (57204.0, 36.0), (57754.0, 37.0),
])

# Observatory geodetic coordinates: east longitude (deg), latitude (deg), altitude (m).
SITES: dict[str, tuple[float, float, float]] = {
    "500": (0.0, 0.0, -6378137.0),  # geocentre sentinel (offset forced to zero)
    "F51": (-156.2570, 20.7075, 3055.0),  # Pan-STARRS 1, Haleakala
    "W84": (-70.8065, -30.1690, 2207.0),  # DECam, Cerro Tololo (Blanco)
    "695": (-111.5997, 31.9633, 2120.0),  # Kitt Peak (Mosaic3 on Mayall, 90Prime on Bok)
}


# --------------------------------------------------------------------------------------------
# Time, ephemeris, observer
# --------------------------------------------------------------------------------------------

def utc_to_tt_mjd(mjd_utc: np.ndarray | float) -> np.ndarray:
    """UTC MJD -> TT MJD with the leap-second table (valid 1997-07 onward; TDB-TT <= 1.7 ms ignored)."""
    m = np.asarray(mjd_utc, dtype=float)
    if np.any(m < _LEAP_SECONDS[0, 0]):
        raise ValueError("utc_to_tt_mjd: dates before 1997-07-01 need a longer leap-second table")
    k = np.searchsorted(_LEAP_SECONDS[:, 0], m, side="right") - 1
    return m + (_LEAP_SECONDS[k, 1] + 32.184) / 86400.0


@lru_cache(maxsize=1)
def _ephem_table() -> tuple[float, float, np.ndarray]:
    with np.load(_EPHEM_FILE) as z:
        return float(z["mjd_tdb0"]), float(z["step_days"]), z["xyz_nano_au"].astype(np.float64) * 1e-9


def earth_barycentric_au(mjd_utc: np.ndarray | float) -> np.ndarray:
    """Earth-geocentre position relative to the Solar System barycentre, ICRF, AU.

    8-point Lagrange interpolation of a 2-day JPL Horizons DE441 table (1998-01-21 .. 2030-12-31,
    quantised to 1e-9 AU). Interpolation error was measured < 1e-8 AU against off-grid Horizons
    vectors. Raises outside the table rather than silently degrading.
    """
    scalar = np.ndim(mjd_utc) == 0
    t = np.atleast_1d(utc_to_tt_mjd(mjd_utc))
    mjd0, step, xyz = _ephem_table()
    u = (t - mjd0) / step
    base = np.floor(u).astype(np.int64) - 3
    if np.any(base < 0) or np.any(base + 7 >= len(xyz)):
        raise ValueError(
            f"earth_barycentric_au: epochs outside ephemeris table MJD {mjd0 + 3 * step:.0f}"
            f"..{mjd0 + (len(xyz) - 5) * step:.0f}")
    s = u - base  # in [3, 4)
    nodes = np.arange(8.0)
    diff = s[:, None] - nodes[None, :]
    w = np.empty((len(s), 8))
    for k in range(8):
        others = np.delete(nodes, k)
        w[:, k] = np.prod(diff[:, others.astype(int)], axis=1) / np.prod(k - others)
    idx = base[:, None] + np.arange(8)[None, :]
    out = np.einsum("nk,nkj->nj", w, xyz[idx])
    return out[0] if scalar else out


def observer_offset_au(mjd_utc: np.ndarray, site: str) -> np.ndarray:
    """Geocentric ICRF position of an observatory (AU). Ignores precession/nutation/polar motion
    (< 3e-7 AU effect on a 4.3e-5 AU vector) and UT1-UTC (< 1 s of rotation)."""
    m = np.atleast_1d(np.asarray(mjd_utc, dtype=float))
    if site not in SITES or site == "500":
        return np.zeros((len(m), 3))
    lon, lat, alt = SITES[site]
    a, f = 6378137.0, 1.0 / 298.257223563
    e2 = f * (2 - f)
    phi = math.radians(lat)
    n = a / math.sqrt(1 - e2 * math.sin(phi) ** 2)
    rxy = (n + alt) * math.cos(phi)
    z = (n * (1 - e2) + alt) * math.sin(phi)
    era = 2 * np.pi * (0.7790572732640 + 1.00273781191135448 * (m + 2400000.5 - 2451545.0))
    ang = era + math.radians(lon)
    au_m = 149597870700.0
    return np.column_stack([rxy * np.cos(ang), rxy * np.sin(ang), np.full_like(ang, z)]) / au_m


def _site_codes(table: DetectionTable) -> np.ndarray:
    n = len(table)
    if "obs_code" in table.extra:
        return np.asarray(table.extra["obs_code"]).astype(str)
    s = table.survey.lower()
    code = "500"
    has_ps1 = any(k in s for k in ("ps1", "pan-starrs", "panstarrs"))
    has_dec = any(k in s for k in ("decam", "nsc"))
    if has_ps1 and not has_dec:
        code = "F51"
    elif has_dec and not has_ps1:
        code = "W84"  # NSC also holds Mosaic3/90Prime rows; pass extra['obs_code'] to be exact
    return np.full(n, code)


def observer_barycentric_au(mjd_utc: np.ndarray, sites: np.ndarray | str = "500") -> np.ndarray:
    """Observer position relative to the SSB (Earth geocentre + topocentric offset), ICRF AU."""
    m = np.atleast_1d(np.asarray(mjd_utc, dtype=float))
    out = earth_barycentric_au(m)
    sites = np.full(len(m), sites) if isinstance(sites, str) else np.asarray(sites).astype(str)
    for code in np.unique(sites):
        sel = sites == code
        out[sel] += observer_offset_au(m[sel], code)
    return out


# --------------------------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------------------------

def radec_to_vec(ra_deg, dec_deg) -> np.ndarray:
    ra = np.deg2rad(np.asarray(ra_deg, dtype=float))
    dec = np.deg2rad(np.asarray(dec_deg, dtype=float))
    cd = np.cos(dec)
    return np.stack([cd * np.cos(ra), cd * np.sin(ra), np.sin(dec)], axis=-1)


def vec_to_radec(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v = np.asarray(v, dtype=float)
    u = v / np.linalg.norm(v, axis=-1, keepdims=True)
    return np.rad2deg(np.arctan2(u[..., 1], u[..., 0])) % 360.0, np.rad2deg(np.arcsin(np.clip(u[..., 2], -1, 1)))


def tangent_basis_vec(center: np.ndarray) -> np.ndarray:
    """Rows (n, east, north) for a gnomonic plane centred on unit vector ``center``; works at the poles."""
    n = center / np.linalg.norm(center)
    ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.999 else np.array([1.0, 0.0, 0.0])
    e = np.cross(ref, n)
    e /= np.linalg.norm(e)
    nn = np.cross(n, e)
    return np.stack([n, e, nn])


def gnomonic(v: np.ndarray, basis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gnomonic (xi, eta) in arcsec of direction vectors ``v`` (any length) on ``basis``."""
    d = v @ basis[0]
    return (v @ basis[1]) / d * ARCSEC_PER_RAD, (v @ basis[2]) / d * ARCSEC_PER_RAD


def bound_speed_arcsec_yr(r_au: float | np.ndarray, factor: float = 1.0) -> np.ndarray:
    """Escape speed sqrt(2 GM / r) expressed as angular rate at distance r (arcsec/yr)."""
    r = np.asarray(r_au, dtype=float)
    return factor * np.sqrt(2.0 * GM_BARY / r) / r * ARCSEC_PER_RAD


def _project_to_sphere(s_hat: np.ndarray, obs: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Barycentric position on |X| = r along the observed ray obs + rho * s_hat (rho > 0)."""
    b = np.einsum("ij,ij->i", obs, s_hat)
    c = np.einsum("ij,ij->i", obs, obs) - r * r
    rho = -b + np.sqrt(b * b - c)
    return obs + rho[:, None] * s_hat


# --------------------------------------------------------------------------------------------
# Two-body propagation (universal variables, vectorised over epochs)
# --------------------------------------------------------------------------------------------

def _stumpff(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = np.empty_like(z)
    s = np.empty_like(z)
    pos, neg, small = z > 1e-6, z < -1e-6, np.abs(z) <= 1e-6
    sz = np.sqrt(z[pos])
    c[pos] = (1 - np.cos(sz)) / z[pos]
    s[pos] = (sz - np.sin(sz)) / sz ** 3
    sn = np.sqrt(-z[neg])
    c[neg] = (np.cosh(sn) - 1) / (-z[neg])
    s[neg] = (np.sinh(sn) - sn) / sn ** 3
    zs = z[small]
    c[small] = 0.5 - zs / 24 + zs * zs / 720
    s[small] = 1 / 6 - zs / 120 + zs * zs / 5040
    return c, s


def kepler_propagate(x0: np.ndarray, v0: np.ndarray, dt_yr: np.ndarray, mu: float = GM_BARY) -> np.ndarray:
    """Propagate one state (AU, AU/yr) by each dt (yr) on a two-body orbit; returns (n, 3) positions.

    Universal-variable Kepler equation solved by Newton iteration; valid for any conic.
    """
    dt = np.atleast_1d(np.asarray(dt_yr, dtype=float))
    r0 = float(np.linalg.norm(x0))
    sqmu = math.sqrt(mu)
    vr0 = float(np.dot(x0, v0)) / r0
    alpha = 2.0 / r0 - float(np.dot(v0, v0)) / mu
    chi = sqmu * dt / r0
    for _ in range(50):
        z = alpha * chi * chi
        c, s = _stumpff(z)
        f = r0 * vr0 / sqmu * chi * chi * c + (1 - alpha * r0) * chi ** 3 * s + r0 * chi - sqmu * dt
        fp = r0 * vr0 / sqmu * chi * (1 - z * s) + (1 - alpha * r0) * chi * chi * c + r0
        step = f / fp
        chi = chi - step
        if np.all(np.abs(step) < 1e-13 * (1 + np.abs(chi))):
            break
    z = alpha * chi * chi
    c, s = _stumpff(z)
    ff = 1 - chi * chi * c / r0
    gg = dt - chi ** 3 * s / sqmu
    return ff[:, None] * x0[None, :] + gg[:, None] * v0[None, :]


def astrometric_directions(x0: np.ndarray, v0: np.ndarray, t_ref_mjd_tt: float, mjd_tt: np.ndarray,
                           obs: np.ndarray, *, light_time: bool = True) -> np.ndarray:
    """Observer->object vectors (AU) at epochs ``mjd_tt`` for a barycentric state at ``t_ref``."""
    dt = (np.asarray(mjd_tt) - t_ref_mjd_tt) / DAYS_PER_YR
    pos = kepler_propagate(x0, v0, dt)
    if light_time:
        for _ in range(2):
            lt = np.linalg.norm(pos - obs, axis=1) / C_AU_PER_YR
            pos = kepler_propagate(x0, v0, dt - lt)
    return pos - obs


# --------------------------------------------------------------------------------------------
# Configuration and results
# --------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class LinkConfig:
    """Every tolerance a scientist might want to change lives here (units in the names)."""

    r_min_au: float = 40.0
    r_max_au: float = 1500.0
    min_nights: int = 5
    # preprocessing
    same_night_radius_arcsec: float = 1.0
    stationary_radius_arcsec: float = 1.0
    stationary_min_sep_days: float = 10.0
    stationary_min_matches: int = 1
    remove_stationary: bool = True
    # astrometric error model when no per-detection error is supplied
    default_fwhm_arcsec: float = 1.1
    astrometric_floor_arcsec: float = 0.05
    explicit_error_floor_arcsec: float = 0.0  # added in quadrature to catalogue-supplied errors
    default_sigma_arcsec: float = 0.15  # when mag_err is also missing
    # search grid
    gamma_tol_arcsec: float = 1.5  # max residual parallax inside a season window from the 1/r step
    rdot_tol_arcsec: float = 1.5  # same, from neglecting rdot inside a window (sets rdot grid)
    v_max_factor: float = 1.0  # cone half-angle = factor * escape speed at r
    season_gap_days: float = 45.0
    season_max_days: float = 160.0
    # seeding
    pair_dt_min_days: float = 8.0
    pair_radius_budget_arcsec: float = 90.0  # cap v_max * dt_max (cost control)
    pair_dt_floor_days: float = 4.0  # dt_max never below this, even if it busts the budget
    cluster_tol_arcsec: float = 2.5
    seed_min_nights: int = 3
    max_component_obs: int = 60
    # extension
    ext_iterations: int = 5
    link_tol_arcsec: float = 1.5
    ext_tol_max_arcsec: float = 12.0  # circular gate cap
    # elliptical gates for short seeds (see _extend): caps on the 3-sigma half-length and half-width
    ext_tol_major_max_arcsec: float = 1500.0
    ext_tol_minor_max_arcsec: float = 30.0
    search_rms_max_arcsec: float = 1.5
    # final orbit fit
    final_gather_tol_arcsec: float = 1.5
    final_outlier_sigma: float = 5.0
    max_rms_arcsec: float = 1.0
    max_chi2_dof: float | None = None
    require_bound: bool = True
    rdot_prior_frac_escape: float = 0.5
    max_links: int | None = None
    verbose: bool = False


@dataclass
class Link:
    """A candidate barycentric orbit. Angles in arcsec; r, rdot in AU, AU/yr; times MJD (UTC)."""

    det_ids: tuple[str, ...]
    det_index: np.ndarray  # rows of the input DetectionTable
    obs_index: np.ndarray  # night-detections used (internal)
    n_nights: int
    n_detections: int
    time_span_days: float
    mjd_ref: float
    r_au: float
    r_err_au: float
    rdot_au_yr: float
    rdot_err_au_yr: float
    ra_deg: float  # barycentric direction at mjd_ref
    dec_deg: float
    x_arcsec: float  # gnomonic barycentric position on the field plane at mjd_ref
    y_arcsec: float
    vx_arcsec_yr: float  # barycentric angular velocity (east, north)
    vy_arcsec_yr: float
    v_over_v_circ: float
    bound: bool
    rms_arcsec: float  # sqrt(mean(dxi^2 + deta^2)) over night-detections
    chi2: float
    dof: int
    mag_median: dict
    mag_chi2_dof: float
    n_injected: int = 0
    truth_label: str = ""
    truth_purity: float = 0.0
    search_gamma: float = 0.0
    state: tuple = ()  # (x0[3], v0[3], mjd_tt_ref) barycentric AU, AU/yr

    def summary(self) -> dict:
        return {k: getattr(self, k) for k in (
            "n_nights", "n_detections", "time_span_days", "r_au", "r_err_au", "rdot_au_yr",
            "ra_deg", "dec_deg", "vx_arcsec_yr", "vy_arcsec_yr", "rms_arcsec", "chi2", "dof",
            "mag_chi2_dof", "n_injected", "truth_label", "truth_purity", "bound")}


@dataclass
class Observations:
    """Night-detections: one row per (night, source) after same-night collapse and stationary cut."""

    ra: np.ndarray
    dec: np.ndarray
    mjd: np.ndarray  # UTC
    t_yr: np.ndarray  # TT years from mjd_ref
    sigma: np.ndarray  # arcsec
    night: np.ndarray  # dense night index 0..n_nights-1
    site: np.ndarray  # observatory code per night-detection
    s_hat: np.ndarray  # observed unit vectors
    obs_pos: np.ndarray  # observer barycentric (AU)
    members_ptr: np.ndarray
    members: np.ndarray  # input-table row indices
    night_mjd: np.ndarray
    night_t: np.ndarray
    mjd_ref: float
    mjd_tt_ref: float
    basis: np.ndarray
    xg: np.ndarray  # geocentric gnomonic coords (arcsec) on the field plane
    yg: np.ndarray
    area_deg2: float
    stats: dict

    def __len__(self) -> int:
        return len(self.ra)

    def member_rows(self, idx: Sequence[int]) -> np.ndarray:
        idx = np.asarray(idx, dtype=int)
        if len(idx) == 0:
            return np.zeros(0, dtype=int)
        return np.concatenate([self.members[self.members_ptr[i]:self.members_ptr[i + 1]] for i in idx])


# --------------------------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------------------------

def detection_sigma_arcsec(table: DetectionTable, config: LinkConfig) -> np.ndarray:
    """Per-detection 1-D astrometric sigma: explicit extra columns if present, else an SNR model
    sigma = sqrt(floor^2 + (0.6 * FWHM / SNR)^2) with SNR = 1.0857 / mag_err."""
    n = len(table)
    for key in ("pos_err_arcsec", "sigma_pos_arcsec"):
        if key in table.extra:
            s = np.asarray(table.extra[key], dtype=float)
            break
    else:
        if "ra_err_arcsec" in table.extra and "dec_err_arcsec" in table.extra:
            s = np.sqrt(0.5 * (np.asarray(table.extra["ra_err_arcsec"], float) ** 2
                               + np.asarray(table.extra["dec_err_arcsec"], float) ** 2))
        else:
            s = np.full(n, np.nan)
    me = np.asarray(table.mag_err, dtype=float)
    snr = np.where(me > 0, 1.0857 / np.where(me > 0, me, 1.0), np.nan)
    model = np.sqrt(config.astrometric_floor_arcsec ** 2 + (0.6 * config.default_fwhm_arcsec / snr) ** 2)
    s = np.where(np.isfinite(s) & (s > 0), np.sqrt(s ** 2 + config.explicit_error_floor_arcsec ** 2), model)
    return np.where(np.isfinite(s) & (s > 0), s, config.default_sigma_arcsec)


def night_keys(mjd_utc: np.ndarray, sites: np.ndarray) -> np.ndarray:
    """Integer local-midnight date: floor(mjd + east_lon/360 + 0.5). Same local night -> same key."""
    lon = np.array([SITES.get(s, (0.0, 0.0, 0.0))[0] for s in sites]) if len(sites) else np.zeros(0)
    return np.floor(np.asarray(mjd_utc) + lon / 360.0 + 0.5).astype(np.int64)


def _components(n: int, pairs: np.ndarray) -> np.ndarray:
    if len(pairs) == 0:
        return np.arange(n)
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    return connected_components(g, directed=False)[1]


def prepare_observations(table: DetectionTable, config: LinkConfig = LinkConfig(), *,
                         area_deg2: float | None = None) -> Observations:
    """Collapse same-night repeats and remove stationary sources; build night-detections."""
    t0 = time.perf_counter()
    n_in = len(table)
    ok = np.isfinite(table.ra_deg) & np.isfinite(table.dec_deg) & np.isfinite(table.mjd)
    rows = np.flatnonzero(ok)
    if len(rows) == 0:
        raise ValueError("no observations left after preprocessing")
    sites_all = _site_codes(table)
    sig_all = detection_sigma_arcsec(table, config)
    sites = sites_all[rows]
    mjd = np.asarray(table.mjd)[rows]
    u = radec_to_vec(table.ra_deg[rows], table.dec_deg[rows])
    nk = night_keys(mjd, sites)
    nk_dense = np.unique(nk, return_inverse=True)[1]

    # 1. same-night collapse: KD-tree on (unit vector, night * big) so different nights never pair
    chord = config.same_night_radius_arcsec / ARCSEC_PER_RAD
    pts = np.column_stack([u, nk_dense.astype(float) * 10.0])
    pairs = cKDTree(pts).query_pairs(chord, output_type="ndarray")
    comp = _components(len(rows), pairs)
    order = np.argsort(comp, kind="stable")
    comp_sorted = comp[order]
    starts = np.flatnonzero(np.r_[True, np.diff(comp_sorted) != 0])
    ptr = np.r_[starts, len(order)]
    n_obs = len(starts)
    w = 1.0 / sig_all[rows] ** 2
    lab = comp_sorted  # component id per sorted element
    cid = np.unique(lab, return_inverse=True)[1]
    wsum = np.bincount(cid, weights=w[order], minlength=n_obs)
    uc = np.column_stack([np.bincount(cid, weights=(w * u[:, k])[order], minlength=n_obs) for k in range(3)])
    uc /= np.linalg.norm(uc, axis=1, keepdims=True)
    mjd_c = np.bincount(cid, weights=(w * mjd)[order], minlength=n_obs) / wsum
    sig_c = 1.0 / np.sqrt(wsum)
    first = order[starts]
    night_c = nk_dense[first]
    site_c = sites[first]
    members = rows[order]

    # 2. stationary removal: counterpart within radius on a night >= min_sep away
    keep = np.ones(n_obs, dtype=bool)
    n_stat = 0
    if config.remove_stationary and n_obs > 1:
        tree = cKDTree(uc)
        rs = config.stationary_radius_arcsec / ARCSEC_PER_RAD
        counts = tree.query_ball_point(uc, rs, return_length=True)
        cand = np.flatnonzero(counts > 1)
        nmatch = np.zeros(n_obs, dtype=np.int64)
        for lo in range(0, len(cand), 50000):
            chunk = cand[lo:lo + 50000]
            lists = tree.query_ball_point(uc[chunk], rs)
            lens = np.fromiter((len(x) for x in lists), dtype=np.int64, count=len(lists))
            src = np.repeat(chunk, lens)
            dst = np.fromiter((j for x in lists for j in x), dtype=np.int64, count=int(lens.sum()))
            good = np.abs(mjd_c[dst] - mjd_c[src]) >= config.stationary_min_sep_days
            # count distinct other nights
            key = np.unique(np.column_stack([src[good], night_c[dst[good]]]), axis=0)
            nmatch += np.bincount(key[:, 0], minlength=n_obs) if len(key) else 0
        stat = nmatch >= config.stationary_min_matches
        keep = ~stat
        n_stat = int(stat.sum())

    idx = np.flatnonzero(keep)
    mem_lists_ptr = np.r_[0, np.cumsum(np.diff(ptr)[idx])]
    mem = np.concatenate([members[ptr[i]:ptr[i + 1]] for i in idx]) if len(idx) else np.zeros(0, int)
    uc, mjd_c, sig_c, night_c, site_c = uc[idx], mjd_c[idx], sig_c[idx], night_c[idx], site_c[idx]
    if len(idx) == 0:
        raise ValueError("no observations left after preprocessing")
    nights_u, night_dense = np.unique(night_c, return_inverse=True)
    mjd_ref = float(np.round(np.mean(mjd_c), 3))
    mjd_tt_ref = float(utc_to_tt_mjd(mjd_ref))
    t_yr = (utc_to_tt_mjd(mjd_c) - mjd_tt_ref) / DAYS_PER_YR
    night_mjd = np.bincount(night_dense, weights=mjd_c) / np.bincount(night_dense)
    night_t = np.bincount(night_dense, weights=t_yr) / np.bincount(night_dense)
    obs_pos = observer_barycentric_au(mjd_c, site_c)
    center = uc.mean(axis=0)
    basis = tangent_basis_vec(center)
    xg, yg = gnomonic(uc, basis)
    radius_deg = math.degrees(math.acos(np.clip(np.min(uc @ basis[0]), -1, 1)))
    if radius_deg > 25:
        warnings.warn(f"field radius {radius_deg:.1f} deg: gnomonic search plane is distorted; tile the input")
    if area_deg2 is None:
        cell = 0.05 * 3600.0
        occ = np.unique(np.column_stack([np.floor(xg / cell), np.floor(yg / cell)]), axis=0)
        area_deg2 = float(len(occ) * 0.05 ** 2)
    ra_c, dec_c = vec_to_radec(uc)
    stats = {
        "n_input": n_in, "n_valid": len(rows), "n_night_detections": n_obs,
        "n_stationary_removed": n_stat, "n_obs": len(idx), "n_nights": len(nights_u),
        "field_radius_deg": radius_deg, "area_deg2": area_deg2,
        "prepare_seconds": time.perf_counter() - t0,
    }
    return Observations(
        ra=ra_c, dec=dec_c, mjd=mjd_c, t_yr=t_yr, sigma=sig_c, night=night_dense, site=site_c, s_hat=uc,
        obs_pos=obs_pos, members_ptr=mem_lists_ptr, members=mem, night_mjd=night_mjd, night_t=night_t,
        mjd_ref=mjd_ref, mjd_tt_ref=mjd_tt_ref, basis=basis, xg=xg, yg=yg, area_deg2=area_deg2, stats=stats,
    )


# --------------------------------------------------------------------------------------------
# Search
# --------------------------------------------------------------------------------------------

def _season_windows(night_t: np.ndarray, config: LinkConfig) -> list[np.ndarray]:
    """Groups of night indices: seasons split at gaps > season_gap_days; long seasons are cut into
    half-overlapping windows <= season_max_days."""
    order = np.argsort(night_t)
    tt = night_t[order] * DAYS_PER_YR
    cuts = np.flatnonzero(np.diff(tt) > config.season_gap_days) + 1
    out = []
    seasons = np.split(np.arange(len(tt)), cuts)
    i = 0
    while i < len(seasons):
        j = i
        while j + 1 < len(seasons) and tt[seasons[j + 1][-1]] - tt[seasons[i][0]] <= config.season_max_days:
            j += 1  # merge whole seasons while the window stays short enough (sparse cadences)
        grp = np.concatenate(seasons[i:j + 1])
        i = j + 1
        t_g = tt[grp]
        span = t_g[-1] - t_g[0]
        if span <= config.season_max_days:
            out.append(order[grp])
            continue
        n_win = int(math.ceil(span / (config.season_max_days / 2))) - 1
        starts = np.linspace(t_g[0], t_g[-1] - config.season_max_days, max(n_win, 1))
        for s in starts:
            sel = (t_g >= s - 1e-9) & (t_g <= s + config.season_max_days + 1e-9)
            out.append(order[grp[sel]])
    return [w for w in out if len(w) >= 2]


def _window_nonlinearity_au(obs: Observations, windows: list[np.ndarray]) -> float:
    """Max deviation (AU) of the observer's sky-projected position from a straight line in time
    within any season window: sets how coarse the 1/r grid may be."""
    nvec = obs.basis[0]
    worst = 0.0
    for w in windows:
        sel = np.isin(obs.night, w)
        if sel.sum() < 3:
            continue
        o = obs.obs_pos[sel]
        perp = o - np.outer(o @ nvec, nvec)
        t = obs.t_yr[sel]
        a = np.column_stack([np.ones_like(t), t])
        comp = perp @ obs.basis[1:3].T  # (n, 2)
        coef, *_ = np.linalg.lstsq(a, comp, rcond=None)
        # 2-D norm so the grid is invariant under rotations about the line of sight
        worst = max(worst, float(np.max(np.linalg.norm(comp - a @ coef, axis=1))))
    return max(worst, 0.02)


def _gamma_grid(obs: Observations, windows, config: LinkConfig) -> np.ndarray:
    a_nl = _window_nonlinearity_au(obs, windows)
    step = 2.0 * config.gamma_tol_arcsec / (ARCSEC_PER_RAD * a_nl)
    g_lo, g_hi = 1.0 / config.r_max_au, 1.0 / config.r_min_au
    n = max(int(math.ceil((g_hi - g_lo) / step)), 1)
    return g_lo + (np.arange(n) + 0.5) * (g_hi - g_lo) / n


def _rdot_grid(gamma: float, half_window_yr: float, a_nl: float, config: LinkConfig) -> np.ndarray:
    r = 1.0 / gamma
    v_esc = math.sqrt(2 * GM_BARY / r)
    # position error from rdot inside a window: rdot * T * gamma^2 * a_nl * ARCSEC
    d = 2.0 * config.rdot_tol_arcsec / (half_window_yr * gamma * gamma * a_nl * ARCSEC_PER_RAD)
    n = int(math.ceil(2 * v_esc / d))
    if n <= 1:
        return np.zeros(1)
    return -v_esc + (np.arange(n) + 0.5) * 2 * v_esc / n


def _project(obs: Observations, gamma: float, rdot: float, obs_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r = 1.0 / gamma + rdot * obs.t_yr
    x = _project_to_sphere(obs.s_hat, obs_pos, r)
    return gnomonic(x, obs.basis)


@dataclass
class _Cand:
    obs_idx: np.ndarray
    gamma: float
    c: float  # d(gamma)/dt (1/AU/yr)
    params: np.ndarray
    rms: float
    n_nights: int


_EXT_INNER_ITERATIONS = 4
# other nights that must confirm a candidate from an elliptical gate (1 let 2 false 5-night links
# into the blind Sedna control field)
_ELLIPSE_MIN_CONFIRM = 2


def _night_jacobian_planes(obs: Observations, gamma: float, rdot: float, obs_pos: np.ndarray,
                            night_members: list, h: float, probe_arcsec: float = 1800.0) -> np.ndarray:
    """Per night, dp/dgamma as a linear function of search-plane position:
    J(x, y) = j0 + ja * x + jb * y, returned as (n_nights, 2, 3) for the x and y components.

    The parallax Jacobian depends on where in the field a source sits (the observer's
    perpendicular offset is taken about that line of sight), by ~3% per 2 deg. A seed's
    prediction on another night must use J at its own predicted position, not the mean over
    whatever else was detected that night. Evaluated exactly at three probe points."""
    out = np.zeros((len(night_members), 2, 3))
    d = probe_arcsec / ARCSEC_PER_RAD
    b = obs.basis
    u = b[0][None, :] + np.array([[0.0], [d], [0.0]]) * b[1][None, :] + np.array([[0.0], [0.0], [d]]) * b[2][None, :]
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    for n, m in enumerate(night_members):
        if not len(m):
            continue
        o = np.repeat(obs_pos[m].mean(axis=0)[None, :], 3, axis=0)
        t = float(obs.t_yr[m].mean())
        r0 = 1.0 / gamma + rdot * t
        s = r0 * u - o  # observed directions whose projection at this gamma lands on the probes
        s /= np.linalg.norm(s, axis=1, keepdims=True)
        x0, y0 = gnomonic(_project_to_sphere(s, o, np.full(3, r0)), b)
        x1, y1 = gnomonic(_project_to_sphere(s, o, np.full(3, 1.0 / (gamma + h) + rdot * t)), b)
        for c, j in enumerate(((x1 - x0) / h, (y1 - y0) / h)):
            out[n, c] = (j[0], (j[1] - j[0]) / probe_arcsec, (j[2] - j[0]) / probe_arcsec)
    return out


def _confirm_elliptical_hits(hk: np.ndarray, hn: np.ndarray, hj: np.ndarray, assign: np.ndarray,
                             obs: Observations, x: np.ndarray, y: np.ndarray, jx: np.ndarray, jy: np.ndarray,
                             a_mat: np.ndarray, b_vec: np.ndarray, c_prev: np.ndarray,
                             v_lin: np.ndarray, g0: float, g2: np.ndarray, gamma: float, slack: np.ndarray,
                             config: LinkConfig) -> None:
    """For seed rows ``hk`` with candidate detections ``hj`` (night ``hn``) inside elliptical
    gates: refit each seed with each candidate added (rank-2 update of the normal equations of
    ``_extend``'s last solve, same linearisation), predict the seed's other candidates, and
    attach (in ``assign``, in place) the candidate confirmed on the most other nights together
    with its confirming candidates, one per night, if confirmed on >= _ELLIPSE_MIN_CONFIRM nights."""
    if len(hk) == 0:
        return
    order = np.lexsort((hn, hk))
    hk, hn, hj = hk[order], hn[order], hj[order]
    tj = obs.t_yr[hj]
    fj = tj * (1 + (g0 + c_prev[hk]) / gamma * tj)
    dfj = tj * tj / gamma
    knj = -gamma * gamma * g2[hk] * tj * tj
    one, zero = np.ones_like(tj), np.zeros_like(tj)
    axj = np.stack([one, zero, fj, zero, jx[hj], jx[hj] * tj + v_lin[hk, 0] * dfj], axis=-1)
    ayj = np.stack([zero, one, zero, fj, jy[hj], jy[hj] * tj + v_lin[hk, 1] * dfj], axis=-1)
    wj = 1.0 / obs.sigma[hj] ** 2
    rx = x[hj] - jx[hj] * knj + v_lin[hk, 0] * c_prev[hk] * dfj
    ry = y[hj] - jy[hj] * knj + v_lin[hk, 1] * c_prev[hk] * dfj
    a_h = a_mat[hk] + wj[:, None, None] * (axj[:, :, None] * axj[:, None, :] + ayj[:, :, None] * ayj[:, None, :])
    b_h = b_vec[hk] + wj[:, None] * (axj * rx[:, None] + ayj * ry[:, None])
    dscale = 1.0 / np.sqrt(np.einsum("kii->ki", a_h))
    cov_h = np.linalg.pinv(a_h * dscale[:, :, None] * dscale[:, None, :]) * dscale[:, :, None] * dscale[:, None, :]
    p_h = np.einsum("kij,kj->ki", cov_h, b_h)
    # all ordered pairs (a, b) of candidates of the same seed on different nights
    starts = np.flatnonzero(np.r_[True, np.diff(hk) != 0])
    sizes = np.diff(np.r_[starts, len(hk)])
    size_of = np.repeat(sizes, sizes)
    start_of = np.repeat(starts, sizes)
    pa = np.repeat(np.arange(len(hk)), size_of)
    pb = np.repeat(start_of, size_of) + (np.arange(len(pa)) - np.repeat(np.cumsum(size_of) - size_of, size_of))
    keep = hn[pa] != hn[pb]
    pa, pb = pa[keep], pb[keep]
    if len(pa) == 0:
        return
    k = hk[pa]
    pp = p_h[pa]
    dc = (pp[:, 5] - c_prev[k]) * dfj[pb]
    dgt = pp[:, 4] + pp[:, 5] * tj[pb] + knj[pb]
    mx = pp[:, 0] + pp[:, 2] * fj[pb] + v_lin[k, 0] * dc + jx[hj[pb]] * dgt
    my = pp[:, 1] + pp[:, 3] * fj[pb] + v_lin[k, 1] * dc + jy[hj[pb]] * dgt
    dx, dy = x[hj[pb]] - mx, y[hj[pb]] - my
    cxx = np.einsum("pi,pij,pj->p", axj[pb], cov_h[pa], axj[pb])
    cyy = np.einsum("pi,pij,pj->p", ayj[pb], cov_h[pa], ayj[pb])
    cxy = np.einsum("pi,pij,pj->p", axj[pb], cov_h[pa], ayj[pb])
    base = config.link_tol_arcsec + np.hypot(pp[:, 2], pp[:, 3]) * slack[hn[pb]]
    # the refitted seed may still leave one combination of (dg, c) loose (J and v nearly
    # parallel near the ecliptic): test the confirming candidate on the refitted ellipse
    half_tr = 0.5 * (cxx + cyy)
    disc = np.sqrt(np.maximum(0.25 * (cxx - cyy) ** 2 + cxy * cxy, 0))
    h_min = base + 3.0 * np.sqrt(np.maximum(half_tr - disc, 0))
    h_maj = base + 3.0 * np.sqrt(np.maximum(half_tr + disc, 0))
    ang = 0.5 * np.arctan2(2 * cxy, cxx - cyy)
    ca, sa = np.cos(ang), np.sin(ang)
    d = ((dx * ca + dy * sa) / h_maj) ** 2 + ((dy * ca - dx * sa) / h_min) ** 2
    ok = (d <= 1.0) & (h_min <= config.ext_tol_minor_max_arcsec)
    pa, pb, d = pa[ok], pb[ok], d[ok]
    if len(pa) == 0:
        return
    # confirmations per candidate: distinct other nights
    nights_conf = np.unique(np.column_stack([pa, hn[pb]]), axis=0)
    n_conf = np.bincount(nights_conf[:, 0], minlength=len(hk))
    for s, sz in zip(starts, sizes):
        best = s + int(np.argmax(n_conf[s:s + sz]))
        if n_conf[best] < _ELLIPSE_MIN_CONFIRM:
            continue
        kr = hk[best]
        assign[kr, hn[best]] = hj[best]
        sel = np.flatnonzero(pa == best)
        for i in sel[np.argsort(d[sel])[::-1]]:  # best residual per night written last
            assign[kr, hn[pb[i]]] = hj[pb[i]]


def _extend(obs: Observations, seeds: list[np.ndarray], x: np.ndarray, y: np.ndarray, jx: np.ndarray,
            jy: np.ndarray, trees: list, night_members: list, gamma: float, rdot_s: float, gamma_step: float,
            config: LinkConfig, jplane: np.ndarray) -> list[_Cand]:
    """Batched seed extension. With gdot = -gamma^2 rdot_s + c (total d(1/r)/dt) the model is

        p_i = p0 + v tau_i (1 + (gdot/gamma) tau_i) - J_i (dg + c tau_i - gamma^2 rddot tau_i^2 / 2)

    where J = dp/dgamma at the step, the tau^2 velocity term is angular-momentum conservation
    (omega ~ 1/r^2) and rddot = -GM gamma^2 + |v|^2/gamma is two-body radial acceleration. The
    bracket is gamma_true(t) - gamma_step(t) to first order in r_true - r_step (the projection is
    linear in r, so there is no gdot^2/gamma term); a point projected at the step's distance
    sits at p_true + J (gamma_step - gamma_true), hence the minus sign. Linear in
    (x0, y0, vx, vy, dg, c) given the previous iteration's c and v; Gaussian priors on dg (one grid
    step) and c (bound rdot)."""
    k_n = len(seeds)
    if k_n == 0:
        return []
    # Sign convention above: dg, c are offsets of the TRUE gamma, gdot from the step's.
    jx, jy, jplane = -jx, -jy, -jplane
    n_n = len(obs.night_t)
    assign = -np.ones((k_n, n_n), dtype=np.int64)
    for k, s in enumerate(seeds):
        assign[k, obs.night[s]] = s
    r = 1.0 / gamma
    v_esc = math.sqrt(2 * GM_BARY / r)
    sig_c = gamma * gamma * config.rdot_prior_frac_escape * v_esc
    sig_dg = gamma_step
    g0 = -gamma * gamma * rdot_s
    tn = obs.night_t
    slack = np.array([(np.ptp(obs.t_yr[m]) if len(m) else 0.0) for m in night_members])
    c_prev = np.zeros(k_n)
    g2 = np.full(k_n, -0.5 * GM_BARY * gamma * gamma)  # rddot / 2 (AU/yr^2)
    params = np.zeros((k_n, 6))

    def known(t):  # gamma offset from radial acceleration
        return -gamma * gamma * g2[:, None] * t * t

    for it in range(config.ext_iterations + 1):
        mask = assign >= 0
        ii = np.where(mask, assign, 0)
        w = mask / obs.sigma[ii] ** 2
        tau = obs.t_yr[ii]
        jxi, jyi = jx[ii], jy[ii]
        z = np.zeros_like(tau)
        o = np.ones_like(tau)
        prior = np.diag([1e-10, 1e-10, 1e-10, 1e-10, 1.0 / sig_dg ** 2, 1.0 / sig_c ** 2])[None]
        # The model is linear only given (c, g2), which enter the tau^2 terms. c also enters the
        # angular-momentum term v tau^2 c / gamma; that coupling is linearised about (v_lin,
        # c_prev) (Gauss-Newton), so the c column and the prediction covariance carry it: without
        # it a short seed's ellipse in other seasons misses a ~15" component along v (measured on
        # 2015 RR245). Iterate on the SAME assignment and leave (c_prev, g2, v_lin) at the values
        # the final solve used, so predictions and residuals below are consistent with ``params``.
        for inner in range(_EXT_INNER_ITERATIONS):
            v_lin = params[:, 2:4].copy()
            f = tau * (1 + ((g0 + c_prev) / gamma)[:, None] * tau)
            dfc = tau * tau / gamma
            kn_i = known(tau)
            # design rows for x and y: columns (x0, y0, vx, vy, dg, c)
            ax = np.stack([o, z, f, z, jxi, jxi * tau + v_lin[:, 0:1] * dfc], axis=-1)
            ay = np.stack([z, o, z, f, jyi, jyi * tau + v_lin[:, 1:2] * dfc], axis=-1)
            a_mat = np.einsum("kn,kni,knj->kij", w, ax, ax) + np.einsum("kn,kni,knj->kij", w, ay, ay) + prior
            lin = c_prev[:, None] * dfc
            b_vec = (np.einsum("kn,kni,kn->ki", w, ax, x[ii] - jxi * kn_i + v_lin[:, 0:1] * lin)
                     + np.einsum("kn,kni,kn->ki", w, ay, y[ii] - jyi * kn_i + v_lin[:, 1:2] * lin))
            # Jacobi-scale before inverting: columns span 1 (position) to ~1e5 (parallax
            # Jacobian, arcsec per 1/AU), so the raw normal matrix is badly conditioned.
            dscale = 1.0 / np.sqrt(np.einsum("kii->ki", a_mat))
            a_s = a_mat * dscale[:, :, None] * dscale[:, None, :]
            try:
                cov = np.linalg.inv(a_s)
            except np.linalg.LinAlgError:
                cov = np.linalg.pinv(a_s)
            cov = cov * dscale[:, :, None] * dscale[:, None, :]
            params = np.einsum("kij,kj->ki", cov, b_vec)
            if inner == _EXT_INNER_ITERATIONS - 1:
                break
            c_prev = params[:, 5]
            v_rad = np.hypot(params[:, 2], params[:, 3]) / ARCSEC_PER_RAD
            g2 = 0.5 * (-GM_BARY * gamma * gamma + v_rad * v_rad / gamma)
        if it == config.ext_iterations:
            break
        # predict all nights
        fn = tn[None, :] * (1 + ((g0 + c_prev) / gamma)[:, None] * tn[None, :])
        dfn = tn[None, :] ** 2 / gamma
        dgt = params[:, 4:5] + params[:, 5:6] * tn[None, :] + known(tn[None, :])
        dc = (params[:, 5] - c_prev)[:, None] * dfn
        pxa = params[:, 0:1] + params[:, 2:3] * fn + v_lin[:, 0:1] * dc
        pya = params[:, 1:2] + params[:, 3:4] * fn + v_lin[:, 1:2] * dc
        jxp = jplane[None, :, 0, 0] + jplane[None, :, 0, 1] * pxa + jplane[None, :, 0, 2] * pya
        jyp = jplane[None, :, 1, 0] + jplane[None, :, 1, 1] * pxa + jplane[None, :, 1, 2] * pya
        px = pxa + jxp * dgt
        py = pya + jyp * dgt
        on = np.ones_like(fn)
        zn = np.zeros_like(fn)
        gx = np.stack([on, zn, fn, zn, jxp, jxp * tn[None, :] + v_lin[:, 0:1] * dfn], axis=-1)
        gy = np.stack([zn, on, zn, fn, jyp, jyp * tn[None, :] + v_lin[:, 1:2] * dfn], axis=-1)
        # 2-D prediction covariance; its trace gives a rotation-invariant circular gate
        cxx = np.einsum("kni,kij,knj->kn", gx, cov, gx)
        cyy = np.einsum("kni,kij,knj->kn", gy, cov, gy)
        cxy = np.einsum("kni,kij,knj->kn", gx, cov, gy)
        sp = np.sqrt(np.maximum(cxx + cyy, 0))
        vabs = np.hypot(params[:, 2], params[:, 3])
        base = config.link_tol_arcsec + vabs[:, None] * slack[None, :]
        tol = base + 3.0 * sp
        # A short seed leaves (dg, c) set by their priors, so in other seasons its prediction
        # covariance is a thin ellipse (measured on 2015 RR245: 3-sigma 600-1200" long, 6-13"
        # wide) that the circular gate above can never accept. Detections inside such ellipses
        # are only candidates: one is attached only if, refitted with it, the seed also
        # predicts another candidate on a different night (``_confirm_elliptical_hits``). An
        # unconfirmed attachment let 40 noise detections per night capture a 500 AU seed.
        half_tr = 0.5 * (cxx + cyy)
        disc = np.sqrt(np.maximum(0.25 * (cxx - cyy) ** 2 + cxy * cxy, 0))
        h_min = base + 3.0 * np.sqrt(np.maximum(half_tr - disc, 0))
        h_maj = base + 3.0 * np.sqrt(np.maximum(half_tr + disc, 0))
        ang = 0.5 * np.arctan2(2 * cxy, cxx - cyy)  # major-axis direction
        ell = ((tol > config.ext_tol_max_arcsec) & (h_min <= config.ext_tol_minor_max_arcsec)
               & (h_maj <= config.ext_tol_major_max_arcsec))
        new_assign = -np.ones_like(assign)
        hit_k, hit_n, hit_j = [], [], []
        for n in range(n_n):
            if trees[n] is None:
                continue
            rows = np.flatnonzero(tol[:, n] <= config.ext_tol_max_arcsec)
            if len(rows):
                d, j = trees[n].query(np.column_stack([px[rows, n], py[rows, n]]),
                                      distance_upper_bound=float(tol[rows, n].max()))
                good = np.isfinite(d) & (d <= tol[rows, n])
                new_assign[rows[good], n] = night_members[n][j[good]]
            rows = np.flatnonzero(ell[:, n])
            if len(rows) == 0:
                continue
            hits = trees[n].query_ball_point(np.column_stack([px[rows, n], py[rows, n]]), h_maj[rows, n])
            lens = np.fromiter((len(hh) for hh in hits), dtype=np.int64, count=len(hits))
            if lens.sum() == 0:
                continue
            kk = np.repeat(rows, lens)
            jj = night_members[n][np.fromiter((q for hh in hits for q in hh), dtype=np.int64, count=int(lens.sum()))]
            dx, dy = x[jj] - px[kk, n], y[jj] - py[kk, n]
            ca, sa = np.cos(ang[kk, n]), np.sin(ang[kk, n])
            q = ((dx * ca + dy * sa) / h_maj[kk, n]) ** 2 + ((dy * ca - dx * sa) / h_min[kk, n]) ** 2
            inside = q <= 1.0
            hit_k.append(kk[inside])
            hit_n.append(np.full(int(inside.sum()), n))
            hit_j.append(jj[inside])
        if hit_k:
            _confirm_elliptical_hits(np.concatenate(hit_k), np.concatenate(hit_n), np.concatenate(hit_j), new_assign,
                                     obs, x, y, jx, jy, a_mat, b_vec, c_prev, v_lin, g0, g2, gamma, slack, config)
        assign = new_assign
    # final residuals with exact per-observation model
    mask = assign >= 0
    ii = np.where(mask, assign, 0)
    tau = obs.t_yr[ii]
    f = tau * (1 + ((g0 + c_prev) / gamma)[:, None] * tau)
    dgt = params[:, 4:5] + params[:, 5:6] * tau + known(tau)
    dc = (params[:, 5] - c_prev)[:, None] * tau * tau / gamma
    rx = x[ii] - (params[:, 0:1] + params[:, 2:3] * f + v_lin[:, 0:1] * dc + jx[ii] * dgt)
    ry = y[ii] - (params[:, 1:2] + params[:, 3:4] * f + v_lin[:, 1:2] * dc + jy[ii] * dgt)
    r2 = np.where(mask, rx * rx + ry * ry, 0.0)
    # drop worst outliers beyond tolerance
    bad = mask & (np.sqrt(r2) > config.link_tol_arcsec + 3 * obs.sigma[ii])
    mask &= ~bad
    r2 = np.where(mask, r2, 0.0)
    nn = mask.sum(axis=1)
    rms = np.sqrt(r2.sum(axis=1) / np.maximum(nn, 1))
    g_fit = gamma + params[:, 4]
    vabs = np.hypot(params[:, 2], params[:, 3])
    with np.errstate(divide="ignore", invalid="ignore"):
        v_lim = bound_speed_arcsec_yr(1.0 / np.clip(g_fit, 1e-6, None), config.v_max_factor) * 1.1 + 1.0
    ok = ((nn >= config.min_nights) & (rms <= config.search_rms_max_arcsec) & (vabs <= v_lim)
          & (g_fit >= 0.8 / config.r_max_au) & (g_fit <= 1.25 / config.r_min_au))
    out = []
    for k in np.flatnonzero(ok):
        idx = assign[k][mask[k]]
        out.append(_Cand(np.sort(idx), float(g_fit[k]), float(g0 + params[k, 5]), params[k].copy(), float(rms[k]),
                         int(nn[k])))
    return out


def _search_grid(obs: Observations, config: LinkConfig) -> tuple[np.ndarray, float]:
    windows = _season_windows(obs.night_t, config)
    return _gamma_grid(obs, windows, config), _window_nonlinearity_au(obs, windows)


def _search(obs: Observations, config: LinkConfig, obs_pos: np.ndarray, diag: dict,
            grid: tuple[np.ndarray, float] | None = None) -> list[_Cand]:
    windows = _season_windows(obs.night_t, config)
    gammas, a_nl = grid if grid is not None else _search_grid(obs, config)
    gamma_step = float(gammas[1] - gammas[0]) if len(gammas) > 1 else (1 / config.r_min_au - 1 / config.r_max_au)
    night_members = [np.flatnonzero(obs.night == n) for n in range(len(obs.night_t))]
    half_windows = [max(np.ptp(obs.night_t[w]) / 2, 1e-3) for w in windows]
    diag.update({"n_windows": len(windows), "window_nonlinearity_au": a_nl, "n_gamma": len(gammas),
                 "gamma_step": gamma_step})
    cands: list[_Cand] = []
    n_pairs_tot = n_seeds_tot = n_steps = n_giant = 0
    h = 1e-7
    for gamma in gammas:
        r = 1.0 / gamma
        vmax = float(bound_speed_arcsec_yr(r, config.v_max_factor))
        rdots = _rdot_grid(gamma, max(half_windows), a_nl, config)
        for rdot in rdots:
            n_steps += 1
            x, y = _project(obs, gamma, rdot, obs_pos)
            xp, yp = _project(obs, gamma + h, rdot, obs_pos)
            jx, jy = (xp - x) / h, (yp - y) / h
            trees = [cKDTree(np.column_stack([x[m], y[m]])) if len(m) else None for m in night_members]
            dt_max = max(config.pair_radius_budget_arcsec / vmax * DAYS_PER_YR, config.pair_dt_floor_days)
            dt_min = min(config.pair_dt_min_days, 0.5 * dt_max)
            seeds: list[np.ndarray] = []
            for w, hw in zip(windows, half_windows):
                t_w = float(np.mean(obs.night_t[w]))
                ts = hw
                pa_l, pb_l = [], []
                wn = np.sort(w)
                for ia in range(len(wn)):
                    a = wn[ia]
                    for b in wn[ia + 1:]:
                        dtd = abs(obs.night_t[b] - obs.night_t[a]) * DAYS_PER_YR
                        if dtd < dt_min or dtd > dt_max:
                            continue
                        rad = vmax * dtd / DAYS_PER_YR * 1.02 + 2 * config.link_tol_arcsec
                        sp = trees[a].sparse_distance_matrix(trees[b], rad, output_type="ndarray")
                        if len(sp):
                            pa_l.append(night_members[a][sp["i"]])
                            pb_l.append(night_members[b][sp["j"]])
                if not pa_l:
                    continue
                pa = np.concatenate(pa_l)
                pb = np.concatenate(pb_l)
                dt = obs.t_yr[pb] - obs.t_yr[pa]
                vx = (x[pb] - x[pa]) / dt
                vy = (y[pb] - y[pa]) / dt
                okv = np.hypot(vx, vy) <= vmax * 1.02 + 2 * config.link_tol_arcsec / np.abs(dt)
                pa, pb, vx, vy, dt = pa[okv], pb[okv], vx[okv], vy[okv], dt[okv]
                n_pairs_tot += len(pa)
                if len(pa) < 2:
                    continue
                x0 = x[pa] + vx * (t_w - obs.t_yr[pa])
                y0 = y[pa] + vy * (t_w - obs.t_yr[pa])
                pts = np.column_stack([x0, y0, vx * ts, vy * ts])
                edges = cKDTree(pts).query_pairs(config.cluster_tol_arcsec, output_type="ndarray")
                if len(edges) == 0:
                    continue
                inv = np.unique(edges)
                comp = _components(len(pa), edges)
                labels = comp[inv]
                # members per component
                order = np.argsort(labels, kind="stable")
                lab_s = labels[order]
                cuts = np.flatnonzero(np.diff(lab_s)) + 1
                for grp in np.split(inv[order], cuts):
                    o = np.unique(np.concatenate([pa[grp], pb[grp]]))
                    if len(o) > config.max_component_obs:
                        n_giant += 1
                        continue
                    if len(np.unique(obs.night[o])) >= config.seed_min_nights:
                        seeds.append(o)
            n_seeds_tot += len(seeds)
            if seeds:
                jplane = _night_jacobian_planes(obs, float(gamma), float(rdot), obs_pos, night_members, h)
                cands.extend(_extend(obs, seeds, x, y, jx, jy, trees, night_members, gamma, float(rdot), gamma_step,
                                     config, jplane))
    diag.update({"n_steps": n_steps, "n_pairs": n_pairs_tot, "n_seeds": n_seeds_tot,
                 "n_giant_components": n_giant, "n_search_candidates": len(cands)})
    return cands


def _dedupe(cands: list[_Cand], overlap: float = 0.5) -> list[_Cand]:
    best: dict[tuple, _Cand] = {}
    for c in cands:
        key = tuple(c.obs_idx.tolist())
        if key not in best or c.rms < best[key].rms:
            best[key] = c
    ranked = sorted(best.values(), key=lambda c: (-c.n_nights, c.rms))
    owner: dict[int, int] = {}
    kept: list[_Cand] = []
    for c in ranked:
        hits = sum(1 for i in c.obs_idx.tolist() if i in owner)
        if hits > overlap * len(c.obs_idx):
            continue
        for i in c.obs_idx.tolist():
            owner.setdefault(i, len(kept))
        kept.append(c)
    return kept


# --------------------------------------------------------------------------------------------
# Orbit fit
# --------------------------------------------------------------------------------------------

def _state_from_params(p: np.ndarray, basis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    a, b, g, ad, bd, gd = p
    x0 = (basis[0] + a * basis[1] + b * basis[2]) / g
    v0 = (ad * basis[1] + bd * basis[2] + gd * basis[0]) / g
    return x0, v0


def _orbit_residuals(p, obs: Observations, idx: np.ndarray, obs_pos: np.ndarray, mjd_tt: np.ndarray,
                     sig_rdot_prior: float):
    x0, v0 = _state_from_params(p, obs.basis)
    d = astrometric_directions(x0, v0, obs.mjd_tt_ref, mjd_tt, obs_pos[idx])
    xi, eta = gnomonic(d, obs.basis)
    s = obs.sigma[idx]
    rdot = float(np.dot(x0, v0) / np.linalg.norm(x0))
    return np.concatenate([(xi - obs.xg[idx]) / s, (eta - obs.yg[idx]) / s, [rdot / sig_rdot_prior]])


def _fit_orbit(obs: Observations, idx: np.ndarray, obs_pos: np.ndarray, p0: np.ndarray, config: LinkConfig):
    mjd_tt = utc_to_tt_mjd(obs.mjd[idx])
    r0 = 1.0 / p0[2]
    sig = max(config.rdot_prior_frac_escape * math.sqrt(2 * GM_BARY / r0), 1e-3)
    lo = np.array([-1.0, -1.0, 1.0 / (3 * config.r_max_au), -1.0, -1.0, -1.0])
    hi = np.array([1.0, 1.0, 3.0 / config.r_min_au, 1.0, 1.0, 1.0])
    p0 = np.clip(p0, lo + 1e-12, hi - 1e-12)
    res = optimize.least_squares(_orbit_residuals, p0, args=(obs, idx, obs_pos, mjd_tt, sig), bounds=(lo, hi),
                                 x_scale=np.array([1e-5, 1e-5, p0[2] * 1e-2, 1e-5, 1e-5, 1e-3]), method="trf",
                                 max_nfev=200)
    return res


def _initial_params(c: _Cand) -> np.ndarray:
    x0, y0, vx, vy = c.params[:4]
    a, b = x0 / ARCSEC_PER_RAD, y0 / ARCSEC_PER_RAD
    g_sphere = c.gamma
    g_bk = g_sphere * math.sqrt(1 + a * a + b * b)
    rdot_over_r = -c.c / max(g_sphere, 1e-9)
    return np.array([a, b, g_bk, vx / ARCSEC_PER_RAD, vy / ARCSEC_PER_RAD, rdot_over_r])


def _finalize(obs: Observations, table: DetectionTable, c: _Cand, obs_pos: np.ndarray, gtrees: list,
              night_members: list, config: LinkConfig) -> Link | None:
    idx = c.obs_idx
    p = _initial_params(c)
    for _ in range(3):
        res = _fit_orbit(obs, idx, obs_pos, p, config)
        p = res.x
        x0, v0 = _state_from_params(p, obs.basis)
        # gather: predict every night at its mean epoch, take nearest within tolerance
        nights_t = utc_to_tt_mjd(obs.night_mjd)
        dn = astrometric_directions(x0, v0, obs.mjd_tt_ref, nights_t,
                                    np.array([obs_pos[m].mean(axis=0) for m in night_members]))
        pxn, pyn = gnomonic(dn, obs.basis)
        new = []
        for n in range(len(night_members)):
            if gtrees[n] is None:
                continue
            d, j = gtrees[n].query([pxn[n], pyn[n]], distance_upper_bound=config.final_gather_tol_arcsec * 4 + 5)
            if np.isfinite(d):
                new.append(night_members[n][j])
        cand = np.unique(np.r_[idx, np.asarray(new, dtype=int)])
        mjd_tt = utc_to_tt_mjd(obs.mjd[cand])
        d = astrometric_directions(x0, v0, obs.mjd_tt_ref, mjd_tt, obs_pos[cand])
        xi, eta = gnomonic(d, obs.basis)
        rr = np.hypot(xi - obs.xg[cand], eta - obs.yg[cand])
        thr = np.maximum(config.final_gather_tol_arcsec, config.final_outlier_sigma * obs.sigma[cand])
        sel = cand[rr <= thr]
        if len(sel) == 0:
            return None
        # one per night: keep the best residual
        rsel = rr[rr <= thr]
        order = np.lexsort((rsel, obs.night[sel]))
        sel, rsel = sel[order], rsel[order]
        firsts = np.r_[True, np.diff(obs.night[sel]) != 0]
        sel = np.sort(sel[firsts])
        if len(np.unique(obs.night[sel])) < config.min_nights:
            return None
        if np.array_equal(sel, idx):
            break
        idx = sel
    res = _fit_orbit(obs, idx, obs_pos, p, config)
    p = res.x
    x0, v0 = _state_from_params(p, obs.basis)
    s = obs.sigma[idx]
    rx, ry = res.fun[:len(idx)] * s, res.fun[len(idx):2 * len(idx)] * s
    rms = float(np.sqrt(np.mean(rx * rx + ry * ry)))
    chi2 = float(np.sum(res.fun ** 2))  # includes the rdot prior pseudo-datum, which dof counts
    n_n = int(len(np.unique(obs.night[idx])))
    dof = 2 * len(idx) - 6 + 1
    r = float(np.linalg.norm(x0))
    rdot = float(np.dot(x0, v0) / r)
    try:
        jac = res.jac
        cov = np.linalg.inv(jac.T @ jac)
    except np.linalg.LinAlgError:
        cov = np.full((6, 6), np.nan)
    g = p[2]
    r_err = float(math.sqrt(max(cov[2, 2], 0)) / g * r) if np.isfinite(cov[2, 2]) else float("nan")
    rdot_err = float(math.sqrt(max(cov[5, 5], 0)) / g) if np.isfinite(cov[5, 5]) else float("nan")
    energy = 0.5 * float(np.dot(v0, v0)) - GM_BARY / r
    bound = energy < 0
    if n_n < config.min_nights or rms > config.max_rms_arcsec:
        return None
    if config.max_chi2_dof is not None and chi2 / max(dof, 1) > config.max_chi2_dof:
        return None
    if config.require_bound and not bound:
        return None
    if not (config.r_min_au / 1.25 <= r <= config.r_max_au * 1.25):
        return None
    rows = obs.member_rows(idx)
    ra0, dec0 = vec_to_radec(x0)
    xb, yb = gnomonic(x0[None, :], obs.basis)
    xb2, yb2 = gnomonic((x0 + v0 * 1e-3)[None, :], obs.basis)
    vx, vy = float((xb2 - xb)[0] / 1e-3), float((yb2 - yb)[0] / 1e-3)
    v_circ = math.sqrt(GM_BARY / r) / r * ARCSEC_PER_RAD
    mag_med, mag_chi = _mag_stats(table, rows)
    n_inj = int(np.sum(np.asarray(table.extra["injected"])[rows].astype(bool))) if "injected" in table.extra else 0
    label, purity = "", 0.0
    if "truth" in table.extra:
        tl = np.asarray(table.extra["truth"]).astype(str)[rows]
        tl = tl[tl != ""]
        if len(tl):
            vals, cnt = np.unique(tl, return_counts=True)
            label, purity = str(vals[np.argmax(cnt)]), float(cnt.max() / len(rows))
    return Link(
        det_ids=tuple(np.asarray(table.det_id)[rows].tolist()), det_index=np.sort(rows), obs_index=idx,
        n_nights=n_n, n_detections=len(rows), time_span_days=float(np.ptp(obs.mjd[idx])),
        mjd_ref=obs.mjd_ref, r_au=r, r_err_au=r_err, rdot_au_yr=rdot, rdot_err_au_yr=rdot_err,
        ra_deg=float(ra0), dec_deg=float(dec0), x_arcsec=float(xb[0]), y_arcsec=float(yb[0]),
        vx_arcsec_yr=vx, vy_arcsec_yr=vy, v_over_v_circ=math.hypot(vx, vy) / v_circ, bound=bool(bound),
        rms_arcsec=rms, chi2=chi2, dof=dof, mag_median=mag_med, mag_chi2_dof=mag_chi, n_injected=n_inj,
        truth_label=label, truth_purity=purity, search_gamma=c.gamma, state=(x0, v0, obs.mjd_tt_ref),
    )


def _mag_stats(table: DetectionTable, rows: np.ndarray) -> tuple[dict, float]:
    mag = np.asarray(table.mag, float)[rows]
    me = np.asarray(table.mag_err, float)[rows]
    band = np.asarray(table.band).astype(str)[rows]
    med: dict = {}
    chi = 0.0
    dof = 0
    for b in np.unique(band):
        sel = (band == b) & np.isfinite(mag)
        if not sel.any():
            continue
        m = mag[sel]
        e = np.sqrt(np.where(np.isfinite(me[sel]) & (me[sel] > 0), me[sel], 0.1) ** 2 + 0.03 ** 2)
        med[str(b)] = float(np.median(m))
        wm = np.sum(m / e ** 2) / np.sum(1 / e ** 2)
        chi += float(np.sum(((m - wm) / e) ** 2))
        dof += int(sel.sum()) - 1
    return med, (chi / dof if dof > 0 else float("nan"))


def link(table: DetectionTable, config: LinkConfig = LinkConfig(), *, diagnostics: dict | None = None,
         _obs: Observations | None = None, _observer_sign: float = 1.0,
         _grid: tuple[np.ndarray, float] | None = None) -> list[Link]:
    """Find barycentric-orbit links with >= config.min_nights distinct nights.

    Links are sorted by (-n_nights, rms). ``diagnostics`` (if a dict is passed) is filled with
    preprocessing counts, grid sizes, pair/seed counts and timings.
    """
    if config.min_nights < config.seed_min_nights:
        raise ValueError("min_nights must be >= seed_min_nights")
    diag = diagnostics if diagnostics is not None else {}
    t0 = time.perf_counter()
    obs = _obs if _obs is not None else prepare_observations(table, config)
    diag.update(obs.stats)
    obs_pos = obs.obs_pos * _observer_sign
    t1 = time.perf_counter()
    cands = _search(obs, config, obs_pos, diag, _grid)
    t2 = time.perf_counter()
    cands = _dedupe(cands)
    night_members = [np.flatnonzero(obs.night == n) for n in range(len(obs.night_t))]
    gtrees = [cKDTree(np.column_stack([obs.xg[m], obs.yg[m]])) if len(m) else None for m in night_members]
    links: list[Link] = []
    for c in cands:
        lk = _finalize(obs, table, c, obs_pos, gtrees, night_members, config)
        if lk is not None:
            links.append(lk)
    # final de-duplication on detection sets
    links.sort(key=lambda l: (-l.n_nights, l.rms_arcsec))
    owner: set[int] = set()
    final: list[Link] = []
    for lk in links:
        o = set(lk.obs_index.tolist())
        if len(o & owner) > 0.5 * len(o):
            continue
        owner |= o
        final.append(lk)
    if config.max_links is not None:
        final = final[:config.max_links]
    t3 = time.perf_counter()
    diag.update({"n_deduped_candidates": len(cands), "n_links": len(final), "search_seconds": t2 - t1,
                 "fit_seconds": t3 - t2, "total_seconds": t3 - t0})
    if config.verbose:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in diag.items()})
    return final


# --------------------------------------------------------------------------------------------
# False-alarm nulls
# --------------------------------------------------------------------------------------------

_OBLIQUITY = math.radians(23.4392911)
_ECLIPTIC_POLE = np.array([0.0, -math.sin(_OBLIQUITY), math.cos(_OBLIQUITY)])


def _rotate_about(v: np.ndarray, axis: np.ndarray, ang: float) -> np.ndarray:
    k = axis / np.linalg.norm(axis)
    c, s = math.cos(ang), math.sin(ang)
    return v * c + np.cross(k, v) * s + np.outer(v @ k, k) * (1 - c)


def _shuffle_nights(obs: Observations, rng: np.random.Generator, min_shift_days: float) -> Observations:
    """Give each night's detections the epoch (and hence observer position) of another night."""
    n = len(obs.night_t)
    tn = obs.night_mjd
    best, best_bad = None, n + 1
    for _ in range(200):
        perm = rng.permutation(n)
        bad = int(np.sum(np.abs(tn[perm] - tn) < min_shift_days))
        if bad < best_bad:
            best, best_bad = perm, bad
        if bad == 0:
            break
    shift_days = (tn[best] - tn)[obs.night]
    mjd = obs.mjd + shift_days
    t_yr = (utc_to_tt_mjd(mjd) - obs.mjd_tt_ref) / DAYS_PER_YR
    cnt = np.bincount(obs.night)
    return replace(obs, mjd=mjd, t_yr=t_yr, night_mjd=np.bincount(obs.night, weights=mjd) / cnt,
                   night_t=np.bincount(obs.night, weights=t_yr) / cnt,
                   obs_pos=observer_barycentric_au(mjd, obs.site),
                   stats={**obs.stats, "shuffle_unshifted_nights": best_bad})


@dataclass
class NullResult:
    """Links found when no real Solar System body can link. Counts are per realization."""

    kind: str
    area_deg2: float
    links: list  # per realization: list[Link]
    diagnostics: list

    @property
    def n_realizations(self) -> int:
        return len(self.links)

    def counts(self, min_nights: int, max_rms_arcsec: float = np.inf) -> np.ndarray:
        return np.array([sum(1 for l in ls if l.n_nights >= min_nights and l.rms_arcsec <= max_rms_arcsec)
                         for ls in self.links])

    def rate_table(self, n_nights_values: Sequence[int] = (3, 4, 5, 6, 7, 8, 10, 12),
                   rms_values: Sequence[float] = (0.3, 0.5, 1.0, np.inf), cl: float = 0.9) -> dict:
        """False links per deg^2 (mean, and Poisson upper limit at ``cl``) with n_nights >= k and rms <= x."""
        from scipy.stats import chi2
        mean = np.zeros((len(n_nights_values), len(rms_values)))
        upper = np.zeros_like(mean)
        denom = self.n_realizations * self.area_deg2
        for i, k in enumerate(n_nights_values):
            for j, x in enumerate(rms_values):
                tot = int(self.counts(k, x).sum())
                mean[i, j] = tot / denom
                upper[i, j] = 0.5 * chi2.ppf(cl, 2 * (tot + 1)) / denom
        return {"n_nights": list(n_nights_values), "rms_arcsec": list(rms_values), "per_deg2": mean,
                "upper_per_deg2": upper, "cl": cl, "kind": self.kind, "area_deg2": self.area_deg2,
                "n_realizations": self.n_realizations}

    def threshold_n_nights(self, far_per_deg2: float, max_rms_arcsec: float = np.inf, cl: float = 0.9,
                           n_max: int = 100) -> int | None:
        """Smallest n_nights whose Poisson upper limit (at ``cl``) on the null rate is <= far_per_deg2.
        Returns None if the null run is too small to certify that rate at any n_nights."""
        from scipy.stats import chi2
        denom = self.n_realizations * self.area_deg2
        for k in range(1, n_max + 1):
            tot = int(self.counts(k, max_rms_arcsec).sum())
            if 0.5 * chi2.ppf(cl, 2 * (tot + 1)) / denom <= far_per_deg2:
                return k
        return None


def false_alarm_null(table: DetectionTable, config: LinkConfig = LinkConfig(), *, kind: str = "parallax_flip",
                     n_realizations: int = 1, seed: int = 0, area_deg2: float | None = None,
                     min_shift_days: float = 30.0, obs: Observations | None = None) -> NullResult:
    """Run the linker on the same data with the physics broken so no real body can link.

    kind:
      * ``"parallax_flip"``: observer barycentric vector negated (exactly one realization).
      * ``"parallax_rotate"``: observer vector rotated about the field-centre line of sight by
        2*pi*k/(n+1), k = 1..n (n realizations). The per-night parallax shift pattern is rotated
        rigidly on the sky, an isometry, so for isotropic noise the chance-link count has exactly
        the same distribution as with the true geometry.
      * ``"night_shuffle"``: each night's detections get another night's epoch with
        |shift| >= min_shift_days where possible (n realizations).
    A real body at distance r has geocentric reflex ~ gamma*O(t); the search removes gamma'*O'(t),
    leaving gamma*O - gamma'*O', which is not linear in time for any gamma' > 0 when O' != O.
    Per-night detection sets, densities and footprints are untouched.

    Do NOT phase-shift the Earth orbit (rotate about the ecliptic pole) instead: that maps the
    observed epochs to Earth positions with a different parallax-rate pattern and was measured to
    inflate the chance rate 4-5x on synthetic noise (see tests/test_linker.py).
    """
    obs = obs if obs is not None else prepare_observations(table, config, area_deg2=area_deg2)
    rng = np.random.default_rng(seed)
    if kind == "parallax_flip":
        variants = [replace(obs, obs_pos=-obs.obs_pos)]
    elif kind == "parallax_rotate":
        variants = [replace(obs, obs_pos=_rotate_about(obs.obs_pos, obs.basis[0], 2 * np.pi * k / (n_realizations + 1)))
                    for k in range(1, n_realizations + 1)]
    elif kind == "_ecliptic_phase":  # biased; kept only to document the failure mode
        variants = [replace(obs, obs_pos=_rotate_about(obs.obs_pos, _ECLIPTIC_POLE, 2 * np.pi * k / (n_realizations + 1)))
                    for k in range(1, n_realizations + 1)]
    elif kind == "night_shuffle":
        variants = [_shuffle_nights(obs, rng, min_shift_days) for _ in range(n_realizations)]
    else:
        raise ValueError(f"unknown null kind {kind!r}")
    # The chance rate depends on how densely the hypothesis space is searched, so every null reuses
    # the 1/r grid of the real-geometry search.
    grid = _search_grid(obs, config)
    all_links, diags = [], []
    for v in variants:
        d: dict = {}
        all_links.append(link(table, config, diagnostics=d, _obs=v, _grid=grid))
        diags.append(d)
    return NullResult(kind=kind, area_deg2=obs.area_deg2, links=all_links, diagnostics=diags)


# --------------------------------------------------------------------------------------------
# Synthetic surveys, noise and injection (SIMULATION)
# --------------------------------------------------------------------------------------------

def opposition_mjd(ra_deg: float, dec_deg: float, year_start_mjd: float) -> float:
    """MJD within one year after ``year_start_mjd`` when the field is closest to opposition."""
    t = year_start_mjd + np.arange(0.0, 366.0, 0.5)
    e = earth_barycentric_au(t)
    return float(t[np.argmax(e @ radec_to_vec(ra_deg, dec_deg) / np.linalg.norm(e, axis=1))])


def synthetic_exposures(ra_deg: float, dec_deg: float, *, start_mjd: float = 55200.0, n_years: float = 4.0,
                        nights_per_season: int = 15, season_half_days: float = 100.0, visits_per_night: int = 2,
                        visit_spacing_min: float = 16.0, fov_radius_deg: float = 0.6, dither_deg: float = 0.05,
                        bands: Sequence[str] = ("g", "r", "i", "z"), maglim_mean: float = 22.0,
                        maglim_sd: float = 0.3, site: str = "F51", survey: str = "synthetic",
                        seed: int = 0) -> ExposureTable:
    """SIMULATION: a PS1/DECam-like cadence for one field: seasons of +/- season_half_days around
    opposition, ``nights_per_season`` random nights each, ``visits_per_night`` visits per night."""
    rng = np.random.default_rng(seed)
    rows = []
    midnight_frac = (-SITES.get(site, (0.0, 0.0, 0.0))[0] / 360.0) % 1.0
    end = start_mjd + 365.25 * n_years
    opp = opposition_mjd(ra_deg, dec_deg, start_mjd - 365.0)
    while opp < end + season_half_days:
        days = np.unique(np.round(opp + rng.uniform(-season_half_days, season_half_days, nights_per_season)))
        for d in days:
            if not (start_mjd <= d < end):
                continue
            t_night = np.floor(d) + midnight_frac + rng.uniform(-0.12, 0.12)
            band = str(rng.choice(bands))
            ml = rng.normal(maglim_mean, maglim_sd)
            cosd = max(math.cos(math.radians(dec_deg)), 0.02)
            for v in range(visits_per_night):
                rows.append((t_night + v * visit_spacing_min / 1440.0, ra_deg + rng.normal(0, dither_deg) / cosd,
                             dec_deg + rng.normal(0, dither_deg), band, ml + rng.normal(0, 0.05)))
        opp += 365.25
    rows.sort()
    n = len(rows)
    cols = list(zip(*rows))
    return ExposureTable(exposure_id=[f"{survey}_{i:05d}" for i in range(n)], mjd=cols[0],
                         ra_deg=np.mod(cols[1], 360.0), dec_deg=np.clip(cols[2], -90, 90),
                         fov_radius_deg=np.full(n, fov_radius_deg), band=cols[3], maglim=cols[4], survey=survey,
                         extra={"obs_code": np.full(n, site)})


def _exposure_sites(exposures: ExposureTable) -> np.ndarray:
    if "obs_code" in exposures.extra:
        return np.asarray(exposures.extra["obs_code"]).astype(str)
    dummy = DetectionTable(det_id=["x"], ra_deg=[0.0], dec_deg=[0.0], mjd=[0.0], mag=[0.0], mag_err=[0.0], band=["r"],
                           exposure_id=[""], survey=exposures.survey)
    return np.full(len(exposures), _site_codes(dummy)[0])


def _random_in_cap(rng: np.random.Generator, n: int, ra0: float, dec0: float, radius_deg: float):
    b = tangent_basis_vec(radec_to_vec(ra0, dec0))
    rr = np.radians(radius_deg) * np.sqrt(rng.uniform(0, 1, n))
    th = rng.uniform(0, 2 * np.pi, n)
    v = np.cos(rr)[:, None] * b[0] + np.sin(rr)[:, None] * (np.cos(th)[:, None] * b[1] + np.sin(th)[:, None] * b[2])
    return vec_to_radec(v)


def synthetic_noise_detections(exposures: ExposureTable, *, orphans_per_exposure: float = 300.0, n_stars: int = 0,
                               star_detect_prob: float = 0.8, n_same_night_bursts: int = 0, seed: int = 0,
                               survey: str = "synthetic_noise") -> DetectionTable:
    """SIMULATION: Poisson single-exposure orphans uniform in each footprint, optional stationary stars
    detected per exposure with ``star_detect_prob``, optional same-night bursts (one position detected
    in every visit of a single night). ``extra['truth']`` is 'orphan' / 'star' / 'burst'."""
    rng = np.random.default_rng(seed)
    sites = _exposure_sites(exposures)
    parts: list[tuple] = []

    def add(ra, dec, i, mag, kind):
        k = len(ra)
        parts.append((np.asarray(ra, float), np.asarray(dec, float), np.full(k, exposures.mjd[i]), np.asarray(mag, float),
                      np.full(k, exposures.band[i]), np.full(k, exposures.exposure_id[i]), np.full(k, kind),
                      np.full(k, sites[i]), np.full(k, exposures.maglim[i])))

    for i in range(len(exposures)):
        k = rng.poisson(orphans_per_exposure)
        ra, dec = _random_in_cap(rng, k, exposures.ra_deg[i], exposures.dec_deg[i], exposures.fov_radius_deg[i])
        add(ra, dec, i, exposures.maglim[i] - rng.exponential(0.6, k), "orphan")
    if n_stars:
        c0 = vec_to_radec(radec_to_vec(exposures.ra_deg, exposures.dec_deg).mean(axis=0))
        sra, sdec = _random_in_cap(rng, n_stars, float(c0[0]), float(c0[1]), float(np.median(exposures.fov_radius_deg)))
        smag = rng.uniform(17, 21.5, n_stars)
        sv = radec_to_vec(sra, sdec)
        jit = 0.05 / 3600.0
        for i in range(len(exposures)):
            inside = sv @ radec_to_vec(exposures.ra_deg[i], exposures.dec_deg[i]) >= math.cos(
                math.radians(exposures.fov_radius_deg[i]))
            det = inside & (rng.uniform(0, 1, n_stars) < star_detect_prob)
            k = int(det.sum())
            add(sra[det] + rng.normal(0, jit, k) / np.cos(np.radians(sdec[det])), sdec[det] + rng.normal(0, jit, k), i,
                smag[det], "star")
    if n_same_night_bursts:
        keys = night_keys(exposures.mjd, sites)
        uk = np.unique(keys)
        for _ in range(n_same_night_bursts):
            sel = np.flatnonzero(keys == rng.choice(uk))
            ra, dec = _random_in_cap(rng, 1, exposures.ra_deg[sel[0]], exposures.dec_deg[sel[0]],
                                     0.8 * exposures.fov_radius_deg[sel[0]])
            for i in sel:
                add(ra + rng.normal(0, 0.05 / 3600, 1), dec + rng.normal(0, 0.05 / 3600, 1), i, [20.0], "burst")
    cols = [np.concatenate([p[k] for p in parts]) for k in range(9)]
    ra, dec, mjd, mag, band, exp, kind, site, ml = cols
    n = len(ra)
    snr = 5.0 * 10 ** (-0.4 * (mag - np.where(np.isfinite(ml), ml, 22.0)))
    return DetectionTable(
        det_id=[f"N{i:07d}" for i in range(n)], ra_deg=np.mod(ra, 360.0), dec_deg=dec, mjd=mjd, mag=mag,
        mag_err=1.0857 / snr, band=band, exposure_id=exp, survey=survey,
        extra={"injected": np.zeros(n, bool), "inj_id": -np.ones(n, np.int64), "truth": kind.astype("U16"),
               "obs_code": site.astype("U8"), "pos_err_arcsec": np.full(n, np.nan)})


@dataclass(frozen=True)
class InjectionModel:
    """Detection model for injected sources (all synthetic):
    p(detect) = p_max / (1 + exp((m - maglim - m50_offset) / width));
    SNR = snr_at_maglim * 10^(-0.4 (m - maglim)); sigma_pos = sqrt(floor^2 + (0.6 FWHM / SNR)^2);
    mag_err = 1.0857 / SNR. Object magnitudes are r-band AB; ``colors`` give band - r."""

    m50_offset_mag: float = 0.0
    rolloff_width_mag: float = 0.15
    p_max: float = 0.95
    snr_at_maglim: float = 5.0
    fwhm_arcsec: float = 1.1
    astrometric_floor_arcsec: float = 0.03
    colors: tuple = (("g", 0.65), ("r", 0.0), ("i", -0.2), ("z", -0.3), ("y", -0.35), ("VR", 0.1))


@dataclass
class SyntheticObject:
    x0: np.ndarray  # barycentric AU at mjd_tt_ref
    v0: np.ndarray  # AU/yr
    mjd_tt_ref: float
    mag_r: float
    inj_id: int

    @property
    def r_au(self) -> float:
        return float(np.linalg.norm(self.x0))


def _box_bounds(box) -> tuple[float, float, float, float]:
    """(ra_min, ra_width, dec_min, dec_max) of an RA/Dec box with attributes ra_min, ra_max, dec_min,
    dec_max (``ra_min > ra_max`` wraps through RA = 0, as ``ps1.Box``)."""
    w = (box.ra_max - box.ra_min) % 360.0
    if w == 0 and box.ra_max != box.ra_min:
        w = 360.0
    return float(box.ra_min), float(w), float(box.dec_min), float(box.dec_max)


def _random_in_box(rng: np.random.Generator, n: int, box) -> tuple[np.ndarray, np.ndarray]:
    """Uniform on the sphere inside an RA/Dec box."""
    ra0, w, d0, d1 = _box_bounds(box)
    ra = (ra0 + rng.uniform(0, w, n)) % 360.0
    dec = np.degrees(np.arcsin(rng.uniform(math.sin(math.radians(d0)), math.sin(math.radians(d1)), n)))
    return ra, dec


def _in_box(box, ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    ra0, w, d0, d1 = _box_bounds(box)
    return (((np.asarray(ra) - ra0) % 360.0) <= w) & (np.asarray(dec) >= d0) & (np.asarray(dec) <= d1)


def random_bound_objects(n: int, r_au: float | Sequence[float], mag_r: float | Sequence[float], *, ra_deg: float,
                         dec_deg: float, radius_deg: float, mjd_ref: float, seed: int = 0,
                         vt_frac_range: tuple[float, float] = (0.2, 1.2), rdot_frac: float = 0.5,
                         id_offset: int = 0, box=None) -> list[SyntheticObject]:
    """SIMULATION: bound orbits whose geocentric position at ``mjd_ref`` lies in a cap of ``radius_deg``
    (or, when ``box`` is given, uniformly in that RA/Dec box; ``ra_deg``/``dec_deg``/``radius_deg``
    are then ignored). Tangential speed U(vt_frac_range) * v_circ (capped at 0.95 v_esc), random
    direction; radial speed U(-1, 1) * rdot_frac * remaining bound budget."""
    rng = np.random.default_rng(seed)
    r_arr = np.broadcast_to(np.asarray(r_au, float), (n,))
    m_arr = np.broadcast_to(np.asarray(mag_r, float), (n,))
    if box is None:
        ra, dec = _random_in_cap(rng, n, ra_deg, dec_deg, radius_deg)
    else:
        ra, dec = _random_in_box(rng, n, box)
    x = _project_to_sphere(radec_to_vec(ra, dec), earth_barycentric_au(np.full(n, mjd_ref)), r_arr)
    tt_ref = float(utc_to_tt_mjd(mjd_ref))
    out = []
    for k in range(n):
        r = float(r_arr[k])
        vc, ve = math.sqrt(GM_BARY / r), math.sqrt(2 * GM_BARY / r)
        u = x[k] / r
        b = tangent_basis_vec(u)
        vt = min(rng.uniform(*vt_frac_range) * vc, 0.95 * ve)
        th = rng.uniform(0, 2 * np.pi)
        vr = rdot_frac * rng.uniform(-1, 1) * math.sqrt(max((0.95 * ve) ** 2 - vt * vt, 0.0))
        v = vt * (math.cos(th) * b[1] + math.sin(th) * b[2]) + vr * u
        out.append(SyntheticObject(x0=x[k].copy(), v0=v, mjd_tt_ref=tt_ref, mag_r=float(m_arr[k]), inj_id=id_offset + k))
    return out


def _empty_like_injection(survey: str) -> DetectionTable:
    return DetectionTable(det_id=[], ra_deg=[], dec_deg=[], mjd=[], mag=[], mag_err=[], band=[], exposure_id=[],
                          survey=survey, extra={"injected": np.zeros(0, bool), "inj_id": np.zeros(0, np.int64),
                                                "truth": np.zeros(0, "U16"), "obs_code": np.zeros(0, "U8"),
                                                "pos_err_arcsec": np.zeros(0)})


def _coverage_lookup(exposures: ExposureTable, coverage):
    """Sorted (exposure row, cell key) codes of a per-exposure occupied-cell map (``ps1.Coverage``:
    attributes cell_deg, exposure_id, offsets, keys and a ``cell_keys(ra, dec, cell_deg)`` method).
    Exposures absent from the map cover nothing."""
    row = {e: i for i, e in enumerate(exposures.exposure_id)}
    codes = []
    for k, e in enumerate(np.asarray(coverage.exposure_id).astype(str)):
        if e in row:
            keys = np.asarray(coverage.keys[coverage.offsets[k]:coverage.offsets[k + 1]], np.int64)
            codes.append(row[e] * (1 << 36) + keys)
    return np.unique(np.concatenate(codes)) if codes else np.zeros(0, np.int64)


def inject_synthetic_objects(exposures: ExposureTable, objects: Sequence[SyntheticObject],
                             model: InjectionModel = InjectionModel(), seed: int = 0,
                             survey: str = "synthetic_injection", coverage=None) -> DetectionTable:
    """SIMULATION: observe synthetic orbits at the given exposure epochs and footprints (two-body,
    light-time, topocentric). Rows carry ``extra['injected'] = True``, ``inj_id``, ``truth = 'INJ<id>'``
    and the true per-detection ``pos_err_arcsec``.

    Footprint: by default a disk of ``fov_radius_deg`` about each exposure centre (synthetic
    surveys). Pass ``coverage`` (a per-exposure occupied-cell map such as the ``ps1.Coverage``
    written by ``ps1.build_exposures``) to use the measured footprint instead; for PS1 the
    bounding disk of a region-clipped footprint over-counts covering exposures."""
    rng = np.random.default_rng(seed)
    sites = _exposure_sites(exposures)
    obs_pos = observer_barycentric_au(exposures.mjd, sites)
    mjd_tt = utc_to_tt_mjd(exposures.mjd)
    centers = radec_to_vec(exposures.ra_deg, exposures.dec_deg)
    cosr = np.cos(np.radians(exposures.fov_radius_deg))
    cov_codes = _coverage_lookup(exposures, coverage) if coverage is not None else None
    rows = np.arange(len(exposures), dtype=np.int64)
    colors = dict(model.colors)
    col = np.array([colors.get(str(b), 0.0) for b in exposures.band])
    ml = np.where(np.isfinite(exposures.maglim), exposures.maglim, 22.0)
    parts = []
    for obj in objects:
        d = astrometric_directions(obj.x0, obj.v0, obj.mjd_tt_ref, mjd_tt, obs_pos)
        u = d / np.linalg.norm(d, axis=1, keepdims=True)
        if cov_codes is None:
            inside = np.einsum("ij,ij->i", u, centers) >= cosr
        else:
            ra_u, dec_u = vec_to_radec(u)
            code = rows * (1 << 36) + coverage.cell_keys(ra_u, dec_u, coverage.cell_deg)
            pos = np.minimum(np.searchsorted(cov_codes, code), max(len(cov_codes) - 1, 0))
            inside = (cov_codes[pos] == code) if len(cov_codes) else np.zeros(len(code), bool)
        m = obj.mag_r + col
        p = model.p_max / (1 + np.exp((m - ml - model.m50_offset_mag) / model.rolloff_width_mag))
        det = inside & (rng.uniform(0, 1, len(m)) < p)
        k = int(det.sum())
        if k == 0:
            continue
        snr = model.snr_at_maglim * 10 ** (-0.4 * (m[det] - ml[det]))
        sig = np.sqrt(model.astrometric_floor_arcsec ** 2 + (0.6 * model.fwhm_arcsec / snr) ** 2)
        b = tangent_basis_vec(u[det].mean(axis=0))
        un = (u[det] + (rng.normal(0, 1, k) * sig / ARCSEC_PER_RAD)[:, None] * b[1]
              + (rng.normal(0, 1, k) * sig / ARCSEC_PER_RAD)[:, None] * b[2])
        ra, dec = vec_to_radec(un)
        merr = 1.0857 / snr
        parts.append((ra, dec, exposures.mjd[det], m[det] + rng.normal(0, 1, k) * merr, merr, exposures.band[det],
                      exposures.exposure_id[det], np.full(k, obj.inj_id), sig, sites[det]))
    if not parts:
        return _empty_like_injection(survey)
    ra, dec, mjd, mag, merr, band, exp, ids, sig, site = [np.concatenate([p[k] for p in parts]) for k in range(10)]
    n = len(ra)
    return DetectionTable(
        det_id=[f"INJ{ids[i]}_{i}" for i in range(n)], ra_deg=ra, dec_deg=dec, mjd=mjd, mag=mag, mag_err=merr,
        band=band, exposure_id=exp, survey=survey,
        extra={"injected": np.ones(n, bool), "inj_id": ids.astype(np.int64),
               "truth": np.array([f"INJ{i}" for i in ids], dtype="U16"), "obs_code": site.astype("U8"),
               "pos_err_arcsec": sig})


def merge_detection_tables(tables: Sequence[DetectionTable]) -> DetectionTable:
    """Concatenate tables whose ``extra`` keys differ, filling gaps (bool False, int -1, float nan, str '')."""
    protos: dict[str, np.ndarray] = {}
    for t in tables:
        for k, v in t.extra.items():
            protos.setdefault(k, np.asarray(v))
    filled = []
    for t in tables:
        extra = {}
        for k, proto in protos.items():
            if k in t.extra:
                v = np.asarray(t.extra[k])
            elif proto.dtype.kind == "b":
                v = np.zeros(len(t), bool)
            elif proto.dtype.kind in "iu":
                v = -np.ones(len(t), proto.dtype)
            elif proto.dtype.kind == "f":
                v = np.full(len(t), np.nan)
            else:
                v = np.full(len(t), "")
            extra[k] = v.astype(str) if v.dtype.kind in "US" else v
        filled.append(replace(t, extra=extra))
    return DetectionTable.concat(filled)


def injection_recovery(background: DetectionTable, exposures: ExposureTable, *, r_values: Sequence[float],
                       mag_values: Sequence[float], n_per_cell: int = 5, config: LinkConfig = LinkConfig(),
                       model: InjectionModel = InjectionModel(), seed: int = 0,
                       place_radius_deg: float | None = None, min_purity: float = 0.8,
                       box=None, coverage=None, inj_filter=None) -> dict:
    """SIMULATION: inject ``n_per_cell`` objects per (r, mag), run ``link`` once on background +
    injections, and report completeness. An object is recovered when one link holds >=
    config.min_nights of its nights and >= ``min_purity`` of that link's rows are that object.

    Placement: by default a cap of ``place_radius_deg`` about the mean exposure centre (synthetic
    tests). For a real search pass the searched RA/Dec ``box``: objects start uniformly in it at
    the median epoch, and injected detections outside it are dropped (the search never sees
    them), so objects can drift out. ``coverage`` is forwarded to ``inject_synthetic_objects``.
    ``inj_filter(injected_table) -> bool mask`` applies the survey's own source selection (e.g.
    orphan selection against the full catalogue) to the injected rows before linking.

    ``detectable`` = objects with >= min_nights distinct nights detected and selected (the ceiling
    any linker could reach); ``completeness`` = recovered / injected; ``efficiency`` = recovered /
    detectable.
    """
    c = vec_to_radec(radec_to_vec(exposures.ra_deg, exposures.dec_deg).mean(axis=0))
    rad = place_radius_deg if place_radius_deg is not None else 0.6 * float(np.median(exposures.fov_radius_deg))
    mjd_ref = float(np.median(exposures.mjd))
    objs: list[SyntheticObject] = []
    cell_of: dict[int, tuple[int, int]] = {}
    for i, r in enumerate(r_values):
        for j, m in enumerate(mag_values):
            new = random_bound_objects(n_per_cell, r, m, ra_deg=float(c[0]), dec_deg=float(c[1]), radius_deg=rad,
                                       mjd_ref=mjd_ref, seed=seed * 1000003 + i * 1009 + j, id_offset=len(objs),
                                       box=box)
            for o in new:
                cell_of[o.inj_id] = (i, j)
            objs.extend(new)
    inj = inject_synthetic_objects(exposures, objs, model, seed=seed + 7, coverage=coverage)
    n_inj_raw = len(inj)
    if len(inj) and box is not None:
        inj = inj.select(_in_box(box, inj.ra_deg, inj.dec_deg))
    n_inj_in_box = len(inj)
    if len(inj) and inj_filter is not None:
        inj = inj.select(np.asarray(inj_filter(inj), bool))
    table = merge_detection_tables([background, inj]) if len(inj) else background
    diag: dict = {}
    links = link(table, config, diagnostics=diag)
    inj_id = np.asarray(table.extra["inj_id"]) if "inj_id" in table.extra else -np.ones(len(table), int)
    keys = night_keys(np.asarray(table.mjd), _site_codes(table))
    shape = (len(r_values), len(mag_values))
    injected, detectable, recovered = np.zeros(shape, int), np.zeros(shape, int), np.zeros(shape, int)
    for o in objs:
        i, j = cell_of[o.inj_id]
        injected[i, j] += 1
        if len(np.unique(keys[inj_id == o.inj_id])) >= config.min_nights:
            detectable[i, j] += 1
    r_fit: dict[int, tuple[float, float, float]] = {}
    for lk in links:
        ids = inj_id[lk.det_index]
        vals, cnt = np.unique(ids[ids >= 0], return_counts=True)
        if not len(vals):
            continue
        best = int(vals[np.argmax(cnt)])
        if (cnt.max() / len(ids) >= min_purity and best not in r_fit
                and len(np.unique(keys[lk.det_index[ids == best]])) >= config.min_nights):
            o = objs[best]  # true distance at the link's reference epoch
            r_true = float(np.linalg.norm(kepler_propagate(o.x0, o.v0, [(lk.state[2] - o.mjd_tt_ref) / DAYS_PER_YR])[0]))
            r_fit[best] = (lk.r_au, lk.r_err_au, r_true)
            recovered[cell_of[best]] += 1
    return {
        "empirical_tag": "simulation (synthetic bound orbits injected at exposure epochs)",
        "r_values": list(r_values), "mag_values": list(mag_values), "injected": injected,
        "detectable": detectable, "recovered": recovered, "completeness": recovered / np.maximum(injected, 1),
        "efficiency": np.where(detectable > 0, recovered / np.maximum(detectable, 1), np.nan),
        "r_fit": r_fit, "n_links": len(links), "n_links_without_injection": sum(1 for l in links if l.n_injected == 0),
        "n_inj_rows": {"observed": n_inj_raw, "in_box": n_inj_in_box, "selected": len(inj)},
        "diagnostics": diag,
    }
