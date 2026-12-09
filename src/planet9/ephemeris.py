"""Barycentric element conversion and a Cassini/Saturn tidal-quadrupole constraint on Planet Nine.

Part 1 (measurement-frame transformation): JPL SBDB serves *heliocentric* osculating elements.
The Sun orbits the solar-system barycentre (SSB) at ~0.001-0.01 AU and ~9-16 m/s, mostly from
Jupiter and Saturn. For eTNOs near perihelion this velocity offset shifts the osculating
semi-major axis by several AU (da ~ 2 a^2 v dv / mu). Barycentric elements are the quasi-
conserved quantities that matter for long-term dynamics and for a > 250 AU sample cuts.

This module carries a self-contained giant-planet ephemeris (Standish/JPL "Keplerian elements
for approximate positions of the major planets", Table 1, valid 1800-2050 AD, J2000 ecliptic),
so it does not depend on ``dynamics.py``. Terrestrial planets (sum ~6e-6 M_sun) are ignored;
their SSB contribution is < 3e-6 AU.

Part 2 (simulation): a planet of mass m at distance r9 along unit vector u exerts a tidal
quadrupole on Saturn's heliocentric orbit, a = (G m / r9^3) (3 (r.u) u - r). We integrate the
linearized perturbed-minus-unperturbed Saturn orbit over the Cassini 2004-2017 baseline,
project onto a range observable, remove everything absorbable by refitting Saturn's six orbital
elements, and report the post-fit RMS range residual against the ~20-50 m Cassini floor
(Fienga et al. 2016, 2020; Holman & Payne 2016). Because the response is exactly linear in the
tidal tensor, unit-tensor responses are computed once and cached, which makes sky grids cheap.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
import math
from typing import Sequence

import numpy as np
from scipy.integrate import solve_ivp
from scipy.stats import chi2

from planet9.catalog import TNOObject

# --------------------------------------------------------------------------------------
# constants
# --------------------------------------------------------------------------------------

GAUSS_K = 0.01720209895                      # AU^{3/2} day^{-1} M_sun^{-1/2}
GM_SUN_AU3_D2 = GAUSS_K**2                   # AU^3 / day^2 (SBDB heliocentric convention)
DAYS_PER_YEAR = 365.25
GM_SUN_AU3_YR2 = GM_SUN_AU3_D2 * DAYS_PER_YEAR**2
AU_M = 1.495978707e11
DAY_S = 86400.0
YEAR_S = DAYS_PER_YEAR * DAY_S
AU_PER_DAY_TO_M_S = AU_M / DAY_S
AU_PER_YR2_TO_M_S2 = AU_M / YEAR_S**2
J2000_JD = 2451545.0
OBLIQUITY_J2000_DEG = 23.439281
M_EARTH_SUN = 1.0 / 332946.0487              # Earth mass in solar masses (GM ratio, DE440)

# Sun / planet-system mass ratios (IAU 2015 / DE440 system masses incl. satellites)
PLANET_MASS_RATIO = {
    "jupiter": 1.0 / 1047.348644,
    "saturn": 1.0 / 3497.9018,
    "uranus": 1.0 / 22902.98,
    "neptune": 1.0 / 19412.26,
}
GIANT_PLANETS = ("jupiter", "saturn", "uranus", "neptune")
SUM_GIANT_MASS = sum(PLANET_MASS_RATIO[p] for p in GIANT_PLANETS)
MU_BARY_AU3_D2 = GM_SUN_AU3_D2 * (1.0 + SUM_GIANT_MASS)

# Standish (JPL) Table 1, 1800-2050 AD. Columns: a [AU], e, I [deg], L [deg], varpi [deg], Omega [deg]
# followed by their rates per Julian century.
_STANDISH = {
    "emb": (
        (1.00000261, 0.01671123, -0.00001531, 100.46457166, 102.93768193, 0.0),
        (0.00000562, -0.00004392, -0.01294668, 35999.37244981, 0.32327364, 0.0),
    ),
    "jupiter": (
        (5.20288700, 0.04838624, 1.30439695, 34.39644051, 14.72847983, 100.47390909),
        (-0.00011607, -0.00013253, -0.00183714, 3034.74612775, 0.21252668, 0.20469106),
    ),
    "saturn": (
        (9.53667594, 0.05386179, 2.48599187, 49.95424423, 92.59887831, 113.66242448),
        (-0.00125060, -0.00050991, 0.00193609, 1222.49362201, -0.41897216, -0.28867794),
    ),
    "uranus": (
        (19.18916464, 0.04725744, 0.77263783, 313.23810451, 170.95427630, 74.01692503),
        (-0.00196176, -0.00004397, -0.00242939, 428.48202785, 0.40805281, 0.04240589),
    ),
    "neptune": (
        (30.06992276, 0.00859048, 1.77004347, -55.12002969, 44.96476227, 131.78422574),
        (0.00026291, 0.00005105, 0.00035372, 218.45945325, -0.32241464, -0.00508664),
    ),
}

CASSINI_START_JD = 2453187.0                 # 2004-07-01, Saturn orbit insertion
CASSINI_END_JD = 2458011.0                   # 2017-09-15, Grand Finale
SATURN_A_AU = 9.537
SATURN_PERIOD_YR = 29.457
CASSINI_RANGE_FLOOR_M = 30.0
DEFAULT_OBSERVABLE = "earth_range"
DEFAULT_FIT_BASIS = "stm"
CASSINI_MODEL_TAG = "simulation / linearized tidal-quadrupole ephemeris model (not full INPOP/DE440 global fit)"
BARYCENTRIC_TAG = (
    "measurement (deterministic heliocentric->SSB frame transformation of JPL SBDB osculating elements; "
    "giant-planet Standish mean-element ephemeris)"
)


# --------------------------------------------------------------------------------------
# two-body machinery
# --------------------------------------------------------------------------------------

def solve_kepler(mean_anomaly_rad: float, e: float, tol: float = 1e-14, max_iter: int = 100) -> float:
    """Solve M = E - e sin E (elliptic) or M = e sinh F - F (hyperbolic) by safeguarded Newton.

    Returns the eccentric (or hyperbolic) anomaly. Residual is guaranteed < 1e-12 rad.
    """
    if e < 1.0:
        m = math.remainder(mean_anomaly_rad, 2.0 * math.pi)  # [-pi, pi]
        ecc = m + math.copysign(0.85 * e, math.sin(m)) if e > 0.8 else m
        for _ in range(max_iter):
            f = ecc - e * math.sin(ecc) - m
            step = f / (1.0 - e * math.cos(ecc))
            ecc -= step
            if abs(step) < tol:
                break
        if abs(ecc - e * math.sin(ecc) - m) > 1e-12:
            raise RuntimeError(f"Kepler solver failed to converge (M={mean_anomaly_rad}, e={e})")
        return ecc + (mean_anomaly_rad - m)
    m = mean_anomaly_rad
    h = math.asinh(m / e)
    for _ in range(max_iter):
        f = e * math.sinh(h) - h - m
        step = f / (e * math.cosh(h) - 1.0)
        h -= step
        if abs(step) < tol * max(1.0, abs(h)):
            break
    if abs(e * math.sinh(h) - h - m) > 1e-12 * max(1.0, abs(m)):
        raise RuntimeError(f"hyperbolic Kepler solver failed (M={m}, e={e})")
    return h


def _rotation_pqw_to_ecliptic(i_rad: float, om_rad: float, w_rad: float) -> np.ndarray:
    co, so = math.cos(om_rad), math.sin(om_rad)
    cw, sw = math.cos(w_rad), math.sin(w_rad)
    ci, si = math.cos(i_rad), math.sin(i_rad)
    return np.array(
        [
            [co * cw - so * sw * ci, -co * sw - so * cw * ci, so * si],
            [so * cw + co * sw * ci, -so * sw + co * cw * ci, -co * si],
            [sw * si, cw * si, ci],
        ]
    )


def elements_to_state(
    a: float, e: float, i_deg: float, om_deg: float, w_deg: float, ma_deg: float, mu: float
) -> tuple[np.ndarray, np.ndarray]:
    """Osculating elements -> Cartesian (r, v) in the ecliptic frame. Units follow ``mu``.

    Hyperbolic orbits use a < 0 and e > 1 with ``ma_deg`` the hyperbolic mean anomaly.
    """
    rot = _rotation_pqw_to_ecliptic(math.radians(i_deg), math.radians(om_deg), math.radians(w_deg))
    m = math.radians(ma_deg)
    if e < 1.0:
        ecc = solve_kepler(m, e)
        b_fac = math.sqrt(1.0 - e * e)
        r_pqw = np.array([a * (math.cos(ecc) - e), a * b_fac * math.sin(ecc), 0.0])
        r = a * (1.0 - e * math.cos(ecc))
        fac = math.sqrt(mu * a) / r
        v_pqw = np.array([-fac * math.sin(ecc), fac * b_fac * math.cos(ecc), 0.0])
    else:
        if a >= 0.0:
            raise ValueError("hyperbolic orbit requires a < 0")
        h = solve_kepler(m, e)
        b_fac = math.sqrt(e * e - 1.0)
        r_pqw = np.array([a * (math.cosh(h) - e), -a * b_fac * math.sinh(h), 0.0])
        r = a * (1.0 - e * math.cosh(h))
        fac = math.sqrt(-mu * a) / r
        v_pqw = np.array([-fac * math.sinh(h), fac * b_fac * math.cosh(h), 0.0])
    return rot @ r_pqw, rot @ v_pqw


@dataclass(frozen=True)
class OsculatingElements:
    a: float          # AU (negative if unbound)
    e: float
    i: float          # deg
    q: float          # AU
    ad: float         # AU (inf if unbound)
    om: float         # deg
    w: float          # deg
    ma: float         # deg (hyperbolic mean anomaly if unbound)

    @property
    def varpi(self) -> float:
        return (self.om + self.w) % 360.0


def state_to_elements(r_vec: np.ndarray, v_vec: np.ndarray, mu: float) -> OsculatingElements:
    """Cartesian (r, v) -> osculating elements for gravitational parameter ``mu``."""
    r_vec = np.asarray(r_vec, dtype=float)
    v_vec = np.asarray(v_vec, dtype=float)
    r = float(np.linalg.norm(r_vec))
    v2 = float(v_vec @ v_vec)
    h_vec = np.cross(r_vec, v_vec)
    h = float(np.linalg.norm(h_vec))
    e_vec = np.cross(v_vec, h_vec) / mu - r_vec / r
    e = float(np.linalg.norm(e_vec))
    inv_a = 2.0 / r - v2 / mu
    a = 1.0 / inv_a
    inc = math.acos(max(-1.0, min(1.0, h_vec[2] / h)))
    n_vec = np.array([-h_vec[1], h_vec[0], 0.0])
    n = float(np.linalg.norm(n_vec))
    if n > 1e-14 * h:
        om = math.atan2(n_vec[1], n_vec[0])
        w = math.atan2(float(np.cross(n_vec, e_vec) @ h_vec) / h, float(n_vec @ e_vec))
    else:  # equatorial: node undefined, put perihelion longitude into w
        om = 0.0
        w = math.atan2(e_vec[1], e_vec[0]) * (1.0 if h_vec[2] >= 0 else -1.0)
    rv = float(r_vec @ v_vec)
    q = h * h / (mu * (1.0 + e))
    if e < 1.0:
        ecc = math.atan2(rv / math.sqrt(mu * a), 1.0 - r / a)
        ma = math.degrees(ecc - e * math.sin(ecc)) % 360.0
        ad = a * (1.0 + e)
    else:
        hyp = math.asinh(rv / (e * math.sqrt(-mu * a)))
        ma = math.degrees(e * math.sinh(hyp) - hyp)
        ad = math.inf
    return OsculatingElements(
        a=a, e=e, i=math.degrees(inc), q=q, ad=ad,
        om=math.degrees(om) % 360.0, w=math.degrees(w) % 360.0, ma=ma,
    )


# --------------------------------------------------------------------------------------
# giant-planet ephemeris and SSB offset
# --------------------------------------------------------------------------------------

def standish_elements(body: str, jd: float) -> tuple[float, float, float, float, float, float]:
    """Mean J2000-ecliptic elements (a, e, i, Omega, omega, M) [AU, -, deg x4] at Julian date ``jd``."""
    base, rate = _STANDISH[body]
    t_cy = (jd - J2000_JD) / 36525.0
    a, e, inc, lam, varpi, node = (b + r * t_cy for b, r in zip(base, rate))
    return a, e, inc, node % 360.0, (varpi - node) % 360.0, (lam - varpi) % 360.0


def planet_heliocentric_state(body: str, jd: float) -> tuple[np.ndarray, np.ndarray]:
    """Heliocentric J2000 ecliptic (r [AU], v [AU/day]) of a planet from Standish mean elements."""
    a, e, inc, node, argp, ma = standish_elements(body, jd)
    mass = PLANET_MASS_RATIO.get(body, 0.0)
    return elements_to_state(a, e, inc, node, argp, ma, GM_SUN_AU3_D2 * (1.0 + mass))


def ssb_offset(jd: float) -> tuple[np.ndarray, np.ndarray]:
    """Heliocentric position [AU] and velocity [AU/day] of the solar-system barycentre.

    r_ssb = sum(m_j r_j) / M_total, v_ssb = sum(m_j v_j) / M_total, with M_total = M_sun + sum m_j.
    Barycentric state of any body is then (r_hel - r_ssb, v_hel - v_ssb).
    """
    r_acc = np.zeros(3)
    v_acc = np.zeros(3)
    for body in GIANT_PLANETS:
        r_j, v_j = planet_heliocentric_state(body, jd)
        r_acc += PLANET_MASS_RATIO[body] * r_j
        v_acc += PLANET_MASS_RATIO[body] * v_j
    denom = 1.0 + SUM_GIANT_MASS
    return r_acc / denom, v_acc / denom


# --------------------------------------------------------------------------------------
# TNO frame conversion
# --------------------------------------------------------------------------------------

def _precise_a_e(obj: TNOObject) -> tuple[float, float]:
    """Recover a, e at full precision from q and ad when they are consistent with the rounded a.

    SBDB rounds a and e to 4 significant figures but q and ad to 5-6, so for e ~ 0.98 objects
    (a = q / (1 - e)) the rounded e alone misplaces a by ~0.4%.
    """
    q, ad = obj.q, obj.ad
    if math.isfinite(ad) and ad > q > 0.0:
        a = 0.5 * (q + ad)
        if abs(a - obj.a) <= 5e-3 * obj.a + 1e-3:
            return a, (ad - q) / (ad + q)
    return obj.a, obj.e


def tno_state(obj: TNOObject, mu: float = GM_SUN_AU3_D2) -> tuple[np.ndarray, np.ndarray]:
    """Cartesian state (AU, AU/day) of a TNOObject's elements, interpreted with parameter ``mu``."""
    a, e = _precise_a_e(obj)
    return elements_to_state(a, e, obj.i, obj.om, obj.w, obj.ma, mu)


def _with_elements(obj: TNOObject, el: OsculatingElements) -> TNOObject:
    return replace(obj, a=el.a, e=el.e, i=el.i, q=el.q, ad=el.ad, om=el.om, w=el.w, ma=el.ma % 360.0 if el.e < 1 else el.ma)


def to_barycentric_tno(obj: TNOObject) -> TNOObject:
    """Return a new TNOObject carrying barycentric osculating elements at the same epoch.

    Identity fields (pdes, names, H, arc, class) are unchanged so downstream joins on pdes work.
    The heliocentric state uses mu = GM_sun (SBDB convention); the barycentric elements use
    mu_total = GM_sun (1 + sum of giant-planet masses).
    """
    r_hel, v_hel = tno_state(obj, GM_SUN_AU3_D2)
    r_ssb, v_ssb = ssb_offset(obj.epoch_jd)
    el = state_to_elements(r_hel - r_ssb, v_hel - v_ssb, MU_BARY_AU3_D2)
    return _with_elements(obj, el)


def from_barycentric_tno(obj_bary: TNOObject) -> TNOObject:
    """Inverse of :func:`to_barycentric_tno` (barycentric elements -> heliocentric elements)."""
    r_b, v_b = elements_to_state(
        obj_bary.a, obj_bary.e, obj_bary.i, obj_bary.om, obj_bary.w, obj_bary.ma, MU_BARY_AU3_D2
    )
    r_ssb, v_ssb = ssb_offset(obj_bary.epoch_jd)
    el = state_to_elements(r_b + r_ssb, v_b + v_ssb, GM_SUN_AU3_D2)
    return _with_elements(obj_bary, el)


def convert_catalog_to_barycentric(objects: Sequence[TNOObject]) -> list[TNOObject]:
    """Convert every object to barycentric elements (SSB offset cached per epoch)."""
    cache: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    out: list[TNOObject] = []
    for obj in objects:
        if obj.epoch_jd not in cache:
            cache[obj.epoch_jd] = ssb_offset(obj.epoch_jd)
        r_ssb, v_ssb = cache[obj.epoch_jd]
        r_hel, v_hel = tno_state(obj, GM_SUN_AU3_D2)
        el = state_to_elements(r_hel - r_ssb, v_hel - v_ssb, MU_BARY_AU3_D2)
        out.append(_with_elements(obj, el))
    return out


LANDMARK_OBJECTS = {
    "90377": "Sedna",
    "2012 VP113": "2012 VP113",
    "541132": "Leleakuhonua (2015 TG387)",
    "2023 KQ14": "2023 KQ14 (Ammonite)",
    "2013 SY99": "2013 SY99",
    "2014 FE72": "2014 FE72",
}


def _wrap180(x: float) -> float:
    return (x + 180.0) % 360.0 - 180.0


def barycentric_shift_diagnostics(
    objects: Sequence[TNOObject],
    *,
    a_boundary: float = 250.0,
    a_detached_min: float = 150.0,
    q_detached_min: float = 40.0,
    top_n: int = 10,
) -> dict:
    """Quantify how the heliocentric -> barycentric conversion moves a, q, varpi.

    Reports summary statistics for all objects and for detached eTNOs (q > q_detached_min and
    a > a_detached_min in either frame), lists objects whose a crosses ``a_boundary``, tabulates
    landmark sednoids/eTNOs, and gives sample-size changes under common cuts.
    """
    bary = convert_catalog_to_barycentric(objects)
    rows = []
    for h, b in zip(objects, bary):
        a_h, _ = _precise_a_e(h)
        rows.append(
            {
                "pdes": h.pdes,
                "full_name": h.full_name,
                "a_hel": a_h,
                "a_bary": b.a,
                "da": b.a - a_h,
                "q_hel": h.q,
                "q_bary": b.q,
                "dq": b.q - h.q,
                "e_hel": h.e,
                "e_bary": b.e,
                "i_hel": h.i,
                "i_bary": b.i,
                "varpi_hel": h.varpi,
                "varpi_bary": b.varpi,
                "dvarpi": _wrap180(b.varpi - h.varpi),
                "unbound_bary": b.e >= 1.0,
            }
        )

    def _stats(sub: list[dict]) -> dict:
        if not sub:
            return {"n": 0}
        da = np.array([r["da"] for r in sub])
        dq = np.array([r["dq"] for r in sub])
        dv = np.array([r["dvarpi"] for r in sub])
        fa = np.array([r["da"] / r["a_hel"] for r in sub])
        return {
            "n": len(sub),
            "median_abs_da_au": float(np.median(np.abs(da))),
            "max_abs_da_au": float(np.max(np.abs(da))),
            "median_abs_frac_da": float(np.median(np.abs(fa))),
            "median_abs_dq_au": float(np.median(np.abs(dq))),
            "max_abs_dq_au": float(np.max(np.abs(dq))),
            "median_abs_dvarpi_deg": float(np.median(np.abs(dv))),
            "max_abs_dvarpi_deg": float(np.max(np.abs(dv))),
        }

    detached = [
        r for r in rows
        if r["q_hel"] > q_detached_min and max(r["a_hel"], r["a_bary"]) > a_detached_min
    ]
    crossers = [
        {**r, "direction": "up" if r["a_bary"] > a_boundary else "down"}
        for r in rows
        if (r["a_hel"] - a_boundary) * (r["a_bary"] - a_boundary) < 0.0
    ]
    crossers.sort(key=lambda r: -abs(r["da"]))

    def _count(key_a: str, key_q: str, a_min: float, q_min: float) -> int:
        return sum(1 for r in rows if r[key_a] > a_min and r[key_q] > q_min)

    cuts = {}
    for label, a_min, q_min in [
        ("a>150,q>30", 150.0, 30.0),
        ("a>250,q>30", 250.0, 30.0),
        ("a>250,q>40", 250.0, 40.0),
        ("a>150,q>50 (sednoids)", 150.0, 50.0),
    ]:
        cuts[label] = {
            "n_hel": _count("a_hel", "q_hel", a_min, q_min),
            "n_bary": _count("a_bary", "q_bary", a_min, q_min),
        }

    by_pdes = {r["pdes"]: r for r in rows}
    landmarks = {
        name: by_pdes[p] for p, name in LANDMARK_OBJECTS.items() if p in by_pdes
    }
    top = sorted(detached, key=lambda r: -abs(r["da"]))[:top_n]
    return {
        "tag": BARYCENTRIC_TAG,
        "n_objects": len(rows),
        "n_unbound_bary": sum(r["unbound_bary"] for r in rows),
        "all": _stats(rows),
        "detached": _stats(detached),
        "a_boundary_au": a_boundary,
        "boundary_crossers": crossers,
        "landmarks": landmarks,
        "top_detached_da": top,
        "sample_sizes": cuts,
        "rows": rows,
    }


# --------------------------------------------------------------------------------------
# Saturn tidal quadrupole and Cassini range residual
# --------------------------------------------------------------------------------------

def ecliptic_unit_vector(lon_deg: float | np.ndarray, lat_deg: float | np.ndarray) -> np.ndarray:
    lon = np.radians(lon_deg)
    lat = np.radians(lat_deg)
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def equatorial_to_ecliptic_unit(ra_deg: float | np.ndarray, dec_deg: float | np.ndarray) -> np.ndarray:
    ra = np.radians(ra_deg)
    dec = np.radians(dec_deg)
    x = np.cos(dec) * np.cos(ra)
    y = np.cos(dec) * np.sin(ra)
    z = np.sin(dec)
    eps = math.radians(OBLIQUITY_J2000_DEG)
    ce, se = math.cos(eps), math.sin(eps)
    return np.stack([x, ce * y + se * z, -se * y + ce * z], axis=-1)


def tidal_coefficient_yr2(m_earth: float | np.ndarray, r_9_au: float | np.ndarray) -> np.ndarray:
    """G m_9 / r_9^3 in yr^-2."""
    return GM_SUN_AU3_YR2 * np.asarray(m_earth) * M_EARTH_SUN / np.asarray(r_9_au, dtype=float) ** 3


def tidal_tensor(m_earth: float, r_9_au: float, u_hat_9: Sequence[float]) -> np.ndarray:
    """Symmetric, traceless tidal tensor T = (G m / r^3)(3 u u^T - I) in yr^-2; a_tidal = T r."""
    u = np.asarray(u_hat_9, dtype=float)
    u = u / np.linalg.norm(u)
    return float(tidal_coefficient_yr2(m_earth, r_9_au)) * (3.0 * np.outer(u, u) - np.eye(3))


def saturn_tidal_acceleration(
    r_sat_vec: Sequence[float] | np.ndarray,
    m_earth: float,
    r_9_au: float,
    u_hat_9: Sequence[float],
) -> tuple[np.ndarray, np.ndarray]:
    """Tidal acceleration on Saturn (heliocentric, relative to the Sun) from a distant mass.

    a_tidal = (G m_9 / r_9^3) (3 (r_sat . u) u - r_sat). ``r_sat_vec`` may have shape (..., 3).
    Returns (acceleration in AU/yr^2, acceleration in m/s^2).
    """
    r = np.asarray(r_sat_vec, dtype=float)
    acc = r @ tidal_tensor(m_earth, r_9_au, u_hat_9).T
    return acc, acc * AU_PER_YR2_TO_M_S2


def _saturn_rhs(_t: float, y: np.ndarray, mu: float) -> np.ndarray:
    r = y[0:3]
    v = y[3:6]
    rn = math.sqrt(r @ r)
    rhat = r / rn
    grad = -mu / rn**3 * (np.eye(3) - 3.0 * np.outer(rhat, rhat))
    out = np.empty_like(y)
    out[0:3] = v
    out[3:6] = -mu * r / rn**3
    # homogeneous STM (6x6) followed by 9 forced responses to a = E_kl r
    blocks = y[6:].reshape(-1, 6)  # rows: 6 STM columns, then 9 forced variational states
    d_pos = blocks[:, 0:3]
    d_vel = blocks[:, 3:6]
    d_out = np.empty_like(blocks)
    d_out[:, 0:3] = d_vel
    d_out[:, 3:6] = d_pos @ grad.T
    forced = d_out[6:, 3:6]
    for idx in range(9):
        k, l = divmod(idx, 3)
        forced[idx, k] += r[l]
    out[6:] = d_out.ravel()
    return out


@dataclass(frozen=True)
class _ResponseBasis:
    t_yr: np.ndarray            # (N,)
    obs_unit: np.ndarray        # (9, N) observable response [AU] to unit tensor component E_kl [yr^-2]
    design: np.ndarray          # (N, 6) fit basis
    projector_perp: np.ndarray  # (N, N) residual-maker I - B B^+


@lru_cache(maxsize=16)
def _response_basis(
    span_yr: float, n_samples: int, start_jd: float, observable: str, fit_basis: str
) -> _ResponseBasis:
    mu = GM_SUN_AU3_YR2 * (1.0 + PLANET_MASS_RATIO["saturn"])
    r0, v0 = planet_heliocentric_state("saturn", start_jd)
    v0 = v0 * DAYS_PER_YEAR
    y0 = np.concatenate([r0, v0, np.eye(6).ravel(), np.zeros(9 * 6)])
    t_eval = np.linspace(0.0, span_yr, n_samples)
    sol = solve_ivp(
        _saturn_rhs, (0.0, span_yr), y0, t_eval=t_eval, method="DOP853",
        rtol=1e-11, atol=1e-14, args=(mu,),
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    y = sol.y  # (102, N)
    r_sat = y[0:3].T
    blocks = y[6:].reshape(15, 6, -1)  # (15 states, 6 components, N)
    stm_pos = blocks[:6, 0:3, :]       # (6, 3, N)
    forced_pos = blocks[6:, 0:3, :]    # (9, 3, N)

    if observable == "radial":
        los = r_sat / np.linalg.norm(r_sat, axis=1, keepdims=True)
    elif observable == "earth_range":
        r_e = np.array(
            [planet_heliocentric_state("emb", start_jd + t * DAYS_PER_YEAR)[0] for t in t_eval]
        )
        d = r_sat - r_e
        los = d / np.linalg.norm(d, axis=1, keepdims=True)
    else:
        raise ValueError(f"unknown observable {observable!r}")

    obs_unit = np.einsum("kcn,nc->kn", forced_pos, los)
    if fit_basis == "harmonic":
        n_sat = 2.0 * math.pi / SATURN_PERIOD_YR
        tc = t_eval - 0.5 * span_yr
        c, s = np.cos(n_sat * t_eval), np.sin(n_sat * t_eval)
        design = np.column_stack([np.ones_like(tc), tc, c, s, tc * c, tc * s])
    elif fit_basis == "stm":
        design = np.einsum("kcn,nc->nk", stm_pos, los)
    else:
        raise ValueError(f"unknown fit_basis {fit_basis!r}")
    design = design / np.linalg.norm(design, axis=0, keepdims=True)
    u_svd, s_svd, _ = np.linalg.svd(design, full_matrices=False)
    rank = int(np.sum(s_svd > 1e-10 * s_svd[0]))
    u_r = u_svd[:, :rank]
    proj = np.eye(n_samples) - u_r @ u_r.T
    return _ResponseBasis(t_yr=t_eval, obs_unit=obs_unit, design=design, projector_perp=proj)


@dataclass(frozen=True)
class CassiniResidual:
    sigma_range_m: float        # post-fit RMS range residual
    raw_rms_m: float            # RMS of un-fitted range perturbation
    raw_max_m: float            # max |un-fitted range perturbation|
    postfit_max_m: float
    absorption_ratio: float     # raw_rms / sigma_range
    tidal_accel_m_s2: float     # |a_tidal| at Saturn's start position
    t_yr: np.ndarray
    raw_m: np.ndarray
    residual_m: np.ndarray
    tag: str = CASSINI_MODEL_TAG


def _unit_tensor_shape(u: np.ndarray) -> np.ndarray:
    """(3 u u^T - I) for u of shape (..., 3) -> (..., 3, 3)."""
    u = u / np.linalg.norm(u, axis=-1, keepdims=True)
    return 3.0 * u[..., :, None] * u[..., None, :] - np.eye(3)


def cassini_residual_analysis(
    m_earth: float,
    r_9_au: float,
    lon_ecl_deg: float,
    lat_ecl_deg: float,
    span_yr: float = 13.0,
    *,
    n_samples: int = 600,
    start_jd: float = CASSINI_START_JD,
    observable: str = DEFAULT_OBSERVABLE,
    fit_basis: str = DEFAULT_FIT_BASIS,
) -> CassiniResidual:
    """Linearized Saturn range perturbation from a static tidal quadrupole, before and after refit.

    observable: "earth_range" (default; projection on the Earth-Saturn line of sight, Earth from
    Standish EMB elements, its own tidal perturbation ignored) or "radial" (heliocentric Saturn
    distance only).
    fit_basis: "stm" (default) = exact partials of the observable w.r.t. Saturn's 6 initial-state
    components, i.e. the true element-absorption space; or "harmonic" = [1, t, cos nt, sin nt,
    t cos nt, t sin nt]. The harmonic set is NOT the element-partial space: for a near-circular
    orbit the radial partials span only ~{1, cos nt, sin nt}, so the extra t-modulated columns
    soak up genuine quadrupole signal (radial+harmonic post-fit RMS is 30-500x below raw versus
    ~10-80x for the stm basis). Use it only as an optimistic lower bound on detectability.
    The planet's direction is held fixed over the span (P9 moves < 1 deg in 13 yr at r > 300 AU).
    """
    basis = _response_basis(float(span_yr), int(n_samples), float(start_jd), observable, fit_basis)
    shape = _unit_tensor_shape(ecliptic_unit_vector(lon_ecl_deg, lat_ecl_deg))
    coeff = float(tidal_coefficient_yr2(m_earth, r_9_au))
    raw = coeff * np.einsum("k,kn->n", shape.ravel(), basis.obs_unit) * AU_M
    resid = basis.projector_perp @ raw
    sigma = float(np.sqrt(np.mean(resid**2)))
    raw_rms = float(np.sqrt(np.mean(raw**2)))
    r_sat0, _ = planet_heliocentric_state("saturn", start_jd)
    _, acc_ms2 = saturn_tidal_acceleration(r_sat0, m_earth, r_9_au, ecliptic_unit_vector(lon_ecl_deg, lat_ecl_deg))
    return CassiniResidual(
        sigma_range_m=sigma,
        raw_rms_m=raw_rms,
        raw_max_m=float(np.max(np.abs(raw))),
        postfit_max_m=float(np.max(np.abs(resid))),
        absorption_ratio=raw_rms / sigma if sigma > 0 else math.inf,
        tidal_accel_m_s2=float(np.linalg.norm(acc_ms2)),
        t_yr=basis.t_yr,
        raw_m=raw,
        residual_m=resid,
    )


def cassini_range_residual_meters(
    m_earth: float,
    r_9_au: float,
    lon_ecl_deg: float,
    lat_ecl_deg: float,
    span_yr: float = 13.0,
    **kwargs: object,
) -> float:
    """Post-fit RMS Saturn range residual [m] (see :func:`cassini_residual_analysis`)."""
    return cassini_residual_analysis(m_earth, r_9_au, lon_ecl_deg, lat_ecl_deg, span_yr, **kwargs).sigma_range_m  # type: ignore[arg-type]


def _sigma_per_unit_coeff(u_ecl: np.ndarray, span_yr: float = 13.0, **kwargs: object) -> np.ndarray:
    """Post-fit RMS [m] per unit tidal coefficient (G m / r^3 = 1 yr^-2); vectorized over u (..., 3)."""
    basis = _response_basis(
        float(span_yr), int(kwargs.get("n_samples", 600)), float(kwargs.get("start_jd", CASSINI_START_JD)),
        str(kwargs.get("observable", DEFAULT_OBSERVABLE)), str(kwargs.get("fit_basis", DEFAULT_FIT_BASIS)),
    )
    resid_unit = basis.projector_perp @ basis.obs_unit.T  # (N, 9)
    shape = _unit_tensor_shape(np.asarray(u_ecl, dtype=float))
    lead = shape.shape[:-2]
    resid = shape.reshape(-1, 9) @ resid_unit.T * AU_M  # (M, N)
    return np.sqrt(np.mean(resid**2, axis=1)).reshape(lead)


def cassini_ephemeris_loglike(
    m_earth: float,
    r_9_au: float,
    lon_ecl_deg: float,
    lat_ecl_deg: float,
    sigma_cassini_m: float = CASSINI_RANGE_FLOOR_M,
    **kwargs: object,
) -> float:
    """Smooth Gaussian log-likelihood: ln L = -0.5 (sigma_range / sigma_cassini)^2 (Delta chi^2, 1 dof).

    Treats the post-fit RMS signal as unabsorbed structure that an ephemeris fit with a
    ``sigma_cassini_m`` range floor would see; 0 means no penalty.
    """
    s = cassini_range_residual_meters(m_earth, r_9_au, lon_ecl_deg, lat_ecl_deg, **kwargs)
    return -0.5 * (s / sigma_cassini_m) ** 2


def exclusion_probability_from_sigma(sigma_range_m: float | np.ndarray, sigma_cassini_m: float = CASSINI_RANGE_FLOOR_M) -> np.ndarray:
    """Confidence with which a configuration is disfavoured: chi2_1 CDF of (sigma / sigma_cassini)^2."""
    return chi2.cdf((np.asarray(sigma_range_m) / sigma_cassini_m) ** 2, df=1)


def exclusion_probability(
    m_earth: float,
    r_9_au: float,
    lon_ecl_deg: float,
    lat_ecl_deg: float,
    sigma_cassini_m: float = CASSINI_RANGE_FLOOR_M,
    **kwargs: object,
) -> float:
    """chi2_1 CDF of the Cassini Delta chi^2 (0.68 at sigma_range = sigma_cassini, 0.95 at 2x)."""
    s = cassini_range_residual_meters(m_earth, r_9_au, lon_ecl_deg, lat_ecl_deg, **kwargs)
    return float(exclusion_probability_from_sigma(s, sigma_cassini_m))


def r_min_au(
    ra_deg: float | np.ndarray,
    dec_deg: float | np.ndarray,
    m_earth: float,
    sigma_threshold_m: float = CASSINI_RANGE_FLOOR_M,
    **kwargs: object,
) -> np.ndarray:
    """Minimum distance [AU] allowed by the Cassini threshold, from sigma ∝ m / r^3 exactly.

    r_min = (G m S(u) / sigma_threshold)^(1/3), with S(u) the post-fit RMS per unit tidal coefficient.
    """
    s_unit = _sigma_per_unit_coeff(equatorial_to_ecliptic_unit(ra_deg, dec_deg), **kwargs)
    gm = GM_SUN_AU3_YR2 * m_earth * M_EARTH_SUN
    return np.cbrt(gm * s_unit / sigma_threshold_m)


def evaluate_ephemeris_sky_grid(
    m_earth: float = 6.0,
    r_9_au: float = 400.0,
    ra_step_deg: float = 15.0,
    dec_step_deg: float = 10.0,
    sigma_threshold_m: float = CASSINI_RANGE_FLOOR_M,
    **kwargs: object,
) -> dict:
    """RA/Dec grid of post-fit Saturn range residuals and Cassini minimum allowed distance.

    Arrays have shape (n_dec, n_ra). The quadrupole is symmetric under u -> -u, so the map is
    antipodally symmetric.
    """
    ra = np.arange(0.0, 360.0, ra_step_deg)
    dec = np.arange(-90.0, 90.0 + 1e-9, dec_step_deg)
    ra_g, dec_g = np.meshgrid(ra, dec)
    u = equatorial_to_ecliptic_unit(ra_g, dec_g)
    s_unit = _sigma_per_unit_coeff(u, **kwargs)
    sigma = float(tidal_coefficient_yr2(m_earth, r_9_au)) * s_unit
    gm = GM_SUN_AU3_YR2 * m_earth * M_EARTH_SUN
    rmin = np.cbrt(gm * s_unit / sigma_threshold_m)
    return {
        "tag": CASSINI_MODEL_TAG,
        "m_earth": m_earth,
        "r_9_au": r_9_au,
        "sigma_threshold_m": sigma_threshold_m,
        "ra_deg": ra,
        "dec_deg": dec,
        "sigma_range_m": sigma,
        "r_min_au": rmin,
        "exclusion_probability": exclusion_probability_from_sigma(sigma, sigma_threshold_m),
        "r_min_range_au": (float(rmin.min()), float(rmin.max())),
        "sigma_range_m_range": (float(sigma.min()), float(sigma.max())),
    }
