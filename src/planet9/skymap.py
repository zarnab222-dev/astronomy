"""Sky-plane predictions, approximate survey exclusion masks, and search-tile ranking for Planet Nine.

Empirical tag: SIMULATION / MODEL-DEPENDENT INFERENCE. The survey masks below are approximated
literature footprints modelled after Brown, Holman & Batygin (2024, AJ 167, 146); they are NOT
raw pixel-level survey completeness maps. Depths are single nominal V-band-equivalent limits per
survey, colour terms are ignored, and no cadence / linking efficiency is modelled.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import math
from typing import Sequence

import numpy as np

from planet9.dynamics import (
    EMPIRICAL_STATUS,
    GM_SUN,
    Planet9Params,
    elements_to_cartesian,
)

# --------------------------------------------------------------------------------------------
# J2000 coordinate transforms
# --------------------------------------------------------------------------------------------

OBLIQUITY_J2000_DEG = 23.4392911  # IAU 1976 mean obliquity at J2000.0 (84381.448 arcsec)

# ICRS/J2000 equatorial -> IAU 1958 Galactic rotation matrix (ESA 1997, Hipparcos Catalogue
# Vol. 1, eq. 1.5.11): NGP at RA 192.85948 deg, Dec +27.12825 deg, node angle 32.93192 deg.
EQUATORIAL_TO_GALACTIC_MATRIX = np.array(
    [
        [-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
        [+0.4941094278755837, -0.4448296299600112, +0.7469822444972189],
        [-0.8676661490190047, -0.1980763734312015, +0.4559837761750669],
    ]
)


def _unit_vector(lon_deg, lat_deg) -> np.ndarray:
    lon = np.deg2rad(np.asarray(lon_deg, dtype=float))
    lat = np.deg2rad(np.asarray(lat_deg, dtype=float))
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


def _lon_lat(vec: np.ndarray):
    lon = np.rad2deg(np.arctan2(vec[..., 1], vec[..., 0])) % 360.0
    lat = np.rad2deg(np.arcsin(np.clip(vec[..., 2], -1.0, 1.0)))
    if lon.ndim == 0:
        return float(lon), float(lat)
    return lon, lat


def ecliptic_to_equatorial(lon_deg, lat_deg):
    """J2000 ecliptic (lon, lat) -> J2000 equatorial (ra, dec), all in degrees."""
    eps = math.radians(OBLIQUITY_J2000_DEG)
    v = _unit_vector(lon_deg, lat_deg)
    x = v[..., 0]
    y = math.cos(eps) * v[..., 1] - math.sin(eps) * v[..., 2]
    z = math.sin(eps) * v[..., 1] + math.cos(eps) * v[..., 2]
    return _lon_lat(np.stack([x, y, z], axis=-1))


def equatorial_to_galactic(ra_deg, dec_deg):
    """J2000 equatorial (ra, dec) -> Galactic (l, b), all in degrees."""
    return _lon_lat(_unit_vector(ra_deg, dec_deg) @ EQUATORIAL_TO_GALACTIC_MATRIX.T)


# --------------------------------------------------------------------------------------------
# Photometry and apparent motion
# --------------------------------------------------------------------------------------------

EARTH_RADIUS_KM = 6371.0
ARCSEC_PER_RAD = 206264.80624709636
HOURS_PER_YEAR = 365.25 * 24.0


def p9_radius_earth(m_earth):
    """Assumed sub-Neptune mass-radius scaling: R = 3.0 R_earth (m / 6 M_earth)^0.55.

    A modelling assumption, not a measurement. It gives 2.0 / 3.0 / 4.0 R_earth at 3 / 6 / 10
    M_earth; the true radius depends on the unknown envelope fraction.
    """
    return 3.0 * (np.asarray(m_earth, dtype=float) / 6.0) ** 0.55


def absolute_magnitude(m_earth, albedo: float = 0.5):
    """H_V from diameter and geometric albedo: D[km] = 1329 / sqrt(p_V) * 10^(-H/5)."""
    diameter_km = 2.0 * EARTH_RADIUS_KM * p9_radius_earth(m_earth)
    return 5.0 * np.log10(1329.0 / (diameter_km * math.sqrt(albedo)))


def predict_p9_observables(p9: Planet9Params, M_deg, albedo: float = 0.5) -> dict[str, np.ndarray]:
    """Sky position, brightness and opposition motion of Planet Nine at mean anomaly ``M_deg``.

    Works for a single ``Planet9Params`` with scalar or array ``M_deg``; all outputs are arrays
    shaped like ``M_deg``. Directions are heliocentric (the geocentric parallax, < 1 AU / r,
    is below 0.3 deg). V = H + 5 log10(r (r - 1)) with phase function 1 (opposition).
    """
    return _observables(
        np.asarray(p9.m_earth, dtype=float), p9.a, p9.e, p9.i, p9.om, p9.w, np.asarray(M_deg, dtype=float), albedo
    )


def _observables(m_earth, a, e, i_deg, om_deg, w_deg, M_deg, albedo: float) -> dict[str, np.ndarray]:
    r_vec, v_vec = elements_to_cartesian(a, e, i_deg, om_deg, w_deg, M_deg, mu=GM_SUN)
    r = np.linalg.norm(r_vec, axis=-1)
    lon, lat = _lon_lat(r_vec / r[..., None])
    ra, dec = ecliptic_to_equatorial(lon, lat)
    gl, gb = equatorial_to_galactic(ra, dec)

    v_mag = absolute_magnitude(m_earth, albedo) + 5.0 * np.log10(r * (r - 1.0))

    # Opposition geometry: Earth on the Sun-P9 line projected onto the ecliptic, moving prograde
    # on a circular 1 AU orbit. Sky-plane rate = |v_rel - (v_rel . d_hat) d_hat| / |d|.
    lon_r = np.deg2rad(lon)
    earth_r = np.stack([np.cos(lon_r), np.sin(lon_r), np.zeros_like(lon_r)], axis=-1)
    earth_v = 2.0 * math.pi * np.stack([-np.sin(lon_r), np.cos(lon_r), np.zeros_like(lon_r)], axis=-1)
    d_vec = r_vec - earth_r
    d = np.linalg.norm(d_vec, axis=-1)
    v_rel = v_vec - earth_v
    radial = np.sum(v_rel * d_vec, axis=-1) / d
    v_tan = np.sqrt(np.maximum(np.sum(v_rel * v_rel, axis=-1) - radial ** 2, 0.0))
    motion = v_tan / d * ARCSEC_PER_RAD / HOURS_PER_YEAR

    return {
        "r_au": r,
        "ecl_lon_deg": np.asarray(lon),
        "ecl_lat_deg": np.asarray(lat),
        "ra_deg": np.asarray(ra),
        "dec_deg": np.asarray(dec),
        "gal_l_deg": np.asarray(gl),
        "gal_b_deg": np.asarray(gb),
        "V_mag": v_mag,
        "mu_arcsec_per_hr": motion,
    }


# --------------------------------------------------------------------------------------------
# Approximate survey exclusion masks
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SurveyFootprint:
    """Box-like literature approximation of a survey's Planet Nine sensitivity.

    Inside ``|b| < plane_b_deg`` the limit is degraded by ``plane_loss_edge_mag`` at the edge,
    rising linearly to ``plane_loss_mid_mag`` at b = 0 (stellar crowding); if
    ``plane_excluded`` is true there is no coverage there at all.
    """

    name: str
    v_lim: float
    dec_min: float
    dec_max: float
    ra_ranges: tuple[tuple[float, float], ...]
    plane_b_deg: float
    plane_loss_edge_mag: float = 0.0
    plane_loss_mid_mag: float = 0.0
    plane_excluded: bool = False

    def limiting_magnitude(self, ra_deg, dec_deg, gal_b_deg) -> np.ndarray:
        """V limit at each position; -inf where the survey has no coverage."""
        ra = np.asarray(ra_deg, dtype=float) % 360.0
        dec = np.asarray(dec_deg, dtype=float)
        abs_b = np.abs(np.asarray(gal_b_deg, dtype=float))
        inside = (dec > self.dec_min) & (dec <= self.dec_max)
        in_ra = np.zeros(ra.shape, dtype=bool)
        for lo, hi in self.ra_ranges:
            in_ra |= (ra >= lo) & (ra <= hi)
        inside &= in_ra
        in_plane = abs_b < self.plane_b_deg
        loss = self.plane_loss_edge_mag + (self.plane_loss_mid_mag - self.plane_loss_edge_mag) * (
            1.0 - abs_b / self.plane_b_deg
        )
        v_lim = np.where(in_plane, self.v_lim - loss, self.v_lim)
        if self.plane_excluded:
            inside &= ~in_plane
        return np.where(inside, v_lim, -np.inf)


_ALL_SKY_RA = ((0.0, 360.0),)

# Approximated literature footprints (Brown, Holman & Batygin 2024 and the survey papers they
# combine: Brown & Batygin 2022 for ZTF, Belyakov et al. 2022 for DES, BHB 2024 for Pan-STARRS1).
SURVEYS: tuple[SurveyFootprint, ...] = (
    SurveyFootprint(
        name="Pan-STARRS1", v_lim=21.5, dec_min=-30.0, dec_max=90.0, ra_ranges=_ALL_SKY_RA,
        plane_b_deg=15.0, plane_loss_edge_mag=1.5, plane_loss_mid_mag=2.5,
    ),
    SurveyFootprint(
        name="ZTF", v_lim=20.5, dec_min=-30.0, dec_max=90.0, ra_ranges=_ALL_SKY_RA,
        plane_b_deg=12.0, plane_loss_edge_mag=1.5, plane_loss_mid_mag=2.5,
    ),
    SurveyFootprint(
        name="DES", v_lim=23.0, dec_min=-65.0, dec_max=5.0, ra_ranges=((300.0, 360.0), (0.0, 100.0)),
        plane_b_deg=20.0, plane_excluded=True,
    ),
)


def p_detect(V, V_lim, width: float = 0.35):
    """Logistic detection probability: 1 / (1 + exp((V - V_lim) / width)); 0 where V_lim = -inf."""
    V = np.asarray(V, dtype=float)
    V_lim = np.asarray(V_lim, dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        p = 1.0 / (1.0 + np.exp(np.clip((V - V_lim) / width, -700.0, 700.0)))
    return np.where(np.isneginf(V_lim), 0.0, p)


def survey_detection_probabilities(
    ra_deg, dec_deg, gal_b_deg, V, surveys: Sequence[SurveyFootprint] = SURVEYS, width: float = 0.35
) -> dict[str, np.ndarray]:
    """Per-survey detection probability at each position / magnitude."""
    return {s.name: p_detect(V, s.limiting_magnitude(ra_deg, dec_deg, gal_b_deg), width) for s in surveys}


def exclusion_probability(
    ra_deg, dec_deg, gal_b_deg, V, surveys: Sequence[SurveyFootprint] = SURVEYS, width: float = 0.35
) -> np.ndarray:
    """P_excl = 1 - prod_k (1 - p_detect_k), treating the surveys as independent."""
    survive = np.ones(np.shape(V), dtype=float)
    for p in survey_detection_probabilities(ra_deg, dec_deg, gal_b_deg, V, surveys, width).values():
        survive = survive * (1.0 - p)
    return 1.0 - survive


# --------------------------------------------------------------------------------------------
# Search map
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SearchTile:
    rank: int
    ra_center_deg: float
    dec_center_deg: float
    gal_lat_deg: float
    prob_mass_unmasked: float          # posterior mass in the tile before any survey mask
    prob_mass_surviving: float         # posterior mass in the tile not excluded by the surveys
    share_of_surviving: float          # prob_mass_surviving / total surviving mass
    median_r_au: float
    median_V_mag: float
    median_motion_arcsec_hr: float
    recommended_facility: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def recommend_facility(dec_center_deg: float, gal_lat_deg: float, median_V_mag: float) -> str:
    """Rule-of-thumb facility assignment from declination, Galactic latitude and depth."""
    crowded = abs(gal_lat_deg) < 15.0
    if dec_center_deg < 10.0:
        if crowded:
            return "Rubin LSST Galactic-plane fields + DECam difference imaging (crowded)"
        if median_V_mag > 24.0:
            return "Rubin LSST deep shift-and-stack"
        return "Rubin LSST"
    if crowded:
        return "Subaru HSC difference imaging + Galactic-plane NIR (northern crowded zone)"
    if dec_center_deg < 30.0:
        return "Subaru HSC (Rubin LSST northern-ecliptic extension at high airmass)"
    return "Subaru HSC"


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    if values.size == 0 or float(np.sum(weights)) <= 0.0:
        return float("nan")
    order = np.argsort(values)
    cdf = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cdf, 0.5 * cdf[-1])])


@dataclass
class SearchMapResult:
    excluded_fraction: float
    surviving_fraction: float
    per_survey_excluded_fraction: dict[str, float]
    albedo_sensitivity: dict[str, dict[str, float]]
    ra_edges: np.ndarray
    dec_edges: np.ndarray
    prior_grid: np.ndarray        # (n_dec, n_ra) posterior mass before survey masks; sums to 1
    surviving_grid: np.ndarray    # (n_dec, n_ra) posterior mass left after survey masks
    tiles: list[SearchTile]
    distribution: dict[str, dict[str, float]]
    metadata: dict[str, object]

    def to_summary_dict(self) -> dict[str, object]:
        """JSON-serialisable summary including the gridded heatmaps."""
        return {
            "metadata": self.metadata,
            "excluded_fraction": float(self.excluded_fraction),
            "surviving_fraction": float(self.surviving_fraction),
            "per_survey_excluded_fraction": self.per_survey_excluded_fraction,
            "albedo_sensitivity": self.albedo_sensitivity,
            "distribution": self.distribution,
            "ra_edges": self.ra_edges.tolist(),
            "dec_edges": self.dec_edges.tolist(),
            "prior_grid": self.prior_grid.tolist(),
            "surviving_grid": self.surviving_grid.tolist(),
            "tiles": [t.to_dict() for t in self.tiles],
        }


def generate_search_map(
    posterior_result,
    n_mc_per_draw: int = 10,
    albedo: float = 0.5,
    seed: int = 42,
    ra_bin_deg: float = 15.0,
    dec_bin_deg: float = 10.0,
    *,
    top_n: int = 12,
    albedo_grid: Sequence[float] = (0.3, 0.5, 0.7),
    surveys: Sequence[SurveyFootprint] = SURVEYS,
    detection_width_mag: float = 0.35,
) -> SearchMapResult:
    """Project the Planet Nine posterior onto the sky, apply survey masks, rank surviving tiles.

    ``posterior_result`` needs ``samples`` (arrays ``m_earth, a, e, i, om, w``) and normalised
    ``weights`` (e.g. ``dynamics.P9PosteriorResult``). Every weighted posterior draw is placed
    at ``n_mc_per_draw`` mean anomalies M ~ Uniform(0, 360): uniform in M is uniform in time,
    so Kepler's second law concentrates the draws near aphelion, where Planet Nine is faintest.
    Each Monte Carlo point carries weight w_i / n_mc_per_draw and survives the surveys with
    probability 1 - P_excl.
    """
    samples = posterior_result.samples
    weights = np.asarray(posterior_result.weights, dtype=float)
    weights = weights / np.sum(weights)
    n_draw = weights.size
    rng = np.random.default_rng(seed)
    M = rng.uniform(0.0, 360.0, size=(n_draw, n_mc_per_draw))
    col = {k: np.asarray(samples[k], dtype=float)[:, None] for k in ("m_earth", "a", "e", "i", "om", "w")}
    w_pt = np.broadcast_to(weights[:, None] / n_mc_per_draw, M.shape).ravel()

    def observe(p_v: float) -> dict[str, np.ndarray]:
        obs = _observables(col["m_earth"], col["a"], col["e"], col["i"], col["om"], col["w"], M, p_v)
        return {k: np.broadcast_to(v, M.shape).ravel() for k, v in obs.items()}

    obs = observe(albedo)
    p_by_survey = survey_detection_probabilities(
        obs["ra_deg"], obs["dec_deg"], obs["gal_b_deg"], obs["V_mag"], surveys, detection_width_mag
    )
    p_excl = exclusion_probability(
        obs["ra_deg"], obs["dec_deg"], obs["gal_b_deg"], obs["V_mag"], surveys, detection_width_mag
    )
    w_surv = w_pt * (1.0 - p_excl)
    excluded = float(np.sum(w_pt * p_excl))
    surviving = float(np.sum(w_surv))

    sensitivity: dict[str, dict[str, float]] = {}
    for p_v in albedo_grid:
        o = obs if p_v == albedo else observe(p_v)
        pe = exclusion_probability(o["ra_deg"], o["dec_deg"], o["gal_b_deg"], o["V_mag"], surveys, detection_width_mag)
        ex = float(np.sum(w_pt * pe))
        sensitivity[f"{p_v:g}"] = {
            "excluded_fraction": ex,
            "surviving_fraction": 1.0 - ex,
            "median_V_mag": _weighted_median(o["V_mag"], w_pt),
        }

    ra_edges = np.linspace(0.0, 360.0, int(round(360.0 / ra_bin_deg)) + 1)
    dec_edges = np.linspace(-90.0, 90.0, int(round(180.0 / dec_bin_deg)) + 1)
    i_ra = np.clip(np.digitize(obs["ra_deg"], ra_edges) - 1, 0, ra_edges.size - 2)
    i_dec = np.clip(np.digitize(obs["dec_deg"], dec_edges) - 1, 0, dec_edges.size - 2)
    shape = (dec_edges.size - 1, ra_edges.size - 1)
    flat = i_dec * shape[1] + i_ra
    prior_grid = np.bincount(flat, weights=w_pt, minlength=shape[0] * shape[1]).reshape(shape)
    surviving_grid = np.bincount(flat, weights=w_surv, minlength=shape[0] * shape[1]).reshape(shape)

    order = np.argsort(surviving_grid.ravel())[::-1]
    tiles: list[SearchTile] = []
    for cell in order[:top_n]:
        mass = float(surviving_grid.ravel()[cell])
        if mass <= 0.0:
            break
        k_dec, k_ra = divmod(int(cell), shape[1])
        sel = flat == cell
        ra_c = 0.5 * (ra_edges[k_ra] + ra_edges[k_ra + 1])
        dec_c = 0.5 * (dec_edges[k_dec] + dec_edges[k_dec + 1])
        _, gal_b = equatorial_to_galactic(ra_c, dec_c)
        med_v = _weighted_median(obs["V_mag"][sel], w_surv[sel])
        tiles.append(
            SearchTile(
                rank=len(tiles) + 1,
                ra_center_deg=float(ra_c),
                dec_center_deg=float(dec_c),
                gal_lat_deg=float(gal_b),
                prob_mass_unmasked=float(prior_grid[k_dec, k_ra]),
                prob_mass_surviving=mass,
                share_of_surviving=mass / surviving if surviving > 0.0 else 0.0,
                median_r_au=_weighted_median(obs["r_au"][sel], w_surv[sel]),
                median_V_mag=med_v,
                median_motion_arcsec_hr=_weighted_median(obs["mu_arcsec_per_hr"][sel], w_surv[sel]),
                recommended_facility=recommend_facility(float(dec_c), float(gal_b), med_v),
            )
        )

    def spread(key: str, w: np.ndarray) -> dict[str, float]:
        order_k = np.argsort(obs[key])
        cdf = np.cumsum(w[order_k])
        if cdf[-1] <= 0.0:
            return {"p16": float("nan"), "p50": float("nan"), "p84": float("nan")}
        v = obs[key][order_k]
        return {f"p{int(round(q * 100))}": float(v[np.searchsorted(cdf, q * cdf[-1])]) for q in (0.16, 0.50, 0.84)}

    distribution = {
        "r_au_all": spread("r_au", w_pt),
        "V_mag_all": spread("V_mag", w_pt),
        "motion_arcsec_hr_all": spread("mu_arcsec_per_hr", w_pt),
        "r_au_surviving": spread("r_au", w_surv),
        "V_mag_surviving": spread("V_mag", w_surv),
    }
    ess_points = float(np.sum(w_pt) ** 2 / np.sum(w_pt ** 2))
    metadata: dict[str, object] = {
        "empirical_status": EMPIRICAL_STATUS,
        "mask_disclaimer": (
            "Survey masks are approximated literature footprints modelled after Brown, Holman & "
            "Batygin (2024); they are not raw pixel-level survey completeness."
        ),
        "surveys": [asdict(s) for s in surveys],
        "detection_width_mag": detection_width_mag,
        "albedo": albedo,
        "radius_scaling": "R = 3.0 R_earth (m / 6 M_earth)^0.55 (assumption)",
        "photometry": "V = H_V + 5 log10(r (r - 1)), opposition, phase function 1, no colour terms",
        "mean_anomaly_sampling": "M ~ Uniform(0, 360) deg (uniform in time)",
        "n_posterior_draws": int(n_draw),
        "n_mc_per_draw": int(n_mc_per_draw),
        "effective_mc_points": ess_points,
        "seed": int(seed),
        "ra_bin_deg": float(ra_bin_deg),
        "dec_bin_deg": float(dec_bin_deg),
        "grid_layout": "prior_grid[dec_index][ra_index]; cells are not equal-area",
    }
    return SearchMapResult(
        excluded_fraction=excluded,
        surviving_fraction=surviving,
        per_survey_excluded_fraction={k: float(np.sum(w_pt * p)) for k, p in p_by_survey.items()},
        albedo_sensitivity=sensitivity,
        ra_edges=ra_edges,
        dec_edges=dec_edges,
        prior_grid=prior_grid,
        surviving_grid=surviving_grid,
        tiles=tiles,
        distribution=distribution,
        metadata=metadata,
    )
