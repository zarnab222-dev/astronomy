"""Thermal mid-IR / far-IR / mm-wave detectability model for Planet Nine.

Empirical tag: SIMULATION / BLACKBODY THERMAL COOLING MODEL. Every number produced here is a
model prediction, not a measurement. Planet Nine is treated as a uniform-temperature blackbody
disk with ``T_eff = (T_int^4 + T_eq^4)^(1/4)``; ``T_int(M)`` and ``R(M)`` are smooth power laws
anchored to the 4.5 Gyr H/He-envelope cooling tracks of Fortney et al. (2016, ApJL 824, L25).

Why thermal: reflected light scales as ``r^-4`` and depends on the unknown albedo, while
internally powered thermal emission scales as ``r^-2`` (solid angle only) once ``T_int``
dominates ``T_eq`` (beyond ~200 AU), and needs no albedo.

Known physics caveats (not modelled):
* real ice-giant spectra are not blackbodies. At mm wavelengths H2 collision-induced opacity
  makes the brightness temperature exceed T_eff (Neptune: T_b ~ 100+ K at 1-3 mm), so the mm
  fluxes here are conservative. In WISE W1/W2 the CH4/H2O non-equilibrium chemistry and
  opacity windows discussed by Fortney et al. (2016) can raise the 3-5 um flux by orders of
  magnitude over the Wien tail. That is exposed as an explicit brightness-temperature override
  (``w1w2_brightness_temperature_k``), not a default, because it is very model-dependent.
* sensitivities in ``FACILITIES`` are nominal single-number 5-sigma point-source limits. They
  ignore confusion noise, Galactic cirrus, cadence, and shift-and-stack linking efficiency.
"""

from __future__ import annotations

import csv
import functools
import io
import math
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
from scipy.optimize import brentq

EMPIRICAL_TAG = "simulation / blackbody thermal cooling model (Fortney et al. 2016 scaling)"

# ---------------------------------------------------------------------------------------------
# constants (CODATA 2018 exact SI where defined; IAU 2015 nominal values)
# ---------------------------------------------------------------------------------------------

H_PLANCK = 6.62607015e-34  # J s
K_BOLTZMANN = 1.380649e-23  # J / K
C_LIGHT = 299_792_458.0  # m / s
SIGMA_SB = 2.0 * math.pi**5 * K_BOLTZMANN**4 / (15.0 * H_PLANCK**3 * C_LIGHT**2)  # W m^-2 K^-4
AU_M = 1.495978707e11  # m
R_EARTH_M = 6.3781e6  # m, IAU 2015 nominal equatorial
R_SUN_M = 6.957e8  # m, IAU 2015 nominal
T_SUN_K = 5772.0  # K, IAU 2015 nominal effective temperature
L_SUN_W = 3.828e26  # W, IAU 2015 nominal
JY = 1.0e-26  # W m^-2 Hz^-1
AB_ZERO_POINT_JY = 3631.0

# Fortney et al. (2016) 4.5 Gyr anchors used by the power laws below.
_ANCHOR_M_LO, _ANCHOR_M_HI = 5.0, 10.0
_T_INT_LO_K, _T_INT_HI_K = 40.0, 47.0
_R_LO_EARTH, _R_HI_EARTH = 3.0, 3.7
T_INT_MASS_EXPONENT = math.log(_T_INT_HI_K / _T_INT_LO_K) / math.log(_ANCHOR_M_HI / _ANCHOR_M_LO)
RADIUS_MASS_EXPONENT = math.log(_R_HI_EARTH / _R_LO_EARTH) / math.log(_ANCHOR_M_HI / _ANCHOR_M_LO)


# ---------------------------------------------------------------------------------------------
# blackbody radiation
# ---------------------------------------------------------------------------------------------


def planck_B_nu(nu_hz: Any, T_kelvin: Any) -> Any:
    """Planck specific intensity ``B_nu`` in W m^-2 Hz^-1 sr^-1.

    Overflow-safe: for ``x = h nu / k T > 50`` the Wien form ``exp(-x) / (1 - exp(-x))`` is used,
    which underflows smoothly to 0 instead of overflowing ``exp(x)``; for small x ``expm1``
    keeps full precision in the Rayleigh-Jeans limit. ``T <= 0`` returns 0.
    """
    nu = np.asarray(nu_hz, dtype=float)
    T = np.asarray(T_kelvin, dtype=float)
    nu, T = np.broadcast_arrays(nu, T)
    out = np.zeros(nu.shape, dtype=float)
    ok = (T > 0.0) & (nu > 0.0)
    if np.any(ok):
        x = H_PLANCK * nu[ok] / (K_BOLTZMANN * T[ok])
        prefactor = 2.0 * H_PLANCK * nu[ok] ** 3 / C_LIGHT**2
        with np.errstate(over="ignore", under="ignore"):
            wien = x > 50.0
            occupancy = np.empty_like(x)
            occupancy[~wien] = 1.0 / np.expm1(x[~wien])
            e = np.exp(-x[wien])
            occupancy[wien] = e / (1.0 - e)
        out[ok] = prefactor * occupancy
    return out if out.ndim else float(out)


def wavelength_um_to_hz(wavelength_um: Any) -> Any:
    return C_LIGHT / (np.asarray(wavelength_um, dtype=float) * 1e-6)


# ---------------------------------------------------------------------------------------------
# Planet Nine structure: radius and effective temperature
# ---------------------------------------------------------------------------------------------


class RadiusTeff(NamedTuple):
    radius_earth: float
    t_eff_k: float


def ice_giant_radius_earth(m_earth: float) -> float:
    """Radius (R_earth) of a 4.5 Gyr H/He-enveloped ice giant: 3.0 R_e at 5 M_e, 3.7 R_e at 10 M_e."""
    _require_positive(m_earth, "m_earth")
    return _R_LO_EARTH * (m_earth / _ANCHOR_M_LO) ** RADIUS_MASS_EXPONENT


def internal_temperature_k(m_earth: float) -> float:
    """Intrinsic temperature at 4.5 Gyr: 40 K at 5 M_e, 47 K at 10 M_e (power law, Fortney+16)."""
    _require_positive(m_earth, "m_earth")
    return _T_INT_LO_K * (m_earth / _ANCHOR_M_LO) ** T_INT_MASS_EXPONENT


def equilibrium_temperature_k(r_au: float, bond_albedo: float = 0.45) -> float:
    """Full-redistribution solar equilibrium temperature ``[L (1-A) / (16 pi sigma r^2)]^(1/4)``."""
    _require_positive(r_au, "r_au")
    if not 0.0 <= bond_albedo <= 1.0:
        raise ValueError(f"bond_albedo must be in [0, 1], got {bond_albedo}")
    flux_absorbed = L_SUN_W * (1.0 - bond_albedo) / (16.0 * math.pi * SIGMA_SB * (r_au * AU_M) ** 2)
    return flux_absorbed**0.25


def ice_giant_radius_and_teff(m_earth: float, r_au: float, bond_albedo: float = 0.45) -> RadiusTeff:
    """Return ``(radius_earth, t_eff_k)`` with ``T_eff = (T_int^4 + T_eq^4)^(1/4)``."""
    t_int = internal_temperature_k(m_earth)
    t_eq = equilibrium_temperature_k(r_au, bond_albedo)
    return RadiusTeff(ice_giant_radius_earth(m_earth), (t_int**4 + t_eq**4) ** 0.25)


# ---------------------------------------------------------------------------------------------
# flux densities
# ---------------------------------------------------------------------------------------------


def _blackbody_disk_flux_jy(radius_m: float, delta_m: float, wavelength_um: Any, T: float) -> Any:
    # F_nu = int I_nu cos(theta) dOmega over the disk = B_nu * pi (R/d)^2 (small-angle limit).
    # Equivalently surface flux pi B_nu diluted by (R/d)^2: one factor of pi, not two.
    omega_disk = math.pi * (radius_m / delta_m) ** 2
    return planck_B_nu(wavelength_um_to_hz(wavelength_um), T) * omega_disk / JY


def thermal_flux_density_jy(
    m_earth: float,
    r_au: float,
    wavelength_um: Any,
    bond_albedo: float = 0.45,
    delta_au: float | None = None,
    brightness_temperature_k: float | None = None,
) -> Any:
    """Thermal flux density (Jy) of Planet Nine: ``F_nu = pi (R / delta)^2 B_nu(nu, T_eff)``.

    ``delta_au`` is the observer distance; default ``r_au`` (heliocentric ~ geocentric to
    0.25% at 400 AU). ``brightness_temperature_k`` overrides T_eff (non-blackbody spectra).
    """
    radius_earth, t_eff = ice_giant_radius_and_teff(m_earth, r_au, bond_albedo)
    delta = r_au if delta_au is None else delta_au
    _require_positive(delta, "delta_au")
    T = t_eff if brightness_temperature_k is None else brightness_temperature_k
    return _blackbody_disk_flux_jy(radius_earth * R_EARTH_M, delta * AU_M, wavelength_um, T)


def solar_flux_density_1au_jy(wavelength_um: Any) -> Any:
    """Solar flux density at 1 AU, blackbody approximation at T_sun (good to ~10% at 3-5 um)."""
    return _blackbody_disk_flux_jy(R_SUN_M, AU_M, wavelength_um, T_SUN_K)


def reflected_flux_density_jy(
    m_earth: float,
    r_au: float,
    wavelength_um: Any,
    geometric_albedo: float = 0.05,
    delta_au: float | None = None,
) -> Any:
    """Reflected sunlight at opposition (phase function 1): ``F_sun(1AU) p R^2 / (r^2 delta^2)``.

    Scales as ``r^-4``. The default 3-5 um geometric albedo 0.05 is an assumption: CH4 bands
    make ice giants dark near 3.4 um (Neptune ~0.01) with brighter windows near 4-5 um.
    """
    delta = r_au if delta_au is None else delta_au
    _require_positive(delta, "delta_au")
    radius_au = ice_giant_radius_earth(m_earth) * R_EARTH_M / AU_M
    return solar_flux_density_1au_jy(wavelength_um) * geometric_albedo * radius_au**2 / (r_au**2 * delta**2)


def ab_magnitude(flux_jy: float) -> float | None:
    return -2.5 * math.log10(flux_jy / AB_ZERO_POINT_JY) if flux_jy > 0.0 else None


# ---------------------------------------------------------------------------------------------
# facilities
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Facility:
    key: str
    instrument: str
    wavelength_um: float
    limit_5sigma_mjy: float
    role: str
    source: str
    vega_zero_point_jy: float | None = None
    includes_reflected: bool = False


FACILITIES: dict[str, Facility] = {
    f.key: f
    for f in [
        Facility("WISE_W1", "WISE W1", 3.4, 0.054, "archival all-sky", "AllWISE explanatory supplement, 5-sigma", 309.540, True),
        Facility("WISE_W2", "WISE W2", 4.6, 0.071, "archival all-sky", "AllWISE explanatory supplement, 5-sigma", 171.787, True),
        Facility("WISE_W3", "WISE W3", 12.0, 0.73, "archival all-sky", "AllWISE explanatory supplement, 5-sigma", 31.674),
        Facility("WISE_W4", "WISE W4", 22.0, 5.0, "archival all-sky", "AllWISE explanatory supplement, 5-sigma", 8.363),
        Facility("IRAS_60", "IRAS 60 um", 60.0, 500.0, "archival all-sky", "IRAS PSC nominal ~0.5 Jy"),
        Facility("IRAS_100", "IRAS 100 um", 100.0, 1000.0, "archival all-sky", "IRAS PSC nominal ~1 Jy"),
        Facility("AKARI_90", "AKARI FIS WIDE-S 90 um", 90.0, 550.0, "archival all-sky", "AKARI FIS BSC nominal ~0.55 Jy"),
        Facility("JWST_MIRI_F2550W", "JWST MIRI F2550W", 25.5, 0.0131, "pointed follow-up",
                 "JDox pre-launch 26.2 uJy 10-sigma in 10 ks -> 13.1 uJy 5-sigma"),
        Facility("ACT_150", "ACT 150 GHz", 1998.6, 30.0, "mm survey", "Naess et al. 2021 approx. 30-60 mJy; lower end"),
        Facility("ACT_220", "ACT 220 GHz", 1362.7, 60.0, "mm survey", "Naess et al. 2021 approx. 30-60 mJy; upper end"),
        Facility("SPT3G_150", "SPT-3G 150 GHz", 1998.6, 10.0, "mm survey", "assumed ~10 mJy single-season moving-source depth"),
        Facility("SPT3G_220", "SPT-3G 220 GHz", 1362.7, 20.0, "mm survey", "assumed 2x the 150 GHz depth"),
        Facility("CMBS4_150", "CMB-S4 150 GHz", 1998.6, 2.0, "mm survey (projected)", "projected ~1-2 mJy; upper end"),
        Facility("CMBS4_220", "CMB-S4 220 GHz", 1362.7, 4.0, "mm survey (projected)", "assumed 2x the 150 GHz depth"),
    ]
}

_FACILITY_ALIASES = {
    "act": "ACT_150",
    "spt3g": "SPT3G_150",
    "spt": "SPT3G_150",
    "cmbs4": "CMBS4_150",
    "akari": "AKARI_90",
    "akari90um": "AKARI_90",
    "akari90": "AKARI_90",
    "wisew4": "WISE_W4",
    "w4": "WISE_W4",
    "jwstmiri": "JWST_MIRI_F2550W",
    "miri": "JWST_MIRI_F2550W",
    "iras60um": "IRAS_60",
    "iras100um": "IRAS_100",
}


def resolve_facility(facility_name: str) -> Facility:
    """Look up a facility by key (``"CMBS4_150"``) or loose alias (``"CMB-S4"``, ``"AKARI 90um"``)."""
    if facility_name in FACILITIES:
        return FACILITIES[facility_name]
    norm = "".join(ch for ch in facility_name.lower() if ch.isalnum())
    for key in FACILITIES:
        if norm == "".join(ch for ch in key.lower() if ch.isalnum()):
            return FACILITIES[key]
    if norm in _FACILITY_ALIASES:
        return FACILITIES[_FACILITY_ALIASES[norm]]
    raise KeyError(f"unknown facility {facility_name!r}; known: {sorted(FACILITIES)} or aliases {sorted(_FACILITY_ALIASES)}")


def facility_flux_jy(
    facility: Facility,
    m_earth: float,
    r_au: float,
    bond_albedo: float = 0.45,
    delta_au: float | None = None,
    ir_geometric_albedo: float = 0.05,
    w1w2_brightness_temperature_k: float | None = None,
) -> tuple[float, float]:
    """Return ``(thermal_jy, reflected_jy)`` at the facility's (monochromatic) wavelength."""
    t_b = w1w2_brightness_temperature_k if facility.includes_reflected else None
    thermal = float(thermal_flux_density_jy(m_earth, r_au, facility.wavelength_um, bond_albedo, delta_au, t_b))
    reflected = 0.0
    if facility.includes_reflected:
        reflected = float(reflected_flux_density_jy(m_earth, r_au, facility.wavelength_um, ir_geometric_albedo, delta_au))
    return thermal, reflected


def evaluate_multiband_detectability(
    m_earth: float,
    r_au: float,
    bond_albedo: float = 0.45,
    delta_au: float | None = None,
    ir_geometric_albedo: float = 0.05,
    w1w2_brightness_temperature_k: float | None = None,
) -> dict[str, Any]:
    """JSON-serializable per-facility fluxes, magnitudes, SNR and detectability flags.

    SNR uses ``sigma_1 = limit_5sigma / 5``. Non-finite magnitudes are emitted as ``None``.
    """
    radius_earth, t_eff = ice_giant_radius_and_teff(m_earth, r_au, bond_albedo)
    bands: dict[str, Any] = {}
    for key, fac in FACILITIES.items():
        thermal, reflected = facility_flux_jy(
            fac, m_earth, r_au, bond_albedo, delta_au, ir_geometric_albedo, w1w2_brightness_temperature_k
        )
        total = thermal + reflected
        ratio = total / (fac.limit_5sigma_mjy * 1e-3)
        vega = None
        if fac.vega_zero_point_jy is not None and total > 0.0:
            vega = -2.5 * math.log10(total / fac.vega_zero_point_jy)
        bands[key] = {
            "instrument": fac.instrument,
            "wavelength_um": fac.wavelength_um,
            "role": fac.role,
            "flux_thermal_mjy": thermal * 1e3,
            "flux_reflected_mjy": reflected * 1e3,
            "flux_total_mjy": total * 1e3,
            "flux_total_ujy": total * 1e6,
            "ab_mag": ab_magnitude(total),
            "vega_mag": vega,
            "limit_5sigma_mjy": fac.limit_5sigma_mjy,
            "ratio_to_limit": ratio,
            "snr": 5.0 * ratio,
            "detectable_5sigma": bool(ratio >= 1.0),
            "sensitivity_source": fac.source,
        }
    caveats = [
        "blackbody at T_eff; real mm brightness temperatures exceed T_eff (H2 CIA), so mm fluxes are conservative",
        "WISE W1/W2 thermal is the Wien tail unless w1w2_brightness_temperature_k is set; Fortney et al. 2016 "
        "non-equilibrium CH4/H2O chemistry can raise 3-5 um flux by orders of magnitude",
        f"W1/W2 reflected light assumes geometric albedo {ir_geometric_albedo} at opposition",
        "nominal single-number 5-sigma limits; confusion, cirrus, cadence and linking efficiency ignored",
    ]
    return {
        "empirical_tag": EMPIRICAL_TAG,
        "inputs": {
            "m_earth": float(m_earth),
            "r_au": float(r_au),
            "delta_au": float(r_au if delta_au is None else delta_au),
            "bond_albedo": float(bond_albedo),
            "ir_geometric_albedo": float(ir_geometric_albedo),
            "w1w2_brightness_temperature_k": w1w2_brightness_temperature_k,
        },
        "planet": {
            "radius_earth": radius_earth,
            "t_int_k": internal_temperature_k(m_earth),
            "t_eq_k": equilibrium_temperature_k(r_au, bond_albedo),
            "t_eff_k": t_eff,
        },
        "bands": bands,
        "detectable_by": [k for k, b in bands.items() if b["detectable_5sigma"]],
        "caveats": caveats,
    }


def max_detectable_distance_au(
    m_earth: float,
    facility_name: str,
    bond_albedo: float = 0.45,
    snr_threshold: float = 5.0,
    limit_5sigma_mjy: float | None = None,
    r_min_au: float = 30.0,
    r_max_au: float = 1.0e5,
) -> float:
    """Largest heliocentric distance (``delta = r``) at which the facility reaches ``snr_threshold``.

    Solved with Brent's method in ``ln r``. Returns ``nan`` if undetectable even at ``r_min_au``
    and ``inf`` if still detectable at ``r_max_au``. Where ``T_int`` dominates the thermal flux
    falls as ``r^-2`` so ``r_max ~ limit^-1/2`` (optical reflected light: ``r^-4``, ``limit^-1/4``).
    """
    fac = resolve_facility(facility_name)
    limit_jy = (fac.limit_5sigma_mjy if limit_5sigma_mjy is None else limit_5sigma_mjy) * 1e-3 * snr_threshold / 5.0

    def log_excess(log_r: float) -> float:
        r = math.exp(log_r)
        thermal, reflected = facility_flux_jy(fac, m_earth, r, bond_albedo)
        total = thermal + reflected
        return math.log(total / limit_jy) if total > 0.0 else -1e300

    lo, hi = math.log(r_min_au), math.log(r_max_au)
    if log_excess(lo) < 0.0:
        return float("nan")
    if log_excess(hi) >= 0.0:
        return float("inf")
    return math.exp(brentq(log_excess, lo, hi, xtol=1e-12, rtol=1e-12))


# ---------------------------------------------------------------------------------------------
# IRSA AllWISE TAP archival helper
# ---------------------------------------------------------------------------------------------

IRSA_TAP_SYNC_URL = "https://irsa.ipac.caltech.edu/TAP/sync"
ALLWISE_TABLE = "allwise_p3as_psd"


def build_allwise_count_adql(ra_deg: float, dec_deg: float, radius_arcsec: float) -> str:
    ra, dec, rad = float(ra_deg), float(dec_deg), float(radius_arcsec)
    if not (math.isfinite(ra) and math.isfinite(dec) and math.isfinite(rad)):
        raise ValueError("ra/dec/radius must be finite")
    if not -90.0 <= dec <= 90.0:
        raise ValueError(f"dec_deg must be in [-90, 90], got {dec}")
    if not 0.0 < rad <= 3600.0:
        raise ValueError(f"radius_arcsec must be in (0, 3600], got {rad}")
    ra %= 360.0
    return (
        f"SELECT COUNT(*) AS n FROM {ALLWISE_TABLE} WHERE CONTAINS(POINT('ICRS', ra, dec), "
        f"CIRCLE('ICRS', {ra!r}, {dec!r}, {rad / 3600.0!r})) = 1"
    )


@functools.lru_cache(maxsize=256)
def _cached_allwise_count(ra_deg: float, dec_deg: float, radius_arcsec: float, timeout: float) -> tuple[int | None, str | None]:
    adql = build_allwise_count_adql(ra_deg, dec_deg, radius_arcsec)
    params = urllib.parse.urlencode({"QUERY": adql, "FORMAT": "csv", "LANG": "ADQL", "REQUEST": "doQuery"})
    request = urllib.request.Request(f"{IRSA_TAP_SYNC_URL}?{params}", headers={"User-Agent": "planet9-workbench/0.1"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        text = response.read().decode("utf-8", errors="replace")
    rows = list(csv.reader(io.StringIO(text)))
    if len(rows) < 2 or not rows[1]:
        raise ValueError(f"unexpected TAP response: {text[:200]!r}")
    return int(float(rows[1][0])), None


def query_irsa_allwise_count(
    ra_deg: float, dec_deg: float, radius_arcsec: float = 60.0, timeout: float = 15.0
) -> dict[str, Any]:
    """Count AllWISE sources within ``radius_arcsec`` of (ra, dec) via IRSA TAP (cached).

    Never raises on network/server failure: returns ``{"ok": False, "count": None, "error": ...}``
    so offline runs degrade gracefully. Invalid coordinates still raise ``ValueError``.
    Failed queries are not cached.
    """
    adql = build_allwise_count_adql(ra_deg, dec_deg, radius_arcsec)
    key = (round(float(ra_deg) % 360.0, 7), round(float(dec_deg), 7), round(float(radius_arcsec), 4), float(timeout))
    base = {"table": ALLWISE_TABLE, "service": IRSA_TAP_SYNC_URL, "adql": adql, "tag": "measurement (archival catalogue count)"}
    try:
        count, _ = _cached_allwise_count(*key)
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, IndexError) as exc:
        return {**base, "ok": False, "count": None, "error": f"{type(exc).__name__}: {exc}"}
    return {**base, "ok": True, "count": count, "error": None}


def _require_positive(value: float, name: str) -> None:
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"{name} must be positive and finite, got {value}")
