"""Blind recovery of known distant objects in NSC DR2 (gate a of the 2026-12-09 wide-search prereg).

Empirical tag: MEASUREMENT (live JPL SBDB / Horizons, live NSC DR2 rows; truth labels are used
only to score the blind linker output).

Steps, one function each:

1. ``screen_two_body``: SBDB orbits -> two-body places on a daily grid -> NSC exposures whose
   containing circle reaches the place and whose 5-sigma depth reaches the predicted magnitude
   (a loose cut; survivors are re-checked with Horizons in ``horizons_coverage``).
2. ``fetch_night_meas``: every NSC measurement (no cuts) of every catalogue object within a cone
   around the predicted place, one query per night. ``label_meas`` matches them to Horizons places
   at both time conventions (exposure start and mid-exposure) and records coverage per exposure.
3. ``selection_losses``: which ``orphan_sql`` cut removes each true detection.
4. ``run_nsc_control``: harvest orphans in season boxes along the path, label, blind link with the
   near-band settings, score as ``mining.run_control`` does.
"""
from __future__ import annotations

import dataclasses
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree

from . import controls, nsc
from .detections import DetectionTable, ExposureTable

ARCSEC = 1.0 / 3600.0
C_AU_PER_DAY = 173.144632674
# V minus r(AB) for a red distant object (solar V - r = 0.17, TNO g - r ~ 0.7 gives ~0.3); band - r
# from ``linker.InjectionModel`` (red template), u - r = 2.0. Used only to decide whether an
# exposure was deep enough for the night count, never in the blind run.
V_MINUS_R = 0.3
BAND_MINUS_R = {"u": 2.0, "g": 0.65, "r": 0.0, "i": -0.2, "z": -0.3, "Y": -0.35, "VR": 0.1}
# Horizons site per NSC instrument. Bok (ksb) shares Kitt Peak with the Mayall (695); the linker's
# site table has 695 only, and the two telescopes are ~1 km apart (< 1e-4 arcsec at 40 AU).
HORIZONS_SITE = {"c4d": "W84", "k4m": "695", "ksb": "695"}


# ---------------------------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------------------------

def _unit(ra, dec) -> np.ndarray:
    return controls._unit(np.asarray(ra, float), np.asarray(dec, float))


def _radec(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v = v / np.linalg.norm(v, axis=-1, keepdims=True)
    return np.degrees(np.arctan2(v[..., 1], v[..., 0])) % 360.0, np.degrees(np.arcsin(np.clip(v[..., 2], -1, 1)))


def along_cross_arcsec(ra, dec, pra, pdec, rate_ra_cosdec, rate_dec) -> tuple[np.ndarray, np.ndarray]:
    """Offset of (ra, dec) from the prediction (pra, pdec), split along and across the direction
    of motion (rates in any common unit; only their direction is used). Along is positive ahead."""
    dxi, deta = controls.tangent_offsets_arcsec(ra, dec, pra, pdec)
    r = np.hypot(rate_ra_cosdec, rate_dec)
    ux, uy = np.asarray(rate_ra_cosdec, float) / r, np.asarray(rate_dec, float) / r
    return dxi * ux + deta * uy, -dxi * uy + deta * ux


def _sun_ssb_equatorial(jd: np.ndarray) -> np.ndarray:
    """Sun position relative to the solar-system barycentre, ICRF equatorial AU (giant planets only)."""
    from .ephemeris import ssb_offset
    ce, se = math.cos(controls._OBLIQ), math.sin(controls._OBLIQ)
    out = []
    for j in np.atleast_1d(jd):
        x, y, z = -ssb_offset(float(j))[0]
        out.append((x, ce * y - se * z, se * y + ce * z))
    return np.asarray(out)


def earth_heliocentric_au(mjd_utc: np.ndarray) -> np.ndarray:
    from .linker import earth_barycentric_au
    m = np.atleast_1d(np.asarray(mjd_utc, float))
    return earth_barycentric_au(m) - _sun_ssb_equatorial(m + 2400000.5)


def two_body_track(orb: Mapping, mjd_utc: np.ndarray, earth_helio: np.ndarray) -> dict[str, np.ndarray]:
    """Two-body geocentric astrometric place (one light-time iteration), r, delta, rough V."""
    jd = np.asarray(mjd_utc, float) + 2400000.5
    args = (orb["a"], orb["e"], orb["i"], orb["om"], orb["w"], orb["ma"], orb["epoch"])
    pos = controls.kepler_position_au(*args, jd)
    tau = np.linalg.norm(pos - earth_helio, axis=1) / C_AU_PER_DAY
    pos = controls.kepler_position_au(*args, jd - tau)
    geo = pos - earth_helio
    r, delta = np.linalg.norm(pos, axis=1), np.linalg.norm(geo, axis=1)
    ra, dec = _radec(geo)
    return {"ra": ra, "dec": dec, "r": r, "delta": delta, "v": orb["H"] + 5 * np.log10(r * delta)}


def predicted_band_mag(vmag, band) -> np.ndarray:
    b = np.asarray(band).astype(str)
    off = np.array([BAND_MINUS_R.get(x, 0.0) for x in b])
    return np.asarray(vmag, float) - V_MINUS_R + off


# ---------------------------------------------------------------------------------------------
# step 1: candidate controls
# ---------------------------------------------------------------------------------------------

def sbdb_objects(h_max: float, sb_class: str, *, cache_dir: Path | None) -> list[dict]:
    """SBDB query API: objects of orbit class ``sb_class`` with H < h_max (elements + H)."""
    import urllib.parse
    params = {"fields": ",".join(controls.SBDB_FIELDS), "sb-class": sb_class,
              "sb-cdata": json.dumps({"AND": [f"H|LT|{h_max}"]}, separators=(",", ":"))}
    url = controls.SBDB_QUERY_URL + "?" + urllib.parse.urlencode(params)
    payload = json.loads(controls.cached_get(url, "sbdb", cache_dir))
    if "fields" not in payload:
        raise controls.ControlsError(f"SBDB reply without fields: {str(payload)[:300]}")
    out = []
    for row in payload.get("data", []):
        rec = dict(zip(payload["fields"], row))
        for k in ("a", "e", "i", "om", "w", "ma", "epoch", "H", "q", "ad"):
            rec[k] = float(rec[k]) if rec.get(k) not in (None, "") else math.nan
        rec["sb_class"] = sb_class
        out.append(rec)
    return out


def _exposure_tree(exp: ExposureTable) -> cKDTree:
    return cKDTree(_unit(exp.ra_deg, exp.dec_deg))


def screen_two_body(orbits: Sequence[Mapping], exp: ExposureTable, *, grid: np.ndarray | None = None,
                    r_min: float = 40.0, v_max: float = 23.5, margin_deg: float = 0.3,
                    depth_margin: float = 0.5, tree: cKDTree | None = None) -> list[dict]:
    """Two-body pre-filter. An exposure counts when its containing circle plus ``margin_deg``
    reaches the two-body place at the exposure mid-time, r >= ``r_min`` - 1, and the exposure's
    5-sigma limit is within ``depth_margin`` of the predicted band magnitude (V <= ``v_max`` + 0.5
    is required at that time too). Returns one row per object with any such exposure."""
    if grid is None:
        grid = np.arange(56150.0, 58850.0, 1.0)
    earth = earth_heliocentric_au(grid)
    tree = tree or _exposure_tree(exp)
    fov = np.asarray(exp.fov_radius_deg, float)
    big = float(fov.max()) + margin_deg + 0.1
    chord = 2 * math.sin(math.radians(big) / 2)
    emjd = np.asarray(exp.mjd, float)
    inst = np.asarray(exp.extra["instrument"]).astype(str)
    nights_all = np.asarray(exp.extra["night"], np.int64)
    out = []
    for orb in orbits:
        if not all(np.isfinite([orb["a"], orb["e"], orb["H"]])) or orb["e"] >= 1:
            continue
        tr = two_body_track(orb, grid, earth)
        ok_day = (tr["r"] >= r_min - 1.0) & (tr["v"] <= v_max + 0.5)
        if not ok_day.any():
            continue
        days = np.flatnonzero(ok_day)
        hits = tree.query_ball_point(_unit(tr["ra"][days], tr["dec"][days]), chord)
        lens = np.fromiter((len(h) for h in hits), np.int64, len(hits))
        if lens.sum() == 0:
            continue
        di = np.repeat(days, lens)
        ei = np.fromiter((x for h in hits for x in h), np.int64, int(lens.sum()))
        near = np.abs(emjd[ei] - grid[di]) <= 0.5
        di, ei = di[near], ei[near]
        if len(ei) == 0:
            continue
        # linear interpolation between grid days (motion < 0.07 deg/day at r >= 40 AU)
        f = np.interp(emjd[ei], grid, np.arange(len(grid), dtype=float))
        lo = np.clip(np.floor(f).astype(int), 0, len(grid) - 2)
        w = (f - lo)[:, None]
        v = (1 - w) * _unit(tr["ra"][lo], tr["dec"][lo]) + w * _unit(tr["ra"][lo + 1], tr["dec"][lo + 1])
        pra, pdec = _radec(v)
        sep = controls.angsep_deg(pra, pdec, exp.ra_deg[ei], exp.dec_deg[ei])
        vm = (1 - w[:, 0]) * tr["v"][lo] + w[:, 0] * tr["v"][lo + 1]
        mag = predicted_band_mag(vm, exp.band[ei])
        keep = (sep <= fov[ei] + margin_deg) & (exp.maglim[ei] >= mag - depth_margin)
        ei = np.unique(ei[keep])
        if len(ei) == 0:
            continue
        nights = np.unique(np.char.add(inst[ei], nights_all[ei].astype(str)))
        out.append({"pdes": orb["pdes"], "full_name": orb.get("full_name", ""), "H": orb["H"],
                    "n_exposures": int(len(ei)), "n_nights": int(len(nights)),
                    "r_min_au": float(tr["r"][days].min()), "v_min": float(tr["v"][days].min()),
                    "instruments": sorted(set(inst[ei].tolist())),
                    "exposure_index": ei.tolist()})
    out.sort(key=lambda d: -d["n_nights"])
    return out


# ---------------------------------------------------------------------------------------------
# Horizons at an explicit site
# ---------------------------------------------------------------------------------------------

def horizons_grid_site(designation: str, site: str, mjd_start: float, mjd_stop: float, step: str = "1d", *,
                       cache_dir: Path | None) -> controls.Ephemeris:
    def cal(m: float) -> str:
        return f"'JD {m + 2400000.5:.6f}'"
    url = controls._horizons_url(designation, CENTER=f"'{site}'", START_TIME=cal(mjd_start),
                                 STOP_TIME=cal(mjd_stop), STEP_SIZE=f"'{step}'")
    return controls._horizons_call(url, designation, cache_dir)


def horizons_times_site(designation: str, site: str, mjd_utc: Sequence[float], *, cache_dir: Path | None,
                        chunk: int = 60) -> controls.Ephemeris:
    times = np.unique(np.round(np.asarray(mjd_utc, float), 8))
    parts = []
    for k in range(0, len(times), chunk):
        tl = " ".join(f"'{x + 2400000.5:.8f}'" for x in times[k:k + chunk])
        url = controls._horizons_url(designation, CENTER=f"'{site}'", TLIST_TYPE="JD", TLIST=tl)
        parts.append(controls._horizons_call(url, designation, cache_dir))
    if not parts:
        raise ValueError("no times given")
    return controls._concat_eph(parts, designation)


def eph_lookup(eph: controls.Ephemeris, mjd: np.ndarray) -> np.ndarray:
    """Row index of ``eph`` for each time (exact match at 1e-8 day; -1 when missing)."""
    lut = {k: j for j, k in enumerate(np.round(eph.mjd_utc, 8))}
    return np.array([lut.get(k, -1) for k in np.round(np.asarray(mjd, float), 8)], np.int64)


def horizons_coverage(designation: str, exp: ExposureTable, exp_index: Sequence[int], *, cache_dir: Path | None,
                      mjd_range: tuple[float, float] = (56150.0, 58850.0)) -> dict:
    """Horizons daily grid per site, interpolated to each screened exposure's mid-time. An exposure
    covers the place when the place is inside the containing circle; ``inside_inscribed`` marks the
    conservative subset. ``deep`` compares the 5-sigma limit with the predicted band magnitude.
    Coverage on the detector itself (chip gaps, dead CCDs) is decided later from the measurements."""
    idx = np.asarray(exp_index, np.int64)
    inst = np.asarray(exp.extra["instrument"]).astype(str)[idx]
    rows = {k: np.full(len(idx), np.nan) for k in ("pred_ra", "pred_dec", "vmag", "r_au", "delta_au", "elong",
                                                    "rate_ra", "rate_dec")}
    for site in sorted({HORIZONS_SITE[i] for i in inst}):
        m = np.array([HORIZONS_SITE[i] == site for i in inst])
        eph = horizons_grid_site(designation, site, *mjd_range, cache_dir=cache_dir)
        t = np.asarray(exp.mjd, float)[idx[m]]
        ra, dec = eph.interpolate(t)
        rows["pred_ra"][m], rows["pred_dec"][m] = ra, dec
        for key, arr in (("vmag", eph.vmag), ("r_au", eph.r_au), ("delta_au", eph.delta_au),
                         ("elong", eph.elong_deg), ("rate_ra", eph.rate_ra_cosdec), ("rate_dec", eph.rate_dec)):
            rows[key][m] = np.interp(t, eph.mjd_utc, arr)
    sep = controls.angsep_deg(rows["pred_ra"], rows["pred_dec"], exp.ra_deg[idx], exp.dec_deg[idx])
    band = exp.band[idx]
    mag = predicted_band_mag(rows["vmag"], band)
    inscribed = np.array([nsc.INSCRIBED_RADIUS_DEG.get(i, 0.95) for i in inst])
    return {"exposure_index": idx, "exposure": exp.exposure_id[idx], "instrument": inst, "band": band,
            "mjd_mid": np.asarray(exp.mjd, float)[idx], "mjd_start": np.asarray(exp.extra["mjd_start"], float)[idx],
            "exptime": np.asarray(exp.extra["exptime"], float)[idx], "night": np.asarray(exp.extra["night"])[idx],
            "maglim": exp.maglim[idx], "pred_band_mag": mag, "sep_deg": sep,
            "inside_fov": sep <= exp.fov_radius_deg[idx], "inside_inscribed": sep <= inscribed,
            "deep": exp.maglim[idx] >= mag, **rows}


def count_nights(cov: Mapping[str, np.ndarray], mask: np.ndarray) -> int:
    key = np.char.add(np.asarray(cov["instrument"]).astype(str)[mask], np.asarray(cov["night"])[mask].astype(str))
    return int(len(np.unique(key)))
