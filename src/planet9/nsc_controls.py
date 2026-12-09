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

def sbdb_objects(h_max: float, sb_class: str, *, cache_dir: Path | None, h_min: float | None = None) -> list[dict]:
    """SBDB query API: objects of orbit class ``sb_class`` with h_min < H < h_max (elements + H)."""
    import urllib.parse
    cuts = [f"H|LT|{h_max}"] + ([f"H|GT|{h_min}"] if h_min is not None else [])
    params = {"fields": ",".join(controls.SBDB_FIELDS), "sb-class": sb_class,
              "sb-cdata": json.dumps({"AND": cuts}, separators=(",", ":"))}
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
        rr = (1 - w[:, 0]) * tr["r"][lo] + w[:, 0] * tr["r"][lo + 1]
        tight = keep & (sep <= fov[ei]) & (exp.maglim[ei] >= mag) & (rr >= r_min)
        if not keep.any():
            continue
        ei_t = np.unique(ei[tight])
        n_t = len(np.unique(np.char.add(inst[ei_t], nights_all[ei_t].astype(str)))) if len(ei_t) else 0
        r_med = float(np.median(rr[tight])) if tight.any() else float("nan")
        v_med = float(np.median(vm[tight])) if tight.any() else float("nan")
        ei = np.unique(ei[keep])
        nights = np.unique(np.char.add(inst[ei], nights_all[ei].astype(str)))
        out.append({"pdes": orb["pdes"], "full_name": orb.get("full_name", ""), "H": orb["H"],
                    "a": orb["a"], "e": orb["e"], "n_exposures": int(len(ei)), "n_nights": int(len(nights)),
                    "n_nights_tight": int(n_t), "r_median_tight_au": r_med, "v_median_tight": v_med,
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


GRID_RANGE = (56150.0, 58850.0)  # 2012-08-28 .. 2019-09-18, brackets every NSC DR2 exposure


def horizons_grids(designation: str, sites: Iterable[str], *, cache_dir: Path | None) -> dict[str, controls.Ephemeris]:
    return {s: horizons_grid_site(designation, s, *GRID_RANGE, cache_dir=cache_dir) for s in sorted(set(sites))}


def grid_place(grids: Mapping[str, controls.Ephemeris], instrument: np.ndarray, mjd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Place from the daily Horizons grid of each row's site (cubic Hermite, ~0.2 arcsec)."""
    inst = np.asarray(instrument).astype(str)
    ra, dec = np.full(len(inst), np.nan), np.full(len(inst), np.nan)
    for site, eph in grids.items():
        m = np.array([HORIZONS_SITE.get(i, "W84") == site for i in inst], bool)
        if m.any():
            ra[m], dec[m] = eph.interpolate(np.asarray(mjd, float)[m])
    return ra, dec


def horizons_coverage(designation: str, exp: ExposureTable, exp_index: Sequence[int], *,
                      grids: Mapping[str, controls.Ephemeris]) -> dict:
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
        eph = grids[site]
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


# ---------------------------------------------------------------------------------------------
# step 2: every NSC measurement near the predicted place, labelled
# ---------------------------------------------------------------------------------------------

NIGHT_SELECT = (
    "o.id AS objectid, o.ndet, o.deltamjd, o.flags AS o_flags, o.ra AS o_ra, o.dec AS o_dec, "
    "m.measid, m.ra, m.dec, m.raerr, m.decerr, m.mjd, m.filter, m.mag_auto, m.magerr_auto, "
    "m.exposure, m.ccdnum, m.fwhm, m.flags, e.exptime, e.fwhm AS exp_fwhm, e.instrument"
)


def night_meas_sql(ra: float, dec: float, radius_deg: float, mjd_lo, mjd_hi) -> str:
    """All measurements (no quality or orphan cuts) of catalogue objects whose mean position lies
    in a cone, restricted to one or more time intervals (scalars or sequences). A moving-object
    measurement absorbed into a static object is caught because that object's mean position sits
    within ~1 arcsec of the measurement."""
    lo, hi = np.atleast_1d(mjd_lo), np.atleast_1d(mjd_hi)
    tcut = " OR ".join(f"(m.mjd > {a:.6f} AND m.mjd < {b:.6f})" for a, b in zip(lo, hi))
    if len(lo) == 1:
        tcut = f"m.mjd > {lo[0]:.6f} AND m.mjd < {hi[0]:.6f}"
    else:
        tcut = f"({tcut})"
    return (f"SELECT {NIGHT_SELECT} FROM nsc_dr2.object AS o "
            "JOIN nsc_dr2.meas AS m ON m.objectid = o.id "
            "JOIN nsc_dr2.exposure AS e ON e.exposure = m.exposure "
            f"WHERE q3c_radial_query(o.ra, o.dec, {ra:.7f}, {dec:.7f}, {radius_deg:.6f}) "
            f"AND {tcut}")


def night_queries(cov: Mapping[str, np.ndarray], mask: np.ndarray, pad_arcsec: float = 90.0,
                  group_deg: float = 0.0) -> list[dict]:
    """Cones over the exposures in ``mask``: one per (instrument, night), or with ``group_deg`` > 0
    consecutive nights of one instrument are merged while their places stay within ``group_deg`` of
    the group's first place (fewer, larger queries; the time cut stays one interval per night)."""
    inst = np.asarray(cov["instrument"]).astype(str)
    night = np.asarray(cov["night"]).astype(np.int64)
    per_night = []
    for key in sorted(set(zip(inst[mask].tolist(), night[mask].tolist()))):
        m = mask & (inst == key[0]) & (night == key[1])
        t = np.asarray(cov["mjd_start"])[m]
        per_night.append({"instrument": key[0], "night": int(key[1]), "m": m, "mjd_lo": float(t.min() - 0.02),
                          "mjd_hi": float(t.max() + np.asarray(cov["exptime"])[m].max() / 86400 + 0.02)})
    groups: list[list[dict]] = []
    for q in per_night:
        g = groups[-1] if groups else None
        if g and group_deg > 0 and g[0]["instrument"] == q["instrument"]:
            ra0, dec0 = cov["pred_ra"][g[0]["m"]][0], cov["pred_dec"][g[0]["m"]][0]
            if controls.angsep_deg(cov["pred_ra"][q["m"]], cov["pred_dec"][q["m"]], ra0, dec0).max() <= group_deg:
                g.append(q)
                continue
        groups.append([q])
    out = []
    for g in groups:
        m = np.any([q["m"] for q in g], axis=0)
        u = _unit(cov["pred_ra"][m], cov["pred_dec"][m]).mean(axis=0)
        ra, dec = _radec(u[None, :])
        sep = controls.angsep_deg(cov["pred_ra"][m], cov["pred_dec"][m], ra[0], dec[0]).max()
        lo, hi = [q["mjd_lo"] for q in g], [q["mjd_hi"] for q in g]
        out.append({"instrument": g[0]["instrument"], "night": g[0]["night"] if len(g) == 1 else [q["night"] for q in g],
                    "ra": float(ra[0]), "dec": float(dec[0]), "radius_deg": float(sep + pad_arcsec * ARCSEC),
                    "mjd_lo": lo[0] if len(g) == 1 else lo, "mjd_hi": hi[0] if len(g) == 1 else hi})
    return out


def fetch_night_meas(queries: Sequence[Mapping], *, cache_dir: Path, workers: int = 2,
                     retry_wait_s: float = 30.0, verbose: bool = True) -> tuple[list[dict], list[dict]]:
    """Run the night cones (at most 2 in flight). Returns (results, errors); a failed query is
    listed in errors and never treated as an empty night."""
    def one(q):
        sql = night_meas_sql(q["ra"], q["dec"], q["radius_deg"], q["mjd_lo"], q["mjd_hi"])
        last = ""
        t_q = time.perf_counter()
        for attempt in range(8):
            try:
                cols = nsc.parse_csv(nsc.query_sql(sql, cache_dir=cache_dir, timeout=300))
                if verbose:
                    print(f"  query {len(cols.get('measid', ()))} rows, {attempt + 1} attempts, "
                          f"{time.perf_counter() - t_q:.0f} s", flush=True)
                return cols, None
            except Exception as exc:  # noqa: BLE001 - recorded as an error, never as empty
                last = f"{type(exc).__name__}: {str(exc)[:300]}"
                if verbose:
                    print(f"  query failed after {time.perf_counter() - t_q:.0f} s: {last[:120]}", flush=True)
                # the server reports its own connection-pool exhaustion as HTTP 400; that one is transient
                if "too many clients" not in last or attempt == 7:
                    break
                time.sleep(min(retry_wait_s * (attempt + 1), 120.0))
        return None, last
    with ThreadPoolExecutor(max_workers=min(workers, 2)) as pool:
        res = list(pool.map(one, queries))
    ok, err = [], []
    for q, (cols, e) in zip(queries, res):
        if e:
            err.append({**q, "error": e})
        else:
            ok.append({**q, "cols": cols})
    return ok, err


def concat_cols(parts: Iterable[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Concatenate parsed CSV column dicts, de-duplicated on ``measid``."""
    parts = [p for p in parts if p and len(p.get("measid", ())) > 0]
    if not parts:
        return {}
    keys = list(parts[0].keys())
    cat = {}
    for k in keys:
        vals = [np.asarray(p[k]) for p in parts]
        if any(v.dtype.kind in "US" for v in vals):
            vals = [v.astype(str) for v in vals]
        cat[k] = np.concatenate(vals)
    _, first = np.unique(cat["measid"].astype(str), return_index=True)
    first.sort()
    return {k: v[first] for k, v in cat.items()}


def label_meas(cols: Mapping[str, np.ndarray], eph_start: Mapping[str, controls.Ephemeris],
               eph_mid: Mapping[str, controls.Ephemeris], *, match_arcsec: float,
               convention: str = "mid", max_match_arcsec: float = 5.0) -> dict[str, np.ndarray]:
    """Offsets of every measurement from the Horizons place at the exposure start (``mjd``) and at
    mid-exposure (``mjd + exptime/2``), per site (``eph_*`` keyed by Horizons site code, rows at
    exactly those times). Truth = the nearest measurement within ``match_arcsec`` of the place at
    the ``convention`` time, at most one per exposure."""
    n = len(cols["measid"])
    inst = np.asarray(cols["instrument"]).astype(str)
    t0 = np.asarray(cols["mjd"], float)
    tm = t0 + np.asarray(cols["exptime"], float) / 2 / 86400
    keys = ("sep_start", "sep_mid", "along_start", "cross_start", "along_mid", "cross_mid", "rate_arcsec_hr",
            "rate_ra", "rate_dec", "pred_vmag", "pred_r_au", "pred_ra_mid", "pred_dec_mid", "pos_3sigma_arcsec")
    out = {k: np.full(n, np.nan) for k in keys}
    sites = np.array([HORIZONS_SITE.get(i, "W84") for i in inst])
    for site in sorted(set(sites.tolist())):
        m = sites == site
        for tag, t, eph in (("start", t0, eph_start.get(site)), ("mid", tm, eph_mid.get(site))):
            if eph is None:
                continue
            j = eph_lookup(eph, t[m])
            ok = j >= 0
            rows = np.flatnonzero(m)[ok]
            jj = j[ok]
            out[f"sep_{tag}"][rows] = controls.angsep_deg(cols["ra"][rows], cols["dec"][rows],
                                                         eph.ra_deg[jj], eph.dec_deg[jj]) * 3600
            a, c = along_cross_arcsec(cols["ra"][rows], cols["dec"][rows], eph.ra_deg[jj], eph.dec_deg[jj],
                                      eph.rate_ra_cosdec[jj], eph.rate_dec[jj])
            out[f"along_{tag}"][rows], out[f"cross_{tag}"][rows] = a, c
            if tag == "mid":
                out["rate_arcsec_hr"][rows] = eph.rate_arcsec_hr[jj]
                out["rate_ra"][rows], out["rate_dec"][rows] = eph.rate_ra_cosdec[jj], eph.rate_dec[jj]
                out["pred_vmag"][rows], out["pred_r_au"][rows] = eph.vmag[jj], eph.r_au[jj]
                out["pred_ra_mid"][rows], out["pred_dec_mid"][rows] = eph.ra_deg[jj], eph.dec_deg[jj]
                out["pos_3sigma_arcsec"][rows] = np.hypot(eph.ra_3sigma[jj], eph.dec_3sigma[jj])
    sep = out[f"sep_{convention}"]
    # match radius: the base radius plus Horizons' own 3-sigma place uncertainty, capped at 5 arcsec
    unc = np.where(np.isfinite(out["pos_3sigma_arcsec"]), out["pos_3sigma_arcsec"], 0.0)
    radius = np.minimum(match_arcsec + unc, max(match_arcsec, max_match_arcsec))
    out["match_radius_arcsec"] = radius
    truth = np.zeros(n, bool)
    expo = np.asarray(cols["exposure"]).astype(str)
    cand = np.flatnonzero(np.isfinite(sep) & (sep <= radius))
    for e in np.unique(expo[cand]):
        c = cand[expo[cand] == e]
        truth[c[np.argmin(sep[c])]] = True
    out["truth"] = truth
    return out


def exposure_coverage(cols: Mapping[str, np.ndarray], sep_arcsec: np.ndarray, truth: np.ndarray,
                      exposures: Sequence[str], *, cover_arcsec: float = 60.0, min_cover: int = 3) -> np.ndarray:
    """Per exposure in ``exposures``: True when the catalogue holds >= ``min_cover`` measurements
    from that exposure within ``cover_arcsec`` of the place (the place fell on a working CCD) or a
    true detection. ``sep_arcsec`` must be measured from the place at each row's own time.
    Exposures whose night query failed must be excluded by the caller, not passed as uncovered."""
    expo = np.asarray(cols.get("exposure", np.zeros(0, str))).astype(str)
    sep = np.asarray(sep_arcsec, float)
    near = expo[np.isfinite(sep) & (sep < cover_arcsec)]
    names, counts = np.unique(near, return_counts=True)
    n_near = dict(zip(names.tolist(), counts.tolist()))
    det = set(expo[np.asarray(truth, bool)].tolist())
    return np.array([n_near.get(e, 0) >= min_cover or e in det for e in np.asarray(exposures).astype(str)], bool)


# ---------------------------------------------------------------------------------------------
# step 3: what the orphan selection costs
# ---------------------------------------------------------------------------------------------

ORPHAN_CUT_ORDER = ("deltamjd", "o_flags", "flags", "fwhm_ratio", "magerr")


def _orphan_defaults() -> dict:
    import inspect
    p = inspect.signature(nsc.orphan_sql).parameters
    return {k: p[k].default for k in ("max_deltamjd", "max_flags", "fwhm_ratio", "max_magerr")}


def orphan_cut_failures(cols: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Offline mirror of every cut in ``nsc.orphan_sql`` at its own defaults: one boolean column per
    cut, True where the row FAILS it (missing values fail, as SQL comparisons with NULL do).
    ``kept`` is the conjunction of passes."""
    d = _orphan_defaults()
    f = lambda k: np.asarray(cols[k], float)
    lo, hi = d["fwhm_ratio"]
    with np.errstate(invalid="ignore"):
        fail = {
            "deltamjd": ~(f("deltamjd") < d["max_deltamjd"]),
            "o_flags": ~(f("o_flags") <= d["max_flags"]),
            "flags": ~(f("flags") <= d["max_flags"]),
            "fwhm_ratio": ~((f("fwhm") >= lo * f("exp_fwhm")) & (f("fwhm") <= hi * f("exp_fwhm"))),
            "magerr": ~(f("magerr_auto") <= d["max_magerr"]),
        }
    fail["kept"] = ~np.any(np.column_stack([fail[k] for k in ORPHAN_CUT_ORDER]), axis=1)
    return fail


def selection_losses(cols: Mapping[str, np.ndarray], truth: np.ndarray, nights: np.ndarray,
                     harvested_ids: set[str] | None = None) -> dict:
    """True detections (and nights) before and after the orphan selection. Every loss is attributed
    to the first failing cut in ``ORPHAN_CUT_ORDER``; each cut is also counted on its own. With
    ``harvested_ids`` (measids actually returned by ``orphan_sql``) the offline mirror is checked
    against the server."""
    truth = np.asarray(truth, bool)
    nights = np.asarray(nights)
    fail = orphan_cut_failures(cols)
    kept = fail["kept"] & truth
    first = np.full(len(truth), "", dtype=object)
    for k in reversed(ORPHAN_CUT_ORDER):
        first[fail[k]] = k
    lost = truth & ~fail["kept"]
    out = {"n_true_all_meas": int(truth.sum()), "n_true_nights_all_meas": int(len(np.unique(nights[truth]))),
           "n_true_orphan_selected": int(kept.sum()),
           "n_true_nights_orphan_selected": int(len(np.unique(nights[kept]))),
           "lost_first_cut": {k: int(np.sum(lost & (first == k))) for k in ORPHAN_CUT_ORDER},
           "fail_each_cut": {k: int(np.sum(truth & fail[k])) for k in ORPHAN_CUT_ORDER}}
    if harvested_ids is not None:
        ids = np.asarray(cols["measid"]).astype(str)
        got = np.array([i in harvested_ids for i in ids], bool)
        out["n_true_in_harvest"] = int(np.sum(truth & got))
        out["mirror_vs_server_disagree"] = int(np.sum(truth & (got != fail["kept"])))
    return out


# ---------------------------------------------------------------------------------------------
# time convention
# ---------------------------------------------------------------------------------------------

def time_convention_fit(along_start: np.ndarray, rate_arcsec_hr: np.ndarray, exptime_s: np.ndarray,
                        group: np.ndarray, sigma_arcsec: np.ndarray, *, clip: float = 5.0) -> dict:
    """Weighted least squares on true detections, along-track offset from the place at ``mjd``:

        along = c_group + delta * rate + beta * rate * exptime / 2      (rate in arcsec/s)

    beta = 1 if ``mjd`` is the exposure start and the measured centroid is the mid-exposure place;
    beta = 0 if ``mjd`` is already mid-exposure. delta (s) absorbs a constant clock offset (e.g. a
    TAI/UTC mix-up). c_group (one per object and season) absorbs along-track orbit error.
    Rows beyond ``clip`` sigma of the fit are dropped iteratively."""
    y = np.asarray(along_start, float)
    rate = np.asarray(rate_arcsec_hr, float) / 3600.0
    x2 = rate * np.asarray(exptime_s, float) / 2.0
    g = np.unique(np.asarray(group).astype(str), return_inverse=True)[1]
    s = np.asarray(sigma_arcsec, float)
    keep = np.isfinite(y) & np.isfinite(rate) & np.isfinite(x2) & np.isfinite(s) & (s > 0)
    ng = int(g.max()) + 1 if len(g) else 0
    res: dict = {"n": 0}
    for _ in range(10):
        X = np.column_stack([np.eye(ng)[g[keep]], rate[keep], x2[keep]]) if keep.any() else np.zeros((0, ng + 2))
        used = X[:, :ng].any(axis=0)
        X = np.column_stack([X[:, :ng][:, used], X[:, ng:]])
        if len(X) <= X.shape[1]:
            return {"n": int(keep.sum()), "error": "too few rows for the fit"}
        w = 1.0 / s[keep]
        coef, *_ = np.linalg.lstsq(X * w[:, None], y[keep] * w, rcond=None)
        r = (y - np.column_stack([np.eye(ng)[g][:, used], rate, x2]) @ coef) / s
        dof = int(keep.sum() - X.shape[1])
        chi2 = float(np.sum(r[keep] ** 2))
        scale = math.sqrt(max(chi2 / dof, 1.0))
        new = keep & (np.abs(r) <= clip * scale)
        cov = np.linalg.inv((X * w[:, None]).T @ (X * w[:, None])) * scale ** 2
        res = {"n": int(keep.sum()), "n_groups": int(used.sum()), "delta_s": float(coef[-2]),
               "delta_err_s": float(math.sqrt(cov[-2, -2])), "beta": float(coef[-1]),
               "beta_err": float(math.sqrt(cov[-1, -1])), "chi2_dof": chi2 / dof, "error_scale": scale,
               "n_clipped": int(np.sum(np.isfinite(y) & ~new & np.isfinite(r)))}
        if np.array_equal(new, keep):
            break
        keep = new
    return res


def intra_night_tracklets(ra, dec, mjd_start, exposure, night, exptime_s=None, *, v_min_arcsec_hr: float = 5.0,
                          v_max_arcsec_hr: float = 200.0, tol_arcsec: float = 1.5, min_exposures: int = 3,
                          max_dt_days: float = 0.2, pair_span: int = 2) -> list[np.ndarray]:
    """Straight-line tracklets of fast movers inside single nights: a pair of detections in two
    exposures sets a rate, every other exposure of that night must hold a detection within
    ``tol_arcsec`` of the line to count. The tolerance grows by rate x (sum of the three exposure
    times) / 2, so membership does not presuppose where in the exposure the centroid lies. Returns
    row-index arrays (one row per exposure)."""
    ra, dec, t = (np.asarray(x, float) for x in (ra, dec, mjd_start))
    et_all = np.zeros(len(t)) if exptime_s is None else np.asarray(exptime_s, float)
    expo, night = np.asarray(exposure).astype(str), np.asarray(night)
    out, seen = [], set()
    for n in np.unique(night):
        rows = np.flatnonzero(night == n)
        if len(np.unique(expo[rows])) < min_exposures:
            continue
        ra0, dec0 = float(np.median(ra[rows])), float(np.median(dec[rows]))
        x, y = controls.tangent_offsets_arcsec(ra[rows], dec[rows], ra0, dec0)
        ex = expo[rows]
        names = list(dict.fromkeys(ex[np.argsort(t[rows], kind="stable")]))
        groups = {e: np.flatnonzero(ex == e) for e in names}
        tmed = {e: float(np.median(t[rows][groups[e]])) for e in names}
        trees = {e: cKDTree(np.column_stack([x[g], y[g]])) for e, g in groups.items()}
        claimed: set[int] = set()
        for ia, ea in enumerate(names):
            for eb in names[ia + 1:ia + 1 + pair_span]:
                dt = (tmed[eb] - tmed[ea]) * 24.0
                if dt <= 0 or dt > max_dt_days * 24:
                    continue
                ga, gb = groups[ea], groups[eb]
                sp = trees[ea].sparse_distance_matrix(trees[eb], v_max_arcsec_hr * dt, output_type="ndarray")
                for i, j in zip(ga[sp["i"]], gb[sp["j"]]):
                    if i in claimed or j in claimed:
                        continue
                    vx =(x[j] - x[i]) / ((t[rows][j] - t[rows][i]) * 24)
                    vy = (y[j] - y[i]) / ((t[rows][j] - t[rows][i]) * 24)
                    if not v_min_arcsec_hr <= math.hypot(vx, vy) <= v_max_arcsec_hr:
                        continue
                    mem = [i, j]
                    for ec in names:
                        if ec in (ea, eb):
                            continue
                        gc = groups[ec]
                        h = (t[rows][gc] - t[rows][i]) * 24
                        d = np.hypot(x[gc] - x[i] - vx * h, y[gc] - y[i] - vy * h)
                        k = int(np.argmin(d))
                        slack = math.hypot(vx, vy) * (et_all[rows][[i, j]].sum() + et_all[rows][gc[k]]) / 2 / 3600
                        if d[k] <= tol_arcsec + slack:
                            mem.append(gc[k])
                    if len(mem) >= min_exposures:
                        key = tuple(sorted(rows[mem].tolist()))
                        if key not in seen:
                            seen.add(key)
                            out.append(np.array(key))
                            claimed.update(mem)
    # keep maximal sets only
    out.sort(key=len, reverse=True)
    final: list[np.ndarray] = []
    used: set[int] = set()
    for k in out:
        if not set(k.tolist()) & used:
            final.append(k)
            used |= set(k.tolist())
    return final


def exposure_time_fraction_fit(ra, dec, mjd_start, exptime_s, sigma_arcsec, tracklets: Sequence[np.ndarray], *,
                               grid: np.ndarray | None = None) -> dict:
    """Fit f in t_eff = mjd + f * exptime: each tracklet is a straight line in (x, y) against t_eff,
    f shared by all tracklets. f = 0.5 means ``mjd`` is the exposure start and the centroid is the
    mid-exposure place; f = 0 means ``mjd`` is already the mid-exposure time. Profile chi2 over a
    grid of f; the 1-sigma interval is where chi2 rises by the reduced chi2 at the minimum."""
    grid = np.round(np.arange(-0.5, 1.5001, 0.005), 6) if grid is None else np.asarray(grid, float)
    ra, dec, t, et, s = (np.asarray(v, float) for v in (ra, dec, mjd_start, exptime_s, sigma_arcsec))
    prep = []
    for k in tracklets:
        x, y = controls.tangent_offsets_arcsec(ra[k], dec[k], float(np.mean(ra[k])), float(np.mean(dec[k])))
        prep.append((x, y, (t[k] - t[k].mean()) * 24.0, et[k] / 3600.0, 1.0 / s[k] ** 2))
    chi = np.zeros(len(grid))
    for x, y, h, e, w in prep:
        for gi, f in enumerate(grid):
            tt = h + f * e
            A = np.column_stack([np.ones_like(tt), tt]) * np.sqrt(w)[:, None]
            for z in (x, y):
                c, *_ = np.linalg.lstsq(A, z * np.sqrt(w), rcond=None)
                chi[gi] += float(np.sum((z * np.sqrt(w) - A @ c) ** 2))
    i = int(np.argmin(chi))
    n = sum(2 * len(p[0]) for p in prep)
    dof = n - 4 * len(prep) - 1
    red = chi[i] / dof if dof > 0 else float("nan")
    inside = grid[chi <= chi[i] + max(red, 1.0)]
    return {"f_best": float(grid[i]), "f_1sigma": [float(inside.min()), float(inside.max())],
            "chi2_min": float(chi[i]), "dof": int(dof), "chi2_dof": red,
            "chi2_at_f0": float(np.interp(0.0, grid, chi)), "chi2_at_f0.5": float(np.interp(0.5, grid, chi)),
            "n_tracklets": len(prep), "n_detections": int(n // 2)}


# ---------------------------------------------------------------------------------------------
# step 4: labelled orphan field, blind run
# ---------------------------------------------------------------------------------------------

def seasons_from_times(mjd: np.ndarray, gap_days: float = 120.0, pad_days: float = 5.0) -> list[tuple[float, float]]:
    t = np.sort(np.asarray(mjd, float))
    if len(t) == 0:
        return []
    cuts = np.flatnonzero(np.diff(t) > gap_days) + 1
    return [(float(c[0] - pad_days), float(c[-1] + pad_days)) for c in np.split(t, cuts)]


def season_box(grid: controls.Ephemeris, span: tuple[float, float], margin_deg: float) -> tuple[float, float, float, float]:
    t = np.arange(span[0], span[1] + 0.5, 1.0)
    ra, dec = grid.interpolate(t)
    return controls.path_box(ra, dec, margin_deg)


def corridor_boxes(ra: np.ndarray, dec: np.ndarray, *, segment_deg: float, margin_deg: float
                   ) -> list[tuple[float, float, float, float]]:
    """Cover a track with RA/Dec boxes, one per piece no longer than ``segment_deg`` from its first
    point, each padded by ``margin_deg`` (a corridor, much smaller than the track's bounding box)."""
    boxes, i, n = [], 0, len(ra)
    while i < n:
        j = i
        while j + 1 < n and controls.angsep_deg(ra[j + 1], dec[j + 1], ra[i], dec[i]) <= segment_deg:
            j += 1
        boxes.append(controls.path_box(np.asarray(ra[i:j + 2]), np.asarray(dec[i:j + 2]), margin_deg))
        i = j + 1
    return boxes


def union_area_deg2(boxes: Sequence[tuple[float, float, float, float]], step_deg: float = 0.01) -> float:
    """Sky area of a union of RA/Dec boxes (RA may wrap), by sampling a grid in (RA, sin Dec)."""
    if not boxes:
        return 0.0
    dec_lo, dec_hi = min(b[2] for b in boxes), max(b[3] for b in boxes)
    s = np.arange(math.sin(math.radians(dec_lo)), math.sin(math.radians(dec_hi)), math.radians(step_deg))
    ra = np.arange(0.0, 360.0, step_deg)
    hit = 0
    for sv in s:
        d = math.degrees(math.asin(sv))
        row = np.zeros(len(ra), bool)
        for b in boxes:
            if b[2] <= d <= b[3]:
                row |= controls._in_box(ra, np.full(len(ra), d), *b)
        hit += int(row.sum())
    return hit * step_deg * math.degrees(math.radians(step_deg))


def label_field_rows(field: DetectionTable, truth_ids: Mapping[str, Mapping[str, float]]) -> DetectionTable:
    """Copy the truth label and the Horizons r/V onto orphan rows by ``measid`` (scoring only)."""
    ids = np.asarray(field.det_id).astype(str)
    extra = dict(field.extra)
    extra["truth"] = np.array([i in truth_ids for i in ids], bool)
    for k in ("pred_r_au", "pred_vmag"):
        extra[k] = np.array([truth_ids[i][k] if i in truth_ids else np.nan for i in ids], float)
    return DetectionTable(**{c: getattr(field, c) for c in field._columns}, survey=field.survey, extra=extra)


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def build_labels(designation: str, exp: ExposureTable, exp_index: Sequence[int], *, cache: Path,
                 match_arcsec: float = 1.0, cand_arcsec: float = 20.0, group_deg: float = 0.0) -> dict:
    """Steps 1-3 for one control: Horizons coverage, every nearby NSC measurement, labels at both
    time conventions, per-exposure coverage on the detector, nights available."""
    inst_all = np.asarray(exp.extra["instrument"]).astype(str)
    idx = np.asarray(exp_index, np.int64)
    grids = horizons_grids(designation, (HORIZONS_SITE[i] for i in inst_all[idx]), cache_dir=cache)
    cov = horizons_coverage(designation, exp, idx, grids=grids)
    qmask = cov["inside_fov"] & (cov["r_au"] >= 0)
    queries = night_queries(cov, qmask, group_deg=group_deg)
    ok, err = fetch_night_meas(queries, cache_dir=cache / "sql")
    failed_nights = {(e["instrument"], int(n)) for e in err for n in np.atleast_1d(e["night"])}
    cols = concat_cols([o["cols"] for o in ok])
    out = {"designation": designation, "grids": grids, "cov": cov, "queries": queries, "query_errors": err,
           "cols": cols}
    if not cols:
        out.update(lab=None, covered=np.zeros(len(idx), bool), query_failed=np.zeros(len(idx), bool))
        return out
    # grid places first (cheap), exact Horizons only for rows that can matter
    inst = np.asarray(cols["instrument"]).astype(str)
    t0 = np.asarray(cols["mjd"], float)
    tm = t0 + np.asarray(cols["exptime"], float) / 2 / 86400
    gra, gdec = grid_place(grids, inst, tm)
    gsep = controls.angsep_deg(cols["ra"], cols["dec"], gra, gdec) * 3600
    cand = gsep < cand_arcsec
    eph_s, eph_m = {}, {}
    sites = np.array([HORIZONS_SITE.get(i, "W84") for i in inst])
    for site in sorted(set(sites[cand].tolist())):
        m = cand & (sites == site)
        eph_s[site] = horizons_times_site(designation, site, t0[m], cache_dir=cache)
        eph_m[site] = horizons_times_site(designation, site, tm[m], cache_dir=cache)
    lab = label_meas(cols, eph_s, eph_m, match_arcsec=match_arcsec)
    lab["grid_sep"] = gsep
    expo = np.asarray(cov["exposure"]).astype(str)
    covered = exposure_coverage(cols, gsep, lab["truth"], expo)
    qfail = np.array([(i, int(n)) in failed_nights for i, n in zip(cov["instrument"], cov["night"])], bool)
    out.update(lab=lab, covered=covered & qmask & ~qfail, query_failed=qfail & qmask)
    return out


def available_summary(st: Mapping) -> dict:
    cov = st["cov"]
    fov = cov["inside_fov"]
    cvd, deep, qf = st["covered"], cov["deep"], st["query_failed"]
    r = {"n_screened_exposures": int(len(fov)),
         "nights_inside_fov_deep": count_nights(cov, fov & deep),
         "nights_inside_inscribed_deep": count_nights(cov, cov["inside_inscribed"] & deep),
         "nights_on_detector": count_nights(cov, cvd),
         "nights_available": count_nights(cov, cvd & deep),
         "exposures_available": int(np.sum(cvd & deep)),
         "nights_query_failed": count_nights(cov, qf),
         "r_au_range": [float(np.nanmin(cov["r_au"][fov])) if fov.any() else None,
                        float(np.nanmax(cov["r_au"][fov])) if fov.any() else None],
         "vmag_range": [float(np.nanmin(cov["vmag"][fov])) if fov.any() else None,
                        float(np.nanmax(cov["vmag"][fov])) if fov.any() else None]}
    lab = st.get("lab")
    if lab is not None:
        truth = lab["truth"]
        inst = np.asarray(st["cols"]["instrument"]).astype(str)
        nights = nsc.night_id(np.asarray(st["cols"]["mjd"], float), inst)
        r["n_true_meas"] = int(truth.sum())
        r["nights_detected_any_cut"] = int(len(np.unique(np.char.add(inst[truth], nights[truth].astype(str)))))
    return r


def truth_rows(st: Mapping) -> dict[str, np.ndarray]:
    """Per true detection: identifiers, timing, rates, offsets at both conventions, cut columns."""
    c, lab = st["cols"], st["lab"]
    t = np.asarray(lab["truth"], bool)
    keep = ("measid", "objectid", "exposure", "instrument", "filter", "mjd", "exptime", "ra", "dec", "raerr", "decerr",
            "mag_auto", "magerr_auto", "ndet", "deltamjd", "o_flags", "flags", "fwhm", "exp_fwhm", "ccdnum")
    out = {k: np.asarray(c[k])[t] for k in keep}
    for k in ("sep_start", "sep_mid", "along_start", "cross_start", "along_mid", "cross_mid", "rate_arcsec_hr",
              "pred_vmag", "pred_r_au", "pos_3sigma_arcsec", "match_radius_arcsec"):
        out[k] = np.asarray(lab[k])[t]
    fail = orphan_cut_failures(c)
    for k in ORPHAN_CUT_ORDER + ("kept",):
        out[f"cut_{k}" if k != "kept" else "orphan_kept"] = fail[k][t]
    return out


def harvest_field(st: Mapping, *, cache: Path, margin_deg: float = 0.1, seasons: Sequence[int] | None = None,
                  tile_deg: float = 0.5, segment_deg: float = 0.5) -> dict:
    """Orphans (``nsc.orphan_sql`` cuts, unchanged) in a corridor of boxes along each observing
    season's path, each restricted to that season's time span. Returns the labelled field and the
    box list (one record per box)."""
    cov = st["cov"]
    # seasons from every exposure that put the place on a detector, deep or not: the depth test uses
    # an assumed colour, and a detection on a "shallow" night is still a detection the linker may use
    avail = st["covered"]
    spans = seasons_from_times(cov["mjd_mid"][avail])
    nights_per = []
    for a, b in spans:
        m = avail & (cov["mjd_mid"] >= a) & (cov["mjd_mid"] <= b)
        nights_per.append(count_nights(cov, m))
    use = list(range(len(spans))) if seasons is None else list(seasons)
    site = "W84" if "W84" in st["grids"] else sorted(st["grids"])[0]
    parts, info, errors = [], [], []
    for k in use:
        span = spans[k]
        tt = np.arange(span[0], span[1] + 0.5, 1.0)
        tra, tdec = st["grids"][site].interpolate(tt)
        for box in corridor_boxes(tra, tdec, segment_deg=segment_deg, margin_deg=margin_deg):
            rec = {"season": k, "mjd_span": span, "box": box, "area_deg2": controls.box_area_deg2(box),
                   "nights_available": nights_per[k]}
            det = None
            for attempt in range(4):  # finished tiles are cached, so a retry only redoes the failed ones
                try:
                    t_h = time.perf_counter()
                    det = nsc.harvest_orphans(*box, tile_deg=tile_deg, workers=2, cache_dir=cache / "sql")
                    break
                except Exception as exc:  # noqa: BLE001 - a failed harvest is recorded, never an empty field
                    rec["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
                    if "too many clients" not in rec["error"] or attempt == 3:
                        break
                    time.sleep(30.0 * (attempt + 1))
            if det is None:
                errors.append(rec)
                info.append(rec)
                continue
            rec.pop("error", None)
            t = np.asarray(det.extra["mjd_start"], float)
            det = det.select((t >= span[0]) & (t <= span[1]))
            rec["n_orphans"] = len(det)
            print(f"  harvest season {k} box {np.round(box, 3).tolist()}: {len(det)} orphans, "
                  f"{time.perf_counter() - t_h:.0f} s", flush=True)
            info.append(rec)
            parts.append(det)
    field = DetectionTable.concat(parts) if parts else None
    if field is not None:
        _, first = np.unique(field.det_id, return_index=True)
        field = field.select(np.sort(first))
    truth_ids = {}
    if st.get("lab") is not None:
        lab, c = st["lab"], st["cols"]
        for j in np.flatnonzero(lab["truth"]):
            truth_ids[str(c["measid"][j])] = {"pred_r_au": float(lab["pred_r_au"][j]), "pred_vmag": float(lab["pred_vmag"][j])}
    if field is not None:
        field = label_field_rows(field, truth_ids)
    return {"field": field, "seasons": info, "season_nights_all": nights_per, "errors": errors,
            "area_deg2_union": union_area_deg2([r["box"] for r in info if "error" not in r]),
            "truth_ids": truth_ids}


def _link_row(l) -> dict:
    return {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in l.summary().items()} | {
        "mjd_ref": float(l.mjd_ref), "mag_median": l.mag_median, "chi2_dof": float(l.chi2 / max(l.dof, 1))}


def run_blind(field: DetectionTable, config, *, area_deg2: float) -> dict:
    """Blind link (labels stripped, ``mining.nsc_orphans``) and score as ``mining.run_control`` does."""
    from .linker import link
    from .mining import nsc_orphans, true_barycentric_r_au
    blind = nsc_orphans(field)
    assert "truth" not in blind.extra
    diag: dict = {}
    t0 = time.perf_counter()
    links = link(blind, config, diagnostics=diag)
    seconds = time.perf_counter() - t0
    score = controls.score_recovery([l.det_ids for l in links], field, min_nights=config.min_nights)
    out = {"n_orphans": len(field), "n_links": len(links), "link_seconds": round(seconds, 1),
           **{f"score_{k}": v for k, v in dataclasses.asdict(score).items()}}
    truth = np.asarray(field.extra["truth"], bool)
    codes = np.asarray(blind.extra["obs_code"]).astype(str)
    row = {d: i for i, d in enumerate(field.det_id)}
    if score.best_link >= 0:
        best = links[score.best_link]
        out["best_link"] = _link_row(best)
        out["true_r_au"] = true_barycentric_r_au(field, best.mjd_ref, site=codes[truth])
        out["true_r_au_definition"] = ("mining.true_barycentric_r_au: barycentric distance at the link's reference "
                                       "epoch from Horizons heliocentric r at each truth detection; same quantity as best_link.r_au")
        rows = np.array([row[d] for d in best.det_ids])
        out["best_link_rows"] = {"measid": field.det_id[rows], "mjd": field.mjd[rows], "ra": field.ra_deg[rows],
                                 "dec": field.dec_deg[rows], "band": field.band[rows], "mag": field.mag[rows],
                                 "obs_code": codes[rows], "truth": truth[rows]}
    true_ids = set(field.det_id[truth])
    others = []
    for k, l in enumerate(links):
        if k == score.best_link or (set(l.det_ids) & true_ids):
            continue
        rows = np.array([row[d] for d in l.det_ids])
        others.append(dict(_link_row(l), detections=[
            {"measid": str(field.det_id[i]), "mjd": float(field.mjd[i]), "ra_deg": float(field.ra_deg[i]),
             "dec_deg": float(field.dec_deg[i]), "band": str(field.band[i]), "mag": float(field.mag[i])} for i in rows]))
    out["other_links"] = others
    out["n_false_links"] = len(others)
    out["false_links_per_deg2"] = len(others) / area_deg2 if area_deg2 > 0 else None
    out["diagnostics"] = {k: v for k, v in diag.items() if isinstance(v, (int, float, str))}
    out["_links"] = links
    return out


def known_check(best_rows: Mapping[str, np.ndarray], designation: str) -> dict:
    """``known.check_track`` on the linked detections' observed places, at the site holding most of them."""
    from . import known
    codes = np.asarray(best_rows["obs_code"]).astype(str)
    names, counts = np.unique(codes, return_counts=True)
    site = str(names[np.argmax(counts)])
    m = codes == site
    pts = list(zip(np.asarray(best_rows["ra"], float)[m], np.asarray(best_rows["dec"], float)[m],
                   np.asarray(best_rows["mjd"], float)[m]))
    res = known.check_track(pts, site=site)
    names_found = [x["name"] for x in res["matches"]]
    key = lambda s: "".join(str(s).upper().replace("(", " ").replace(")", " ").split())
    res["designation"] = designation
    res["names_object"] = any(key(designation) in key(n) or key(n) in key(designation) for n in names_found)
    return res


# ---------------------------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------------------------

def _season_mask(t: np.ndarray, seasons: Sequence[Mapping]) -> np.ndarray:
    m = np.zeros(len(t), bool)
    for s in seasons:
        if "error" not in s:
            m |= (t >= s["mjd_span"][0]) & (t <= s["mjd_span"][1])
    return m


def run_nsc_control(designation: str, exp: ExposureTable, exp_index: Sequence[int], *, cache: Path,
                    config=None, match_arcsec: float = 1.0, min_nights: int = 5,
                    seasons: Sequence[int] | None = None, margin_deg: float = 0.1, do_link: bool = True,
                    do_known: bool = True, group_deg: float = 0.0) -> dict:
    """MEASUREMENT: steps 1-5 for one known object; truth labels are used only for scoring."""
    from .mining import CONTROL_CONFIG
    if config is None:
        config = dataclasses.replace(CONTROL_CONFIG, r_max_au=150.0)
    t_start = time.perf_counter()
    st = build_labels(designation, exp, exp_index, cache=cache, match_arcsec=match_arcsec, group_deg=group_deg)
    out: dict = {"designation": designation, "empirical_tag": "measurement", "match_arcsec": match_arcsec,
                 "config": dataclasses.asdict(config), "coverage": available_summary(st),
                 "night_query_errors": st["query_errors"]}
    cov = st["cov"]
    det_expo = set()
    if st["lab"] is not None:
        det_expo = set(np.asarray(st["cols"]["exposure"]).astype(str)[np.asarray(st["lab"]["truth"], bool)].tolist())
    fov = cov["inside_fov"]
    out["exposures"] = {k: np.asarray(cov[k])[fov] for k in (
        "exposure", "instrument", "band", "night", "mjd_mid", "exptime", "maglim", "pred_band_mag", "sep_deg",
        "inside_inscribed", "deep", "r_au", "vmag")}
    out["exposures"]["on_detector"] = st["covered"][fov]
    out["exposures"]["query_failed"] = st["query_failed"][fov]
    out["exposures"]["detected"] = np.array([e in det_expo for e in np.asarray(cov["exposure"])[fov]], bool)
    nearest = {}
    if st["lab"] is not None:
        ce = np.asarray(st["cols"]["exposure"]).astype(str)
        sep = np.where(np.isfinite(st["lab"]["sep_mid"]), st["lab"]["sep_mid"], st["lab"]["grid_sep"])
        for e_, s_, m_ in zip(ce, sep, np.asarray(st["cols"]["mag_auto"], float)):
            if np.isfinite(s_) and s_ < nearest.get(e_, (np.inf, 0))[0]:
                nearest[e_] = (float(s_), float(m_))
    out["exposures"]["nearest_meas_sep_arcsec"] = [nearest.get(e, (None, None))[0] for e in np.asarray(cov["exposure"])[fov]]
    out["exposures"]["nearest_meas_mag"] = [nearest.get(e, (None, None))[1] for e in np.asarray(cov["exposure"])[fov]]
    if st["lab"] is not None:
        tr = truth_rows(st)
        out["truth_detections"] = tr
        inst = np.asarray(st["cols"]["instrument"]).astype(str)
        nights = np.char.add(inst, nsc.night_id(np.asarray(st["cols"]["mjd"], float), inst).astype(str))
        out["selection_all_nights"] = selection_losses(st["cols"], st["lab"]["truth"], nights)
    n_av = out["coverage"]["nights_available"]
    out["eligible"] = bool(n_av >= min_nights)
    if not out["eligible"] and st["query_errors"]:
        # failed lookups are not empty nights: the threshold is undecided, not failed
        out["eligible"] = None
        out["status"] = "incomplete_query_errors"
        out["seconds_total"] = round(time.perf_counter() - t_start, 1)
        return _jsonable(out)
    if not out["eligible"] or not do_link:
        out["status"] = "below_threshold" if not out["eligible"] else "labels_only"
        out["seconds_total"] = round(time.perf_counter() - t_start, 1)
        return _jsonable(out)
    hv = harvest_field(st, cache=cache, margin_deg=margin_deg, seasons=seasons)
    out["seasons"] = hv["seasons"]
    out["season_nights_all"] = hv["season_nights_all"]
    out["seasons_used"] = list(range(len(hv["season_nights_all"]))) if seasons is None else list(seasons)
    out["field_area_deg2_union"] = hv["area_deg2_union"]
    out["harvest_errors"] = hv["errors"]
    field = hv["field"]
    if hv["errors"]:
        out["status"] = "harvest_failed"
        out["seconds_total"] = round(time.perf_counter() - t_start, 1)
        return _jsonable(out)
    # selection losses restricted to the harvested seasons, checked against the server's rows
    c, lab = st["cols"], st["lab"]
    inst = np.asarray(c["instrument"]).astype(str)
    in_seasons = _season_mask(np.asarray(c["mjd"], float), hv["seasons"])
    in_box = np.zeros(len(in_seasons), bool)
    for s in hv["seasons"]:
        m = (np.asarray(c["mjd"], float) >= s["mjd_span"][0]) & (np.asarray(c["mjd"], float) <= s["mjd_span"][1])
        in_box |= m & controls._in_box(np.asarray(c["o_ra"], float), np.asarray(c["o_dec"], float), *s["box"])
    nights = np.char.add(inst, nsc.night_id(np.asarray(c["mjd"], float), inst).astype(str))
    sub = {k: np.asarray(v)[in_box] for k, v in c.items()}
    out["selection_harvested_seasons"] = selection_losses(
        sub, np.asarray(lab["truth"])[in_box], nights[in_box],
        harvested_ids=set(np.asarray(field.det_id).astype(str)) if field is not None else set())
    out["selection_harvested_seasons"]["n_true_outside_season_boxes"] = int(np.sum(lab["truth"] & ~in_box))
    cov = st["cov"]
    avail = st["covered"] & cov["deep"] & _season_mask(cov["mjd_mid"], hv["seasons"])
    out["nights_available_in_field"] = count_nights(cov, avail)
    if field is None or len(field) == 0:
        out["status"] = "empty_field"
        return _jsonable(out)
    truth = np.asarray(field.extra["truth"], bool)
    out["field_n_orphans"] = len(field)
    out["field_n_true"] = int(truth.sum())
    print(f"[{designation}] linking {len(field)} orphans, {int(truth.sum())} true, "
          f"{out['field_area_deg2_union']:.2f} deg2", flush=True)
    blind = run_blind(field, config, area_deg2=hv["area_deg2_union"])
    links = blind.pop("_links")
    out["blind"] = blind
    out["recovered"] = bool(blind["score_recovered"])
    if "best_link" in blind:
        b, br = blind["best_link"], blind["best_link_rows"]
        out["nights_linked"] = blind["score_n_link_true_nights"]
        out["fitted_minus_true_r_au"] = b["r_au"] - blind["true_r_au"]
        # magnitude consistency against the prediction (V -> band with the red template)
        pv = np.array([field.extra["pred_vmag"][list(field.det_id).index(d)] for d in br["measid"]])
        resid = np.asarray(br["mag"], float) - predicted_band_mag(pv, br["band"])
        out["best_link_mag_minus_pred"] = {str(bd): float(np.nanmedian(resid[np.asarray(br["band"]) == bd]))
                                           for bd in np.unique(br["band"])}
        if do_known and out["recovered"]:
            try:
                out["known_check"] = known_check(br, designation)
            except Exception as exc:  # noqa: BLE001
                out["known_check"] = {"verdict": "error", "detail": f"{type(exc).__name__}: {exc}"}
    out["status"] = "linked"
    out["seconds_total"] = round(time.perf_counter() - t_start, 1)
    return _jsonable(out)


def time_convention_report(results: Sequence[Mapping], floor_arcsec: float = 0.01) -> dict:
    """Pooled time-convention fit over every control's true detections, per instrument and overall.
    Groups (intercepts) are object x season (gap > 120 d)."""
    rows = []
    for r in results:
        tr = r.get("truth_detections")
        if not tr:
            continue
        t = np.asarray(tr["mjd"], float)
        order = np.argsort(t)
        season = np.zeros(len(t), int)
        season[order] = np.cumsum(np.r_[0, np.diff(t[order]) > 120])
        for k in range(len(t)):
            rows.append((r["designation"], season[k], str(tr["instrument"][k]), float(tr["along_start"][k]),
                         float(tr["along_mid"][k]), float(tr["cross_mid"][k]), float(tr["rate_arcsec_hr"][k]),
                         float(tr["exptime"][k]), float(tr["raerr"][k]), float(tr["decerr"][k])))
    if not rows:
        return {"n": 0}
    des, sea, inst, a0, am, cm, rate, et, re, de = (np.array(x) for x in zip(*rows))
    a0, am, cm, rate, et, re, de = (np.asarray(x, float) for x in (a0, am, cm, rate, et, re, de))
    sig = np.sqrt(0.5 * (re ** 2 + de ** 2) + floor_arcsec ** 2)
    group = np.char.add(np.char.add(des.astype(str), "|"), sea.astype(str))
    out = {"model": "along_start = c[object,season] + delta*rate + beta*rate*exptime/2; beta=1: mjd is exposure start, "
                    "beta=0: mjd is mid-exposure", "sigma": f"catalogue raerr/decerr (+{floor_arcsec} arcsec in quadrature)",
           "all": time_convention_fit(a0, rate, et, group, sig)}
    for i in np.unique(inst):
        m = inst == i
        shift = rate[m] / 3600 * et[m] / 2
        out[str(i)] = {"fit": time_convention_fit(a0[m], rate[m], et[m], group[m], sig[m]),
                       "n": int(m.sum()), "median_along_start": float(np.median(a0[m])),
                       "median_along_mid": float(np.median(am[m])), "median_cross": float(np.median(cm[m])),
                       "median_predicted_half_exposure_shift": float(np.median(shift)),
                       "exptime_values": sorted(set(et[m].tolist())), "rate_range_arcsec_hr": [float(rate[m].min()), float(rate[m].max())]}
    return out


def truth_window_nights(mjd: np.ndarray, config=None) -> dict:
    """Distinct nights of the given (orphan-selected) true detections in each of the linker's own
    season windows (``linker._season_windows``, read-only). A window with fewer than
    ``seed_min_nights`` nights cannot seed a link, so if no window reaches it the object is lost to
    cadence however clean its detections are."""
    from . import linker as _linker
    if config is None:
        from .mining import CONTROL_CONFIG
        config = dataclasses.replace(CONTROL_CONFIG, r_max_au=150.0)
    nights =np.unique(np.floor(np.asarray(mjd, float) - 0.5))
    if len(nights) == 0:
        return {"n_nights": 0, "window_nights": [], "max_window_nights": 0,
                "seed_min_nights": config.seed_min_nights, "seedable": False}
    wins = _linker._season_windows(nights / _linker.DAYS_PER_YR, config)
    per = [int(len(w)) for w in wins]
    mx = max(per, default=1)
    return {"n_nights": int(len(nights)), "window_nights": per, "max_window_nights": mx,
            "seed_min_nights": config.seed_min_nights, "seedable": mx >= config.seed_min_nights}


def _truth_windows(r: Mapping) -> dict | None:
    t = r.get("truth_detections")
    if not t:
        return None
    kept = np.asarray(t["orphan_kept"], bool)
    return truth_window_nights(np.asarray(t["mjd"], float)[kept])


def summarize(results: Sequence[Mapping], sample: Mapping, *, r_band: tuple[float, float] = (45.0, 150.0)) -> dict:
    """Control table, recovered fraction (exact binomial 95%) over eligible in-band controls, false
    links per deg2 over the linked fields, pooled time-convention fit."""
    from .mining import clopper_pearson
    stratum = {s["pdes"]: k for k, v in sample["strata"].items() for s in v["selected"]}
    table = []
    for r in results:
        b = r.get("blind", {})
        bl = b.get("best_link", {})
        cov = r["coverage"]
        rmed = float(np.median(r["truth_detections"]["pred_r_au"])) if r.get("truth_detections") else None
        table.append({
            "designation": r["designation"], "name": r.get("screen", {}).get("full_name", "").strip(),
            "stratum": stratum.get(r["designation"]), "status": r["status"], "eligible": r["eligible"],
            "n_query_errors": len(r.get("night_query_errors", [])) + len(r.get("harvest_errors", [])),
            "r_helio_au": rmed if rmed is not None else cov["r_au_range"][0], "vmag_range": cov["vmag_range"],
            "nights_inside_fov_deep": cov["nights_inside_fov_deep"], "nights_available": cov["nights_available"],
            "nights_detected_any_cut": cov.get("nights_detected_any_cut"),
            "nights_after_orphan_selection": r.get("selection_harvested_seasons", {}).get("n_true_nights_orphan_selected"),
            "nights_linked": r.get("nights_linked"), "recovered": r.get("recovered"),
            "purity": b.get("score_purity"), "fitted_r_au": bl.get("r_au"), "true_r_au": b.get("true_r_au"),
            "fitted_minus_true_r_au": r.get("fitted_minus_true_r_au"), "chi2_dof": bl.get("chi2_dof"),
            "rms_arcsec": bl.get("rms_arcsec"), "mag_chi2_dof": bl.get("mag_chi2_dof"),
            "n_false_links": b.get("n_false_links"), "field_area_deg2": r.get("field_area_deg2_union"),
            "field_n_orphans": r.get("field_n_orphans"), "link_seconds": b.get("link_seconds"),
            "known_check": (r.get("known_check") or {}).get("verdict"),
            "known_check_names_object": (r.get("known_check") or {}).get("names_object"),
            "selection_lost_first_cut": r.get("selection_harvested_seasons", {}).get("lost_first_cut"),
            "truth_season_windows": _truth_windows(r)})
    def in_band(t):
        return t["r_helio_au"] is not None and r_band[0] <= t["r_helio_au"] < r_band[1]
    elig = [t for t in table if t["eligible"] and t["status"] == "linked" and in_band(t)]
    k, n = sum(bool(t["recovered"]) for t in elig), len(elig)
    linked = [t for t in table if t["status"] == "linked"]
    n_false = sum(t["n_false_links"] or 0 for t in linked)
    area = sum(t["field_area_deg2"] or 0 for t in linked)
    return {"empirical_tag": "measurement (real NSC DR2 rows, Horizons truth used only for scoring)",
            "controls": table,
            "recovered_fraction_in_band": {"band_au": list(r_band), "k": k, "n": n, "fraction": k / n if n else None,
                                           "ci95_clopper_pearson": clopper_pearson(k, n).tolist(),
                                           "designations": [t["designation"] for t in elig]},
            "false_links": {"n": n_false, "area_deg2_summed_over_fields": area,
                            "per_deg2": n_false / area if area else None},
            "time_convention": time_convention_report(results)}


def main(argv: Sequence[str] | None = None) -> None:
    import argparse
    p = argparse.ArgumentParser(description="NSC DR2 known-object control")
    p.add_argument("designation")
    p.add_argument("--screen", type=Path, required=True, help="screen_two_body JSON")
    p.add_argument("--exposures", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--match-arcsec", type=float, default=1.0)
    p.add_argument("--seasons", type=int, nargs="*")
    p.add_argument("--labels-only", action="store_true")
    p.add_argument("--no-known", action="store_true")
    p.add_argument("--group-deg", type=float, default=0.0)
    a = p.parse_args(argv)
    rows = {r["pdes"].strip(): r for r in json.loads(a.screen.read_text())["rows"]}
    exp = ExposureTable.load(a.exposures)
    row = rows[a.designation]
    res = run_nsc_control(a.designation, exp, row["exposure_index"], cache=a.cache, match_arcsec=a.match_arcsec,
                          seasons=a.seasons, do_link=not a.labels_only, do_known=not a.no_known,
                          group_deg=a.group_deg)
    res["screen"] = {k: v for k, v in row.items() if k != "exposure_index"}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: res.get(k) for k in ("designation", "status", "eligible", "recovered", "nights_linked",
                                              "fitted_minus_true_r_au", "seconds_total")}))
    print(json.dumps(res.get("coverage")))


if __name__ == "__main__":
    main()
