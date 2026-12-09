"""Known-object positive controls in Pan-STARRS1 DR2 single-epoch detections.

The archive search is only meaningful if the pipeline recovers real, known, slow-moving
bodies from the same archive. This module

* wraps JPL Horizons (observer ephemerides from Pan-STARRS1, MPC code F51) and the JPL SBDB
  query API with a small on-disk cache,
* selects distant (r > 50 au) known objects bright enough for PS1 single epochs,
* pulls the MAST PS1 DR2 ``Detection`` rows along each object's 2009.5-2015.0 sky path with
  time-constrained cone queries, evaluates the ephemeris at each detection's own time, and
  labels detections within a measured match radius as truth,
* builds labelled ``DetectionTable`` fields (truth + background, raw quality flags) for blind
  linker runs, and scores linker output against them (``score_recovery``).

Time conventions (see ``ps1_obstime_to_utc_mjd``): the PS1 DR2 schema documents
``Detection.obsTime`` as "Modified Julian Date at the midpoint of the observation". The time
scale is not stated in the schema; measured against fast-moving main-belt asteroids it is TAI
(``PS1_OBSTIME_SCALE``), i.e. UTC = obsTime - 34/35 s in 2009-2015. Horizons is always queried with UTC Julian
dates (``TIME_TYPE=UT``), so every comparison happens on the UTC exposure midpoint, which is
also the ``DetectionTable.mjd`` contract.

All network results are measurements; nothing is fabricated on failure (``ControlsError``).
"""
from __future__ import annotations

from dataclasses import dataclass
import csv
import gzip
import hashlib
import io
import json
import math
import os
from pathlib import Path
import threading
import time
from typing import Callable, Iterable, Mapping, Sequence
import urllib.error
import urllib.parse
import urllib.request

import numpy as np

from planet9.detections import DetectionTable

USER_AGENT = "astro-archive-research/0.1"
MAST_PS1_DETECTION_URL = "https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/detection.csv"
HORIZONS_URL = "https://ssd.jpl.nasa.gov/api/horizons.api"
SBDB_QUERY_URL = "https://ssd-api.jpl.nasa.gov/sbdb_query.api"
PS1_SITE = "F51"
PS1_BANDS = {1: "g", 2: "r", 3: "i", 4: "z", 5: "y"}
MAST_PAGESIZE = 50000

#: Columns kept from MAST ``Detection`` (identifiers, astrometry, photometry, every quality column).
PS1_COLUMNS = (
    "detectID", "objID", "imageID", "surveyID", "filterID", "obsTime", "expTime",
    "ra", "dec", "raErr", "decErr", "psfFlux", "psfFluxErr", "apFlux", "kronFlux",
    "psfMajorFWHM", "psfMinorFWHM", "psfQf", "psfQfPerfect", "psfChiSq", "psfLikelihood",
    "extNSigma", "sky", "infoFlag", "infoFlag2", "infoFlag3",
)
_PS1_INT_COLUMNS = {"detectID", "objID", "imageID", "surveyID", "filterID", "infoFlag",
                    "infoFlag2", "infoFlag3"}

#: Measured: obsTime is the exposure midpoint on the TAI scale. Along-track residuals of 31
#: detections of 7 numbered main-belt asteroids (28-43"/h) against Horizons give
#: (true UTC - obsTime) = -34.5 s median, matching -(TAI-UTC) = -34/-35 s; the UTC-midpoint
#: (0 s) and exposure-start (+15..22 s) hypotheses are excluded (data/.../obstime_convention.json).
PS1_OBSTIME_SCALE = "TAI"
PS1_OBSTIME_IS_MIDPOINT = True

# TAI-UTC (s) step table, valid 2009-2017: (first MJD of the step, TAI-UTC).
_LEAP_TABLE = ((54832.0, 34.0), (56109.0, 35.0), (57204.0, 36.0), (57754.0, 37.0))

DEFAULT_CACHE_DIR = Path(os.environ.get(
    "P9_CONTROLS_DIR", Path(__file__).resolve().parents[2] / "data" / "archive_cache" / "controls"))

PS1_3PI_MJD = (55013.0, 57023.0)  # 2009-07-01 .. 2015-01-01 (UTC)
ARCSEC = 1.0 / 3600.0


class ControlsError(RuntimeError):
    """A service failed or returned something unusable. Nothing is fabricated."""


# ---------------------------------------------------------------------------
# HTTP layer (polite, cached, mockable)
# ---------------------------------------------------------------------------

_SERVICE_SLOTS = {"mast": threading.BoundedSemaphore(3), "horizons": threading.BoundedSemaphore(1),
                  "sbdb": threading.BoundedSemaphore(1)}
_SERVICE_MIN_INTERVAL = {"mast": 0.0, "horizons": 0.5, "sbdb": 0.5}
_last_call: dict[str, float] = {}
_last_lock = threading.Lock()


def _urlopen(url: str, timeout: float) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


#: Transport hook; tests replace this with a fake that never touches the network.
transport: Callable[[str, float], bytes] = _urlopen


def http_get(url: str, service: str, *, timeout: float = 180.0, retries: int = 6) -> bytes:
    """GET with a per-service concurrency cap and exponential backoff on 429/5xx/timeouts."""
    slot = _SERVICE_SLOTS[service]
    delay = 2.0
    last_err: Exception | None = None
    for _ in range(retries):
        with slot:
            gap = _SERVICE_MIN_INTERVAL[service]
            if gap:
                with _last_lock:
                    wait = _last_call.get(service, 0.0) + gap - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
            try:
                return transport(url, timeout)
            except urllib.error.HTTPError as err:
                last_err = err
                if err.code not in (429, 500, 502, 503, 504):
                    raise ControlsError(f"{service} HTTP {err.code} for {url[:200]}") from err
                retry_after = err.headers.get("Retry-After") if err.headers else None
                if retry_after and retry_after.isdigit():
                    delay = max(delay, float(retry_after))
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as err:
                last_err = err
            finally:
                with _last_lock:
                    _last_call[service] = time.monotonic()
        time.sleep(delay)
        delay = min(delay * 2.0, 120.0)
    raise ControlsError(f"{service} failed after {retries} attempts: {last_err!r}")


def cached_get(url: str, service: str, cache_dir: Path | None) -> bytes:
    """``http_get`` behind a gzip file cache keyed by the URL hash (``cache_dir=None``: no cache)."""
    if cache_dir is None:
        return http_get(url, service)
    path = Path(cache_dir) / "http" / service / (hashlib.sha1(url.encode()).hexdigest() + ".gz")
    if path.exists():
        return gzip.decompress(path.read_bytes())
    body = http_get(url, service)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_bytes(gzip.compress(body))
    os.replace(tmp, path)
    return body


# ---------------------------------------------------------------------------
# time scales
# ---------------------------------------------------------------------------


def tai_minus_utc(mjd: np.ndarray | float) -> np.ndarray:
    """TAI-UTC in seconds for MJDs in 2009-2017 (leap-second step table)."""
    mjd = np.asarray(mjd, dtype=float)
    if np.any(mjd < _LEAP_TABLE[0][0]):
        raise ValueError("leap table starts at 2009-01-01")
    out = np.full(mjd.shape, _LEAP_TABLE[0][1])
    for start, val in _LEAP_TABLE[1:]:
        out = np.where(mjd >= start, val, out)
    return out


def ps1_obstime_to_utc_mjd(obstime: np.ndarray, exptime_s: np.ndarray | float = 0.0,
                           scale: str | None = None, is_midpoint: bool | None = None) -> np.ndarray:
    """Convert PS1 ``Detection.obsTime`` to the UTC MJD of the exposure midpoint.

    ``scale`` ("UTC" or "TAI") and ``is_midpoint`` default to the measured module constants.
    """
    scale = PS1_OBSTIME_SCALE if scale is None else scale
    is_midpoint = PS1_OBSTIME_IS_MIDPOINT if is_midpoint is None else is_midpoint
    t = np.asarray(obstime, dtype=float).copy()
    if scale.upper() == "TAI":
        t = t - tai_minus_utc(t) / 86400.0
    elif scale.upper() != "UTC":
        raise ValueError(f"unknown time scale {scale!r}")
    if not is_midpoint:
        t = t + 0.5 * np.asarray(exptime_s, dtype=float) / 86400.0
    return t


def ps1_night(mjd_utc) -> np.ndarray:
    """Integer night label for Haleakala (UTC-10): nights split at local noon (22:00 UTC)."""
    return np.floor(np.asarray(mjd_utc, dtype=float) - 22.0 / 24.0).astype(np.int64)


# ---------------------------------------------------------------------------
# spherical helpers
# ---------------------------------------------------------------------------


def _unit(ra_deg, dec_deg) -> np.ndarray:
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], axis=-1)


def angsep_deg(ra1, dec1, ra2, dec2) -> np.ndarray:
    """Great-circle separation (haversine, stable at small angles)."""
    ra1, dec1, ra2, dec2 = (np.radians(np.asarray(x, dtype=float)) for x in (ra1, dec1, ra2, dec2))
    s = np.sin((dec2 - dec1) / 2) ** 2 + np.cos(dec1) * np.cos(dec2) * np.sin((ra2 - ra1) / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(s, 0.0, 1.0))))


def tangent_offsets_arcsec(ra, dec, ra0, dec0) -> tuple[np.ndarray, np.ndarray]:
    """Gnomonic (xi, eta) of (ra, dec) about (ra0, dec0), arcsec; xi is the dRA*cos(dec) axis."""
    ra, dec, ra0, dec0 = (np.radians(np.asarray(x, dtype=float)) for x in (ra, dec, ra0, dec0))
    cosc = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(ra - ra0)
    xi = np.cos(dec) * np.sin(ra - ra0) / cosc
    eta = (np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(ra - ra0)) / cosc
    return np.degrees(xi) * 3600.0, np.degrees(eta) * 3600.0


# ---------------------------------------------------------------------------
# JPL Horizons
# ---------------------------------------------------------------------------


@dataclass
class Ephemeris:
    """Observer ephemeris from F51. ``rate_*`` in arcsec/hour; ``r_au`` heliocentric,
    ``delta_au`` observer distance; ``elong_deg`` solar elongation; ``vmag`` predicted V."""

    designation: str
    mjd_utc: np.ndarray
    ra_deg: np.ndarray
    dec_deg: np.ndarray
    rate_ra_cosdec: np.ndarray
    rate_dec: np.ndarray
    vmag: np.ndarray
    r_au: np.ndarray
    delta_au: np.ndarray
    elong_deg: np.ndarray
    ra_3sigma: np.ndarray | None = None   # arcsec, Horizons formal 3-sigma (quantity 36)
    dec_3sigma: np.ndarray | None = None

    def __post_init__(self) -> None:
        nan = np.full(len(self.mjd_utc), np.nan)
        self.ra_3sigma = nan.copy() if self.ra_3sigma is None else np.asarray(self.ra_3sigma, float)
        self.dec_3sigma = nan.copy() if self.dec_3sigma is None else np.asarray(self.dec_3sigma, float)

    @property
    def rate_arcsec_hr(self) -> np.ndarray:
        return np.hypot(self.rate_ra_cosdec, self.rate_dec)

    def __len__(self) -> int:
        return len(self.mjd_utc)

    def interpolate(self, mjd: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Position at arbitrary times by cubic-Hermite interpolation on unit vectors using the
        Horizons rates (accurate to the ~0.2" diurnal-parallax term on a daily grid)."""
        mjd = np.asarray(mjd, dtype=float)
        t = self.mjd_utc
        if len(t) < 2:
            raise ValueError("need >= 2 ephemeris rows to interpolate")
        i = np.clip(np.searchsorted(t, mjd) - 1, 0, len(t) - 2)
        h = t[i + 1] - t[i]
        s = (mjd - t[i]) / h
        ra0, ra1 = self.ra_deg[i], self.ra_deg[i + 1]
        ra1 = ra0 + ((ra1 - ra0 + 180.0) % 360.0 - 180.0)
        dec0, dec1 = self.dec_deg[i], self.dec_deg[i + 1]
        cd0 = np.cos(np.radians(dec0))
        cd1 = np.cos(np.radians(dec1))
        hr = h * 24.0
        m_ra0 = self.rate_ra_cosdec[i] / 3600.0 / np.maximum(cd0, 1e-9) * hr
        m_ra1 = self.rate_ra_cosdec[i + 1] / 3600.0 / np.maximum(cd1, 1e-9) * hr
        m_d0 = self.rate_dec[i] / 3600.0 * hr
        m_d1 = self.rate_dec[i + 1] / 3600.0 * hr
        h00 = 2 * s**3 - 3 * s**2 + 1
        h10 = s**3 - 2 * s**2 + s
        h01 = -2 * s**3 + 3 * s**2
        h11 = s**3 - s**2
        ra = h00 * ra0 + h10 * m_ra0 + h01 * ra1 + h11 * m_ra1
        dec = h00 * dec0 + h10 * m_d0 + h01 * dec1 + h11 * m_d1
        return ra % 360.0, dec


def _horizons_command(designation: str) -> str:
    des = designation.strip()
    return f"{des};" if des.isdigit() else f"DES={des};"


def _parse_horizons(result: str, designation: str) -> Ephemeris:
    if "$$SOE" not in result:
        raise ControlsError(f"Horizons returned no ephemeris for {designation!r}: {result[-600:]}")
    head, body = result.split("$$SOE", 1)
    body = body.split("$$EOE", 1)[0]
    header_line = [ln for ln in head.splitlines() if ln.strip().startswith("Date")][-1]
    names = [h.strip() for h in header_line.split(",")]

    def col(prefix: str) -> int:
        for k, n in enumerate(names):
            if n.startswith(prefix):
                return k
        raise ControlsError(f"Horizons column {prefix!r} missing in {names}")

    idx = {"t": col("Date"), "ra": col("R.A."), "dec": col("DEC"), "dra": col("dRA*cosD"),
           "ddec": col("d(DEC)/dt"), "v": col("APmag"), "r": names.index("r"),
           "delta": col("delta"), "elong": col("S-O-T")}
    optional = {"ra3": "RA_3sigma", "dec3": "DEC_3sigma"}
    for k, prefix in optional.items():
        if any(n.startswith(prefix) for n in names):
            idx[k] = col(prefix)
    rows = [ln.split(",") for ln in body.strip().splitlines() if ln.strip()]

    def num(tok: str) -> float:
        tok = tok.strip()
        return float(tok) if tok and tok != "n.a." else math.nan

    arr = {k: np.array([num(r[j]) for r in rows]) for k, j in idx.items()}
    return Ephemeris(designation, arr["t"] - 2400000.5, arr["ra"], arr["dec"], arr["dra"],
                     arr["ddec"], arr["v"], arr["r"], arr["delta"], arr["elong"],
                     arr.get("ra3"), arr.get("dec3"))


def _horizons_url(designation: str, **params: str) -> str:
    base = {"format": "json", "COMMAND": f"'{_horizons_command(designation)}'",
            "EPHEM_TYPE": "OBSERVER", "CENTER": f"'{PS1_SITE}'", "QUANTITIES": "'1,3,9,19,20,23,36'",
            "ANG_FORMAT": "DEG", "CSV_FORMAT": "YES", "EXTRA_PREC": "YES", "OBJ_DATA": "NO",
            "CAL_FORMAT": "JD", "TIME_TYPE": "UT"}
    base.update(params)
    return HORIZONS_URL + "?" + urllib.parse.urlencode(base, quote_via=urllib.parse.quote)


def _horizons_call(url: str, designation: str, cache_dir: Path | None) -> Ephemeris:
    raw = cached_get(url, "horizons", cache_dir)
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as err:
        raise ControlsError(f"Horizons returned non-JSON: {raw[:200]!r}") from err
    if "error" in payload:
        raise ControlsError(f"Horizons error for {designation!r}: {payload['error']}")
    return _parse_horizons(payload.get("result", ""), designation)


def horizons_at_times(designation: str, mjd_utc: Sequence[float], *, cache_dir: Path | None = DEFAULT_CACHE_DIR,
                      chunk: int = 60) -> Ephemeris:
    """Astrometric ICRF ephemeris from F51 at an explicit list of UTC MJDs (Horizons TLIST)."""
    times = np.unique(np.round(np.asarray(mjd_utc, dtype=float), 8))
    parts = []
    for k in range(0, len(times), chunk):
        jd = times[k:k + chunk] + 2400000.5
        tlist = " ".join(f"'{x:.8f}'" for x in jd)
        url = _horizons_url(designation, TLIST_TYPE="JD", TLIST=tlist)
        parts.append(_horizons_call(url, designation, cache_dir))
    if not parts:
        raise ValueError("no times given")
    return _concat_eph(parts, designation)


def horizons_grid(designation: str, mjd_start: float, mjd_stop: float, step: str = "1d", *,
                  cache_dir: Path | None = DEFAULT_CACHE_DIR) -> Ephemeris:
    """Regular-step ephemeris (UTC) between two MJDs."""
    def cal(mjd: float) -> str:
        return f"'JD {mjd + 2400000.5:.6f}'"
    url = _horizons_url(designation, START_TIME=cal(mjd_start), STOP_TIME=cal(mjd_stop),
                        STEP_SIZE=f"'{step}'")
    return _horizons_call(url, designation, cache_dir)


def _concat_eph(parts: Sequence[Ephemeris], designation: str) -> Ephemeris:
    fields = ("mjd_utc", "ra_deg", "dec_deg", "rate_ra_cosdec", "rate_dec", "vmag", "r_au",
              "delta_au", "elong_deg", "ra_3sigma", "dec_3sigma")
    cat = {f: np.concatenate([getattr(p, f) for p in parts]) for f in fields}
    order = np.argsort(cat["mjd_utc"])
    return Ephemeris(designation, **{f: v[order] for f, v in cat.items()})


# ---------------------------------------------------------------------------
# SBDB + control selection
# ---------------------------------------------------------------------------

SBDB_FIELDS = ("pdes", "full_name", "name", "a", "e", "i", "om", "w", "ma", "epoch", "H", "q", "ad")


def sbdb_bright_tnos(h_max: float, *, cache_dir: Path | None = DEFAULT_CACHE_DIR) -> list[dict]:
    """TNO-class objects with H <= h_max from the SBDB query API (orbital elements + H)."""
    params = {"fields": ",".join(SBDB_FIELDS), "sb-class": "TNO",
              "sb-cdata": json.dumps({"AND": [f"H|LT|{h_max}"]}, separators=(",", ":"))}
    url = SBDB_QUERY_URL + "?" + urllib.parse.urlencode(params)
    payload = json.loads(cached_get(url, "sbdb", cache_dir))
    out = []
    for row in payload.get("data", []):
        rec = dict(zip(payload["fields"], row))
        for k in ("a", "e", "i", "om", "w", "ma", "epoch", "H", "q", "ad"):
            rec[k] = float(rec[k]) if rec.get(k) not in (None, "") else math.nan
        out.append(rec)
    return out


_OBLIQ = math.radians(23.4392911)


def kepler_position_au(a, e, inc, om, w, ma, epoch_jd, jd) -> np.ndarray:
    """Two-body heliocentric ICRF-equatorial position (au); adequate for target pre-selection."""
    n = 0.9856076686 / a**1.5
    m = np.radians((ma + n * (np.asarray(jd) - epoch_jd)) % 360.0)
    ecc_anom = m.copy()
    for _ in range(50):
        ecc_anom = ecc_anom - (ecc_anom - e * np.sin(ecc_anom) - m) / (1 - e * np.cos(ecc_anom))
    x_orb = a * (np.cos(ecc_anom) - e)
    y_orb = a * math.sqrt(1 - e * e) * np.sin(ecc_anom)
    i, o, ww = math.radians(inc), math.radians(om), math.radians(w)
    px = math.cos(o) * math.cos(ww) - math.sin(o) * math.sin(ww) * math.cos(i)
    py = math.sin(o) * math.cos(ww) + math.cos(o) * math.sin(ww) * math.cos(i)
    pz = math.sin(ww) * math.sin(i)
    qx = -math.cos(o) * math.sin(ww) - math.sin(o) * math.cos(ww) * math.cos(i)
    qy = -math.sin(o) * math.sin(ww) + math.cos(o) * math.cos(ww) * math.cos(i)
    qz = math.cos(ww) * math.sin(i)
    xe, ye, ze = px * x_orb + qx * y_orb, py * x_orb + qy * y_orb, pz * x_orb + qz * y_orb
    ce, se = math.cos(_OBLIQ), math.sin(_OBLIQ)
    return np.stack([xe, ce * ye - se * ze, se * ye + ce * ze], axis=-1)


def preselect_controls(tnos: Iterable[Mapping], *, r_min: float = 50.0, v_max: float = 22.5,
                       dec_min: float = -30.0, mjd: float = 56000.0) -> list[dict]:
    """Two-body screen at ``mjd`` (2012.2): r > r_min, rough V = H + 5 log10(r^2) <= v_max + 0.5,
    heliocentric Dec > dec_min - 2. Survivors must be confirmed with Horizons."""
    out = []
    jd = mjd + 2400000.5
    for t in tnos:
        if not all(np.isfinite([t["a"], t["e"], t["H"]])) or t["e"] >= 1:
            continue
        pos = kepler_position_au(t["a"], t["e"], t["i"], t["om"], t["w"], t["ma"], t["epoch"], jd)
        r = float(np.linalg.norm(pos))
        dec = math.degrees(math.asin(pos[2] / r))
        v = t["H"] + 5 * math.log10(r * r)
        if r > r_min and v <= v_max + 0.5 and dec > dec_min - 2.0:
            out.append({**t, "r_2012": r, "v_rough": v, "dec_helio": dec})
    return sorted(out, key=lambda d: d["v_rough"])


# ---------------------------------------------------------------------------
# MAST PS1 DR2 detections
# ---------------------------------------------------------------------------


def _ps1_url(ra: float, dec: float, radius: float, mjd_min: float | None, mjd_max: float | None,
             columns: Sequence[str]) -> str:
    params = [("ra", f"{ra:.7f}"), ("dec", f"{dec:.7f}"), ("radius", f"{radius:.7f}"),
              ("pagesize", str(MAST_PAGESIZE)), ("columns", "[" + ",".join(columns) + "]")]
    if mjd_min is not None:
        params.append(("obsTime.gte", f"{mjd_min:.6f}"))
    if mjd_max is not None:
        params.append(("obsTime.lte", f"{mjd_max:.6f}"))
    return MAST_PS1_DETECTION_URL + "?" + urllib.parse.urlencode(params, safe="[],")


def _parse_ps1_csv(raw: bytes, columns: Sequence[str]) -> dict[str, np.ndarray]:
    text = raw.decode("utf-8", errors="replace")
    reader = csv.reader(io.StringIO(text))
    try:
        header = next(reader)
    except StopIteration:
        return {c: np.array([], dtype=np.int64 if c in _PS1_INT_COLUMNS else float) for c in columns}
    if header[:1] and not set(columns) <= set(header):
        raise ControlsError(f"unexpected MAST header {header[:5]} / {text[:200]!r}")
    rows = [r for r in reader if r]
    out = {}
    for c in columns:
        j = header.index(c)
        vals = [r[j] for r in rows]
        if c in _PS1_INT_COLUMNS:
            out[c] = np.array([int(v) if v not in ("", "null", "NULL") else -1 for v in vals], dtype=np.int64)
        else:
            f = np.array([float(v) if v not in ("", "null", "NULL") else math.nan for v in vals])
            out[c] = np.where(f == -999.0, math.nan, f)  # MAST float sentinel, as in ps1.parse_csv
    return out


def ps1_cone(ra: float, dec: float, radius: float, mjd_min: float | None = None,
             mjd_max: float | None = None, *, columns: Sequence[str] = PS1_COLUMNS,
             cache_dir: Path | None = DEFAULT_CACHE_DIR, _depth: int = 0) -> dict[str, np.ndarray]:
    """PS1 DR2 detections in a cone, optionally restricted to an obsTime range (raw obsTime).

    MAST caps a page at 50,000 rows; a full page is split into two time halves (an exact
    partition) instead of relying on unordered pagination.
    """
    url = _ps1_url(ra, dec, radius, mjd_min, mjd_max, columns)
    res = _parse_ps1_csv(cached_get(url, "mast", cache_dir), columns)
    n = len(res[columns[0]])
    if n < MAST_PAGESIZE:
        return res
    if _depth > 20:
        raise ControlsError("cone still saturated after 20 time splits")
    lo = PS1_3PI_MJD[0] - 400 if mjd_min is None else mjd_min
    hi = PS1_3PI_MJD[1] + 400 if mjd_max is None else mjd_max
    mid = 0.5 * (lo + hi)
    a = ps1_cone(ra, dec, radius, lo, mid, columns=columns, cache_dir=cache_dir, _depth=_depth + 1)
    b = ps1_cone(ra, dec, radius, mid + 1e-6, hi, columns=columns, cache_dir=cache_dir, _depth=_depth + 1)
    return {c: np.concatenate([a[c], b[c]]) for c in columns}


def ps1_objid_detections(objid: int, *, columns: Sequence[str] = ("detectID", "objID", "obsTime", "ra", "dec", "filterID"),
                         cache_dir: Path | None = DEFAULT_CACHE_DIR) -> dict[str, np.ndarray]:
    """Every PS1 DR2 detection carrying ``objid`` (all epochs), to test whether a moving-object
    detection's objID is a singleton, an intra-night group, or shared with a static source."""
    params = [("objID", str(int(objid))), ("pagesize", str(MAST_PAGESIZE)), ("columns", "[" + ",".join(columns) + "]")]
    url = MAST_PS1_DETECTION_URL + "?" + urllib.parse.urlencode(params, safe="[],")
    return _parse_ps1_csv(cached_get(url, "mast", cache_dir), columns)


def _merge_unique(chunks: Sequence[Mapping[str, np.ndarray]], columns: Sequence[str]) -> dict[str, np.ndarray]:
    if not chunks:
        return {c: np.array([], dtype=np.int64 if c in _PS1_INT_COLUMNS else float) for c in columns}
    cat = {c: np.concatenate([ch[c] for ch in chunks]) for c in columns}
    _, keep = np.unique(cat["detectID"], return_index=True)
    keep.sort()
    return {c: v[keep] for c, v in cat.items()}


def ps1_rows_to_table(rows: Mapping[str, np.ndarray], survey: str = "ps1dr2") -> DetectionTable:
    """Raw PS1 rows -> ``DetectionTable`` (UTC midpoint MJD, AB mag from Jy psfFlux, raw flags in extra)."""
    flux = rows["psfFlux"]
    with np.errstate(divide="ignore", invalid="ignore"):
        mag = np.where(flux > 0, -2.5 * np.log10(flux / 3631.0), np.nan)
        mag_err = np.where(flux > 0, 2.5 / math.log(10) * rows["psfFluxErr"] / flux, np.nan)
    band = np.array([PS1_BANDS.get(int(f), "?") for f in rows["filterID"]])
    extra = {k: np.asarray(v) for k, v in rows.items() if k not in ("ra", "dec")}
    return DetectionTable(
        det_id=rows["detectID"].astype(str), ra_deg=rows["ra"], dec_deg=rows["dec"],
        mjd=ps1_obstime_to_utc_mjd(rows["obsTime"], rows["expTime"]),
        mag=mag, mag_err=mag_err, band=band,
        exposure_id=(rows["imageID"] // 100).astype(str), survey=survey, extra=extra)


# ---------------------------------------------------------------------------
# path-following queries
# ---------------------------------------------------------------------------


@dataclass
class PathWindow:
    ra_deg: float
    dec_deg: float
    radius_deg: float
    mjd_min: float
    mjd_max: float


def plan_path_windows(eph: Ephemeris, *, max_span_deg: float = 0.03, max_days: float = 20.0,
                      margin_deg: float = 0.03, min_elong: float = 45.0) -> list[PathWindow]:
    """Cover the ephemeris track with time-bounded cones. Rows with solar elongation below
    ``min_elong`` are skipped (PS1 does not observe there). Each window spans consecutive
    grid rows whose positions lie within ``max_span_deg`` of the window centre; the cone
    radius adds ``margin_deg`` for ephemeris slop and local background sampling."""
    ok = eph.elong_deg >= min_elong
    xyz = _unit(eph.ra_deg, eph.dec_deg)
    windows: list[PathWindow] = []
    i, n = 0, len(eph)
    step = np.median(np.diff(eph.mjd_utc)) if n > 1 else 1.0
    while i < n:
        if not ok[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and ok[j + 1] and eph.mjd_utc[j + 1] - eph.mjd_utc[i] <= max_days:
            c = xyz[i:j + 2].mean(axis=0)
            c /= np.linalg.norm(c)
            if np.degrees(np.arccos(np.clip(xyz[i:j + 2] @ c, -1, 1))).max() > max_span_deg:
                break
            j += 1
        c = xyz[i:j + 1].mean(axis=0)
        c /= np.linalg.norm(c)
        span = np.degrees(np.arccos(np.clip(xyz[i:j + 1] @ c, -1, 1))).max()
        ra_c = math.degrees(math.atan2(c[1], c[0])) % 360.0
        dec_c = math.degrees(math.asin(c[2]))
        # pad by one grid step of motion on each side so detections between grid rows are inside
        pad_motion = float(eph.rate_arcsec_hr[i:j + 1].max()) * 24.0 * step / 3600.0
        windows.append(PathWindow(ra_c, dec_c, span + pad_motion + margin_deg,
                                  eph.mjd_utc[i] - 0.5 * step, eph.mjd_utc[j] + 0.5 * step))
        i = j + 1
    return windows


def _map_threads(fn, items, workers: int = 3):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, items))


def fetch_path_detections(eph: Ephemeris, *, cache_dir: Path | None = DEFAULT_CACHE_DIR,
                          **plan_kw) -> tuple[dict[str, np.ndarray], list[PathWindow]]:
    """All PS1 detections inside the time-bounded cones that follow the ephemeris track.
    Windows are planned in UTC while MAST filters on raw (TAI) obsTime, so limits are widened
    by 1 minute."""
    windows = plan_path_windows(eph, **plan_kw)
    pad = 60.0 / 86400.0

    def one(w: PathWindow):
        return ps1_cone(w.ra_deg, w.dec_deg, w.radius_deg, w.mjd_min - pad, w.mjd_max + pad,
                        cache_dir=cache_dir)
    chunks = _map_threads(one, windows)
    return _merge_unique(chunks, PS1_COLUMNS), windows


# ---------------------------------------------------------------------------
# labelling
# ---------------------------------------------------------------------------


@dataclass
class EpochRecord:
    """One PS1 exposure frame (``frame_id``) near the predicted position."""

    frame_id: int
    mjd_utc: float
    band: str
    pred_ra: float
    pred_dec: float
    pred_vmag: float
    r_au: float
    rate_arcsec_hr: float
    n_local: int            # background detections in this frame within the coverage radius
    n_local_same_ccd: int   # ... on the chip closest to the prediction
    covered: bool
    nearest_sep_arcsec: float
    detected: bool
    density_per_arcsec2: float  # measured from the annulus in this frame


def label_path(rows: Mapping[str, np.ndarray], designation: str, *, match_radius_arcsec: float,
               cover_radius_arcsec: float = 60.0, min_cover: int = 3,
               coarse: Ephemeris, cache_dir: Path | None = DEFAULT_CACHE_DIR):
    """Exact ephemeris at each candidate detection's own time, then truth labels and per-frame
    coverage / detection records.

    Returns (per-row dict with truth/residual columns, list[EpochRecord], exact Ephemeris).
    A frame is ``covered`` when it has >= ``min_cover`` detections within
    ``cover_radius_arcsec`` of the prediction on the same CCD as the nearest one (chip-gap
    and masked-cell losses inside that radius still count as covered, so the derived
    efficiency is conservative)."""
    n = len(rows["detectID"])
    mjd = ps1_obstime_to_utc_mjd(rows["obsTime"], rows["expTime"])
    out = {"truth": np.zeros(n, bool), "truth_sep_arcsec": np.full(n, np.nan),
           "truth_dxi_arcsec": np.full(n, np.nan), "truth_deta_arcsec": np.full(n, np.nan),
           "pred_vmag": np.full(n, np.nan), "pred_r_au": np.full(n, np.nan)}
    if n == 0:
        return out, [], None
    pra, pdec = coarse.interpolate(mjd)
    near = angsep_deg(rows["ra"], rows["dec"], pra, pdec) * 3600.0 < cover_radius_arcsec + 30.0
    if not near.any():
        return out, [], None
    exact = horizons_at_times(designation, np.unique(mjd[near]), cache_dir=cache_dir)
    key = np.round(exact.mjd_utc, 8)
    lut = {k: j for j, k in enumerate(key)}
    sel = np.flatnonzero(near)
    jj = np.array([lut[k] for k in np.round(mjd[sel], 8)])
    sep = angsep_deg(rows["ra"][sel], rows["dec"][sel], exact.ra_deg[jj], exact.dec_deg[jj]) * 3600.0
    dxi, deta = tangent_offsets_arcsec(rows["ra"][sel], rows["dec"][sel], exact.ra_deg[jj], exact.dec_deg[jj])
    out["truth_sep_arcsec"][sel] = sep
    out["truth_dxi_arcsec"][sel] = dxi
    out["truth_deta_arcsec"][sel] = deta
    out["pred_vmag"][sel] = exact.vmag[jj]
    out["pred_r_au"][sel] = exact.r_au[jj]

    frames = rows["imageID"][sel] // 100
    epochs: list[EpochRecord] = []
    for f in np.unique(frames):
        m = frames == f
        s, idx = sep[m], sel[m]
        k = jj[m][0]
        in_cov = s < cover_radius_arcsec
        nearest = int(np.argmin(s))
        ccd = rows["imageID"][idx[nearest]] % 100
        same_ccd = in_cov & (rows["imageID"][idx] % 100 == ccd)
        inner, outer = 2.0 * match_radius_arcsec, cover_radius_arcsec
        n_ann = int(np.sum((s >= inner) & (s < outer)))
        density = n_ann / (math.pi * (outer**2 - inner**2))
        detected = bool(s[nearest] <= match_radius_arcsec)
        covered = int(same_ccd.sum()) >= min_cover or detected
        if detected:
            # one truth row per frame: the nearest (duplicates within a frame are not expected)
            out["truth"][idx[nearest]] = True
        epochs.append(EpochRecord(
            frame_id=int(f), mjd_utc=float(exact.mjd_utc[k]),
            band=PS1_BANDS.get(int(rows["filterID"][idx[nearest]]), "?"),
            pred_ra=float(exact.ra_deg[k]), pred_dec=float(exact.dec_deg[k]),
            pred_vmag=float(exact.vmag[k]), r_au=float(exact.r_au[k]),
            rate_arcsec_hr=float(exact.rate_arcsec_hr[k]), n_local=int(in_cov.sum()),
            n_local_same_ccd=int(same_ccd.sum()), covered=bool(covered),
            nearest_sep_arcsec=float(s[nearest]), detected=detected, density_per_arcsec2=density))
    epochs.sort(key=lambda e: e.mjd_utc)
    return out, epochs, exact


def chance_match_expectation(epochs: Sequence[EpochRecord], match_radius_arcsec: float) -> float:
    """Expected number of background detections falling inside the match radius, summed over
    covered frames, from each frame's measured annulus density."""
    a = math.pi * match_radius_arcsec**2
    return float(sum(e.density_per_arcsec2 * a for e in epochs if e.covered))


# ---------------------------------------------------------------------------
# labelled fields
# ---------------------------------------------------------------------------


def tile_box(ra_min: float, ra_max: float, dec_min: float, dec_max: float,
             radius_deg: float) -> list[tuple[float, float]]:
    """Cone centres (hex-ish grid in local tangent steps) covering an RA/Dec box (RA may wrap)."""
    span_ra = (ra_max - ra_min) % 360.0
    step = radius_deg * math.sqrt(3.0)
    centres = []
    n_dec = max(1, math.ceil((dec_max - dec_min) / (1.5 * radius_deg)) + 1)
    for k in range(n_dec):
        d = min(dec_min + k * 1.5 * radius_deg, dec_max)
        # widest cos(dec) in this row's band, so the true RA spacing never exceeds the hex step
        cosd = max(math.cos(math.radians(max(abs(d) - 0.75 * radius_deg, 0.0))), 1e-3)
        n_ra = max(1, math.ceil(span_ra * cosd / step) + 1)
        off = 0.5 * step / cosd if k % 2 else 0.0
        for m in range(n_ra + (1 if k % 2 else 0)):
            r = ra_min + min(m * step / cosd - off, span_ra + 0.5 * step / cosd)
            centres.append(((r) % 360.0, d))
    return centres


def _in_box(ra, dec, ra_min, ra_max, dec_min, dec_max) -> np.ndarray:
    return (((ra - ra_min) % 360.0) <= ((ra_max - ra_min) % 360.0)) & (dec >= dec_min) & (dec <= dec_max)


def path_box(ra: np.ndarray, dec: np.ndarray, margin_deg: float) -> tuple[float, float, float, float]:
    """Smallest RA/Dec box (RA-wrap aware) containing the points plus margin (RA margin / cos dec)."""
    ref = float(ra[0])
    rel = (np.asarray(ra) - ref + 180.0) % 360.0 - 180.0
    dmax = float(np.max(np.abs(dec))) + margin_deg
    cosd = max(math.cos(math.radians(min(dmax, 89.0))), 1e-3)
    return ((ref + rel.min() - margin_deg / cosd) % 360.0, (ref + rel.max() + margin_deg / cosd) % 360.0,
            float(np.min(dec)) - margin_deg, float(np.max(dec)) + margin_deg)


def fetch_box(box: tuple[float, float, float, float], mjd_min: float | None = None,
              mjd_max: float | None = None, *, tile_radius_deg: float = 0.1,
              cache_dir: Path | None = DEFAULT_CACHE_DIR) -> dict[str, np.ndarray]:
    """Every PS1 detection in an RA/Dec box (optionally time-limited), via tiled cones."""
    centres = tile_box(*box, tile_radius_deg)

    def one(c):
        return ps1_cone(c[0], c[1], tile_radius_deg, mjd_min, mjd_max, cache_dir=cache_dir)
    rows = _merge_unique(_map_threads(one, centres), PS1_COLUMNS)
    keep = _in_box(rows["ra"], rows["dec"], *box)
    return {k: v[keep] for k, v in rows.items()}


FIELD_EXTRA_KEYS = ("truth", "truth_sep_arcsec", "truth_dxi_arcsec", "truth_deta_arcsec",
                    "pred_vmag", "pred_r_au")


def label_field(field_rows: Mapping[str, np.ndarray], labelled_path_rows: Mapping[str, np.ndarray],
                designation: str) -> DetectionTable:
    """Field rows -> ``DetectionTable`` with truth columns copied from the labelled path rows by
    detectID (rows the path queries never saw are background: truth=False, residual nan)."""
    table = ps1_rows_to_table(field_rows)
    n = len(table)
    lut = {int(d): j for j, d in enumerate(labelled_path_rows["detectID"])}
    j = np.array([lut.get(int(d), -1) for d in field_rows["detectID"]], dtype=np.int64)
    hit = j >= 0
    extra = dict(table.extra)
    for k in FIELD_EXTRA_KEYS:
        src = np.asarray(labelled_path_rows[k])
        col = np.zeros(n, bool) if k == "truth" else np.full(n, np.nan)
        col[hit] = src[j[hit]]
        extra[k] = col
    extra["control"] = np.full(n, designation)
    return DetectionTable(table.det_id, table.ra_deg, table.dec_deg, table.mjd, table.mag,
                          table.mag_err, table.band, table.exposure_id, survey=table.survey,
                          extra=extra)


# ---------------------------------------------------------------------------
# scoring linker output
# ---------------------------------------------------------------------------


@dataclass
class RecoveryScore:
    recovered: bool
    best_link: int            # index into ``links`` (-1 if none touches the truth)
    purity: float             # true members / link size, for the best link
    completeness: float       # true members in the best link / all true detections
    n_true: int
    n_true_nights: int
    n_link_true_nights: int


def score_recovery(links: Sequence[Iterable[str]], table: DetectionTable, *, min_purity: float = 0.5,
                   min_nights: int = 3) -> RecoveryScore:
    """Score linker output (sets of det_ids) against ``table.extra['truth']``.

    The best link is the one with the most true members (ties: higher purity). The control
    counts as recovered when that link has purity >= ``min_purity`` and its true members span
    >= ``min_nights`` distinct nights (``ps1_night``)."""
    truth = np.asarray(table.extra["truth"], bool)
    true_ids = set(np.asarray(table.det_id)[truth].tolist())
    night = {d: int(n) for d, n in zip(table.det_id[truth], ps1_night(table.mjd[truth]))}
    n_true_nights = len(set(night.values()))
    best = (-1, 0, 0.0, 0)
    for k, link in enumerate(links):
        ids = set(map(str, link))
        if not ids:
            continue
        hit = ids & true_ids
        purity = len(hit) / len(ids)
        if (len(hit), purity) > (best[1], best[2]):
            best = (k, len(hit), purity, len({night[d] for d in hit}))
    k, n_hit, purity, nights = best
    completeness = n_hit / len(true_ids) if true_ids else 0.0
    recovered = k >= 0 and purity >= min_purity and nights >= min_nights
    return RecoveryScore(recovered, k, purity, completeness, len(true_ids), n_true_nights, nights)


# ---------------------------------------------------------------------------
# seasons and field construction
# ---------------------------------------------------------------------------


@dataclass
class Season:
    mjd_min: float
    mjd_max: float
    box: tuple[float, float, float, float]


def observing_seasons(eph: Ephemeris, *, min_elong: float = 45.0, margin_deg: float = 0.05,
                      min_days: float = 5.0) -> list[Season]:
    """Contiguous runs of solar elongation >= ``min_elong`` with the RA/Dec box of that run's
    track plus ``margin_deg``."""
    ok = eph.elong_deg >= min_elong
    seasons, i, n = [], 0, len(eph)
    while i < n:
        if not ok[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and ok[j + 1]:
            j += 1
        if eph.mjd_utc[j] - eph.mjd_utc[i] >= min_days:
            sl = slice(i, j + 1)
            seasons.append(Season(float(eph.mjd_utc[i]) - 1.0, float(eph.mjd_utc[j]) + 1.0,
                                  path_box(eph.ra_deg[sl], eph.dec_deg[sl], margin_deg)))
        i = j + 1
    return seasons


def box_area_deg2(box: tuple[float, float, float, float]) -> float:
    ra_min, ra_max, dec_min, dec_max = box
    return float(((ra_max - ra_min) % 360.0) * (180.0 / math.pi)
                 * (math.sin(math.radians(dec_max)) - math.sin(math.radians(dec_min))))


def fetch_season_field(eph: Ephemeris, *, cache_dir: Path | None = DEFAULT_CACHE_DIR,
                       tile_radius_deg: float = 0.1, margin_deg: float = 0.05) -> dict[str, np.ndarray]:
    """Every detection inside each season's path box, restricted to that season's time span.
    (Seasons never overlap in time, so the union is a partition with no duplicates.)"""
    chunks = [fetch_box(s.box, s.mjd_min, s.mjd_max, tile_radius_deg=tile_radius_deg, cache_dir=cache_dir)
              for s in observing_seasons(eph, margin_deg=margin_deg)]
    return _merge_unique(chunks, PS1_COLUMNS)


# ---------------------------------------------------------------------------
# measured statistics
# ---------------------------------------------------------------------------

#: Named bits of the PS1 DetectionFlags / DetectionFlags2 / DetectionFlags3 masks (PS1 DR2 docs).
PS1_FLAG_BITS = {
    "infoFlag": {0x1: "PSFMODEL", 0x2: "EXTMODEL", 0x4: "FITTED", 0x8: "FAIL", 0x10: "POOR", 0x20: "PAIR",
                 0x40: "PSFSTAR", 0x80: "SATSTAR", 0x100: "BLEND", 0x200: "EXTERNAL", 0x400: "BADPSF",
                 0x800: "DEFECT", 0x1000: "SATURATED", 0x2000: "CR_LIMIT", 0x4000: "EXT_LIMIT",
                 0x8000: "MOMENTS_FAILURE", 0x10000: "SKY_FAILURE", 0x20000: "SKYVAR_FAILURE",
                 0x40000: "BELOW_MOMENTS_SN", 0x100000: "BIG_RADIUS", 0x200000: "AP_MAGS",
                 0x400000: "BLEND_FIT", 0x800000: "EXTENDED_FIT", 0x1000000: "EXTENDED_STATS",
                 0x2000000: "LINEAR_FIT", 0x4000000: "NONLINEAR_FIT", 0x8000000: "RADIAL_FLUX",
                 0x10000000: "SIZE_SKIPPED", 0x20000000: "PEAK_ON_SPIKE", 0x40000000: "PEAK_ON_GHOST",
                 0x80000000: "PEAK_OFF_CHIP"},
    "infoFlag2": {0x1: "DIFF_WITH_SINGLE", 0x2: "DIFF_WITH_DOUBLE", 0x4: "MATCHED", 0x8: "ON_SPIKE",
                  0x10: "ON_STARCORE", 0x20: "ON_BURNTOOL", 0x40: "ON_CONVPOOR", 0x80: "PASS1_SRC",
                  0x100: "HAS_BRIGHTER_NEIGHBOR", 0x200: "BRIGHT_NEIGHBOR_1", 0x400: "BRIGHT_NEIGHBOR_10",
                  0x800: "DIFF_SELF_MATCH", 0x1000: "SATSTAR_PROFILE", 0x2000: "ECONTOUR_FEW_PTS",
                  0x4000: "RADBIN_NAN_CENTER", 0x8000: "PETRO_NAN_CENTER", 0x10000: "PETRO_NO_PROFILE",
                  0x20000: "PETRO_INSIG_RATIO", 0x40000: "PETRO_RATIO_ZEROBIN", 0x80000: "EXT_FITS_RUN",
                  0x100000: "EXT_FITS_FAIL", 0x200000: "EXT_FITS_RETRY", 0x400000: "EXT_FITS_NONE"},
    "infoFlag3": {0x1: "NOCAL", 0x2: "POOR_PHOTOM", 0x4: "SKIP_PHOTOM", 0x8: "AREA", 0x10: "POOR_ASTROM",
                  0x20: "SKIP_ASTROM", 0x40: "USED_OBJ", 0x80: "USED_CHIP", 0x100: "BLEND_MEAS",
                  0x200: "BLEND_OBJ", 0x400: "WARP_USED", 0x1000: "BLEND_MEAS_X", 0x2000: "ARTIFACT",
                  0x4000: "SYNTH_MAG", 0x8000: "PHOTOM_UBERCAL", 0x10000: "STACK_PRIMARY",
                  0x20000: "STACK_PHOT_SRC", 0x40000: "ICRF_QSO", 0x80000: "IMAGE_EPOCH",
                  0x100000: "PHOTOM_PSF", 0x200000: "PHOTOM_APER", 0x400000: "PHOTOM_KRON",
                  0x1000000: "MASKED_PSF", 0x2000000: "MASKED_APER", 0x4000000: "MASKED_KRON",
                  0x10000000: "OBJECT_HAS_2MASS", 0x20000000: "OBJECT_HAS_GAIA", 0x40000000: "OBJECT_HAS_TYCHO"},
}

QUALITY_SCALARS = ("psfQfPerfect", "psfQf", "psfChiSq", "psfLikelihood", "extNSigma",
                   "psfMajorFWHM", "psfMinorFWHM", "raErr", "decErr")


def wilson_interval(k: int, n: int, z: float = 1.0) -> tuple[float, float]:
    """Wilson score interval (z=1: ~68%)."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def efficiency_table(epochs: Iterable[Mapping], bin_edges: Sequence[float], key: str = "pred_vmag",
                     by_band: bool = True) -> list[dict]:
    """Covered vs detected frame counts in bins of predicted magnitude (optionally per band),
    with a Wilson 68% interval on the fraction."""
    eps = [e for e in epochs if e["covered"]]
    bands = sorted({e["band"] for e in eps}) if by_band else ["all"]
    out = []
    for b in bands:
        sub = [e for e in eps if not by_band or e["band"] == b]
        v = np.array([e[key] for e in sub], dtype=float)
        d = np.array([e["detected"] for e in sub], dtype=bool)
        for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
            m = (v >= lo) & (v < hi)
            n, k = int(m.sum()), int(d[m].sum())
            if n == 0:
                continue
            lo_ci, hi_ci = wilson_interval(k, n)
            out.append({"band": b, "v_lo": lo, "v_hi": hi, "covered": n, "detected": k,
                        "efficiency": k / n, "ci68": [lo_ci, hi_ci]})
    return out


def quality_comparison(rows: Mapping[str, np.ndarray], truth: np.ndarray, background: np.ndarray) -> dict:
    """Quantiles of the scalar quality columns and per-bit set fractions of the flag masks for
    true detections vs a background selection."""
    qs = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99)
    truth, background = np.asarray(truth, bool), np.asarray(background, bool)
    out: dict = {"n_truth": int(truth.sum()), "n_background": int(background.sum()),
                 "quantiles": list(qs), "scalars": {}, "bits": {}}
    for c in QUALITY_SCALARS:
        if c not in rows:
            continue
        x = np.asarray(rows[c], float)
        x = np.where(x == -999, np.nan, x)
        out["scalars"][c] = {
            "truth": np.nanquantile(x[truth], qs).round(4).tolist() if truth.any() else [],
            "background": np.nanquantile(x[background], qs).round(4).tolist() if background.any() else []}
    for fcol, bits in PS1_FLAG_BITS.items():
        if fcol not in rows:
            continue
        f = np.asarray(rows[fcol], np.int64)
        res = {}
        for bit, name in bits.items():
            t = float(np.mean((f[truth] & bit) != 0)) if truth.any() else math.nan
            b = float(np.mean((f[background] & bit) != 0)) if background.any() else math.nan
            if t > 0 or b > 0:
                res[name] = {"truth": round(t, 4), "background": round(b, 4)}
        out["bits"][fcol] = res
    return out


def objid_behaviour(rows: Mapping[str, np.ndarray], truth: np.ndarray, mjd_utc: np.ndarray) -> dict:
    """How PS1 assigns objIDs to true moving-object detections: true detections and nights per
    objID; ``n_rows_same_objid`` also counts non-truth rows sharing the objID (e.g. a coincident
    static source) among the supplied rows."""
    truth = np.asarray(truth, bool)
    obj = np.asarray(rows["objID"])
    nights = ps1_night(mjd_utc)
    per = []
    for o in np.unique(obj[truth]):
        m = truth & (obj == o)
        per.append({"objID": int(o), "n_truth": int(m.sum()), "n_nights": int(len(np.unique(nights[m]))),
                    "n_rows_same_objid": int(np.sum(obj == o))})
    return {"n_truth": int(truth.sum()), "n_objid": len(per),
            "n_objid_single_detection": sum(p["n_truth"] == 1 for p in per),
            "n_objid_multi_night": sum(p["n_nights"] > 1 for p in per),
            "n_objid_shared_with_nontruth": sum(p["n_rows_same_objid"] > p["n_truth"] for p in per),
            "per_objid": per}
