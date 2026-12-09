"""NOIRLab Source Catalog DR2 (NSC DR2) access via Astro Data Lab, anonymously.

Empirical tag: MEASUREMENT (live public survey catalog, no synthetic rows).

Access facts (verified live 2026-12-08, see tests/test_nsc.py for the pinned request shape):
  * Native query service ``https://datalab.noirlab.edu/query/query`` accepts the public
    anonymous token ``anonymous.0.0.anon_access`` in header ``X-DL-AuthToken`` (the same
    default the ``astro-datalab`` client uses). The URL **must** carry ``async=False``;
    without it the server answers ``Error in query(). Try checking that you are logged in.``
    Anonymous native ``async=True`` is refused with that same message. No header -> HTTP 401.
  * Native SQL is PostgreSQL with q3c: ``q3c_radial_query`` / ``q3c_poly_query`` on
    ``nsc_dr2.object`` are indexed and fast; ``nsc_dr2.meas`` is reached through the indexed
    ``meas.objectid`` (a q3c cone directly on the 6.8e10-row ``meas`` table did not return
    within minutes).
  * TAP (``/tap/sync``, ``/tap/async`` UWS) works anonymously for plain ADQL, but q3c is not
    ADQL and ``CONTAINS(POINT, CIRCLE)`` fails server-side (no pgsphere on nsc_dr2).
  * ``mjd`` in ``meas`` / ``exposure`` equals ``dateobs`` = exposure *start*;
    the midpoint is ``mjd + exptime / 2 / 86400``.
"""
from __future__ import annotations

import csv
import hashlib
import io
import os
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
from scipy.spatial import cKDTree

from planet9.detections import DetectionTable, ExposureTable

QUERY_URL = "https://datalab.noirlab.edu/query"
TAP_URL = "https://datalab.noirlab.edu/tap"
ANON_TOKEN = "anonymous.0.0.anon_access"
USER_AGENT = "astro-archive-research/0.1"
SURVEY = "NSC DR2"
DEFAULT_CACHE_DIR = Path(
    os.environ.get("P9_NSC_CACHE", Path(__file__).resolve().parents[2] / "data" / "archive_cache" / "nsc")
)
MAX_CONCURRENT = 3
_SLOTS = threading.BoundedSemaphore(MAX_CONCURRENT)

# Containing-circle radius (ExposureTable.fov_radius_deg) and a conservative inscribed radius
# used for coverage counting. DECam 2.2 deg wide hexagon; Mosaic-3 36' square; 90Prime ~1.08 deg.
FOV_RADIUS_DEG = {"c4d": 1.15, "k4m": 0.43, "ksb": 0.75}
INSCRIBED_RADIUS_DEG = {"c4d": 0.95, "k4m": 0.30, "ksb": 0.50}
# Site longitudes (deg E) for night bookkeeping: CTIO for DECam, Kitt Peak for Mosaic-3 / 90Prime.
SITE_LON_DEG = {"c4d": -70.81, "k4m": -111.60, "ksb": -111.60}
# 5-sigma limit from the archive's 10-sigma depth assuming background-limited noise.
FIVE_FROM_TEN_SIGMA = 2.5 * np.log10(2.0)

# DES supernova / deep fields (centres, deg), excluded from "best high-latitude" rankings.
DES_DEEP_FIELDS = {
    "C1": (54.274, -27.113), "C2": (54.274, -29.090), "C3": (52.648, -28.100),
    "E1": (7.874, -43.010), "E2": (9.500, -43.999),
    "S1": (42.820, 0.000), "S2": (41.194, -0.991),
    "X1": (34.476, -4.931), "X2": (35.664, -6.413), "X3": (36.449, -4.601),
}

EXPOSURE_COLUMNS = (
    "exposure", "instrument", "expnum", "ra", "dec", "mjd", "filter", "exptime", "airmass",
    "fwhm", "nmeas", "nchips", "depth95", "depth10sig", "zpterm", "ebv", "glat", "elat",
)


class DataLabError(RuntimeError):
    """Server-reported query failure (bad SQL, refused request); not retried."""


# --------------------------------------------------------------------------- HTTP layer


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):  # surface 303s to the UWS client
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def _http(url: str, *, headers: Mapping[str, str], timeout: float, data: bytes | None = None
          ) -> tuple[int, bytes, Mapping[str, str]]:
    """One HTTP exchange without following redirects. The single mock point for tests."""
    req = urllib.request.Request(url, data=data, headers=dict(headers))
    try:
        with _OPENER.open(req, timeout=timeout) as r:
            return r.status, r.read(), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read(), dict(e.headers or {})


def _headers(timeout: float) -> dict[str, str]:
    return {
        "User-Agent": USER_AGENT,
        "X-DL-AuthToken": ANON_TOKEN,
        "X-DL-TimeoutRequest": str(int(timeout)),
        "Content-Type": "text/ascii",
    }


def _with_retries(call: Callable[[], tuple[int, bytes, Mapping[str, str]]], retries: int,
                  backoff: float) -> tuple[int, bytes, Mapping[str, str]]:
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            with _SLOTS:
                status, body, hdrs = call()
        except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as e:
            last = e
        else:
            if status < 500 and status != 429:
                return status, body, hdrs
            last = RuntimeError(f"HTTP {status}: {body[:300]!r}")
        if attempt < retries:
            time.sleep(backoff * 2**attempt)
    raise RuntimeError(f"Data Lab request failed after {retries + 1} attempts: {last}")


def _check_body(status: int, body: bytes) -> str:
    text = body.decode("utf-8", "replace")
    head = text.lstrip()[:200]
    if status != 200 or head.startswith("Error") or "QUERY_STATUS\" value=\"ERROR" in text[:2000]:
        raise DataLabError(f"HTTP {status}: {text[:500].strip()}")
    return text


def _cache_path(cache_dir: Path, kind: str, query: str) -> Path:
    key = hashlib.sha256(f"{kind}\n{query}".encode()).hexdigest()[:24]
    return cache_dir / f"{kind}_{key}.csv"


def _cached(cache_dir: Path | None, kind: str, query: str, fetch: Callable[[], str]) -> str:
    if cache_dir is None:
        return fetch()
    path = _cache_path(Path(cache_dir), kind, query)
    if path.exists():
        return path.read_text(encoding="utf-8")
    text = fetch()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    path.with_suffix(".sql").write_text(query, encoding="utf-8")
    return text


def query_sql(sql: str, *, timeout: float = 600, cache_dir: Path | str | None = DEFAULT_CACHE_DIR,
              retries: int = 3, backoff: float = 15.0) -> str:
    """Anonymous synchronous native-SQL query (q3c available); returns CSV text.

    Server-side errors raise ``DataLabError`` immediately; transport errors / 5xx / 429 are
    retried with exponential backoff. Successful results are cached on disk by query hash.
    """
    url = (f"{QUERY_URL}/query?sql={urllib.parse.quote_plus(sql)}"
           "&ofmt=csv&out=&async=False&drop=False&profile=default")

    def fetch() -> str:
        status, body, _ = _with_retries(
            lambda: _http(url, headers=_headers(timeout), timeout=timeout + 60), retries, backoff)
        return _check_body(status, body)

    return _cached(Path(cache_dir) if cache_dir else None, "sql", sql, fetch)


def query_adql_async(adql: str, *, poll: float = 5.0, max_wait: float = 7200,
                     cache_dir: Path | str | None = DEFAULT_CACHE_DIR, retries: int = 3,
                     backoff: float = 15.0) -> str:
    """Anonymous TAP async (UWS) ADQL query for long scans; returns CSV text. No q3c in ADQL."""
    hdr = {"User-Agent": USER_AGENT}

    def fetch() -> str:
        form = urllib.parse.urlencode(
            {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}).encode()
        status, body, h = _with_retries(
            lambda: _http(f"{TAP_URL}/async", headers=hdr, timeout=120, data=form), retries, backoff)
        job = h.get("Location") or h.get("location")
        if status not in (200, 201, 303) or not job:
            raise DataLabError(f"TAP job creation failed: HTTP {status}: {body[:300]!r}")
        _with_retries(lambda: _http(f"{job}/phase", headers=hdr, timeout=120, data=b"PHASE=RUN"),
                      retries, backoff)
        t0 = time.monotonic()
        while True:
            _, ph, _ = _with_retries(lambda: _http(f"{job}/phase", headers=hdr, timeout=120),
                                     retries, backoff)
            phase = ph.decode().strip()
            if phase == "COMPLETED":
                break
            if phase in ("ERROR", "ABORTED"):
                _, err, _ = _http(f"{job}/error", headers=hdr, timeout=120)
                raise DataLabError(f"TAP job {phase}: {err[:500]!r}")
            if time.monotonic() - t0 > max_wait:
                _http(f"{job}/phase", headers=hdr, timeout=120, data=b"PHASE=ABORT")
                raise TimeoutError(f"TAP job {job} still {phase} after {max_wait}s")
            time.sleep(poll)
        status, body, _ = _with_retries(
            lambda: _http(f"{job}/results/result", headers=hdr, timeout=600), retries, backoff)
        return _check_body(status, body)

    return _cached(Path(cache_dir) if cache_dir else None, "adql", adql, fetch)


def parse_csv(text: str) -> dict[str, np.ndarray]:
    """CSV -> columns; numeric where every non-empty value parses (empty -> nan), else str."""
    reader = csv.reader(io.StringIO(text))
    try:
        names = next(reader)
    except StopIteration:
        return {}
    rows = [r for r in reader if r]
    cols: dict[str, np.ndarray] = {}
    for j, name in enumerate(names):
        vals = [r[j] if j < len(r) else "" for r in rows]
        try:
            # float() accepts "106805_550100" (PEP 515 underscores): NSC ids must stay strings.
            if any("_" in v for v in vals):
                raise ValueError(name)
            cols[name] = np.array([float(v) if v != "" else np.nan for v in vals], dtype=np.float64)
        except ValueError:
            cols[name] = np.array(vals, dtype=str)
    return cols


def query_columns(sql: str, **kw) -> dict[str, np.ndarray]:
    return parse_csv(query_sql(sql, **kw))


# --------------------------------------------------------------------------- geometry


def _unit(ra_deg, dec_deg) -> np.ndarray:
    ra, dec = np.radians(ra_deg), np.radians(dec_deg)
    return np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


_ICRS_TO_GAL = np.array([
    [-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
    [+0.4941094278755837, -0.4448296299600112, +0.7469822444972189],
    [-0.8676661490190047, -0.1980763734312015, +0.4559837761750669],
])


def galactic(ra_deg, dec_deg) -> tuple[np.ndarray, np.ndarray]:
    v = _unit(np.atleast_1d(ra_deg), np.atleast_1d(dec_deg)) @ _ICRS_TO_GAL.T
    l = np.degrees(np.arctan2(v[:, 1], v[:, 0])) % 360.0
    b = np.degrees(np.arcsin(np.clip(v[:, 2], -1, 1)))
    return l, b


def angsep_deg(ra1, dec1, ra2, dec2) -> np.ndarray:
    r1, d1, r2, d2 = map(np.radians, (ra1, dec1, ra2, dec2))
    s = np.sin((d2 - d1) / 2) ** 2 + np.cos(d1) * np.cos(d2) * np.sin((r2 - r1) / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(s, 0, 1))))


def night_id(mjd, instrument) -> np.ndarray:
    """Integer night label that flips at local noon at the telescope site."""
    lon = np.array([SITE_LON_DEG.get(str(i), -70.81) for i in np.atleast_1d(instrument)])
    return np.floor(np.asarray(mjd, dtype=float) + lon / 360.0 - 0.5).astype(np.int64)


def sky_cells(cell_deg: float = 1.0) -> dict[str, np.ndarray]:
    """Near-equal-area cells: Dec bands of ``cell_deg``, RA split to ~``cell_deg``^2 each."""
    out: dict[str, list] = {k: [] for k in ("cell", "ra", "dec", "ra_lo", "ra_hi", "dec_lo", "dec_hi", "area")}
    edges = np.arange(-90.0, 90.0 + 1e-9, cell_deg)
    k = 0
    for lo, hi in zip(edges[:-1], edges[1:]):
        band_area = np.degrees(np.sin(np.radians(hi)) - np.sin(np.radians(lo))) * 360.0
        n = max(1, int(round(band_area / cell_deg**2)))
        ra_e = np.linspace(0, 360, n + 1)
        for a, b in zip(ra_e[:-1], ra_e[1:]):
            out["cell"].append(k); k += 1
            out["ra"].append(0.5 * (a + b)); out["dec"].append(0.5 * (lo + hi))
            out["ra_lo"].append(a); out["ra_hi"].append(b)
            out["dec_lo"].append(lo); out["dec_hi"].append(hi)
            out["area"].append(band_area / n)
    return {k: np.asarray(v) for k, v in out.items()}


# --------------------------------------------------------------------------- exposures


def exposures_from_columns(cols: Mapping[str, np.ndarray]) -> ExposureTable:
    inst = np.asarray(cols["instrument"]).astype(str)
    exptime = np.asarray(cols["exptime"], float)
    mjd_start = np.asarray(cols["mjd"], float)
    depth10 = np.asarray(cols["depth10sig"], float)
    extra = {
        "instrument": inst,
        "mjd_start": mjd_start,
        "exptime": exptime,
        "night": night_id(mjd_start, inst),
    }
    for name in ("expnum", "airmass", "fwhm", "nmeas", "nchips", "depth95", "depth10sig",
                 "zpterm", "ebv", "glat", "elat"):
        if name in cols:
            extra[name] = np.asarray(cols[name])
    return ExposureTable(
        exposure_id=np.asarray(cols["exposure"]).astype(str),
        mjd=mjd_start + exptime / 2.0 / 86400.0,
        ra_deg=cols["ra"],
        dec_deg=cols["dec"],
        fov_radius_deg=np.array([FOV_RADIUS_DEG.get(i, 1.15) for i in inst]),
        band=np.asarray(cols["filter"]).astype(str),
        maglim=depth10 + FIVE_FROM_TEN_SIGMA,
        survey=SURVEY,
        extra=extra,
    )


def fetch_exposure_table(*, cache_dir: Path | str | None = DEFAULT_CACHE_DIR,
                         mjd_edges: Sequence[float] | None = None, workers: int = 2,
                         timeout: float = 600) -> ExposureTable:
    """Whole ``nsc_dr2.exposure`` (412,116 rows) in MJD-range chunks via sync native SQL."""
    if mjd_edges is None:
        mjd_edges = np.arange(56000.0, 59800.0 + 1, 200.0)  # DR2 spans ~2012-2019; ends padded
        mjd_edges = np.concatenate([[0.0], mjd_edges, [1e6]])
    sel = ", ".join(EXPOSURE_COLUMNS)
    sqls = [f"SELECT {sel} FROM nsc_dr2.exposure WHERE mjd >= {a} AND mjd < {b}"
            for a, b in zip(mjd_edges[:-1], mjd_edges[1:])]
    with ThreadPoolExecutor(max_workers=min(workers, MAX_CONCURRENT)) as pool:
        parts = list(pool.map(lambda s: query_columns(s, cache_dir=cache_dir, timeout=timeout), sqls))
    tables = [exposures_from_columns(p) for p in parts if p and len(p.get("exposure", ())) > 0]
    return ExposureTable.concat(tables)


def coverage_summary(exp: ExposureTable, *, cell_deg: float = 1.0, deep_maglim: float = 23.0,
                     season_gap_days: float = 120.0,
                     bands: Sequence[str] = ("u", "g", "r", "i", "z", "Y", "VR")
                     ) -> dict[str, np.ndarray]:
    """Per-cell multi-night coverage from exposure centres and inscribed footprints.

    A cell counts an exposure when its centre lies within the instrument's inscribed radius of
    the exposure centre (conservative: chip gaps and dead CCDs are ignored, edges are dropped).
    Columns: n_exp, n_nights, n_nights_deep (any exposure with 5-sigma maglim >= deep_maglim),
    baseline_days (first to last night), n_seasons (night clusters separated by > season_gap_days),
    n_nights_<band>, median_maglim_<band>, glat, linkable (>= 5 nights over >= 365 d).
    """
    cells = sky_cells(cell_deg)
    tree = cKDTree(_unit(cells["ra"], cells["dec"]))
    inst = np.asarray(exp.extra["instrument"]).astype(str)
    rad = np.array([INSCRIBED_RADIUS_DEG.get(i, 0.95) for i in inst])
    chord = 2 * np.sin(np.radians(rad) / 2)
    hits = tree.query_ball_point(_unit(exp.ra_deg, exp.dec_deg), chord)
    lens = np.fromiter((len(h) for h in hits), dtype=np.int64, count=len(hits))
    ei = np.repeat(np.arange(len(exp)), lens)
    ci = np.fromiter((c for h in hits for c in h), dtype=np.int64, count=int(lens.sum()))
    ncell = len(cells["ra"])
    nights = np.asarray(exp.extra.get("night", night_id(exp.mjd, inst)), dtype=np.int64)[ei]
    maglim = exp.maglim[ei]
    band = exp.band[ei]

    out: dict[str, np.ndarray] = {k: cells[k] for k in ("ra", "dec", "ra_lo", "ra_hi", "dec_lo", "dec_hi", "area")}
    out["glat"] = galactic(cells["ra"], cells["dec"])[1]
    out["n_exp"] = np.bincount(ci, minlength=ncell)

    def distinct_nights(mask: np.ndarray) -> np.ndarray:
        key = np.unique(ci[mask] * (1 << 32) + nights[mask])
        return np.bincount(key >> 32, minlength=ncell)

    out["n_nights"] = distinct_nights(np.ones(len(ci), bool))
    out["n_nights_deep"] = distinct_nights(np.isfinite(maglim) & (maglim >= deep_maglim))
    first = np.full(ncell, np.iinfo(np.int64).max)
    last = np.full(ncell, np.iinfo(np.int64).min)
    np.minimum.at(first, ci, nights)
    np.maximum.at(last, ci, nights)
    out["baseline_days"] = np.where(out["n_exp"] > 0, last - first, 0).astype(float)

    key = np.unique(ci * (1 << 32) + nights)
    kc, kn = key >> 32, key & ((1 << 32) - 1)
    new_season = np.ones(len(key), bool)
    new_season[1:] = (kc[1:] != kc[:-1]) | (np.diff(kn) > season_gap_days)
    out["n_seasons"] = np.bincount(kc[new_season], minlength=ncell)

    for b in bands:
        m = band == b
        out[f"n_nights_{b}"] = distinct_nights(m)
        med = np.full(ncell, np.nan)
        good = m & np.isfinite(maglim)
        if good.any():
            order = np.lexsort((maglim[good], ci[good]))
            cs, ms = ci[good][order], maglim[good][order]
            starts = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1]])
            ends = np.r_[starts[1:], len(cs)]
            lo, hi = (starts + ends - 1) // 2, (starts + ends) // 2
            med[cs[starts]] = 0.5 * (ms[lo] + ms[hi])  # sorted within cell -> exact median
        out[f"median_maglim_{b}"] = med
    out["linkable"] = (out["n_nights"] >= 5) & (out["baseline_days"] >= 365)
    return out


def coverage_at(summary: Mapping[str, np.ndarray], ra: float, dec: float) -> dict[str, object]:
    """Row of ``summary`` for the cell containing (ra, dec)."""
    ra = ra % 360.0
    m = ((summary["dec_lo"] <= dec) & (dec < summary["dec_hi"])
         & (summary["ra_lo"] <= ra) & (ra < summary["ra_hi"]))
    i = int(np.flatnonzero(m)[0])
    return {k: (v[i].item() if hasattr(v[i], "item") else v[i]) for k, v in summary.items()}


def in_des_deep_field(ra, dec, radius_deg: float = 1.5) -> np.ndarray:
    ra, dec = np.atleast_1d(ra), np.atleast_1d(dec)
    hit = np.zeros(len(ra), bool)
    for fra, fdec in DES_DEEP_FIELDS.values():
        hit |= angsep_deg(ra, dec, fra, fdec) < radius_deg
    return hit


def best_cells(summary: Mapping[str, np.ndarray], n: int = 10, min_abs_glat: float = 20.0,
               exclude_des_deep: bool = True, key: str = "n_nights_deep") -> np.ndarray:
    """Indices of the ``n`` best cells by ``key`` (ties: n_nights, then baseline)."""
    ok = np.abs(summary["glat"]) > min_abs_glat
    if exclude_des_deep:
        ok &= ~in_des_deep_field(summary["ra"], summary["dec"])
    idx = np.flatnonzero(ok)
    order = np.lexsort((-summary["baseline_days"][idx], -summary["n_nights"][idx], -summary[key][idx]))
    return idx[order[:n]]


def save_summary(summary: Mapping[str, np.ndarray], path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in summary.items()})
    return path


# --------------------------------------------------------------------------- orphans

ORPHAN_SELECT = (
    "o.id AS objectid, o.ndet, o.deltamjd, o.class_star AS o_class_star, o.flags AS o_flags, "
    "o.fwhm AS o_fwhm, m.measid, m.ra, m.dec, m.raerr, m.decerr, m.mjd, m.filter, "
    "m.mag_auto, m.magerr_auto, m.mag_aper2, m.magerr_aper2, m.exposure, m.ccdnum, m.x, m.y, "
    "m.fwhm, m.class_star, m.asemi, m.bsemi, m.theta, m.kron_radius, m.flags, "
    "e.exptime, e.fwhm AS exp_fwhm, e.depth10sig, e.instrument"
)


def orphan_object_mask(ndet, deltamjd, flags, *, max_ndet: int | None = None, max_deltamjd: float = 0.3,
                       max_flags: int = 0) -> np.ndarray:
    """Offline mirror of the object-level cuts in ``orphan_sql`` (same defaults)."""
    ok = (np.asarray(deltamjd, float) < max_deltamjd) & (np.asarray(flags, float) <= max_flags)
    if max_ndet is not None:
        ok &= np.asarray(ndet, float) <= max_ndet
    return ok


def _poly(ra_lo: float, ra_hi: float, dec_lo: float, dec_hi: float) -> str:
    return f"q3c_poly_query(o.ra, o.dec, ARRAY[{ra_lo},{dec_lo}, {ra_hi},{dec_lo}, {ra_hi},{dec_hi}, {ra_lo},{dec_hi}])"


def orphan_sql(ra_lo: float, ra_hi: float, dec_lo: float, dec_hi: float, *, max_ndet: int | None = None,
               max_deltamjd: float = 0.3, max_flags: int = 0, fwhm_ratio: tuple[float, float] = (0.75, 1.75),
               max_magerr: float = 0.25) -> str:
    """Native SQL for single-night orphans in an RA/Dec box (q3c polygon on ``object``).
    ``ra_lo > ra_hi`` means the box wraps through RA = 0 (queried as two polygons).

    Object cuts: deltamjd < max_deltamjd days (all detections in one night), OR-combined
    SExtractor flags <= max_flags, and ndet <= max_ndet only if given. No ndet cut by default: a
    body beyond ~150 AU moves < 0.5" during a night, so NSC merges all of its same-night
    detections into one object, whose ndet is the number of exposures that night (> 3 on most
    nights of well-covered fields). Measurement cuts: flags <= max_flags, fwhm /
    exposure-median-fwhm inside ``fwhm_ratio`` (point-like; rejects cosmic-ray-like sub-PSF
    detections), magerr_auto <= max_magerr.
    """
    if ra_lo > ra_hi:
        where = f"({_poly(ra_lo, 360.0, dec_lo, dec_hi)} OR {_poly(0.0, ra_hi, dec_lo, dec_hi)})"
    else:
        where = _poly(ra_lo, ra_hi, dec_lo, dec_hi)
    ndet_cut = f"AND o.ndet <= {int(max_ndet)} " if max_ndet is not None else ""
    return (
        f"SELECT {ORPHAN_SELECT} FROM nsc_dr2.object AS o "
        "JOIN nsc_dr2.meas AS m ON m.objectid = o.id "
        "JOIN nsc_dr2.exposure AS e ON e.exposure = m.exposure "
        f"WHERE {where} "
        f"{ndet_cut}AND o.deltamjd < {float(max_deltamjd)} "
        f"AND o.flags <= {int(max_flags)} AND m.flags <= {int(max_flags)} "
        f"AND m.fwhm >= {float(fwhm_ratio[0])} * e.fwhm AND m.fwhm <= {float(fwhm_ratio[1])} * e.fwhm "
        f"AND m.magerr_auto <= {float(max_magerr)}"
    )


def detections_from_columns(cols: Mapping[str, np.ndarray]) -> DetectionTable:
    n = len(cols.get("measid", ()))
    if n == 0:
        return _empty_detections()
    exptime = np.asarray(cols["exptime"], float)
    mjd_start = np.asarray(cols["mjd"], float)
    core = {"measid", "ra", "dec", "mjd", "mag_auto", "magerr_auto", "filter", "exposure"}
    extra = {k: np.asarray(v) for k, v in cols.items() if k not in core}
    extra["mjd_start"] = mjd_start
    return DetectionTable(
        det_id=np.asarray(cols["measid"]).astype(str),
        ra_deg=cols["ra"],
        dec_deg=cols["dec"],
        mjd=mjd_start + exptime / 2.0 / 86400.0,
        mag=cols["mag_auto"],
        mag_err=cols["magerr_auto"],
        band=np.asarray(cols["filter"]).astype(str),
        exposure_id=np.asarray(cols["exposure"]).astype(str),
        survey=SURVEY,
        extra=extra,
    )


_EXTRA_KEYS = tuple(s.split(" AS ")[-1].split(".")[-1].strip()
                    for s in ORPHAN_SELECT.split(",")) + ("mjd_start",)
_NUMERIC_EXTRA = set(_EXTRA_KEYS) - {"objectid", "instrument"}


def _empty_detections() -> DetectionTable:
    core = {"measid", "ra", "dec", "mjd", "mag_auto", "magerr_auto", "filter", "exposure"}
    extra = {k: (np.zeros(0) if k in _NUMERIC_EXTRA else np.zeros(0, dtype=str))
             for k in _EXTRA_KEYS if k not in core}
    z, s = np.zeros(0), np.zeros(0, dtype=str)
    return DetectionTable(s, z, z, z, z, z, s, s, survey=SURVEY, extra=extra)


def _tiles(ra_lo, ra_hi, dec_lo, dec_hi, tile_deg) -> list[tuple[float, float, float, float]]:
    """Sub-boxes of about ``tile_deg``; ``ra_lo > ra_hi`` wraps through RA = 0 and is split there."""
    if ra_lo > ra_hi:
        return _tiles(ra_lo, 360.0, dec_lo, dec_hi, tile_deg) + _tiles(0.0, ra_hi, dec_lo, dec_hi, tile_deg)
    nr = max(1, int(np.ceil((ra_hi - ra_lo) * np.cos(np.radians(0.5 * (dec_lo + dec_hi))) / tile_deg)))
    nd = max(1, int(np.ceil((dec_hi - dec_lo) / tile_deg)))
    re, de = np.linspace(ra_lo, ra_hi, nr + 1), np.linspace(dec_lo, dec_hi, nd + 1)
    return [(float(a), float(b), float(c), float(d))
            for c, d in zip(de[:-1], de[1:]) for a, b in zip(re[:-1], re[1:])]


def harvest_orphans(ra_lo: float, ra_hi: float, dec_lo: float, dec_hi: float, *,
                    tile_deg: float = 0.25, workers: int = 3,
                    cache_dir: Path | str | None = DEFAULT_CACHE_DIR, timeout: float = 600,
                    **cuts) -> DetectionTable:
    """Orphan measurements in a box, tiled into ``tile_deg`` sub-queries (<= 3 in flight).

    Tiles share edges; q3c_poly_query is inclusive, so objects exactly on an edge are
    de-duplicated by ``measid``.
    """
    sqls = [orphan_sql(*t, **cuts) for t in _tiles(ra_lo, ra_hi, dec_lo, dec_hi, tile_deg)]
    with ThreadPoolExecutor(max_workers=min(workers, MAX_CONCURRENT)) as pool:
        parts = list(pool.map(lambda s: query_columns(s, cache_dir=cache_dir, timeout=timeout), sqls))
    tables = [detections_from_columns(p) for p in parts if p and len(p.get("measid", ())) > 0]
    if not tables:
        return _empty_detections()
    det = DetectionTable.concat(tables)
    _, first = np.unique(det.det_id, return_index=True)
    det = det.select(np.sort(first))
    obj_cuts = {k: cuts[k] for k in ("max_ndet", "max_deltamjd", "max_flags") if k in cuts}
    return det.select(orphan_object_mask(det.extra["ndet"], det.extra["deltamjd"], det.extra["o_flags"], **obj_cuts))


def orphan_density(det: DetectionTable, area_deg2: float) -> dict[str, object]:
    """Orphan *sources* (distinct objectid) per deg^2, overall and per observed night."""
    obj = np.asarray(det.extra["objectid"]).astype(str)
    inst = np.asarray(det.extra.get("instrument", np.full(len(det), "c4d"))).astype(str)
    nights = night_id(np.asarray(det.extra.get("mjd_start", det.mjd), float), inst)
    _, first = np.unique(obj, return_index=True)
    n_obj = len(first)
    per_night_nights, per_night_counts = np.unique(nights[first], return_counts=True)
    return {
        "n_meas": len(det),
        "n_sources": n_obj,
        "area_deg2": area_deg2,
        "sources_per_deg2": n_obj / area_deg2,
        "n_nights": len(per_night_nights),
        "median_sources_per_deg2_per_night": float(np.median(per_night_counts) / area_deg2) if n_obj else 0.0,
        "mean_sources_per_deg2_per_night": float(np.mean(per_night_counts) / area_deg2) if n_obj else 0.0,
        "per_night": dict(zip(per_night_nights.tolist(), (per_night_counts / area_deg2).tolist())),
    }


def exposures_for(det: DetectionTable, exp: ExposureTable) -> ExposureTable:
    """Rows of ``exp`` referenced by ``det.exposure_id``."""
    return exp.select(np.isin(exp.exposure_id, np.unique(det.exposure_id)))


def exposures_overlapping(exp: ExposureTable, ra: float, dec: float, radius_deg: float = 0.0) -> ExposureTable:
    """Exposures whose containing circle reaches within ``radius_deg`` of (ra, dec)."""
    sep = angsep_deg(exp.ra_deg, exp.dec_deg, ra, dec)
    return exp.select(sep <= exp.fov_radius_deg + radius_deg)


def iter_cells(summary: Mapping[str, np.ndarray], idx: Iterable[int]):
    for i in idx:
        yield {k: (v[i].item() if hasattr(v[i], "item") else v[i]) for k, v in summary.items()}
