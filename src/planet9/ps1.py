"""Bulk harvester for Pan-STARRS1 DR2 single-epoch detections (MAST catalogs API).

Pipeline: ``harvest`` (region -> raw columns, cached on disk) -> ``to_detection_table`` ->
``select_orphans`` (drop sources seen on more than one night) -> ``quality_cuts`` ->
``build_exposures`` (one row per GPC1 exposure with an empirical 5-sigma depth).

API behaviour, measured against catalogs.mast.stsci.edu on 2026-12-08:
  * ``radius`` is documented as <= 1 deg; the server does not validate it (1.5 deg ran 260 s
    and returned a 504), so the client enforces the limit itself.
  * No ``pagesize`` cap was hit up to 658,467 rows in one response; omitting ``pagesize``
    returned every row. Unsorted results come back in a different order on each call, so
    paging is only safe with ``sort_by=detectID``.
  * JSON/CSV responses carry no total-row field. ``/detection/count.json`` with the same
    filters gives the exact row count, which is how truncation is detected here.
  * Column range filters (``ra.gte``, ``ra.lt``, ``dec.gte``, ``dec.lte`` ...) combine with a
    cone and partition it exactly (4 quadrants summed to the cone count), so cells are
    fetched as "circumscribing cone AND RA/Dec range" with no overlap between cells.

Column conventions (STScI "PS1 Detection table fields" and the API metadata endpoint):
  * ``obsTime``: MJD of the exposure *midpoint*, on the TAI scale. ``mjd`` here is UTC
    midpoint: ``obsTime - (TAI-UTC)/86400`` (34 s before 2012-07-01, 35 s after). The
    STScI page says to "add 34 or 35 seconds" to get UTC, which has the sign of the
    UTC->TAI conversion; the code follows the stated TAI scale (UTC = TAI - leap seconds).
    Checked against 9 JPL-identified asteroids in one 80 s pilot exposure (2014): the
    along-track offset from JPL Horizons positions at this UTC midpoint is -5 +/- 5 s,
    which rules out "midpoint UTC" (+35 s), "start TAI" (+40 s) and "start UTC" (+75 s).
  * ``psfFlux`` / ``psfFluxErr`` are in Jansky, so AB mag = -2.5 log10(F / 3631 Jy).
  * ``imageID = 100 * frameID + ccdID``; ``frameID`` identifies a GPC1 exposure.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from planet9.detections import DetectionTable, ExposureTable

API_BASE = "https://catalogs.mast.stsci.edu/api/v0.1/panstarrs/dr2/detection"
USER_AGENT = "astro-archive-research/0.1"
MAX_RADIUS_DEG = 1.0
MAX_CONCURRENCY = 3
SURVEY = "ps1_dr2"
HALEAKALA_LON_DEG = -156.2569
GPC1_FOV_RADIUS_DEG = 1.65  # circle containing the full GPC1 focal plane (~3.3 deg across)
FILTERS = {1: "g", 2: "r", 3: "i", 4: "z", 5: "y"}

DEFAULT_COLUMNS = (
    "detectID", "objID", "ra", "dec", "raErr", "decErr", "obsTime", "expTime", "filterID",
    "surveyID", "imageID", "zp", "airMass", "psfFlux", "psfFluxErr", "psfQf", "psfQfPerfect",
    "psfChiSq", "psfLikelihood", "psfMajorFWHM", "psfMinorFWHM", "extNSigma", "apFlux",
    "apFluxErr", "kronFlux", "sky", "xPos", "yPos", "infoFlag", "infoFlag2", "infoFlag3",
)
INT_COLUMNS = frozenset({
    "detectID", "objID", "ippObjID", "ippDetectID", "uniquePspsP2id", "filterID", "surveyID",
    "imageID", "dvoRegionID", "infoFlag", "infoFlag2", "infoFlag3", "processingVersion",
})
FLOAT_SENTINEL = -999.0

# (TAI - UTC) in seconds, effective from the given UTC MJD (IERS Bulletin C).
_LEAP_TABLE = ((53736.0, 33.0), (54832.0, 34.0), (56109.0, 35.0), (57204.0, 36.0), (57754.0, 37.0))


# ----------------------------------------------------------------------------- flag bits
INFO_FLAG = {
    "FAIL": 0x8, "POOR": 0x10, "PAIR": 0x20, "SATSTAR": 0x80, "BLEND": 0x100, "BADPSF": 0x400,
    "DEFECT": 0x800, "SATURATED": 0x1000, "CR_LIMIT": 0x2000, "EXT_LIMIT": 0x4000,
    "MOMENTS_FAILURE": 0x8000, "SKY_FAILURE": 0x10000, "SKYVAR_FAILURE": 0x20000,
    "SIZE_SKIPPED": 0x10000000, "PEAK_ON_SPIKE": 0x20000000, "PEAK_ON_GHOST": 0x40000000,
    "PEAK_OFF_CHIP": 0x80000000,
}
INFO_FLAG2 = {
    "ON_SPIKE": 0x8, "ON_STARCORE": 0x10, "ON_BURNTOOL": 0x20, "ON_CONVPOOR": 0x40,
    "HAS_BRIGHTER_NEIGHBOR": 0x100, "BRIGHT_NEIGHBOR_1": 0x200, "BRIGHT_NEIGHBOR_10": 0x400,
    "SATSTAR_PROFILE": 0x1000,
}
INFO_FLAG3 = {
    "NOCAL": 0x1, "POOR_PHOTOM": 0x2, "SKIP_PHOTOM": 0x4, "POOR_ASTROM": 0x10,
    "SKIP_ASTROM": 0x20, "ARTIFACT": 0x2000, "MASKED_PSF": 0x1000000,
}


def _bits(table: Mapping[str, int], names: Iterable[str]) -> int:
    out = 0
    for n in names:
        out |= table[n]
    return out


# Detections whose PSF fit or pixels are unreliable, or that are point-source-inconsistent.
# Reasons (STScI DetectionFlags text in quotes):
#   FAIL "fit failed"; BADPSF "failed to get good estimate of PSF"; DEFECT "thought to be a
#   defect"; SATURATED "bleed trail"; SATSTAR "model peak above saturation"; CR_LIMIT
#   "crNsigma above limit" (cosmic-ray-like, sharper than PSF); EXT_LIMIT "extNsigma above
#   limit" (a body at >250 AU moves <~1"/hr and is a point source); MOMENTS/SKY/SKYVAR
#   failures (local measurement broken); PEAK_ON_SPIKE / PEAK_ON_GHOST / PEAK_OFF_CHIP
#   (optical artefacts / edge); BLEND (deblended fragment, photometry and position shared).
DEFAULT_BAD_INFO_FLAG = _bits(INFO_FLAG, (
    "FAIL", "BADPSF", "DEFECT", "SATURATED", "SATSTAR", "CR_LIMIT", "EXT_LIMIT",
    "MOMENTS_FAILURE", "SKY_FAILURE", "SKYVAR_FAILURE", "PEAK_ON_SPIKE", "PEAK_ON_GHOST",
    "PEAK_OFF_CHIP", "BLEND",
))
# >25% of PSF-weighted pixels on a diffraction spike, star core, burntool-corrected trail or
# poorly convolved region; or a much brighter neighbour dominating the footprint.
DEFAULT_BAD_INFO_FLAG2 = _bits(INFO_FLAG2, (
    "ON_SPIKE", "ON_STARCORE", "ON_BURNTOOL", "ON_CONVPOOR", "BRIGHT_NEIGHBOR_10",
))
# Only ARTIFACT ("thought to be non-astronomical"). POOR_/SKIP_PHOTOM/ASTROM are DVO
# outlier flags relative to the *object mean*; a moving body's detection that happened to
# be associated with a static object would be flagged by them, so they are kept.
DEFAULT_BAD_INFO_FLAG3 = _bits(INFO_FLAG3, ("ARTIFACT",))


# ----------------------------------------------------------------------------- time / phot
def tai_minus_utc(mjd: np.ndarray | float) -> np.ndarray:
    """TAI-UTC in seconds at the given MJD (valid 2006-2026; PS1 DR2 spans 2009-2015)."""
    mjd = np.asarray(mjd, dtype=np.float64)
    out = np.full(mjd.shape, 32.0)
    for start, dat in _LEAP_TABLE:
        out = np.where(mjd >= start, dat, out)
    return out


def obstime_to_utc_mid(obs_time_tai: np.ndarray) -> np.ndarray:
    """PS1 ``obsTime`` (TAI midpoint MJD) -> UTC midpoint MJD. Sentinels become nan."""
    t = np.asarray(obs_time_tai, dtype=np.float64)
    t = np.where(t > 0, t, np.nan)
    first = t - tai_minus_utc(t) / 86400.0
    return t - tai_minus_utc(first) / 86400.0


def flux_to_abmag(flux_jy: np.ndarray, flux_err_jy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """AB mag and 1-sigma error from Jansky flux; nan for non-positive / missing flux."""
    f = np.asarray(flux_jy, dtype=np.float64)
    e = np.asarray(flux_err_jy, dtype=np.float64)
    good = np.isfinite(f) & (f > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        mag = np.where(good, -2.5 * np.log10(np.where(good, f, 1.0) / 3631.0), np.nan)
        err = np.where(good & np.isfinite(e) & (e > 0), 2.5 / np.log(10.0) * e / np.where(good, f, 1.0), np.nan)
    return mag, err


def night_index(mjd_utc: np.ndarray, lon_deg: float = HALEAKALA_LON_DEG) -> np.ndarray:
    """Integer observing-night label that rolls over at local solar noon."""
    return np.floor(np.asarray(mjd_utc, dtype=np.float64) + lon_deg / 360.0 - 0.5).astype(np.int64)


# ----------------------------------------------------------------------------- geometry
def radec_to_xyz(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra = np.radians(np.asarray(ra_deg, dtype=np.float64))
    dec = np.radians(np.asarray(dec_deg, dtype=np.float64))
    return np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def angular_sep_deg(ra1, dec1, ra2, dec2) -> np.ndarray:
    ra1, dec1, ra2, dec2 = (np.radians(np.asarray(x, dtype=np.float64)) for x in (ra1, dec1, ra2, dec2))
    s = np.sin((dec2 - dec1) / 2) ** 2 + np.cos(dec1) * np.cos(dec2) * np.sin((ra2 - ra1) / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(s, 0.0, 1.0))))


def _chord(radius_deg: float) -> float:
    return 2.0 * math.sin(math.radians(radius_deg) / 2.0)


@dataclass(frozen=True)
class Box:
    """RA/Dec box in degrees. ``ra_min > ra_max`` means the box wraps through RA=0."""

    ra_min: float
    ra_max: float
    dec_min: float
    dec_max: float

    @property
    def ra_width(self) -> float:
        w = (self.ra_max - self.ra_min) % 360.0
        return 360.0 if w == 0 and self.ra_max != self.ra_min else w

    def contains(self, ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
        dra = (np.asarray(ra, dtype=np.float64) - self.ra_min) % 360.0
        dec = np.asarray(dec, dtype=np.float64)
        return (dra <= self.ra_width) & (dec >= self.dec_min) & (dec <= self.dec_max)

    def area_deg2(self) -> float:
        sr = math.radians(self.ra_width) * (math.sin(math.radians(self.dec_max)) - math.sin(math.radians(self.dec_min)))
        return sr * (180.0 / math.pi) ** 2

    def padded(self, pad_deg: float) -> "Box":
        dmin, dmax = max(-90.0, self.dec_min - pad_deg), min(90.0, self.dec_max + pad_deg)
        cosd = max(math.cos(math.radians(max(abs(dmin), abs(dmax)))), 1e-3)
        dra = pad_deg / cosd
        if self.ra_width + 2 * dra >= 360.0:
            return Box(0.0, 360.0, dmin, dmax)
        return Box((self.ra_min - dra) % 360.0, (self.ra_max + dra) % 360.0, dmin, dmax)

    def bounding_box(self) -> "Box":
        return self

    @classmethod
    def centred(cls, ra: float, dec: float, side_deg: float) -> "Box":
        """Box of ``side_deg`` x ``side_deg`` on the sky (RA extent widened by 1/cos(dec))."""
        half_dec = side_deg / 2.0
        # Choose the RA width so the spherical area equals side_deg**2.
        s = math.sin(math.radians(dec + half_dec)) - math.sin(math.radians(dec - half_dec))
        width = math.degrees(math.radians(side_deg) ** 2 / s)
        return cls((ra - width / 2) % 360.0, (ra + width / 2) % 360.0, dec - half_dec, dec + half_dec)


@dataclass(frozen=True)
class Cone:
    ra: float
    dec: float
    radius: float

    def contains(self, ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
        return angular_sep_deg(self.ra, self.dec, ra, dec) <= self.radius

    def area_deg2(self) -> float:
        return 2 * math.pi * (1 - math.cos(math.radians(self.radius))) * (180.0 / math.pi) ** 2

    def padded(self, pad_deg: float) -> "Cone":
        return Cone(self.ra, self.dec, self.radius + pad_deg)

    def bounding_box(self) -> Box:
        dmin, dmax = self.dec - self.radius, self.dec + self.radius
        if dmax >= 90.0 or dmin <= -90.0:
            return Box(0.0, 360.0, max(dmin, -90.0), min(dmax, 90.0))
        dra = math.degrees(math.asin(min(1.0, math.sin(math.radians(self.radius)) / math.cos(math.radians(self.dec)))))
        return Box((self.ra - dra) % 360.0, (self.ra + dra) % 360.0, dmin, dmax)


Region = Box | Cone


@dataclass(frozen=True)
class Cell:
    """A query unit: cone circumscribing an RA/Dec rectangle, plus range filters."""

    ra: float
    dec: float
    radius: float
    ra_lo: float
    ra_hi: float
    dec_lo: float
    dec_hi: float
    ra_hi_inclusive: bool = False
    dec_hi_inclusive: bool = False

    def params(self) -> dict[str, str]:
        p = {"ra": f"{self.ra:.8f}", "dec": f"{self.dec:.8f}", "radius": f"{self.radius:.8f}",
             "ra.gte": f"{self.ra_lo:.8f}", "dec.gte": f"{self.dec_lo:.8f}"}
        p["ra.lte" if self.ra_hi_inclusive else "ra.lt"] = f"{self.ra_hi:.8f}"
        p["dec.lte" if self.dec_hi_inclusive else "dec.lt"] = f"{self.dec_hi:.8f}"
        return p


def _ra_segments(box: Box) -> list[tuple[float, float, bool]]:
    """Split the box RA range at 360 -> list of (lo, hi, hi_inclusive) within [0, 360]."""
    if box.ra_width >= 360.0:
        return [(0.0, 360.0, True)]
    lo, hi = box.ra_min % 360.0, box.ra_min % 360.0 + box.ra_width
    if hi <= 360.0:
        return [(lo, hi, True)]
    return [(lo, 360.0, False), (0.0, hi - 360.0, True)]


def plan_cells(region: Region, cell_deg: float = 0.25) -> list[Cell]:
    """Tile a region with non-overlapping RA/Dec cells of roughly ``cell_deg`` on a side."""
    box = region.bounding_box()
    nd = max(1, math.ceil((box.dec_max - box.dec_min) / cell_deg))
    dedges = np.linspace(box.dec_min, box.dec_max, nd + 1)
    cells: list[Cell] = []
    for seg_lo, seg_hi, seg_incl in _ra_segments(box):
        for j in range(nd):
            d0, d1 = float(dedges[j]), float(dedges[j + 1])
            cos_min = max(math.cos(math.radians(min(abs(d0), abs(d1)) if d0 * d1 > 0 else 0.0)), 1e-6)
            nr = max(1, math.ceil((seg_hi - seg_lo) * cos_min / cell_deg))
            redges = np.linspace(seg_lo, seg_hi, nr + 1)
            for i in range(nr):
                r0, r1 = float(redges[i]), float(redges[i + 1])
                rc, dc = (r0 + r1) / 2.0, (d0 + d1) / 2.0
                cr = np.array([r0, r1, r0, r1, rc, rc, r0, r1])
                cd = np.array([d0, d0, d1, d1, d0, d1, dc, dc])
                rad = float(angular_sep_deg(rc, dc, cr, cd).max()) * 1.0001 + 1e-6
                if rad > MAX_RADIUS_DEG:
                    raise ValueError(f"cell radius {rad:.3f} deg exceeds the API limit; reduce cell_deg")
                if isinstance(region, Cone):
                    if float(angular_sep_deg(region.ra, region.dec, rc, dc)) > region.radius + rad:
                        continue
                cells.append(Cell(rc % 360.0, dc, rad, r0, r1, d0, d1,
                                  ra_hi_inclusive=seg_incl and i == nr - 1,
                                  dec_hi_inclusive=j == nd - 1))
    return cells


# ----------------------------------------------------------------------------- HTTP client
class HarvestError(RuntimeError):
    pass


def _default_opener(url: str, timeout: float) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


RETRY_HTTP = frozenset({429, 500, 502, 503, 504})


class MastClient:
    """Rate-polite GET client: at most ``max_concurrency`` (<=3) requests in flight,
    exponential backoff on 429/5xx/network errors. ``opener(url, timeout) -> bytes`` is
    injectable for tests."""

    def __init__(self, base: str = API_BASE, *, max_concurrency: int = MAX_CONCURRENCY,
                 timeout: float = 300.0, retries: int = 5, backoff_s: float = 2.0,
                 opener: Callable[[str, float], bytes] | None = None,
                 sleep: Callable[[float], None] = time.sleep):
        self.base = base
        self._sem = threading.BoundedSemaphore(max(1, min(max_concurrency, MAX_CONCURRENCY)))
        self.timeout, self.retries, self.backoff_s = timeout, retries, backoff_s
        self._open = opener or _default_opener
        self._sleep = sleep
        self._lock = threading.Lock()
        self.n_requests = 0
        self.n_bytes = 0
        self.n_retries = 0

    def url(self, suffix: str, params: Mapping[str, str]) -> str:
        return f"{self.base}{suffix}?{urllib.parse.urlencode(params, safe='[],')}"

    def get(self, suffix: str, params: Mapping[str, str]) -> bytes:
        url = self.url(suffix, params)
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            wait = self.backoff_s * (2 ** attempt)
            try:
                with self._sem:
                    with self._lock:
                        self.n_requests += 1
                    body = self._open(url, self.timeout)
                with self._lock:
                    self.n_bytes += len(body)
                return body
            except urllib.error.HTTPError as e:
                if e.code not in RETRY_HTTP:
                    raise HarvestError(f"HTTP {e.code} for {url}") from e
                retry_after = e.headers.get("Retry-After") if e.headers else None
                if retry_after and retry_after.isdigit():
                    wait = max(wait, float(retry_after))
                last = e
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                last = e
            if attempt < self.retries:
                with self._lock:
                    self.n_retries += 1
                self._sleep(wait)
        raise HarvestError(f"gave up after {self.retries + 1} attempts: {url}") from last

    def count(self, params: Mapping[str, str]) -> int:
        payload = json.loads(self.get("/count.json", params))
        return int(payload["data"][0][0])


# ----------------------------------------------------------------------------- parsing
def parse_csv(text: str | bytes, columns: Sequence[str] | None = None) -> dict[str, np.ndarray]:
    """Parse a MAST CSV page into numpy columns.

    Integer columns -> int64 (missing -> -1); float columns -> float64 with the -999
    sentinel and empty fields mapped to nan. Raises ``HarvestError`` on a ragged row, which
    is what a cut-off response looks like.
    """
    if isinstance(text, bytes):
        text = text.decode("utf-8")
    rows = list(csv.reader(io.StringIO(text)))
    if not rows:
        raise HarvestError("empty CSV response (no header)")
    header = rows[0]
    if columns is not None and [h.lower() for h in header] != [c.lower() for c in columns]:
        raise HarvestError(f"unexpected header {header[:5]}...")
    body = rows[1:]
    if body and not body[-1]:
        body = body[:-1]
    ncol = len(header)
    for k, r in enumerate(body):
        if len(r) != ncol:
            raise HarvestError(f"ragged CSV row {k + 1}: {len(r)} fields, expected {ncol}")
    cols = list(zip(*body)) if body else [() for _ in header]
    out: dict[str, np.ndarray] = {}
    for name, vals in zip(header, cols):
        arr = np.asarray(vals, dtype=str)
        canon = next((c for c in INT_COLUMNS if c.lower() == name.lower()), None)
        if canon is not None:
            arr = np.where(arr == "", "-1", arr)
            out[canon] = arr.astype(np.int64) if arr.size else np.zeros(0, np.int64)
        else:
            arr = np.where((arr == "") | (np.char.lower(arr) == "null"), "nan", arr)
            f = arr.astype(np.float64) if arr.size else np.zeros(0, np.float64)
            out[name] = np.where(f == FLOAT_SENTINEL, np.nan, f)
    return out


def _concat_raw(parts: Sequence[Mapping[str, np.ndarray]], columns: Sequence[str]) -> dict[str, np.ndarray]:
    if not parts:
        return {c: np.zeros(0, np.int64 if c in INT_COLUMNS else np.float64) for c in columns}
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def dedupe(raw: Mapping[str, np.ndarray], key: str = "detectID") -> dict[str, np.ndarray]:
    """Keep the first row per ``key``; output sorted by key."""
    _, first = np.unique(raw[key], return_index=True)
    return {k: v[first] for k, v in raw.items()}


# ----------------------------------------------------------------------------- cell fetch
@dataclass
class CellResult:
    cell: Cell
    count: int
    n_rows: int
    n_pages: int
    paged: bool
    from_cache: bool
    raw: dict[str, np.ndarray] = field(repr=False, default_factory=dict)


def _cell_key(cell: Cell, columns: Sequence[str]) -> str:
    canon = json.dumps({"params": cell.params(), "columns": list(columns)}, sort_keys=True)
    return hashlib.sha1(canon.encode()).hexdigest()[:16]


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def fetch_cell(cell: Cell, client: MastClient, *, columns: Sequence[str] = DEFAULT_COLUMNS,
               pagesize: int = 50_000, cache_dir: Path | None = None) -> CellResult:
    """Fetch every detection in one cell, verified against the server-side count.

    Plan: ``count`` first. If it fits in one page, one unsorted request; otherwise (or if
    the single page comes back short) page with ``sort_by=detectID``. The cell is accepted
    only when the number of unique detectIDs equals the count. Validated pages are written
    to ``cache_dir/<key>/`` as gzip'd raw CSV; ``meta.json`` marks a finished cell.
    """
    base = cell.params()
    cdir = None
    if cache_dir is not None:
        cdir = Path(cache_dir) / _cell_key(cell, columns)
        cdir.mkdir(parents=True, exist_ok=True)
        meta_path = cdir / "meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            pages = [parse_csv(gzip.decompress((cdir / p).read_bytes()), columns) for p in meta["pages"]]
            raw = dedupe(_concat_raw(pages, columns))
            if len(raw["detectID"]) == meta["count"]:
                return CellResult(cell, meta["count"], meta["count"], len(meta["pages"]),
                                  meta["paged"], True, raw)

    count = client.count(base)
    col_param = "[" + ",".join(columns) + "]"

    def _page(page: int | None, sort: bool) -> tuple[str, dict[str, np.ndarray]]:
        name = f"page_{page or 1:04d}{'_s' if sort else ''}.csv.gz"
        if cdir is not None and (cdir / name).exists():
            return name, parse_csv(gzip.decompress((cdir / name).read_bytes()), columns)
        params = dict(base, pagesize=str(pagesize), columns=col_param)
        if sort:
            params.update(sort_by="detectID", page=str(page))
        body = client.get(".csv", params)
        parsed = parse_csv(body, columns)
        if cdir is not None:
            _write_atomic(cdir / name, gzip.compress(body, compresslevel=6))
        return name, parsed

    names: list[str] = []
    paged = False
    raw: dict[str, np.ndarray] = _concat_raw([], columns)
    if count > 0 and count <= pagesize:
        name, part = _page(None, sort=False)
        raw = dedupe(part)
        names = [name]
    if count > 0 and len(raw["detectID"]) != count:
        paged = True
        for attempt in range(2):
            npages = math.ceil(count / pagesize)
            parts, names = [], []
            for p in range(1, npages + 1):
                name, part = _page(p, sort=True)
                if p < npages and len(part["detectID"]) != pagesize:
                    raise HarvestError(f"page {p}/{npages} short ({len(part['detectID'])} rows) for {base}")
                parts.append(part)
                names.append(name)
            raw = dedupe(_concat_raw(parts, columns))
            if len(raw["detectID"]) == count:
                break
            if cdir is not None:  # discard inconsistent pages and retry once from the server
                for n in names:
                    (cdir / n).unlink(missing_ok=True)
        else:
            raise HarvestError(f"cell {base}: got {len(raw['detectID'])} unique rows, count={count}")
    if cdir is not None:
        _write_atomic(cdir / "meta.json", json.dumps(
            {"params": base, "columns": list(columns), "count": count, "pages": names, "paged": paged},
            indent=1).encode())
    return CellResult(cell, count, len(raw["detectID"]), len(names), paged, False, raw)


@dataclass
class HarvestResult:
    raw: dict[str, np.ndarray]
    region: Region
    stats: dict


def harvest(region: Region, *, cache_dir: str | Path | None = None,
            columns: Sequence[str] = DEFAULT_COLUMNS, cell_deg: float = 0.25,
            pagesize: int = 50_000, pad_arcsec: float = 10.0, client: MastClient | None = None,
            max_workers: int = MAX_CONCURRENCY, log: Callable[[str], None] | None = None) -> HarvestResult:
    """Harvest all PS1 DR2 detections in ``region`` padded by ``pad_arcsec``.

    The pad lets orphan selection see other-night detections of sources sitting just inside
    the edge; ``raw['in_core']`` marks rows inside the unpadded region.
    """
    columns = tuple(columns)
    for need in ("detectID", "ra", "dec"):
        if need not in columns:
            raise ValueError(f"columns must include {need}")
    client = client or MastClient()
    padded = region.padded(pad_arcsec / 3600.0)
    cells = plan_cells(padded, cell_deg)
    cache = Path(cache_dir) / "cells" if cache_dir is not None else None
    t0 = time.perf_counter()
    req0, bytes0 = client.n_requests, client.n_bytes
    done = [0]
    lock = threading.Lock()

    def _one(c: Cell) -> CellResult:
        r = fetch_cell(c, client, columns=columns, pagesize=pagesize, cache_dir=cache)
        with lock:
            done[0] += 1
            if log:
                log(f"cell {done[0]}/{len(cells)} ra={c.ra:.3f} dec={c.dec:.3f} rows={r.n_rows}"
                    f"{' paged' if r.paged else ''}{' cache' if r.from_cache else ''}")
        return r

    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, MAX_CONCURRENCY))) as ex:
        results = list(ex.map(_one, cells))
    merged = _concat_raw([r.raw for r in results], columns)
    n_raw = len(merged["detectID"])
    merged = dedupe(merged)
    keep = padded.contains(merged["ra"], merged["dec"])
    merged = {k: v[keep] for k, v in merged.items()}
    merged["in_core"] = region.contains(merged["ra"], merged["dec"])
    stats = {
        "n_cells": len(cells), "n_cells_paged": sum(r.paged for r in results),
        "n_cells_from_cache": sum(r.from_cache for r in results),
        "n_requests": client.n_requests - req0, "n_bytes": client.n_bytes - bytes0,
        "n_retries": client.n_retries, "wall_s": time.perf_counter() - t0,
        "n_rows_fetched": n_raw, "n_rows_unique_padded": int(keep.sum()),
        "n_rows_core": int(merged["in_core"].sum()), "core_area_deg2": region.area_deg2(),
        "pad_arcsec": pad_arcsec, "cell_deg": cell_deg, "pagesize": pagesize,
    }
    return HarvestResult(merged, region, stats)


# ----------------------------------------------------------------------------- tables
def to_detection_table(raw: Mapping[str, np.ndarray], survey: str = SURVEY) -> DetectionTable:
    """Raw API columns -> ``DetectionTable``. Every raw column except ra/dec is kept in
    ``extra`` (flags untouched) together with derived ``frame_id``, ``night`` and
    ``obs_time_tai``."""
    mjd = obstime_to_utc_mid(raw["obsTime"])
    mag, mag_err = flux_to_abmag(raw["psfFlux"], raw["psfFluxErr"])
    filt = np.asarray(raw["filterID"], dtype=np.int64)
    band = np.array([FILTERS.get(int(f), "?") for f in filt]) if len(filt) else np.zeros(0, str)
    frame = np.asarray(raw["imageID"], dtype=np.int64) // 100
    extra = {k: np.asarray(v) for k, v in raw.items() if k not in ("ra", "dec", "obsTime")}
    extra.update(obs_time_tai=np.asarray(raw["obsTime"], dtype=np.float64), frame_id=frame,
                 night=night_index(mjd))
    return DetectionTable(
        det_id=np.asarray(raw["detectID"]).astype(str), ra_deg=raw["ra"], dec_deg=raw["dec"],
        mjd=mjd, mag=mag, mag_err=mag_err, band=band,
        exposure_id=np.char.add("ps1_", frame.astype(str)), survey=survey, extra=extra,
    )


# ----------------------------------------------------------------------------- quality cuts
@dataclass(frozen=True)
class QualityCuts:
    """Parameterised per-detection quality cuts, applied in the order of ``CUT_ORDER``.

    * snr_min: PSF-flux S/N. IPP detects on peak significance, so the table holds rows with
      PSF S/N down to ~1; below 5 the false-positive rate per exposure explodes.
    * psf_qf_perfect_min: PSF-weighted fraction of fully unmasked pixels. Low values sit on
      chip gaps, bad columns, edges or masked stars, where spurious peaks concentrate.
    * psf_chisq_max: reduced chi^2 of the PSF fit; a slow distant body is a point source,
      so faint detections far from chi^2~1 are not PSF-like (CR hits, artefacts).
    * bad_info_flag[2,3]: bitmasks, reasons at ``DEFAULT_BAD_INFO_FLAG*``.

    Pilot measurement (RA 37.5, Dec 15, 1 deg^2): on S/N 5-10 detections of static objects
    that are point-like in their bright epochs, EXT_LIMIT fires on 6.2% and all other
    non-S/N cuts together reject 10.5% (psfQfPerfect 8.6%), so these defaults keep ~84% of
    faint point-source detections while removing ~82% of S/N>=5 single-night orphans.
    Drop EXT_LIMIT (``bad_info_flag=DEFAULT_BAD_INFO_FLAG & ~INFO_FLAG['EXT_LIMIT']``) for
    completeness-first runs; it alone removes ~36% of the orphans that survive the others.
    """

    snr_min: float = 5.0
    psf_qf_perfect_min: float = 0.85
    psf_chisq_max: float = 10.0
    bad_info_flag: int = DEFAULT_BAD_INFO_FLAG
    bad_info_flag2: int = DEFAULT_BAD_INFO_FLAG2
    bad_info_flag3: int = DEFAULT_BAD_INFO_FLAG3


CUT_ORDER = ("flux_valid", "snr", "psf_qf_perfect", "info_flag", "info_flag2", "info_flag3", "psf_chisq")


def quality_cuts(dets: DetectionTable, cuts: QualityCuts = QualityCuts()) -> dict[str, np.ndarray]:
    """Per-cut pass masks (``True`` = passes), keyed in ``CUT_ORDER``."""
    x = dets.extra
    flux, ferr = x["psfFlux"].astype(np.float64), x["psfFluxErr"].astype(np.float64)
    valid = np.isfinite(flux) & (flux > 0) & np.isfinite(ferr) & (ferr > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = np.where(valid, flux / np.where(valid, ferr, 1.0), 0.0)
    qfp = np.nan_to_num(x["psfQfPerfect"].astype(np.float64), nan=-1.0)
    chi = np.nan_to_num(x["psfChiSq"].astype(np.float64), nan=np.inf)
    f1, f2, f3 = (x[k].astype(np.int64) for k in ("infoFlag", "infoFlag2", "infoFlag3"))
    return {
        "flux_valid": valid,
        "snr": snr >= cuts.snr_min,
        "psf_qf_perfect": qfp >= cuts.psf_qf_perfect_min,
        "info_flag": (f1 & cuts.bad_info_flag) == 0,
        "info_flag2": (f2 & cuts.bad_info_flag2) == 0,
        "info_flag3": (f3 & cuts.bad_info_flag3) == 0,
        "psf_chisq": chi <= cuts.psf_chisq_max,
    }


def quality_mask(dets: DetectionTable, cuts: QualityCuts = QualityCuts()) -> np.ndarray:
    masks = quality_cuts(dets, cuts)
    out = np.ones(len(dets), bool)
    for k in CUT_ORDER:
        out &= masks[k]
    return out


# ----------------------------------------------------------------------------- orphans
@dataclass
class OrphanResult:
    mask: np.ndarray                 # final orphan mask over all input detections
    stages: dict[str, np.ndarray]    # cumulative masks, in order
    n_static_objects: int


def _group_by(keys: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    uniq, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    return uniq, inv, counts


def _n_far_nights(group: np.ndarray, night: np.ndarray, min_dn: int) -> np.ndarray:
    """Per row: number of distinct nights in the same ``group`` at least ``min_dn`` nights away."""
    pair = np.unique(np.column_stack([group, night]), axis=0)
    span = int(night.max() - night.min()) + 2 * min_dn + 2 if len(night) else 1
    key = pair[:, 0] * span + (pair[:, 1] - (night.min() if len(night) else 0))
    k = group * span + (night - (night.min() if len(night) else 0))
    start = np.searchsorted(key, group * span, side="left")
    end = np.searchsorted(key, (group + 1) * span, side="left")
    lo = np.searchsorted(key, k - min_dn, side="right") - start
    hi = end - np.searchsorted(key, k + min_dn, side="left")
    return np.maximum(lo, 0) + np.maximum(hi, 0)


# Minimum night separation for two detections at one position to count as a static source, and
# the number of such other nights required. Measured on the RA 37.5 / Dec 15 pilot cadence
# (SIMULATION, 1000 random bound orbits per distance, review r1): with no gap, 8.3% (1200 AU)
# and 14.2% (1500 AU) of a body's observed nights had another observed night within 1"
# (consecutive nights near a stationary point); the rest are self-crossings of the looping path
# 48-49 d or ~1 yr apart. Night loss at 1500 AU vs gap: 2-45 d 1.4%, 50 d 0.45% (1200 AU 0.27%,
# 800 AU 0.12%). Cost on the real pilot (quality-passing core orphans, old rule 19,423/deg^2):
# +43 at 2 d, +320 at 15 d, +558 (2.9%) at 50 d; requiring >= 2 other nights instead costs +3,605
# (18.6%). 50 d is the smallest gap under 1% loss at 1500 AU *on this cadence* (the 48-49 d step
# is a property of the pilot's night spacing): re-measure on a new field's cadence.
ORPHAN_MIN_SEP_DAYS = 50.0
ORPHAN_MIN_OTHER_NIGHTS = 1


def select_orphans(dets: DetectionTable, *, match_radius_arcsec: float = 1.0,
                   lon_deg: float = HALEAKALA_LON_DEG, min_sep_days: float = ORPHAN_MIN_SEP_DAYS,
                   min_other_nights: int = ORPHAN_MIN_OTHER_NIGHTS) -> OrphanResult:
    """Keep detections of sources not seen at the same position on other, well-separated nights.

    A position is *static* when it is seen on >= ``min_other_nights`` other distinct nights at
    least ``min_sep_days`` away (and always on a different night). Stages (cumulative):
      1. ``single_night_objid``: drop every detection whose PS1 ``objID`` is static by that
         rule (stars/galaxies, recurring artefacts).
      2. ``no_static_match``: drop candidates within ``match_radius_arcsec`` of the mean
         position of any static object (catches static sources split into several objIDs by
         IPP association).
      3. ``no_cross_night_match``: drop candidates whose other-night neighbours within the
         radius satisfy the static rule (a static source all of whose objIDs are short-lived).
    A slow body is *not* guaranteed to move > 1" between nights: near the stationary points of
    its apparent path a body at >~1000 AU moves < 1"/day, and its looping path can cross
    itself weeks to a year apart. ``min_sep_days=0, min_other_nights=1`` restores the old
    rule (any other night within the radius), which loses 8-15% of nights at 1200-1500 AU.
    Missing objID (<=0) is treated as a unique object per detection. Use all detections
    (no quality cut) as input so that poor detections of stars still mark them static.
    """
    n = len(dets)
    night = night_index(dets.mjd, lon_deg)
    min_dn = max(1, int(math.ceil(min_sep_days)))
    k_req = max(1, int(min_other_nights))
    obj = dets.extra["objID"].astype(np.int64).copy()
    missing = obj <= 0
    obj[missing] = -(np.arange(missing.sum(), dtype=np.int64) + 1)
    uniq, inv, _ = _group_by(obj)
    multi_obj = np.zeros(len(uniq), bool)
    if n:
        np.logical_or.at(multi_obj, inv, _n_far_nights(inv.astype(np.int64), night, min_dn) >= k_req)
    stage1 = ~multi_obj[inv]

    xyz = radec_to_xyz(dets.ra_deg, dets.dec_deg)
    chord = _chord(match_radius_arcsec / 3600.0)
    stage2 = stage1.copy()
    n_static = int(multi_obj.sum())
    if n_static and stage1.any():
        acc = np.zeros((len(uniq), 3))
        np.add.at(acc, inv, xyz)
        centres = acc[multi_obj]
        centres /= np.linalg.norm(centres, axis=1, keepdims=True)
        d, _ = cKDTree(centres).query(xyz[stage1], k=1, distance_upper_bound=chord)
        hit = np.zeros(n, bool)
        hit[np.flatnonzero(stage1)] = np.isfinite(d)
        stage2 &= ~hit

    stage3 = stage2.copy()
    cand = np.flatnonzero(stage2)
    if len(cand) > 1:
        pairs = cKDTree(xyz[cand]).query_pairs(chord, output_type="ndarray")
        if len(pairs):
            a, b = cand[pairs[:, 0]], cand[pairs[:, 1]]
            far = np.abs(night[a] - night[b]) >= min_dn
            src, other = np.r_[a[far], b[far]], np.r_[night[b[far]], night[a[far]]]
            if len(src):
                distinct = np.unique(np.column_stack([src, other]), axis=0)
                n_other = np.bincount(distinct[:, 0], minlength=n)
                stage3 &= n_other < k_req
    stages = {"all": np.ones(n, bool), "single_night_objid": stage1,
              "no_static_match": stage2, "no_cross_night_match": stage3}
    return OrphanResult(stage3, stages, n_static)


def orphan_multiplicity(dets: DetectionTable, mask: np.ndarray) -> dict[str, int]:
    """Among selected rows, count objIDs with one detection vs several (same night by
    construction): a body at >250 AU stays within PS1's 1" association radius over a
    ~15-60 min TTI sequence, so it shows up as a multi-detection single-night objID."""
    obj = dets.extra["objID"][mask].astype(np.int64)
    if len(obj) == 0:
        return {"n_objects": 0, "n_single": 0, "n_multi": 0, "n_det_in_multi": 0}
    _, counts = np.unique(obj, return_counts=True)
    return {"n_objects": int(len(counts)), "n_single": int((counts == 1).sum()),
            "n_multi": int((counts > 1).sum()), "n_det_in_multi": int(counts[counts > 1].sum())}


# ----------------------------------------------------------------------------- coverage
@dataclass
class Coverage:
    """Per-exposure occupied-cell map (region-clipped footprint) on a ~``cell_deg`` grid.

    Cells are dec bands of height ``cell_deg``; within a band RA cells are
    ``cell_deg / cos(dec_band_centre)`` wide. A cell counts as covered by an exposure when
    that exposure has at least one detection in it.
    """

    cell_deg: float
    exposure_id: np.ndarray   # (n_exp,)
    offsets: np.ndarray       # (n_exp + 1,) CSR offsets into keys
    keys: np.ndarray          # int64 cell keys

    @staticmethod
    def cell_keys(ra: np.ndarray, dec: np.ndarray, cell_deg: float) -> np.ndarray:
        dec = np.asarray(dec, dtype=np.float64)
        jd = np.floor((dec + 90.0) / cell_deg).astype(np.int64)
        dcen = -90.0 + (jd + 0.5) * cell_deg
        width = cell_deg / np.maximum(np.cos(np.radians(dcen)), 1e-6)
        ir = np.floor((np.asarray(ra, dtype=np.float64) % 360.0) / width).astype(np.int64)
        return jd * 10_000_000 + ir

    def keys_for(self, exposure_id: str) -> np.ndarray:
        i = np.flatnonzero(self.exposure_id == exposure_id)
        if len(i) == 0:
            return np.zeros(0, np.int64)
        return self.keys[self.offsets[i[0]]:self.offsets[i[0] + 1]]

    def covered(self, exposure_id: str, ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
        return np.isin(self.cell_keys(ra, dec, self.cell_deg), self.keys_for(exposure_id))

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, cell_deg=self.cell_deg, exposure_id=self.exposure_id,
                            offsets=self.offsets, keys=self.keys)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Coverage":
        with np.load(path, allow_pickle=False) as z:
            return cls(float(z["cell_deg"]), z["exposure_id"].astype(str), z["offsets"], z["keys"])


def _interior_cells(keys: np.ndarray, cell_deg: float) -> np.ndarray:
    """Subset of ``keys`` whose 8 neighbours are all in ``keys`` (one-cell erosion), so a
    recovery measurement is not diluted by half-covered cells along the footprint edge."""
    if len(keys) == 0:
        return keys
    jd, ir = keys // 10_000_000, keys % 10_000_000
    width = lambda j: cell_deg / np.maximum(np.cos(np.radians(-90.0 + (j + 0.5) * cell_deg)), 1e-6)
    ra_c = (ir + 0.5) * width(jd)
    ok = np.ones(len(keys), bool)
    for dj in (-1, 0, 1):
        jn = jd + dj
        wn = width(jn)
        for k in (-1, 0, 1):
            if dj == 0 and k == 0:
                continue
            irn = np.floor((ra_c + k * width(jd)) % 360.0 / wn).astype(np.int64)
            ok &= np.isin(jn * 10_000_000 + irn, keys)
    return keys[ok]


def _cell_area_in_region(keys: np.ndarray, cell_deg: float, region: Region | None, sub: int = 8) -> np.ndarray:
    """Approximate area (deg^2) of each cell, clipped to ``region`` by sub-sampling."""
    jd, ir = keys // 10_000_000, keys % 10_000_000
    dcen = -90.0 + (jd + 0.5) * cell_deg
    cosd = np.maximum(np.cos(np.radians(dcen)), 1e-6)
    width = cell_deg / cosd
    full = cell_deg * width * cosd
    if region is None:
        return full
    u = (np.arange(sub) + 0.5) / sub
    gu, gv = np.meshgrid(u, u)
    ra = (ir[:, None] + gu.ravel()[None, :]) * width[:, None]
    dec = -90.0 + (jd[:, None] + gv.ravel()[None, :]) * cell_deg
    frac = region.contains(ra.ravel(), dec.ravel()).reshape(ra.shape).mean(axis=1)
    return full * frac


# ----------------------------------------------------------------------------- depth
def m5_from_flux_err(flux_err_jy: np.ndarray) -> float:
    """5-sigma AB limit from the median PSF flux error of faint (sky-limited) detections."""
    e = np.asarray(flux_err_jy, dtype=np.float64)
    e = e[np.isfinite(e) & (e > 0)]
    if len(e) == 0:
        return float("nan")
    return float(-2.5 * np.log10(5.0 * np.median(e) / 3631.0))


def mag_turnover(mag: np.ndarray, bin_width: float = 0.2, min_n: int = 50) -> float:
    """Peak of the (3-bin smoothed) magnitude histogram: where detection counts roll over."""
    m = np.asarray(mag, dtype=np.float64)
    m = m[np.isfinite(m)]
    if len(m) < min_n:
        return float("nan")
    edges = np.arange(np.floor(m.min()), np.ceil(m.max()) + bin_width, bin_width)
    if len(edges) < 4:
        return float("nan")
    h, _ = np.histogram(m, edges)
    hs = np.convolve(h, np.ones(3) / 3.0, mode="same")
    k = int(np.argmax(hs))
    return float(0.5 * (edges[k] + edges[k + 1]))


def fit_recovery(ref_mag: np.ndarray, detected: np.ndarray, *, min_n: int = 30) -> tuple[float, float, float]:
    """Fit P(det | m) = eff / (1 + exp((m - m50)/w)) by Bernoulli maximum likelihood.

    Returns (m50, w, eff); nan when the sample is too small or never rolls over.
    """
    m = np.asarray(ref_mag, dtype=np.float64)
    y = np.asarray(detected, dtype=bool)
    ok = np.isfinite(m)
    m, y = m[ok], y[ok]
    if len(m) < min_n or y.sum() < 5 or (~y).sum() < 5:
        return float("nan"), float("nan"), float("nan")

    def nll(p):
        m50, logw, logit_eff = p
        eff = 1.0 / (1.0 + math.exp(-logit_eff))
        z = np.clip((m - m50) / math.exp(logw), -50, 50)
        pr = np.clip(eff / (1.0 + np.exp(z)), 1e-9, 1 - 1e-9)
        return -np.sum(np.where(y, np.log(pr), np.log1p(-pr)))

    m0 = float(np.quantile(m[y], 0.9)) if y.any() else float(np.median(m))
    res = minimize(nll, x0=[m0, math.log(0.3), 2.0], method="Nelder-Mead",
                   options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 4000})
    m50, logw, le = res.x
    if not (m.min() - 1 < m50 < m.max() + 1):
        return float("nan"), float("nan"), float("nan")
    return float(m50), float(math.exp(logw)), float(1.0 / (1.0 + math.exp(-le)))


def build_exposures(dets: DetectionTable, *, quality: np.ndarray | None = None,
                    region: Region | None = None, cell_arcmin: float = 4.0,
                    faint_snr: tuple[float, float] = (3.0, 10.0), ref_min_nights: int = 3,
                    ref_bright_mag: float = 15.5, lon_deg: float = HALEAKALA_LON_DEG,
                    survey: str = SURVEY, ref_max_psf_minus_kron: float | None = None
                    ) -> tuple[ExposureTable, Coverage]:
    """One ``ExposureTable`` row per GPC1 exposure (frameID) present in ``dets``.

    * ``mjd``: UTC midpoint (identical for all detections of a frame).
    * centre / ``fov_radius_deg``: centroid and bounding circle of the exposure's detections
      **within the harvested area** (the detection table has no boresight); ``extra``
      ``footprint_clipped`` is always True. ``GPC1_FOV_RADIUS_DEG`` is the full focal plane.
    * ``maglim``: 5-sigma AB limit from the median ``psfFluxErr`` of quality-passing
      detections with ``faint_snr[0] <= S/N < faint_snr[1]`` (sky-limited regime).
    * cross-checks in ``extra``: ``m_turnover`` (histogram peak of S/N>=5 quality mags) and a
      static-star recovery curve -- reference objects detected on >= ``ref_min_nights``
      nights, located in this exposure's covered cells after a one-cell erosion (edge cells
      are only partly covered), with their median band magnitude;
      ``m50_recovery`` / ``recovery_width`` / ``recovery_eff`` from ``fit_recovery``.
      ``recovery_eff`` (bright-star plateau) folds in chip gaps and masked cells.
      The reference includes galaxies unless ``ref_max_psf_minus_kron`` is set (reference objects
      whose median single-epoch psf - kron magnitude exceeds it are dropped; PS1's point-source
      cut is 0.05). Pilot: 42% of reference objects fainter than 15.5 exceed 0.05.
    """
    n = len(dets)
    qual = np.ones(n, bool) if quality is None else np.asarray(quality, bool)
    x = dets.extra
    flux, ferr = x["psfFlux"].astype(np.float64), x["psfFluxErr"].astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = np.where((ferr > 0) & np.isfinite(flux), flux / ferr, np.nan)
    cell_deg = cell_arcmin / 60.0
    ckeys = Coverage.cell_keys(dets.ra_deg, dets.dec_deg, cell_deg)
    night = night_index(dets.mjd, lon_deg)

    # Static reference catalogue: objIDs on >= ref_min_nights nights; median mag per band.
    obj = x["objID"].astype(np.int64)
    ref_ok = (obj > 0) & np.isfinite(dets.mag) & qual
    ref_lookup: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    if ref_ok.any():
        o, nt = obj[ref_ok], night[ref_ok]
        pair = np.unique(np.column_stack([o, nt]), axis=0)
        uo, cnt = np.unique(pair[:, 0], return_counts=True)
        static_ids = uo[cnt >= ref_min_nights]
        if ref_max_psf_minus_kron is not None and "kronFlux" in x:
            with np.errstate(divide="ignore", invalid="ignore"):
                dk = -2.5 * np.log10(flux / x["kronFlux"].astype(np.float64))
            s = ref_ok & np.isin(obj, static_ids) & np.isfinite(dk)
            ids, inv_s = np.unique(obj[s], return_inverse=True)
            order_s = np.argsort(inv_s, kind="stable")
            starts_s = np.flatnonzero(np.r_[True, np.diff(inv_s[order_s]) > 0])
            med_dk = np.array([np.median(seg) for seg in np.split(dk[s][order_s], starts_s[1:])]) if len(ids) else np.zeros(0)
            static_ids = np.setdiff1d(static_ids, ids[med_dk > ref_max_psf_minus_kron])
        acc = np.zeros((len(static_ids), 3))
        sel = ref_ok & np.isin(obj, static_ids)
        idx = np.searchsorted(static_ids, obj[sel])
        np.add.at(acc, idx, radec_to_xyz(dets.ra_deg[sel], dets.dec_deg[sel]))
        ra_s = np.degrees(np.arctan2(acc[:, 1], acc[:, 0])) % 360.0
        dec_s = np.degrees(np.arcsin(np.clip(acc[:, 2] / np.maximum(np.linalg.norm(acc, axis=1), 1e-300), -1, 1)))
        keys_s = Coverage.cell_keys(ra_s, dec_s, cell_deg)
        for b in np.unique(dets.band[sel]):
            sb = sel & (dets.band == b)
            ib = np.searchsorted(static_ids, obj[sb])
            order = np.argsort(ib, kind="stable")
            ib_sorted, mags_sorted = ib[order], dets.mag[sb][order]
            starts = np.flatnonzero(np.r_[True, np.diff(ib_sorted) > 0])
            med = np.array([np.median(seg) for seg in np.split(mags_sorted, starts[1:])])
            ids_b = ib_sorted[starts]
            ref_lookup[str(b)] = (static_ids[ids_b], med, keys_s[ids_b])

    eids, inv = np.unique(dets.exposure_id, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(inv, minlength=len(eids)))]
    rows: dict[str, list] = {k: [] for k in (
        "mjd", "ra", "dec", "fov", "band", "maglim", "frame_id", "night", "exp_time", "n_det",
        "n_det_quality", "covered_area_deg2", "airmass", "zp", "sigma_flux_jy", "m_turnover",
        "m50_recovery", "recovery_width", "recovery_eff", "n_ref")}
    off, allkeys = [0], []
    for e in range(len(eids)):
        ix = order[bounds[e]:bounds[e + 1]]
        q = ix[qual[ix]]
        xyz = radec_to_xyz(dets.ra_deg[ix], dets.dec_deg[ix]).sum(axis=0)
        xyz /= np.linalg.norm(xyz)
        rc = float(np.degrees(np.arctan2(xyz[1], xyz[0])) % 360.0)
        dc = float(np.degrees(np.arcsin(xyz[2])))
        keys = np.unique(ckeys[ix])
        allkeys.append(keys)
        off.append(off[-1] + len(keys))
        faint = q[(snr[q] >= faint_snr[0]) & (snr[q] < faint_snr[1])]
        m5 = m5_from_flux_err(ferr[faint]) if len(faint) >= 10 else float("nan")
        bright_enough = q[snr[q] >= 5.0]
        b = str(dets.band[ix[0]])
        m50 = w = eff = float("nan")
        nref = 0
        if b in ref_lookup:
            ids, med, kref = ref_lookup[b]
            inside = np.isin(kref, _interior_cells(keys, cell_deg)) & (med > ref_bright_mag)
            nref = int(inside.sum())
            if nref:
                got = np.isin(ids[inside], obj[ix])
                m50, w, eff = fit_recovery(med[inside], got)
        rows["mjd"].append(float(np.nanmedian(dets.mjd[ix])))
        rows["ra"].append(rc)
        rows["dec"].append(dc)
        rows["fov"].append(float(angular_sep_deg(rc, dc, dets.ra_deg[ix], dets.dec_deg[ix]).max()))
        rows["band"].append(b)
        rows["maglim"].append(m5)
        rows["frame_id"].append(int(x["frame_id"][ix[0]]) if "frame_id" in x else -1)
        rows["night"].append(int(night[ix[0]]))
        rows["exp_time"].append(float(np.nanmedian(x["expTime"][ix])) if "expTime" in x else float("nan"))
        rows["n_det"].append(len(ix))
        rows["n_det_quality"].append(len(q))
        rows["covered_area_deg2"].append(float(_cell_area_in_region(keys, cell_deg, region).sum()))
        rows["airmass"].append(float(np.nanmedian(x["airMass"][ix])) if "airMass" in x else float("nan"))
        rows["zp"].append(float(np.nanmedian(x["zp"][ix])) if "zp" in x else float("nan"))
        rows["sigma_flux_jy"].append(float(np.median(ferr[faint])) if len(faint) else float("nan"))
        rows["m_turnover"].append(mag_turnover(dets.mag[bright_enough]))
        rows["m50_recovery"].append(m50)
        rows["recovery_width"].append(w)
        rows["recovery_eff"].append(eff)
        rows["n_ref"].append(nref)
    extra = {k: np.asarray(rows[k]) for k in (
        "frame_id", "night", "exp_time", "n_det", "n_det_quality", "covered_area_deg2", "airmass",
        "zp", "sigma_flux_jy", "m_turnover", "m50_recovery", "recovery_width", "recovery_eff", "n_ref")}
    extra["footprint_clipped"] = np.ones(len(eids), bool)
    table = ExposureTable(eids, rows["mjd"], rows["ra"], rows["dec"], rows["fov"], rows["band"],
                          rows["maglim"], survey=survey, extra=extra)
    cov = Coverage(cell_deg, eids.astype(str), np.asarray(off, np.int64),
                   np.concatenate(allkeys) if allkeys else np.zeros(0, np.int64))
    return table, cov


# ----------------------------------------------------------------------------- reporting
def density_report(dets: DetectionTable, orphans: OrphanResult, exposures: ExposureTable,
                   core: np.ndarray, core_area_deg2: float,
                   cuts: QualityCuts = QualityCuts()) -> dict:
    """Orphan surface density (per deg^2) after each orphan stage and each cumulative quality
    cut, in total over the core area and per exposure (normalised by each exposure's covered
    core area), plus the single-detection vs multi-detection objID split."""
    out: dict = {"core_area_deg2": core_area_deg2, "n_detections_core": int(core.sum()), "orphan_stages": {}, "quality_steps": {}}
    for k, m in orphans.stages.items():
        out["orphan_stages"][k] = {"n": int((m & core).sum()), "per_deg2": float((m & core).sum() / core_area_deg2)}
    masks = quality_cuts(dets, cuts)
    eid_index = {e: i for i, e in enumerate(exposures.exposure_id)}
    area = exposures.extra["covered_area_deg2"]
    cum = orphans.mask & core
    steps = [("orphans", cum.copy())]
    for k in CUT_ORDER:
        cum = cum & masks[k]
        steps.append((k, cum.copy()))
    for name, m in steps:
        e_idx = np.array([eid_index[e] for e in dets.exposure_id[m]], dtype=np.int64)
        per_exp = np.bincount(e_idx, minlength=len(exposures)).astype(float)
        good = area > 0.05 * core_area_deg2
        dens = per_exp[good] / area[good]
        mult = orphan_multiplicity(dets, m)
        out["quality_steps"][name] = {
            "n": int(m.sum()), "per_deg2": float(m.sum() / core_area_deg2),
            "per_exposure_per_deg2": {"median": float(np.median(dens)) if len(dens) else float("nan"),
                                      "p10": float(np.percentile(dens, 10)) if len(dens) else float("nan"),
                                      "p90": float(np.percentile(dens, 90)) if len(dens) else float("nan"),
                                      "n_exposures": int(good.sum())},
            "multiplicity": mult,
        }
    return out


# ----------------------------------------------------------------------------- CLI
def run_harvest(region: Region, out_dir: Path, cache_dir: Path, **kw) -> dict:
    """Harvest -> tables -> orphans -> exposures -> report, all saved under ``out_dir``."""
    log = kw.pop("log", print)
    hr = harvest(region, cache_dir=cache_dir, log=log, **kw)
    dets = to_detection_table(hr.raw)
    orph = select_orphans(dets)
    qual = quality_mask(dets)
    dets.extra["orphan"] = orph.mask
    dets.extra["quality_pass"] = qual
    exps, cov = build_exposures(dets, quality=qual, region=region)
    core = dets.extra["in_core"].astype(bool)
    rep = density_report(dets, orph, exps, core, region.area_deg2())
    out_dir.mkdir(parents=True, exist_ok=True)
    dets.save(out_dir / "detections.npz")
    exps.save(out_dir / "exposures.npz")
    cov.save(out_dir / "coverage.npz")
    summary = {"harvest": hr.stats, "density": rep, "region": repr(region)}
    (out_dir / "report.json").write_text(json.dumps(summary, indent=1, default=float))
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Harvest PS1 DR2 detections for a box or cone.")
    ap.add_argument("--ra", type=float, required=True)
    ap.add_argument("--dec", type=float, required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--side", type=float, help="square box side, deg (equal-area)")
    g.add_argument("--radius", type=float, help="cone radius, deg")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--cell-deg", type=float, default=0.25)
    ap.add_argument("--pagesize", type=int, default=50_000)
    a = ap.parse_args(argv)
    region: Region = Box.centred(a.ra, a.dec, a.side) if a.side else Cone(a.ra, a.dec, a.radius)
    summary = run_harvest(region, a.out, a.cache, cell_deg=a.cell_deg, pagesize=a.pagesize)
    print(json.dumps(summary["harvest"], indent=1, default=float))


if __name__ == "__main__":
    main()
