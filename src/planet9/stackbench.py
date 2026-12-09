"""Shared contract for the pixel-level moving-object benchmark (shift-and-stack vs cv).

Every method in the comparison consumes the same ``Cube`` and returns the same ``Candidate``
objects, and every method is scored by the same functions here. Producers and consumers:

  * the data layer fetches archive images as native ``Frame`` cutouts and resamples them with
    ``to_cube`` (implemented in ``stackdata.py``);
  * ``inject`` plants synthetic objects into native ``Frame`` pixels *before* resampling, so no
    method sees a cleaner source than another;
  * detectors implement ``Detector``; cv stages implement ``Enhancer`` and/or ``Rescorer``;
  * ``scramble`` builds the false-alarm null, ``threshold_at_far`` fixes each method's
    threshold on it, ``match`` and ``fit_m50`` turn recoveries into the headline number.

Conventions:
  * ``mjd`` is the UTC MJD of the exposure midpoint; sky coordinates are ICRS degrees.
  * ``Frame.zeropoint`` is the AB magnitude of a source whose total flux is 1 count in
    ``Frame.image``. ``Cube.data`` is rescaled so that every frame has zeropoint ``ZP_REF``.
  * unusable pixels have ``variance = inf`` (there is no separate mask).
  * cube pixel (x, y) is a gnomonic projection about (ra0, dec0): x grows to the east, y to
    the north, pixel centres at integers, patch centre at ((nx-1)/2, (ny-1)/2).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np
from scipy.optimize import minimize

from .linker import (SyntheticObject, astrometric_directions, observer_barycentric_au,
                     utc_to_tt_mjd, vec_to_radec)

ZP_REF = 30.0
ARCSEC_PER_RAD = 206264.80624709636
MOFFAT_BETA = 3.0


# --------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------

@dataclass
class Frame:
    """One native-pixel CCD cutout of one exposure, as archived (sky not subtracted)."""

    image: np.ndarray       # (ny, nx) float32 counts
    variance: np.ndarray    # (ny, nx) float32 counts^2; inf where unusable
    wcs_header: str         # FITS header text of the cutout's celestial WCS, distortion included
    mjd: float
    exptime: float
    band: str
    zeropoint: float
    fwhm_arcsec: float
    exposure_id: str
    ccd: int
    site: str = "W84"
    _wcs: object = field(default=None, repr=False, compare=False)

    def wcs(self):
        if self._wcs is None:
            from astropy.io import fits
            from astropy.wcs import WCS
            self._wcs = WCS(fits.Header.fromstring(self.wcs_header, sep="\n"), relax=True)
        return self._wcs

    def sky_to_pix(self, ra_deg, dec_deg) -> tuple[np.ndarray, np.ndarray]:
        """0-based native pixel coordinates (x = column, y = row)."""
        x, y = self.wcs().all_world2pix(np.atleast_1d(ra_deg), np.atleast_1d(dec_deg), 0)
        return np.asarray(x, float), np.asarray(y, float)

    def pix_to_sky(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        ra, dec = self.wcs().all_pix2world(np.atleast_1d(x), np.atleast_1d(y), 0)
        return np.asarray(ra, float), np.asarray(dec, float)

    def save(self, path: str | Path) -> None:
        meta = {k: getattr(self, k) for k in ("wcs_header", "mjd", "exptime", "band", "zeropoint",
                                              "fwhm_arcsec", "exposure_id", "ccd", "site")}
        np.savez_compressed(path, image=self.image.astype(np.float32),
                            variance=self.variance.astype(np.float32), meta=json.dumps(meta))

    @classmethod
    def load(cls, path: str | Path) -> "Frame":
        with np.load(path, allow_pickle=False) as z:
            return cls(image=z["image"], variance=z["variance"], **json.loads(str(z["meta"])))


@dataclass
class Cube:
    """Time-ordered frames resampled onto one tangent-plane grid at a common zeropoint."""

    data: np.ndarray         # (n, ny, nx) float32, flux at zeropoint ZP_REF, sky not subtracted
    var: np.ndarray          # (n, ny, nx) float32; inf where the frame has no usable pixel
    mjd: np.ndarray          # (n,) UTC midpoints, ascending
    fwhm_arcsec: np.ndarray  # (n,)
    exposure_id: np.ndarray  # (n,) str
    ra0: float
    dec0: float
    pixscale_arcsec: float
    band: str = "r"
    site: str = "W84"

    def __post_init__(self) -> None:
        self.mjd = np.asarray(self.mjd, float)
        self.fwhm_arcsec = np.asarray(self.fwhm_arcsec, float)
        self.exposure_id = np.asarray(self.exposure_id).astype(str)
        n = len(self.mjd)
        if self.data.shape[0] != n or self.var.shape != self.data.shape or len(self.fwhm_arcsec) != n:
            raise ValueError("cube arrays disagree on the number of frames")
        if np.any(np.diff(self.mjd) < 0):
            raise ValueError("cube frames must be time-ordered")

    @property
    def n_frames(self) -> int:
        return len(self.mjd)

    @property
    def shape(self) -> tuple[int, int]:
        return self.data.shape[1], self.data.shape[2]

    @property
    def area_deg2(self) -> float:
        ny, nx = self.shape
        return ny * nx * (self.pixscale_arcsec / 3600.0) ** 2

    def sky_to_pix(self, ra_deg, dec_deg) -> tuple[np.ndarray, np.ndarray]:
        ra, dec = np.radians(np.asarray(ra_deg, float)), np.radians(np.asarray(dec_deg, float))
        a0, d0 = np.radians(self.ra0), np.radians(self.dec0)
        cosc = np.sin(d0) * np.sin(dec) + np.cos(d0) * np.cos(dec) * np.cos(ra - a0)
        xi = np.cos(dec) * np.sin(ra - a0) / cosc
        eta = (np.cos(d0) * np.sin(dec) - np.sin(d0) * np.cos(dec) * np.cos(ra - a0)) / cosc
        s = ARCSEC_PER_RAD / self.pixscale_arcsec
        ny, nx = self.shape
        return (nx - 1) / 2 + xi * s, (ny - 1) / 2 + eta * s

    def pix_to_sky(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        ny, nx = self.shape
        s = self.pixscale_arcsec / ARCSEC_PER_RAD
        xi, eta = (np.asarray(x, float) - (nx - 1) / 2) * s, (np.asarray(y, float) - (ny - 1) / 2) * s
        a0, d0 = np.radians(self.ra0), np.radians(self.dec0)
        den = np.cos(d0) - eta * np.sin(d0)
        ra = a0 + np.arctan2(xi, den)
        dec = np.arctan2((np.sin(d0) + eta * np.cos(d0)) * np.cos(ra - a0), den)
        return np.degrees(ra) % 360.0, np.degrees(dec)

    def nights(self) -> np.ndarray:
        """Integer night index per frame (local-noon rollover for a site near longitude -70 deg)."""
        return np.floor(self.mjd - 0.5 + 70.8 / 360.0 + 0.5).astype(int)

    def subset(self, keep: np.ndarray) -> "Cube":
        keep = np.asarray(keep)
        return Cube(self.data[keep], self.var[keep], self.mjd[keep], self.fwhm_arcsec[keep],
                    self.exposure_id[keep], self.ra0, self.dec0, self.pixscale_arcsec, self.band, self.site)

    def save(self, path: str | Path) -> None:
        meta = dict(ra0=self.ra0, dec0=self.dec0, pixscale_arcsec=self.pixscale_arcsec, band=self.band,
                    site=self.site)
        np.savez(path, data=self.data, var=self.var, mjd=self.mjd, fwhm_arcsec=self.fwhm_arcsec,
                 exposure_id=self.exposure_id, meta=json.dumps(meta))

    @classmethod
    def load(cls, path: str | Path) -> "Cube":
        with np.load(path, allow_pickle=False) as z:
            return cls(z["data"], z["var"], z["mjd"], z["fwhm_arcsec"], z["exposure_id"],
                       **json.loads(str(z["meta"])))


@dataclass(frozen=True)
class SearchSpec:
    """What a detector is asked to look for: bound heliocentric orbits in this distance range."""

    r_min_au: float
    r_max_au: float


@dataclass
class Candidate:
    """A claimed moving object: its predicted sky position at every cube frame epoch
    (nan where the method makes no prediction) and a score where larger means more confident."""

    ra_deg: np.ndarray
    dec_deg: np.ndarray
    score: float
    r_au: float = float("nan")
    meta: dict = field(default_factory=dict)


class Detector(Protocol):
    name: str

    def detect(self, cube: Cube, spec: SearchSpec) -> list[Candidate]: ...


class Enhancer(Protocol):
    """cv stage applied before stacking. Must return a cube on the same grid and epochs."""

    name: str

    def enhance(self, cube: Cube) -> Cube: ...


class Rescorer(Protocol):
    """cv stage applied after stacking: one new score per candidate, larger = more confident."""

    name: str

    def rescore(self, cube: Cube, candidates: Sequence[Candidate]) -> np.ndarray: ...


# --------------------------------------------------------------------------------------------
# Synthetic objects
# --------------------------------------------------------------------------------------------

def ephemeris(obj: SyntheticObject, mjd_utc: np.ndarray, site: str = "W84") -> tuple[np.ndarray, np.ndarray]:
    """Topocentric astrometric ICRS position of a two-body barycentric orbit (light-time included)."""
    mjd_utc = np.atleast_1d(np.asarray(mjd_utc, float))
    d = astrometric_directions(obj.x0, obj.v0, obj.mjd_tt_ref, utc_to_tt_mjd(mjd_utc),
                               observer_barycentric_au(mjd_utc, site))
    return vec_to_radec(d / np.linalg.norm(d, axis=1, keepdims=True))


def moffat_stamp(dx: float, dy: float, fwhm_pix: float, half: int) -> np.ndarray:
    """Unit-flux Moffat profile (beta = MOFFAT_BETA) centred at (half + dx, half + dy)."""
    alpha = fwhm_pix / (2.0 * np.sqrt(2.0 ** (1.0 / MOFFAT_BETA) - 1.0))
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    # 3x3 sub-pixel sampling keeps the flux right for narrow profiles
    sub = (np.arange(3) - 1) / 3.0
    p = np.zeros(xx.shape)
    for sy in sub:
        for sx in sub:
            p += (1 + ((xx + sx - dx) ** 2 + (yy + sy - dy) ** 2) / alpha ** 2) ** (-MOFFAT_BETA)
    return p / p.sum()


def _add_source(image: np.ndarray, x: float, y: float, flux: float, fwhm_pix: float) -> bool:
    half = int(np.ceil(4 * fwhm_pix)) + 1
    ix, iy = int(np.round(x)), int(np.round(y))
    ny, nx = image.shape
    if ix < -half or iy < -half or ix >= nx + half or iy >= ny + half:
        return False
    st = flux * moffat_stamp(x - ix, y - iy, fwhm_pix, half)
    x0, x1, y0, y1 = max(ix - half, 0), min(ix + half + 1, nx), max(iy - half, 0), min(iy + half + 1, ny)
    if x0 >= x1 or y0 >= y1:
        return False
    image[y0:y1, x0:x1] += st[y0 - (iy - half):y1 - (iy - half), x0 - (ix - half):x1 - (ix - half)]
    return 0 <= ix < nx and 0 <= iy < ny


def inject(frames: Sequence[Frame], objects: Sequence[SyntheticObject], *, pixscale_arcsec: float = 0.2626,
           band_minus_r: float = 0.0) -> tuple[list[Frame], dict]:
    """SIMULATION: plant point sources into copies of native frames at their two-body positions.

    Source total flux is ``10**(-0.4 (mag_r + band_minus_r - zeropoint))`` counts, spread over a
    Moffat profile with the frame's measured FWHM. Source shot noise is not added, which is a
    good approximation only for sources fainter than the sky per pixel (the regime tested).
    Returns the new frames and ``truth[inj_id] = {"frame": idx, "x": .., "y": .., "ra": .., "dec": ..}``
    listing the frames where the source centre landed on the cutout.
    """
    out = [Frame(f.image.copy(), f.variance, f.wcs_header, f.mjd, f.exptime, f.band, f.zeropoint,
                 f.fwhm_arcsec, f.exposure_id, f.ccd, f.site, f._wcs) for f in frames]
    mjd = np.array([f.mjd for f in frames])
    truth: dict = {}
    for obj in objects:
        rows = {"frame": [], "x": [], "y": [], "ra": [], "dec": []}
        sites = sorted({f.site for f in frames})
        ra = np.empty(len(frames))
        dec = np.empty(len(frames))
        for s in sites:
            m = np.array([f.site == s for f in frames])
            ra[m], dec[m] = ephemeris(obj, mjd[m], s)
        for i, f in enumerate(out):
            x, y = f.sky_to_pix(ra[i], dec[i])
            flux = 10 ** (-0.4 * (obj.mag_r + band_minus_r - f.zeropoint))
            if _add_source(f.image, float(x[0]), float(y[0]), flux, f.fwhm_arcsec / pixscale_arcsec):
                for k, v in zip(rows, (i, float(x[0]), float(y[0]), ra[i], dec[i])):
                    rows[k].append(v)
        truth[obj.inj_id] = {k: np.asarray(v) for k, v in rows.items()} | {"mag_r": obj.mag_r, "r_au": obj.r_au}
    return out, truth


def inject_into_cube(cube: Cube, objects: Sequence[SyntheticObject]) -> tuple[Cube, dict]:
    """SIMULATION, development only: plant sources directly on the resampled grid. Use it with
    ``synthetic_cube`` to develop offline. The registered comparison uses ``inject`` on native frames."""
    data = cube.data.copy()
    truth: dict = {}
    for obj in objects:
        ra, dec = ephemeris(obj, cube.mjd, cube.site)
        x, y = cube.sky_to_pix(ra, dec)
        flux = 10 ** (-0.4 * (obj.mag_r - ZP_REF))
        hit = [i for i in range(cube.n_frames)
               if _add_source(data[i], float(x[i]), float(y[i]), flux, cube.fwhm_arcsec[i] / cube.pixscale_arcsec)]
        truth[obj.inj_id] = {"frame": np.asarray(hit, int), "x": x[hit], "y": y[hit], "ra": ra[hit],
                             "dec": dec[hit], "mag_r": obj.mag_r, "r_au": obj.r_au}
    return Cube(data, cube.var, cube.mjd, cube.fwhm_arcsec, cube.exposure_id, cube.ra0, cube.dec0,
                cube.pixscale_arcsec, cube.band, cube.site), truth


def synthetic_cube(*, ra0: float = 150.0, dec0: float = 2.2, size_pix: int = 256, n_nights: int = 6,
                   frames_per_night: int = 5, night_step_days: float = 3.0, start_mjd: float = 59300.1,
                   pixscale_arcsec: float = 0.2626, fwhm_arcsec: float = 1.0, sky: float = 200.0,
                   sky_sigma: float = 20.0, seed: int = 0) -> Cube:
    """SIMULATION: pure Gaussian-noise cube for unit tests and offline development."""
    rng = np.random.default_rng(seed)
    mjd = np.sort(np.concatenate([start_mjd + k * night_step_days + np.arange(frames_per_night) * 0.004
                                  for k in range(n_nights)]))
    n = len(mjd)
    data = (sky + rng.normal(0, sky_sigma, (n, size_pix, size_pix))).astype(np.float32)
    var = np.full((n, size_pix, size_pix), sky_sigma ** 2, np.float32)
    return Cube(data, var, mjd, np.full(n, fwhm_arcsec), np.array([f"syn{i}" for i in range(n)]), ra0, dec0,
                pixscale_arcsec)


# --------------------------------------------------------------------------------------------
# False-alarm null
# --------------------------------------------------------------------------------------------

def scramble(cube: Cube, seed: int = 0) -> Cube:
    """Null cube: whole nights are moved to other nights' dates (within-night timing kept).

    Pixels are untouched, so every artifact and every static residual is still there, but a real
    mover's nightly positions no longer follow any physical path. Requires at least 3 nights.
    """
    nights = cube.nights()
    uniq = np.unique(nights)
    if len(uniq) < 3:
        raise ValueError("scramble needs at least 3 nights")
    rng = np.random.default_rng(seed)
    start = {n: cube.mjd[nights == n].min() for n in uniq}
    for _ in range(1000):
        perm = rng.permutation(len(uniq))
        if not np.any(perm == np.arange(len(uniq))):
            break
    else:
        raise RuntimeError("no derangement found")
    new_mjd = cube.mjd.copy()
    for k, n in enumerate(uniq):
        m = nights == n
        new_mjd[m] = cube.mjd[m] - start[n] + start[uniq[perm[k]]]
    order = np.argsort(new_mjd, kind="stable")
    return Cube(cube.data[order], cube.var[order], new_mjd[order], cube.fwhm_arcsec[order],
                cube.exposure_id[order], cube.ra0, cube.dec0, cube.pixscale_arcsec, cube.band, cube.site)


def threshold_at_far(null_scores: Sequence[np.ndarray], area_deg2_per_run: float,
                     far_per_deg2: float = 1.0) -> dict:
    """Score threshold giving at most ``far_per_deg2`` null candidates per square degree.

    ``null_scores`` holds one array of candidate scores per null run. A candidate counts as a
    detection when ``score > threshold``. ``resolved`` is False when the total null area is too
    small to allow even one false alarm at this rate; the threshold is then the null maximum.
    """
    total_area = area_deg2_per_run * len(null_scores)
    pooled = np.sort(np.concatenate([np.asarray(s, float).ravel() for s in null_scores]))[::-1] \
        if len(null_scores) else np.array([])
    allowed = int(np.floor(far_per_deg2 * total_area + 1e-9))
    if len(pooled) <= allowed:
        thr = -np.inf
    else:
        thr = float(pooled[allowed])
    return {"threshold": thr, "allowed_false": allowed, "total_null_area_deg2": total_area,
            "n_null_runs": len(null_scores), "n_null_candidates": int(len(pooled)),
            "resolved": allowed >= 1}


# --------------------------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------------------------

def match(candidates: Sequence[Candidate], truth: dict, cube: Cube, *, tol_arcsec: float = 1.5,
          min_frame_fraction: float = 0.5) -> tuple[dict, np.ndarray]:
    """Match candidates to injected objects.

    A candidate matches an object when it predicts positions on at least ``min_frame_fraction`` of
    the frames where the object was on the patch and the median separation there is under
    ``tol_arcsec``. ``truth`` rows must index cube frames (``truth[id]["frame"]``).
    Returns ``best_score[inj_id]`` (-inf when unmatched) and a per-candidate boolean ``is_real``.
    """
    best = {k: -np.inf for k in truth}
    is_real = np.zeros(len(candidates), bool)
    for inj_id, t in truth.items():
        fr = np.asarray(t["frame"], int)
        if len(fr) == 0:
            continue
        cosd = np.cos(np.radians(t["dec"]))
        for j, c in enumerate(candidates):
            dra = (np.asarray(c.ra_deg)[fr] - t["ra"]) * cosd * 3600.0
            ddec = (np.asarray(c.dec_deg)[fr] - t["dec"]) * 3600.0
            sep = np.hypot(dra, ddec)
            ok = np.isfinite(sep)
            if ok.sum() < min_frame_fraction * len(fr) or np.median(sep[ok]) > tol_arcsec:
                continue
            is_real[j] = True
            best[inj_id] = max(best[inj_id], float(c.score))
    return best, is_real


def _nll(p, m, y):
    m50, w, p0 = p
    if w <= 0.01 or not 0.05 <= p0 <= 1.0:
        return 1e12
    f = np.clip(p0 / (1 + np.exp(np.clip((m - m50) / w, -60, 60))), 1e-9, 1 - 1e-9)
    return -np.sum(y * np.log(f) + (1 - y) * np.log(1 - f))


def fit_m50(mags: np.ndarray, recovered: np.ndarray) -> dict:
    """Maximum-likelihood fit of recovery = p0 / (1 + exp((m - m50) / w)).

    ``m50`` here is the magnitude where recovery falls to half of the bright-end plateau ``p0``.
    """
    m, y = np.asarray(mags, float), np.asarray(recovered, float)
    if y.sum() == 0:
        return {"m50": float("nan"), "width": float("nan"), "plateau": 0.0}
    best = None
    for m0 in np.linspace(m.min(), m.max(), 9):
        r = minimize(_nll, [m0, 0.2, min(max(y[m <= np.median(m)].mean(), 0.1), 1.0)], args=(m, y),
                     method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-6, "maxiter": 2000})
        if best is None or r.fun < best.fun:
            best = r
    return {"m50": float(best.x[0]), "width": float(best.x[1]), "plateau": float(best.x[2])}


def delta_m50(mags: np.ndarray, recovered_a: np.ndarray, recovered_b: np.ndarray, *, n_boot: int = 1000,
              seed: int = 0) -> dict:
    """m50(b) - m50(a) on the same injected objects, with a paired-bootstrap 95% interval."""
    m = np.asarray(mags, float)
    a, b = np.asarray(recovered_a, bool), np.asarray(recovered_b, bool)
    fa, fb = fit_m50(m, a), fit_m50(m, b)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, len(m), len(m))
        d.append(fit_m50(m[i], b[i])["m50"] - fit_m50(m[i], a[i])["m50"])
    d = np.asarray(d)
    d = d[np.isfinite(d)]
    lo, hi = (np.percentile(d, [2.5, 97.5]) if len(d) else (np.nan, np.nan))
    return {"m50_a": fa["m50"], "m50_b": fb["m50"], "delta": fb["m50"] - fa["m50"], "ci95": [float(lo), float(hi)],
            "n_objects": int(len(m)), "n_boot_valid": int(len(d))}


def theoretical_gain_mag(cube: Cube) -> float:
    """Depth gain of an ideal stack over the median single frame, from the frames' own noise and
    seeing (point-source matched filter: per-frame S/N scales as 1 / (sigma * fwhm))."""
    sig = np.array([np.sqrt(np.nanmedian(np.where(np.isfinite(v), v, np.nan))) for v in cube.var])
    w = 1.0 / (sig * cube.fwhm_arcsec)
    return float(2.5 * np.log10(np.sqrt(np.sum(w ** 2)) / np.median(w)))
