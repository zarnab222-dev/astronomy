"""Live public-archive queries (no API keys) for stellar crowding and observing manifests.

* ``query_gaia_stellar_density``: Gaia DR3 source counts in a cone via the ESA Gaia TAP service,
  falling back to CDS VizieR TAP (I/355/gaiadr3). Results are measurements and are cached as
  JSON under ``data/archive_cache/``. Network failure raises ``ArchiveUnavailableError``; no
  value is ever fabricated.
* ``build_observing_manifest``: enriches ranked sky tiles with measured crowding, the
  shift-and-stack cadence needed to reach each tile's predicted magnitude (a prediction from
  ``shift_stack``), and one-click archival inspection URLs.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import re
import socket
import threading
import time
from typing import Any, Callable, Mapping, Sequence
import urllib.error
import urllib.parse
import urllib.request

from planet9 import shift_stack

DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "archive_cache"
ESA_GAIA_TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
VIZIER_TAP = "https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync"
USER_AGENT = "planet9-research/0.1"
MIN_REQUEST_INTERVAL_S = 1.0

# Crowding regimes on Gaia DR3 G < 20.5 surface density [stars/deg^2]. Rough anchors: the
# Galactic poles sit at ~2-3e3/deg^2, |b| ~ 20-30 deg at ~1e4/deg^2, the low-|b| disk at
# 5e4-1e6/deg^2.
CROWDING_THRESHOLDS = (1.0e4, 5.0e4)

# ICRS -> Galactic rotation (Hipparcos/ESA 1997 definition).
_ICRS_TO_GAL = (
    (-0.0548755604162154, -0.8734370902348850, -0.4838350155487132),
    (0.4941094278755837, -0.4448296299600112, 0.7469822444972189),
    (-0.8676661490190047, -0.1980763734312015, 0.4559837761750669),
)


class ArchiveError(RuntimeError):
    """An archive returned something unusable (malformed response, bad query)."""


class ArchiveUnavailableError(ArchiveError):
    """Every service attempt failed. ``network_error`` is True when all failures were
    connectivity/timeouts/HTTP-unavailability rather than malformed responses."""

    def __init__(self, message: str, attempts: list[dict[str, str]], network_error: bool):
        super().__init__(message)
        self.attempts = attempts
        self.network_error = network_error


# ---------------------------------------------------------------------------
# coordinates
# ---------------------------------------------------------------------------


def _unit(lon_deg: float, lat_deg: float) -> tuple[float, float, float]:
    lo, la = math.radians(lon_deg), math.radians(lat_deg)
    return (math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la))


def _lonlat(v: Sequence[float]) -> tuple[float, float]:
    x, y, z = v
    return math.degrees(math.atan2(y, x)) % 360.0, math.degrees(math.asin(max(-1.0, min(1.0, z))))


def icrs_to_galactic(ra_deg: float, dec_deg: float) -> tuple[float, float]:
    v = _unit(ra_deg, dec_deg)
    return _lonlat([sum(_ICRS_TO_GAL[i][j] * v[j] for j in range(3)) for i in range(3)])


def galactic_to_icrs(l_deg: float, b_deg: float) -> tuple[float, float]:
    v = _unit(l_deg, b_deg)
    return _lonlat([sum(_ICRS_TO_GAL[j][i] * v[j] for j in range(3)) for i in range(3)])


def cone_area_sq_deg(radius_arcmin: float) -> float:
    """Exact spherical-cap area 2*pi*(1 - cos r) converted to deg^2."""
    r = math.radians(radius_arcmin / 60.0)
    return 2.0 * math.pi * (1.0 - math.cos(r)) * (180.0 / math.pi) ** 2


def crowding_regime(stars_per_sq_deg: float) -> str:
    lo, hi = CROWDING_THRESHOLDS
    if stars_per_sq_deg < lo:
        return "sparse"
    if stars_per_sq_deg < hi:
        return "moderate"
    return "crowded_galactic_plane"


# ---------------------------------------------------------------------------
# HTTP: rate limited, cached
# ---------------------------------------------------------------------------

_rate_lock = threading.Lock()
_last_request: dict[str, float] = {}


def _throttle(url: str) -> None:
    host = urllib.parse.urlparse(url).netloc
    with _rate_lock:
        wait = MIN_REQUEST_INTERVAL_S - (time.monotonic() - _last_request.get(host, -1e9))
        if wait > 0:
            time.sleep(wait)
        _last_request[host] = time.monotonic()


def _is_network_error(exc: BaseException) -> bool:
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in (408, 429) or exc.code >= 500
    return isinstance(exc, (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError, OSError))


def _tap_sync_csv(endpoint: str, adql: str, timeout: float) -> list[dict[str, str]]:
    _throttle(endpoint)
    data = urllib.parse.urlencode({"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": adql}).encode()
    req = urllib.request.Request(endpoint, data=data, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        text = resp.read().decode("utf-8", errors="replace")
    if text.lstrip().startswith("<"):
        # VOTable error document (or a service ignoring FORMAT): surface its message
        info = re.search(r"<INFO[^>]*name=\"QUERY_STATUS\"[^>]*>(.*?)</INFO>", text, re.S)
        raise ArchiveError(f"TAP returned XML, not CSV: {(info.group(1) if info else text[:300]).strip()}")
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows:
        raise ArchiveError(f"TAP returned no rows: {text[:200]!r}")
    return rows


def _cache_path(cache_dir: Path, kind: str, key: Mapping[str, Any]) -> Path:
    digest = hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
    return cache_dir / f"{kind}_{digest}.json"


# ---------------------------------------------------------------------------
# Gaia DR3 stellar density
# ---------------------------------------------------------------------------


def query_gaia_stellar_density(
    ra_deg: float,
    dec_deg: float,
    radius_arcmin: float = 5.0,
    g_max: float = 20.5,
    timeout: float = 20.0,
    use_cache: bool = True,
    cache_dir: Path | None = None,
    services: Sequence[str] = ("esa", "vizier"),
) -> dict[str, Any]:
    """Measured Gaia DR3 surface density of sources with G < g_max in a cone.

    Counts are server-side ``COUNT(*)`` (no row download). ESA Gaia TAP is tried first, then CDS
    VizieR TAP. Returns stars_per_sq_deg, crowding_regime and provenance; raises
    ``ArchiveUnavailableError`` if every service fails (``network_error`` tells offline apart
    from a malformed response). Cached results report ``provenance['cached'] = True``.
    """
    cache_dir = DEFAULT_CACHE_DIR if cache_dir is None else Path(cache_dir)
    key = {"ra": round(ra_deg, 5), "dec": round(dec_deg, 5), "r_arcmin": round(radius_arcmin, 4), "g_max": round(g_max, 3)}
    path = _cache_path(cache_dir, "gaia_dr3_density", key)
    if use_cache and path.exists():
        out = json.loads(path.read_text(encoding="utf-8"))
        out["provenance"]["cached"] = True
        return out

    r_deg = radius_arcmin / 60.0
    queries = {
        "esa": (
            ESA_GAIA_TAP,
            "measurement: ESA Gaia DR3 TAP",
            f"SELECT COUNT(*) AS n FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT('ICRS', ra, dec), "
            f"CIRCLE('ICRS', {ra_deg:.7f}, {dec_deg:.7f}, {r_deg:.7f})) AND phot_g_mean_mag < {g_max:.3f}",
        ),
        "vizier": (
            VIZIER_TAP,
            "measurement: Gaia DR3 via CDS VizieR TAP (I/355/gaiadr3)",
            f"SELECT COUNT(*) AS n FROM \"I/355/gaiadr3\" WHERE 1=CONTAINS(POINT('ICRS', RA_ICRS, DE_ICRS), "
            f"CIRCLE('ICRS', {ra_deg:.7f}, {dec_deg:.7f}, {r_deg:.7f})) AND Gmag < {g_max:.3f}",
        ),
    }
    attempts: list[dict[str, str]] = []
    all_network = True
    for name in services:
        endpoint, tag, adql = queries[name]
        t0 = time.perf_counter()
        try:
            rows = _tap_sync_csv(endpoint, adql, timeout)
            first = rows[0]
            n_val = first.get("n", first.get("N", next(iter(first.values()))))
            n_stars = int(float(n_val))
        except Exception as exc:  # noqa: BLE001 - classify and fall through to next service
            net = _is_network_error(exc) and not isinstance(exc, ArchiveError)
            all_network &= net
            attempts.append({"service": name, "error": f"{type(exc).__name__}: {exc}", "network": str(net)})
            continue
        area = cone_area_sq_deg(radius_arcmin)
        density = n_stars / area
        gl, gb = icrs_to_galactic(ra_deg, dec_deg)
        out = {
            "ra_deg": ra_deg,
            "dec_deg": dec_deg,
            "gal_lon_deg": gl,
            "gal_lat_deg": gb,
            "radius_arcmin": radius_arcmin,
            "g_max": g_max,
            "n_stars": n_stars,
            "area_sq_deg": area,
            "stars_per_sq_deg": density,
            "stars_per_sq_deg_poisson_err": math.sqrt(max(n_stars, 1)) / area,
            "crowding_regime": crowding_regime(density),
            "provenance": {
                "tag": tag,
                "service": name,
                "endpoint": endpoint,
                "adql": adql,
                "retrieved_utc": datetime.now(timezone.utc).isoformat(),
                "query_seconds": round(time.perf_counter() - t0, 3),
                "failed_attempts": attempts,
                "cached": False,
            },
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(out, indent=2), encoding="utf-8")
        tmp.replace(path)
        return out
    raise ArchiveUnavailableError(
        f"Gaia DR3 density query failed on all services for ({ra_deg:.4f}, {dec_deg:.4f}): {attempts}",
        attempts,
        network_error=all_network,
    )


def deep_star_density_estimate(gaia_stars_per_sq_deg: float, v_limit: float, g_max: float = 20.5, count_slope: float = 0.2) -> float:
    """Prediction: extrapolate Gaia counts to a deeper limit with dN/dm ~ 10**(slope*m).

    slope ~0.1-0.2 at high |b|, ~0.3 in the disk; an assumption, not a measurement. Feed into
    ``shift_stack.simulate_multi_epoch_stack(star_density_per_sq_deg=...)`` for tile-specific
    completeness predictions.
    """
    return gaia_stars_per_sq_deg * 10.0 ** (count_slope * max(v_limit - g_max, 0.0))


# ---------------------------------------------------------------------------
# archival inspection URLs
# ---------------------------------------------------------------------------


def archive_urls(ra_deg: float, dec_deg: float, size_arcmin: float = 5.0) -> dict[str, str]:
    """One-click public viewers/cutouts for a sky position (no keys needed)."""
    ra, dec = f"{ra_deg:.6f}", f"{dec_deg:.6f}"
    q = urllib.parse.quote
    return {
        "legacy_surveys_dr10_viewer": f"https://www.legacysurvey.org/viewer?ra={ra}&dec={dec}&layer=ls-dr10&zoom=14",
        "legacy_surveys_dr10_cutout_jpg": (
            f"https://www.legacysurvey.org/viewer/cutout.jpg?ra={ra}&dec={dec}&layer=ls-dr10&pixscale=0.262"
            f"&size={int(round(size_arcmin * 60 / 0.262))}"
        ),
        "panstarrs1_cutout": (
            f"https://ps1images.stsci.edu/cgi-bin/ps1cutouts?pos={ra}+{dec}&filter=color&filter=g&filter=r&filter=i"
            f"&filetypes=stack&size={int(round(size_arcmin * 60 / 0.25))}"
        ),
        "esasky": f"https://sky.esa.int/esasky/?target={q(ra + ' ' + dec)}&hips=DSS2+color&fov={size_arcmin / 60:.4f}&cooframe=J2000&sci=true",
        "irsa_finderchart": (
            f"https://irsa.ipac.caltech.edu/applications/finderchart/servlet/api?locstr={ra}+{dec}"
            f"&subsetsize={size_arcmin:.1f}&survey=DSS,SDSS,2MASS,WISE&mode=getResult"
        ),
    }


# ---------------------------------------------------------------------------
# observing manifest
# ---------------------------------------------------------------------------


def shift_stack_cadence(
    v_mag: float,
    motion_arcsec_hr: float,
    *,
    fwhm_arcsec: float = 1.0,
    single_frame_m5: float = 23.0,
    snr_detect: float = 6.0,
    exposure_s: float = 90.0,
    overhead_s: float = 30.0,
    min_separation_fwhm: float = 3.0,
    max_baseline_hr: float = 8.0,
    max_exposures: int = 128,
    rate_uncertainty_frac: float = 0.3,
) -> dict[str, Any]:
    """Prediction: shift-and-stack cadence to reach stacked SNR ``snr_detect`` at ``v_mag``.

    n_exposures = ceil((snr_detect / snr_single)^2) (sqrt(N) stacking, sky-limited);
    baseline = max(observing time, time to move ``min_separation_fwhm`` FWHM so the mover
    separates from static residuals); velocity grid step = 0.5 FWHM / baseline per axis,
    covering +/- ``rate_uncertainty_frac`` x rate on each axis.
    """
    snr1 = shift_stack.single_frame_snr_from_mag(v_mag, single_frame_m5)
    n_needed = max(4, math.ceil((snr_detect / snr1) ** 2))
    n_exp = min(n_needed, max_exposures)
    t_obs = n_exp * (exposure_s + overhead_s) / 3600.0
    t_sep = min_separation_fwhm * fwhm_arcsec / max(motion_arcsec_hr, 1e-6)
    baseline = max(t_obs, t_sep)
    dv = shift_stack.max_velocity_grid_step(fwhm_arcsec, baseline)
    half = max(rate_uncertainty_frac * motion_arcsec_hr, dv)
    n_axis = 2 * math.ceil(half / dv - 1e-9) + 1
    gain = shift_stack.estimated_depth_gain_mag(n_exp)
    trail = motion_arcsec_hr * exposure_s / 3600.0
    return {
        "tag": "prediction: sqrt(N) sky-limited shift-and-stack cadence model",
        "snr_single_frame": snr1,
        "n_exposures": n_exp,
        "n_exposures_needed": n_needed,
        "feasible": n_needed <= max_exposures and baseline <= max_baseline_hr,
        "baseline_hr": baseline,
        "multi_night_required": baseline > max_baseline_hr,
        "velocity_step_arcsec_hr": dv,
        "n_velocity_steps_per_axis": n_axis,
        "n_velocity_trials": n_axis * n_axis,
        "estimated_depth_gain_mag": gain,
        "stacked_m5": single_frame_m5 + gain,
        "stacked_snr_expected": snr1 * math.sqrt(n_exp),
        "trail_per_exposure_arcsec": trail,
        "assumptions": {
            "fwhm_arcsec": fwhm_arcsec,
            "single_frame_m5": single_frame_m5,
            "snr_detect": snr_detect,
            "exposure_s": exposure_s,
            "overhead_s": overhead_s,
            "min_separation_fwhm": min_separation_fwhm,
            "rate_uncertainty_frac": rate_uncertainty_frac,
        },
    }


DensityFn = Callable[..., Mapping[str, Any]]


def build_observing_manifest(
    tiles: Sequence[Mapping[str, Any]],
    top_n: int = 6,
    *,
    density_fn: DensityFn | None = None,
    radius_arcmin: float = 5.0,
    g_max: float = 20.5,
    use_cache: bool = True,
    cadence_kwargs: Mapping[str, Any] | None = None,
    deep_count_slope: float = 0.2,
) -> dict[str, Any]:
    """Enrich the first ``top_n`` tiles (input order = rank) with crowding, cadence, and URLs.

    Each tile needs ``ra_center_deg, dec_center_deg, median_V_mag, median_motion_arcsec_hr,
    gal_lat_deg``; other keys pass through. ``density_fn`` defaults to
    ``query_gaia_stellar_density`` (inject a stub for offline use). A failed density query is
    recorded as ``crowding = None`` plus ``crowding_error``, never as a guessed value.
    """
    density_fn = query_gaia_stellar_density if density_fn is None else density_fn
    cadence_kwargs = dict(cadence_kwargs or {})
    out_tiles = []
    for rank, tile in enumerate(list(tiles)[:top_n], start=1):
        ra, dec = float(tile["ra_center_deg"]), float(tile["dec_center_deg"])
        entry: dict[str, Any] = {"rank": rank, **dict(tile)}
        try:
            crowd = dict(density_fn(ra, dec, radius_arcmin=radius_arcmin, g_max=g_max, use_cache=use_cache))
            entry["crowding"] = crowd
            entry["crowding_error"] = None
        except ArchiveError as exc:
            entry["crowding"] = None
            entry["crowding_error"] = str(exc)
        cad = shift_stack_cadence(float(tile["median_V_mag"]), float(tile["median_motion_arcsec_hr"]), **cadence_kwargs)
        entry["shift_stack"] = cad
        if entry["crowding"] is not None:
            v_lim = cad["stacked_m5"]
            entry["deep_star_density_estimate"] = {
                "tag": f"prediction: Gaia G<{g_max} counts extrapolated with dN/dm ~ 10**({deep_count_slope} m)",
                "v_limit": v_lim,
                "stars_per_sq_deg": deep_star_density_estimate(
                    float(entry["crowding"]["stars_per_sq_deg"]), v_lim, g_max, deep_count_slope
                ),
            }
            if entry["crowding"]["crowding_regime"] == "crowded_galactic_plane":
                entry["notes"] = (
                    "crowded field: difference-image against a deep template, use the variance plane "
                    "with bright-star masking and sigma-clipped stacking; expect reduced completeness"
                )
        entry["archive_urls"] = archive_urls(ra, dec, size_arcmin=2.0 * radius_arcmin)
        out_tiles.append(entry)
    return {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "n_input_tiles": len(tiles),
        "top_n": top_n,
        "gaia_query": {"radius_arcmin": radius_arcmin, "g_max": g_max},
        "tiles": out_tiles,
    }


if __name__ == "__main__":
    for label, (l, b) in {"plane l=30 b=0": (30.0, 0.0), "high-lat l=30 b=80": (30.0, 80.0)}.items():
        ra, dec = galactic_to_icrs(l, b)
        try:
            d = query_gaia_stellar_density(ra, dec, radius_arcmin=3.0)
            print(label, f"{d['n_stars']} stars, {d['stars_per_sq_deg']:.0f}/deg^2, {d['crowding_regime']}", d["provenance"]["tag"])
        except ArchiveUnavailableError as e:
            print(label, "unavailable:", e)
