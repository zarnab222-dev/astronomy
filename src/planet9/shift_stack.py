"""Matched-filter shift-and-stack detection of slow-moving outer solar system bodies.

A Planet Nine at r = 300-600 AU moves ~0.25-0.50 arcsec/hr at opposition (Earth-parallax
dominated), so at V ~ 22-24 it is below single-exposure detection limits. Shift-and-stack
co-adds N exposures along trial linear velocity vectors (vx, vy); for the correct vector the
signal adds coherently and the matched-filter SNR grows as sqrt(N) (1.25 log10 N mag deeper).

Units: image coordinates are pixels (x = column, y = row), times are hours, velocities are
pixels/hr unless a name says arcsec. Everything produced by ``simulate_multi_epoch_stack`` and
``benchmark_completeness_vs_crowding`` is a synthetic benchmark simulation, not data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Mapping, Sequence

import numpy as np
from scipy import ndimage
from scipy.special import erf

SYNTHETIC_TAG = "synthetic benchmark simulation"

# Earth's mean orbital speed expressed as an angular rate at 1 AU distance:
# 29.7847 km/s * 3600 s/hr / 1.495978707e8 km/AU * 206264.806 arcsec/rad.
EARTH_REFLEX_ARCSEC_PER_HR_AU = 29.7847 * 3600.0 / 1.495978707e8 * 206264.806  # ~147.8
FWHM_PER_SIGMA = 2.0 * math.sqrt(2.0 * math.log(2.0))  # 2.3548


# ---------------------------------------------------------------------------
# kinematics and survey-design helpers
# ---------------------------------------------------------------------------


def parallactic_velocity_arcsec_per_hr(r_au: float, solar_elongation_deg: float = 180.0) -> float:
    """Apparent sky-plane angular rate [arcsec/hr] of a distant body on a circular prograde orbit.

    Exact two-body circular-orbit geometry in the ecliptic plane (Earth at 1 AU, body at r_au,
    both circular and coplanar): the rate is the component of (v_body - v_earth) perpendicular
    to the line of sight divided by the geocentric distance. At opposition this reduces to
    ``147.8 * (1 - r**-0.5) / (r - 1)``; the common ``148 / r`` shorthand overestimates by
    ~5% at r = 400 AU because it ignores the body's own orbital motion and the 1 AU offset.
    """
    if r_au <= 1.0:
        raise ValueError("r_au must exceed 1 AU (outer solar system body)")
    eps = math.radians(solar_elongation_deg)
    # Line-of-sight unit vector from Earth, angle eps from the Earth->Sun direction (-1, 0).
    ux, uy = -math.cos(eps), math.sin(eps)
    cos_e = math.cos(eps)
    delta = cos_e + math.sqrt(cos_e * cos_e - 1.0 + r_au * r_au)  # geocentric distance [AU]
    bx, by = 1.0 + delta * ux, delta * uy
    v_e = EARTH_REFLEX_ARCSEC_PER_HR_AU  # Earth speed in "arcsec/hr at 1 AU" units
    v_b = v_e / math.sqrt(r_au)
    vbx, vby = -by / r_au * v_b, bx / r_au * v_b  # circular prograde velocity of the body
    rel_x, rel_y = vbx - 0.0, vby - v_e  # Earth velocity at (1, 0) is (0, v_e)
    along = rel_x * ux + rel_y * uy
    tang = math.hypot(rel_x - along * ux, rel_y - along * uy)
    return tang / delta


def max_velocity_grid_step(fwhm_arcsec: float, baseline_hr: float) -> float:
    """Largest velocity spacing [arcsec/hr] keeping worst-case track smear below 0.5 FWHM.

    A velocity error dv displaces the last frame (relative to the first) by dv * baseline, so
    ``dv <= 0.5 * fwhm / baseline_hr`` bounds the smear at half a FWHM (Nyquist-like sampling).
    Units are whatever ``fwhm`` uses per hour (arcsec/hr for arcsec, pix/hr for pixels).
    """
    if fwhm_arcsec <= 0 or baseline_hr <= 0:
        raise ValueError("fwhm and baseline must be positive")
    return 0.5 * fwhm_arcsec / baseline_hr


def estimated_depth_gain_mag(n_exposures: int, efficiency: float = 1.0) -> float:
    """Ideal stacked depth gain 2.5 log10(sqrt(N)) = 1.25 log10(N) [mag], scaled by efficiency."""
    if n_exposures < 1:
        raise ValueError("n_exposures must be >= 1")
    return 1.25 * math.log10(n_exposures) * efficiency


def velocity_grid(center: float, half_width: float, step: float) -> np.ndarray:
    """Symmetric 1-D grid of trial velocities ``center + k*step`` covering +/- half_width."""
    n_half = int(math.ceil(half_width / step - 1e-9))
    return center + step * np.arange(-n_half, n_half + 1, dtype=float)


def single_frame_snr_from_mag(v_mag: float, single_frame_m5: float) -> float:
    """Matched-filter single-exposure SNR of a point source given the 5-sigma limiting magnitude."""
    return 5.0 * 10.0 ** (-0.4 * (v_mag - single_frame_m5))


def mag_from_single_frame_snr(snr: float, single_frame_m5: float) -> float:
    return single_frame_m5 - 2.5 * math.log10(snr / 5.0)


# ---------------------------------------------------------------------------
# PSF and synthetic multi-epoch image cube
# ---------------------------------------------------------------------------


def _pixel_integrated_gaussian_1d(n: int, center: float, sigma: float) -> np.ndarray:
    """Gaussian integrated exactly over unit pixels centred on integer coordinates 0..n-1."""
    edges = (np.arange(n + 1, dtype=float) - 0.5 - center) / (math.sqrt(2.0) * sigma)
    return 0.5 * np.diff(erf(edges))


def pixel_integrated_psf(ny: int, nx: int, x: float, y: float, sigma: float) -> np.ndarray:
    """Unit-flux circular Gaussian PSF integrated over pixels (exact for subpixel centres)."""
    return np.outer(_pixel_integrated_gaussian_1d(ny, y, sigma), _pixel_integrated_gaussian_1d(nx, x, sigma))


def psf_sum_sq(sigma: float) -> float:
    """sum(P**2) for a centred pixel-integrated Gaussian; matched-filter SNR = F*sqrt(sum P^2)/sigma_bg."""
    n = int(2 * math.ceil(6 * sigma) + 1)
    p = pixel_integrated_psf(n, n, n // 2, n // 2, sigma)
    return float(np.sum(p * p))


@dataclass
class SyntheticStack:
    """Synthetic difference-image cube plus ground truth. Tagged ``synthetic benchmark simulation``."""

    frames: np.ndarray            # (n_frames, ny, nx) difference images [counts]
    variance: np.ndarray          # (n_frames, ny, nx) pipeline variance plane (sky + star Poisson)
    times_hr: np.ndarray          # (n_frames,)
    truth: dict[str, object]      # injected moving source parameters (empty if none)
    stars: np.ndarray             # (n_stars, 3) columns x, y, flux_counts
    cosmic_rays: list[tuple[int, int, int, float]]  # (frame, y, x, counts)
    metadata: dict[str, object] = field(default_factory=dict)

    def truth_position(self, t_hr: float) -> tuple[float, float]:
        """True (x, y) of the injected source at time t_hr [pix]."""
        tr = self.truth
        dt = t_hr - float(tr["t_ref_hr"])  # type: ignore[arg-type]
        return (
            float(tr["x0"]) + float(tr["vx_pix_hr"]) * dt,  # type: ignore[arg-type]
            float(tr["y0"]) + float(tr["vy_pix_hr"]) * dt,  # type: ignore[arg-type]
        )


def simulate_multi_epoch_stack(
    *,
    n_frames: int = 16,
    ny: int = 48,
    nx: int = 48,
    times_hr: Sequence[float] | None = None,
    baseline_hr: float = 6.0,
    sigma_bg: float = 30.0,
    psf_sigma_pix: float = 1.5,
    pixel_scale_arcsec: float = 0.263,
    star_density_per_sq_deg: float = 0.0,
    star_mag_range: tuple[float, float] = (16.0, 24.5),
    star_count_slope: float = 0.25,
    single_frame_m5: float = 22.5,
    psf_mismatch_frac: float = 0.03,
    registration_jitter_pix: float = 0.02,
    cosmic_ray_rate: float = 1.0,
    cosmic_ray_counts: tuple[float, float] = (15.0, 150.0),
    snr_single_frame: float | None = 2.0,
    x0: float | None = None,
    y0: float | None = None,
    vx_pix_hr: float = 1.2,
    vy_pix_hr: float = 0.5,
    seed: int | np.random.Generator | None = 0,
) -> SyntheticStack:
    """Generate a realistic synthetic multi-epoch difference-image cube (synthetic benchmark simulation).

    Model (all in counts; sky-limited, so sky level per pixel = sigma_bg**2):
      * Gaussian sky noise sigma_bg in every frame.
      * Stationary field stars, Poisson in number with density ``star_density_per_sq_deg`` and
        magnitudes from dN/dm ~ 10**(slope*m) over ``star_mag_range``. They are template-subtracted
        imperfectly: each frame keeps (a) the star's Poisson photon noise and (b) a systematic
        residual from a per-frame PSF-width mismatch (fractional N(0, psf_mismatch_frac)) and
        astrometric registration jitter (N(0, registration_jitter_pix)), as in Galactic-plane
        difference imaging. The variance plane carries sky + star Poisson only (what a real
        pipeline knows), not the systematic residual.
      * Cosmic rays: Poisson(cosmic_ray_rate) hits per frame, 1-2 pixels each, uniform counts in
        ``cosmic_ray_counts`` x sigma_bg. Not in the variance plane (unmasked).
      * Optional moving source with exact pixel-integrated Gaussian PSF, linear motion
        (vx_pix_hr, vy_pix_hr), and flux set so its single-frame matched-filter SNR equals
        ``snr_single_frame`` (sky-limited). Trailing within an exposure is neglected (<0.1 pix).
    Magnitudes are tied to counts through ``single_frame_m5`` (5-sigma matched-filter limit).
    """
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    if times_hr is None:
        t = np.linspace(0.0, baseline_hr, n_frames)
    else:
        t = np.asarray(times_hr, dtype=float)
        n_frames = t.size
    sq = psf_sum_sq(psf_sigma_pix)
    flux_5sigma = 5.0 * sigma_bg / math.sqrt(sq)

    frames = rng.normal(0.0, sigma_bg, size=(n_frames, ny, nx))
    variance = np.full((n_frames, ny, nx), sigma_bg**2)

    # --- stationary stars (imperfectly subtracted) ---
    area_sq_deg = ny * nx * (pixel_scale_arcsec / 3600.0) ** 2
    pad = 3.0 * psf_sigma_pix  # stars just off the edge still leak light in
    area_padded = (ny + 2 * pad) * (nx + 2 * pad) * (pixel_scale_arcsec / 3600.0) ** 2
    n_stars = int(rng.poisson(star_density_per_sq_deg * area_padded))
    m_lo, m_hi = star_mag_range
    # inverse-CDF sampling of dN/dm ~ 10**(s m) on [m_lo, m_hi]
    u = rng.uniform(size=n_stars)
    a, b = 10.0 ** (star_count_slope * m_lo), 10.0 ** (star_count_slope * m_hi)
    mags = np.log10(a + u * (b - a)) / star_count_slope
    sx = rng.uniform(-pad, nx - 1 + pad, size=n_stars)
    sy = rng.uniform(-pad, ny - 1 + pad, size=n_stars)
    sflux = flux_5sigma * 10.0 ** (-0.4 * (mags - single_frame_m5))
    for xs, ys, fs in zip(sx, sy, sflux):
        p_ref = pixel_integrated_psf(ny, nx, xs, ys, psf_sigma_pix)
        star_counts = fs * p_ref
        variance += star_counts[None]
        frames += rng.normal(0.0, 1.0, size=(n_frames, ny, nx)) * np.sqrt(star_counts)[None]
        for i in range(n_frames):
            s_i = psf_sigma_pix * (1.0 + rng.normal(0.0, psf_mismatch_frac))
            dx, dy = rng.normal(0.0, registration_jitter_pix, size=2)
            frames[i] += fs * (pixel_integrated_psf(ny, nx, xs + dx, ys + dy, max(s_i, 0.3)) - p_ref)

    # --- cosmic rays / bad-pixel outliers ---
    crs: list[tuple[int, int, int, float]] = []
    for i in range(n_frames):
        for _ in range(int(rng.poisson(cosmic_ray_rate))):
            cy, cx = int(rng.integers(0, ny)), int(rng.integers(0, nx))
            amp = float(rng.uniform(*cosmic_ray_counts) * sigma_bg)
            frames[i, cy, cx] += amp
            crs.append((i, cy, cx, amp))
            if rng.uniform() < 0.5:  # short 2-pixel track
                cy2 = min(ny - 1, max(0, cy + int(rng.integers(-1, 2))))
                cx2 = min(nx - 1, max(0, cx + int(rng.integers(-1, 2))))
                frames[i, cy2, cx2] += 0.6 * amp

    # --- moving source ---
    truth: dict[str, object] = {}
    if snr_single_frame is not None and snr_single_frame > 0:
        t_ref = float(t.min())
        span = float(t.max() - t.min())
        if x0 is None:
            x0 = 0.5 * (nx - 1) - 0.5 * vx_pix_hr * span + rng.uniform(-0.5, 0.5)
        if y0 is None:
            y0 = 0.5 * (ny - 1) - 0.5 * vy_pix_hr * span + rng.uniform(-0.5, 0.5)
        flux = snr_single_frame * sigma_bg / math.sqrt(sq)
        for i, ti in enumerate(t):
            xi = x0 + vx_pix_hr * (ti - t_ref)
            yi = y0 + vy_pix_hr * (ti - t_ref)
            frames[i] += flux * pixel_integrated_psf(ny, nx, xi, yi, psf_sigma_pix)
        truth = {
            "x0": float(x0),
            "y0": float(y0),
            "t_ref_hr": t_ref,
            "vx_pix_hr": float(vx_pix_hr),
            "vy_pix_hr": float(vy_pix_hr),
            "flux_counts": float(flux),
            "snr_single_frame": float(snr_single_frame),
            "v_mag_equivalent": mag_from_single_frame_snr(snr_single_frame, single_frame_m5),
            "ideal_snr_stacked": float(snr_single_frame * math.sqrt(n_frames)),
        }

    metadata = {
        "tag": SYNTHETIC_TAG,
        "n_frames": n_frames,
        "shape": (ny, nx),
        "sigma_bg": sigma_bg,
        "psf_sigma_pix": psf_sigma_pix,
        "pixel_scale_arcsec": pixel_scale_arcsec,
        "star_density_per_sq_deg": star_density_per_sq_deg,
        "n_stars_in_patch_expected": star_density_per_sq_deg * area_sq_deg,
        "n_stars_simulated": n_stars,
        "single_frame_m5": single_frame_m5,
        "psf_mismatch_frac": psf_mismatch_frac,
        "registration_jitter_pix": registration_jitter_pix,
        "cosmic_ray_rate": cosmic_ray_rate,
    }
    return SyntheticStack(
        frames=frames,
        variance=variance,
        times_hr=t,
        truth=truth,
        stars=np.column_stack([sx, sy, sflux]) if n_stars else np.zeros((0, 3)),
        cosmic_rays=crs,
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# matched filter + shift-and-stack search
# ---------------------------------------------------------------------------


def matched_filter_snr(
    frames: np.ndarray,
    psf_sigma_pix: float = 1.5,
    variance: np.ndarray | None = None,
    renormalize: bool = True,
    mask_variance_ratio: float | None = 4.0,
) -> np.ndarray:
    """Per-frame matched-filter SNR maps (unit noise variance) for a Gaussian PSF; NaN = masked.

    With a variance plane V this is the inverse-variance matched filter
    ``corr(D*w, K) / sqrt(corr(w, K^2))`` with weights w = 1/V (K = unit-sum Gaussian; K^2 is a
    Gaussian of width sigma/sqrt(2) scaled by 1/(4 pi sigma^2)). Pixels with
    V > ``mask_variance_ratio`` x median(V) (bright-star cores, where template-subtraction
    residuals dominate) get zero weight, and output pixels that lose more than half of their
    matched-filter weight are returned as NaN. Without V, the Gaussian-filtered frame is used.
    ``renormalize`` then divides each frame by its robust (MAD) sigma so unmodelled residuals do
    not inflate the SNR scale.
    """
    frames = np.asarray(frames, dtype=float)
    s = psf_sigma_pix
    if variance is None:
        snr = ndimage.gaussian_filter(frames, sigma=(0, s, s), mode="nearest")
    else:
        variance = np.asarray(variance, dtype=float)
        w = 1.0 / np.maximum(variance, 1e-12)
        if mask_variance_ratio is not None:
            w[variance > mask_variance_ratio * np.median(variance, axis=(1, 2), keepdims=True)] = 0.0
        num = ndimage.gaussian_filter(frames * w, sigma=(0, s, s), mode="nearest")
        den = ndimage.gaussian_filter(w, sigma=(0, s / math.sqrt(2.0), s / math.sqrt(2.0)), mode="nearest")
        den /= 4.0 * math.pi * s * s
        with np.errstate(invalid="ignore", divide="ignore"):
            snr = num / np.sqrt(den)
        w_ref = np.median(den, axis=(1, 2), keepdims=True)
        snr[den < 0.5 * w_ref] = np.nan
    if renormalize or variance is None:
        med = np.nanmedian(snr, axis=(1, 2), keepdims=True)
        sig = 1.4826 * np.nanmedian(np.abs(snr - med), axis=(1, 2), keepdims=True)
        snr = (snr - med) / np.maximum(sig, 1e-12)
    return snr


def _robust_coadd(
    sub: np.ndarray,
    sigma_clip: float | None,
    local_noise: bool,
    min_frac: float = 0.5,
    prior_dof: float = 0.0,
) -> np.ndarray:
    """Across-frame robust coadd of aligned unit-variance SNR samples (axis 0); NaN = missing.

    Rejects samples farther than ``sigma_clip`` from the per-pixel median, sums the kept ones
    and divides by sqrt(n_kept). With ``local_noise`` the result is further divided by
    max(1, s) where s^2 is the kept-sample variance shrunk toward the nominal 1 with
    ``prior_dof`` pseudo-samples: pixels whose aligned samples scatter more than unit variance
    (star residuals, mis-aligned sources) are down-weighted, never up-weighted. A correctly
    aligned moving source is coherent across frames, so its own scatter stays ~1. (Shrinkage
    with prior_dof = 16-48 was tested on the synthetic benchmark and did not improve signal
    recovery while fattening the crowded-field null tail, hence the default of 0.)
    """
    n = sub.shape[0]
    finite = np.isfinite(sub)
    nv = finite.sum(axis=0)
    if sigma_clip is None:
        keep = finite
    else:
        srt = np.sort(sub, axis=0)  # NaN sorts last
        lo = np.clip((nv - 1) // 2, 0, n - 1)[None]
        hi = np.clip(nv // 2, 0, n - 1)[None]
        med = 0.5 * (np.take_along_axis(srt, lo, 0) + np.take_along_axis(srt, hi, 0))
        with np.errstate(invalid="ignore"):
            keep = finite & (np.abs(sub - med) <= sigma_clip)
    k = keep.sum(axis=0)
    vals = np.where(keep, sub, 0.0)
    total = vals.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        coadd = total / np.sqrt(k)
        if local_noise:
            mean = total / k
            ss = (np.where(keep, (sub - mean[None]) ** 2, 0.0)).sum(axis=0)
            var = (prior_dof + ss) / (prior_dof + np.maximum(k - 1, 0))
            coadd = coadd / np.maximum(1.0, np.sqrt(var))
    coadd[k < max(2, int(math.ceil(min_frac * n)))] = np.nan
    return coadd


@dataclass
class ShiftStackResult:
    vx: float                      # coarse-to-fine refined velocity [pix/hr]
    vy: float
    x: float                       # refined subpixel position at t_ref [pix]
    y: float
    snr_stacked: float             # detection statistic: max stacked SNR over the coarse grid
    t_ref_hr: float
    snr_refined: float             # stacked SNR at the refined (vx, vy, x, y), same calibration
    vx_grid: float                 # best trial-grid node [pix/hr]
    vy_grid: float
    candidates: list[dict[str, float]]
    peak_snr_by_velocity: np.ndarray   # (n_vy, n_vx) max stacked SNR per trial velocity
    best_snr_map: np.ndarray           # (ny, nx) stacked SNR map at the best velocity (nan = invalid)
    n_velocity_trials: int
    n_independent_trials_approx: float
    elapsed_s: float


def _parabolic_offset(m1: float, m0: float, p1: float) -> float:
    den = m1 - 2.0 * m0 + p1
    if not np.isfinite(den) or den >= 0:
        return 0.0
    return float(np.clip(0.5 * (m1 - p1) / den, -0.5, 0.5))


def _refine_peak(
    snr_frames: np.ndarray,
    dt: np.ndarray,
    vx0: float,
    vy0: float,
    px: int,
    py: int,
    step_x: float,
    step_y: float,
    sigma_clip: float | None,
    local_noise: bool,
    subdiv: int = 4,
    half_steps: float = 1.5,
    box: int = 3,
) -> tuple[float, float, float, float, float]:
    """Coarse-to-fine refinement of one detection: dense (vx, vy) sub-grid on a small pixel box.

    Returns (vx, vy, x, y, raw_coadd_peak) with parabolic sub-sample interpolation on the dense
    grid. Only refines parameters of an already-detected peak; detection significance stays the
    coarse-grid statistic (which is what the null calibration applies to).
    """
    n, ny, nx = snr_frames.shape
    k = np.arange(-int(half_steps * subdiv), int(half_steps * subdiv) + 1) / subdiv
    fvx = vx0 + k * step_x if step_x > 0 else np.array([vx0])
    fvy = vy0 + k * step_y if step_y > 0 else np.array([vy0])
    by = np.arange(max(py - box, 0), min(py + box, ny - 1) + 1, dtype=float)
    bx = np.arange(max(px - box, 0), min(px + box, nx - 1) + 1, dtype=float)
    gy, gx = np.meshgrid(by, bx, indexing="ij")
    fidx = np.broadcast_to(np.arange(n, dtype=float)[:, None, None], (n,) + gy.shape)
    vol = np.full((fvy.size, fvx.size) + gy.shape, -np.inf)
    for iy, vy in enumerate(fvy):
        ys = np.broadcast_to(gy[None] + vy * dt[:, None, None], fidx.shape)
        for ix, vx in enumerate(fvx):
            xs = gx[None] + vx * dt[:, None, None]
            sub = ndimage.map_coordinates(snr_frames, [fidx, ys, xs], order=1, mode="nearest", prefilter=False)
            c = _robust_coadd(sub, sigma_clip, local_noise)
            vol[iy, ix] = np.where(np.isfinite(c), c, -np.inf)
    j = np.unravel_index(int(np.argmax(vol)), vol.shape)
    off = [0.0, 0.0, 0.0, 0.0]
    for ax in range(4):
        if 0 < j[ax] < vol.shape[ax] - 1:
            lo, hi = list(j), list(j)
            lo[ax] -= 1
            hi[ax] += 1
            off[ax] = _parabolic_offset(vol[tuple(lo)], vol[j], vol[tuple(hi)])
    vy_r = fvy[j[0]] + off[0] * (step_y / subdiv if step_y > 0 else 0.0)
    vx_r = fvx[j[1]] + off[1] * (step_x / subdiv if step_x > 0 else 0.0)
    y_r = by[j[2]] + off[2]
    x_r = bx[j[3]] + off[3]
    return float(vx_r), float(vy_r), float(x_r), float(y_r), float(vol[j])


def shift_and_stack_search(
    frames: np.ndarray,
    times_hr: Sequence[float],
    vx_grid: Sequence[float],
    vy_grid: Sequence[float],
    psf_sigma_pix: float = 1.5,
    sigma_clip: float | None = 3.5,
    *,
    variance: np.ndarray | None = None,
    t_ref_hr: float | None = None,
    top_k: int = 10,
    candidate_floor: float = 3.0,
    nms_radius_pix: float | None = None,
    renormalize: bool = True,
    local_noise: bool = True,
    mask_variance_ratio: float | None = 4.0,
    refine_local_noise: bool = False,
) -> ShiftStackResult:
    """Matched-filter shift-and-stack over a (vx, vy) grid with robust temporal coaddition.

    1. Per-frame matched-filter SNR maps (inverse-variance weighted if ``variance`` is given).
    2. For each trial velocity, every frame is sampled at ``(x + vx*dt, y + vy*dt)``, dt = t - t_ref,
       by bilinear interpolation (one ``map_coordinates`` call per velocity).
    3. Robust coadd: per pixel, values deviating from the across-frame median by more than
       ``sigma_clip`` (unit-variance units) are rejected (cosmic rays, star residuals), and the
       kept values are summed / sqrt(n_kept); with ``local_noise`` that is divided by
       max(1, scatter of the kept samples). ``sigma_clip=None, local_noise=False`` gives the
       plain sum/sqrt(N) (no outlier protection).
    4. Only pixels whose whole track stays inside the image (plus a filter margin) are valid.
       With ``renormalize`` the stack is re-calibrated by its global median/MAD over all valid
       pixels and velocities, so SNR is measured against the empirical null.
    5. The best peak is refined on a 4x denser velocity sub-grid over a 7x7 pixel box
       (coarse-to-fine), with parabolic interpolation; ``snr_stacked`` stays the coarse-grid
       detection statistic, ``snr_refined`` is the value at the refined parameters.
    Positions are reported at ``t_ref_hr`` (default: mean frame time, which decorrelates the
    position estimate from the velocity-grid error).
    """
    t0 = time.perf_counter()
    frames = np.asarray(frames, dtype=float)
    n, ny, nx = frames.shape
    t = np.asarray(times_hr, dtype=float)
    if t.shape != (n,):
        raise ValueError("times_hr must have one entry per frame")
    vxs = np.asarray(vx_grid, dtype=float)
    vys = np.asarray(vy_grid, dtype=float)
    tref = float(t.mean()) if t_ref_hr is None else float(t_ref_hr)
    dt = t - tref

    snr_frames = matched_filter_snr(frames, psf_sigma_pix, variance=variance, renormalize=True, mask_variance_ratio=mask_variance_ratio)

    margin = int(math.ceil(2.0 * psf_sigma_pix))
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    frame_idx = np.broadcast_to(np.arange(n, dtype=float)[:, None, None], (n, ny, nx))
    stack = np.full((vys.size, vxs.size, ny, nx), np.nan)
    for iy, vy in enumerate(vys):
        ys = yy[None] + vy * dt[:, None, None]
        y_lo = max(margin, int(math.ceil(margin - (vy * dt).min())))
        y_hi = min(ny - 1 - margin, int(math.floor(ny - 1 - margin - (vy * dt).max())))
        for ix, vx in enumerate(vxs):
            x_lo = max(margin, int(math.ceil(margin - (vx * dt).min())))
            x_hi = min(nx - 1 - margin, int(math.floor(nx - 1 - margin - (vx * dt).max())))
            if y_hi < y_lo or x_hi < x_lo:
                continue
            xs = xx[None] + vx * dt[:, None, None]
            cube = ndimage.map_coordinates(
                snr_frames,
                [frame_idx, np.broadcast_to(ys, (n, ny, nx)), xs],
                order=1,
                mode="nearest",
                prefilter=False,
            )
            sub = cube[:, y_lo : y_hi + 1, x_lo : x_hi + 1]
            coadd = _robust_coadd(sub, sigma_clip, local_noise)
            stack[iy, ix, y_lo : y_hi + 1, x_lo : x_hi + 1] = coadd

    valid = np.isfinite(stack)
    if not valid.any():
        raise ValueError("no valid pixels: velocity grid x baseline exceeds the image size")
    med, sig = 0.0, 1.0
    if renormalize:
        vals = stack[valid]
        med = float(np.median(vals))
        sig = float(1.4826 * np.median(np.abs(vals - med)))
        stack = (stack - med) / max(sig, 1e-12)

    filled = np.where(valid, stack, -np.inf)
    peak_by_v = filled.max(axis=(2, 3))
    iy, ix = np.unravel_index(int(np.argmax(peak_by_v)), peak_by_v.shape)
    best_map = filled[iy, ix]
    py, px = np.unravel_index(int(np.argmax(best_map)), best_map.shape)
    step_x = float(vxs[1] - vxs[0]) if vxs.size > 1 else 0.0
    step_y = float(vys[1] - vys[0]) if vys.size > 1 else 0.0
    vx_r, vy_r, x_r, y_r, raw_peak = _refine_peak(
        snr_frames, dt, float(vxs[ix]), float(vys[iy]), int(px), int(py), step_x, step_y,
        sigma_clip, refine_local_noise,
    )
    snr_refined = (raw_peak - med) / max(sig, 1e-12) if renormalize else raw_peak

    # candidate list: local maxima across all velocities, greedy spatial non-max suppression
    if nms_radius_pix is None:
        nms_radius_pix = 2.0 * FWHM_PER_SIGMA * psf_sigma_pix
    local_max = (filled == ndimage.maximum_filter(filled, size=(1, 1, 3, 3), mode="nearest")) & (filled >= candidate_floor)
    cvy, cvx, cy, cx = np.nonzero(local_max)
    order = np.argsort(-filled[cvy, cvx, cy, cx])
    cands: list[dict[str, float]] = []
    for k in order:
        x_k, y_k = float(cx[k]), float(cy[k])
        if any((c["x"] - x_k) ** 2 + (c["y"] - y_k) ** 2 < nms_radius_pix**2 for c in cands):
            continue
        cands.append(
            {
                "vx": float(vxs[cvx[k]]),
                "vy": float(vys[cvy[k]]),
                "x": x_k,
                "y": y_k,
                "snr_stacked": float(filled[cvy[k], cvx[k], cy[k], cx[k]]),
            }
        )
        if len(cands) >= top_k:
            break

    n_valid_pix = float(valid.sum()) / max(vxs.size * vys.size, 1)
    n_indep = vxs.size * vys.size * n_valid_pix / (4.0 * math.pi * psf_sigma_pix**2)
    return ShiftStackResult(
        vx=vx_r,
        vy=vy_r,
        vx_grid=float(vxs[ix]),
        vy_grid=float(vys[iy]),
        x=x_r,
        y=y_r,
        snr_stacked=float(best_map[py, px]),
        snr_refined=float(snr_refined),
        t_ref_hr=tref,
        candidates=cands,
        peak_snr_by_velocity=np.where(np.isfinite(peak_by_v), peak_by_v, np.nan),
        best_snr_map=np.where(valid[iy, ix], stack[iy, ix], np.nan),
        n_velocity_trials=int(vxs.size * vys.size),
        n_independent_trials_approx=float(n_indep),
        elapsed_s=time.perf_counter() - t0,
    )


# ---------------------------------------------------------------------------
# injection-recovery benchmark
# ---------------------------------------------------------------------------

DEFAULT_FIELDS: dict[str, float] = {
    # Deep (V < ~24.5) stellar densities used for the synthetic fields [stars/deg^2]. Order of
    # magnitude only: high-|b| ~ 2e4/deg^2; low-|b| disk ~ 1e6/deg^2 (Gaia G<20.5 alone gives
    # ~1e5-1e6/deg^2 at |b| < 5 deg). Replace with archive.query_gaia_stellar_density() values
    # scaled to survey depth for tile-specific predictions.
    "high_latitude_|b|>25": 2.0e4,
    "galactic_plane_|b|<10": 1.0e6,
}


def _match(cand: Mapping[str, float], sim: SyntheticStack, t_ref: float, dv: float, pos_tol: float, v_tol_steps: float) -> bool:
    xt, yt = sim.truth_position(t_ref)
    return (
        math.hypot(cand["x"] - xt, cand["y"] - yt) <= pos_tol
        and abs(cand["vx"] - float(sim.truth["vx_pix_hr"])) <= v_tol_steps * dv + 1e-9  # type: ignore[arg-type]
        and abs(cand["vy"] - float(sim.truth["vy_pix_hr"])) <= v_tol_steps * dv + 1e-9  # type: ignore[arg-type]
    )


def benchmark_completeness_vs_crowding(
    *,
    snr_values: Sequence[float] = (1.0, 1.5, 2.0, 2.5, 3.0, 4.0),
    fields: Mapping[str, float] | None = None,
    n_trials: int = 12,
    n_null_trials: int = 6,
    n_frames: int = 16,
    shape: tuple[int, int] = (48, 48),
    baseline_hr: float = 6.0,
    psf_sigma_pix: float = 1.5,
    pixel_scale_arcsec: float = 0.263,
    rate_arcsec_hr: float = 0.37,
    n_velocity_steps: int = 9,
    detection_threshold: float = 5.5,
    single_frame_m5: float = 22.5,
    sigma_clip: float | None = 3.5,
    seed: int = 20261208,
) -> dict[str, object]:
    """Reproducible injection-recovery benchmark: completeness vs single-frame SNR and crowding.

    For each field (stellar density) and single-frame SNR, ``n_trials`` cubes are simulated with
    a moving source at a random subpixel start and a random off-node velocity within the inner
    part of a ``n_velocity_steps`` x ``n_velocity_steps`` Nyquist grid centred on the predicted
    rate (``rate_arcsec_hr``, default 0.37"/hr ~ r=400 AU). Recovery = a candidate with
    SNR >= ``detection_threshold`` within 1.5 pix of the true position at the search t_ref whose
    coarse-grid velocity is within 1.5 grid steps of the truth on each axis (nearest or adjacent
    node: the truth is off-node and the velocity Cramer-Rao bound at stacked SNR ~8 is ~0.5
    step). Hits within 2 FWHM of the truth at any velocity count as ``detected_any_velocity``;
    hits elsewhere are false positives. ``n_null_trials`` source-free cubes per field estimate
    the false-alarm rate at the same threshold. Output is tagged synthetic benchmark simulation.
    """
    t_start = time.perf_counter()
    fields = dict(DEFAULT_FIELDS if fields is None else fields)
    ny, nx = shape
    fwhm_pix = FWHM_PER_SIGMA * psf_sigma_pix
    dv = max_velocity_grid_step(fwhm_pix, baseline_hr)
    rate_pix = rate_arcsec_hr / pixel_scale_arcsec
    # predicted direction: mostly along x (ecliptic-aligned image), slight tilt
    v_center = (rate_pix * math.cos(math.radians(20.0)), rate_pix * math.sin(math.radians(20.0)))
    half = (n_velocity_steps // 2) * dv
    vxg = v_center[0] + dv * np.arange(-(n_velocity_steps // 2), n_velocity_steps // 2 + 1)
    vyg = v_center[1] + dv * np.arange(-(n_velocity_steps // 2), n_velocity_steps // 2 + 1)
    times = np.linspace(0.0, baseline_hr, n_frames)
    assoc_radius = 2.0 * fwhm_pix  # hits this close to the true t_ref position are the source itself

    out_fields: dict[str, object] = {}
    for f_idx, (fname, density) in enumerate(fields.items()):
        f_seq = np.random.SeedSequence([seed, f_idx])
        rows = []
        for s_idx, snr in enumerate(snr_values):
            child = np.random.default_rng(np.random.SeedSequence([seed, f_idx, s_idx]))
            n_rec, n_any, rec_snrs, v_err, fp = 0, 0, [], [], 0
            for _ in range(n_trials):
                vx = v_center[0] + child.uniform(-0.6, 0.6) * half
                vy = v_center[1] + child.uniform(-0.6, 0.6) * half
                span = baseline_hr
                x0 = child.uniform(8.0, nx - 9.0 - max(vx * span, 0.0))
                y0 = child.uniform(8.0 - min(vy * span, 0.0), ny - 9.0 - max(vy * span, 0.0))
                sim = simulate_multi_epoch_stack(
                    n_frames=n_frames, ny=ny, nx=nx, times_hr=times, psf_sigma_pix=psf_sigma_pix,
                    pixel_scale_arcsec=pixel_scale_arcsec, star_density_per_sq_deg=density,
                    single_frame_m5=single_frame_m5, snr_single_frame=snr, x0=x0, y0=y0,
                    vx_pix_hr=vx, vy_pix_hr=vy, seed=child,
                )
                res = shift_and_stack_search(
                    sim.frames, sim.times_hr, vxg, vyg, psf_sigma_pix, sigma_clip, variance=sim.variance,
                )
                hits = [c for c in res.candidates if c["snr_stacked"] >= detection_threshold]
                xt, yt = sim.truth_position(res.t_ref_hr)
                near = [c for c in hits if math.hypot(c["x"] - xt, c["y"] - yt) <= assoc_radius]
                matched = [c for c in near if _match(c, sim, res.t_ref_hr, dv, 1.5, 1.5)]
                if matched:
                    n_rec += 1
                    best = max(matched, key=lambda c: c["snr_stacked"])
                    rec_snrs.append(best["snr_stacked"])
                    v_err.append(max(abs(res.vx - vx), abs(res.vy - vy)) / dv)
                n_any += bool(near)
                fp += len(hits) - len(near)
            rows.append(
                {
                    "snr_single_frame": float(snr),
                    "v_mag_equivalent": round(mag_from_single_frame_snr(snr, single_frame_m5), 3),
                    "ideal_snr_stacked": float(snr * math.sqrt(n_frames)),
                    "n_trials": n_trials,
                    "n_recovered": n_rec,
                    "recovery_fraction": n_rec / n_trials if n_trials else float("nan"),
                    "detected_any_velocity_fraction": n_any / n_trials if n_trials else float("nan"),
                    "median_snr_stacked_recovered": float(np.median(rec_snrs)) if rec_snrs else float("nan"),
                    "median_refined_velocity_error_steps": float(np.median(v_err)) if v_err else float("nan"),
                    "false_positives_per_cube": fp / n_trials if n_trials else float("nan"),
                }
            )
        null_rng = np.random.default_rng(f_seq.spawn(1)[0])
        peaks, n_fa = [], 0
        for _ in range(n_null_trials):
            sim = simulate_multi_epoch_stack(
                n_frames=n_frames, ny=ny, nx=nx, times_hr=times, psf_sigma_pix=psf_sigma_pix,
                pixel_scale_arcsec=pixel_scale_arcsec, star_density_per_sq_deg=density,
                single_frame_m5=single_frame_m5, snr_single_frame=None, seed=null_rng,
            )
            res = shift_and_stack_search(sim.frames, sim.times_hr, vxg, vyg, psf_sigma_pix, sigma_clip, variance=sim.variance)
            peaks.append(res.snr_stacked)
            n_fa += int(res.snr_stacked >= detection_threshold)
        out_fields[fname] = {
            "star_density_per_sq_deg": density,
            "expected_stars_per_patch": density * ny * nx * (pixel_scale_arcsec / 3600.0) ** 2,
            "results": rows,
            "null": {
                "n_trials": n_null_trials,
                "false_alarm_cube_fraction": n_fa / n_null_trials if n_null_trials else float("nan"),
                "median_peak_snr": float(np.median(peaks)) if peaks else float("nan"),
                "max_peak_snr": float(np.max(peaks)) if peaks else float("nan"),
            },
        }
    return {
        "tag": SYNTHETIC_TAG,
        "config": {
            "n_frames": n_frames,
            "shape": shape,
            "baseline_hr": baseline_hr,
            "psf_fwhm_pix": fwhm_pix,
            "pixel_scale_arcsec": pixel_scale_arcsec,
            "rate_arcsec_hr": rate_arcsec_hr,
            "velocity_step_pix_hr": dv,
            "velocity_grid_shape": (n_velocity_steps, n_velocity_steps),
            "detection_threshold": detection_threshold,
            "single_frame_m5": single_frame_m5,
            "sigma_clip": sigma_clip,
            "seed": seed,
            "recovery_criterion": "candidate SNR>=threshold, <=1.5 pix of t_ref position, coarse velocity <=1.5 grid steps per axis",
        },
        "fields": out_fields,
        "elapsed_s": time.perf_counter() - t_start,
    }


if __name__ == "__main__":
    import json

    print(f"parallactic rate r=400 AU opposition: {parallactic_velocity_arcsec_per_hr(400.0):.4f} arcsec/hr")
    bench = benchmark_completeness_vs_crowding()
    print(json.dumps(bench, indent=2, default=float))
