"""Classical baseline arm of the stack-vs-cv benchmark: static-sky subtraction, per-frame PSF
matched filter, shift-and-stack over bound heliocentric trial orbits.

No learned components. Heavy loops run on torch tensors with a ``device`` argument (default
"cpu"), so they can move to a GPU later without code changes.

Pipeline (``ShiftStackDetector.detect``):
  1. ``subtract_static``: per-frame mesh sky, leave-one-night-out median template (PSF-matched by a
     Gaussian when the frame's seeing is worse), honest variance, masks around bright or badly
     subtracted static sources and cosmic rays (``var = inf``).
  2. ``matched_filter``: psi_t = (d_t / var_t) (x) P_t, phi_t = (1 / var_t) (x) P_t^2, so that along any
     track sum(psi) / sqrt(sum(phi)) is the signal-to-noise of the optimal point-source flux estimate.
  3. ``TrackModel`` / ``trial_grid``: exact tangent-plane motion of a linearly moving barycentric
     body seen from the moving observer, parametrised by gamma = 1 / distance and proper motion
     (a_e, a_n); a grid whose worst-case mismatch at the window ends is ``tol_fwhm`` FWHM.
  4. integer-pixel shift-and-stack of psi/phi for every trial (per-night partial sums memoised),
     max-projected over trials at the reference epoch, local maxima kept.
  5. refinement of each peak with sub-pixel (bilinear) sampling of psi/phi on the exact model,
     outlier-clipped stack statistic, per-night flux consistency and stamp-shape cuts.
"""
from __future__ import annotations

import math
import time
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

from . import stackbench as sb
from .linker import (DAYS_PER_YR, GM_BARY, observer_barycentric_au, radec_to_vec,
                     tangent_basis_vec)

ARCSEC_PER_RAD = sb.ARCSEC_PER_RAD


# --------------------------------------------------------------------------------------------
# Small torch helpers
# --------------------------------------------------------------------------------------------

def _t(a, device) -> torch.Tensor:
    return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float32, device=device)


def _psf_kernel(fwhm_pix: float, half: int | None = None) -> np.ndarray:
    """Unit-sum Moffat kernel on the same support the contract's injector uses."""
    half = int(np.ceil(4 * fwhm_pix)) + 1 if half is None else half
    return sb.moffat_stamp(0.0, 0.0, fwhm_pix, half)


def _fft_correlate(imgs: torch.Tensor, kernels: torch.Tensor) -> torch.Tensor:
    """Same-size correlation of each image (n, H, W) with its own odd square kernel (n, k, k).

    Zero padding outside the image (pixels beyond the edge carry no information)."""
    n, H, W = imgs.shape
    k = kernels.shape[-1]
    h = k // 2
    Hp, Wp = H + k - 1, W + k - 1
    fi = torch.fft.rfft2(imgs, s=(Hp, Wp))
    # correlation = convolution with the flipped kernel; kernels here are symmetric anyway
    fk = torch.fft.rfft2(torch.flip(kernels, (-2, -1)), s=(Hp, Wp))
    out = torch.fft.irfft2(fi * fk, s=(Hp, Wp))
    return out[:, h:h + H, h:h + W]


def _gauss_kernel(sigma_pix: float) -> np.ndarray:
    half = max(1, int(np.ceil(4 * sigma_pix)))
    x = np.arange(-half, half + 1)
    g = np.exp(-0.5 * (x / max(sigma_pix, 1e-6)) ** 2)
    g /= g.sum()
    return np.outer(g, g)


def _dilate(mask: torch.Tensor, radius: int) -> torch.Tensor:
    """Binary dilation of (n, H, W) or (H, W) boolean masks with a square of half-width ``radius``."""
    if radius <= 0:
        return mask
    m = mask.float()
    squeeze = m.dim() == 2
    if squeeze:
        m = m[None]
    m = F.max_pool2d(m[:, None], 2 * radius + 1, stride=1, padding=radius)[:, 0]
    m = m > 0
    return m[0] if squeeze else m


# --------------------------------------------------------------------------------------------
# 1. Static-sky subtraction
# --------------------------------------------------------------------------------------------

def _mesh_sky(img: torch.Tensor, w: torch.Tensor, cell: int) -> torch.Tensor:
    """Sigma-clipped median sky on a coarse mesh, bilinearly interpolated back (H, W)."""
    H, W = img.shape
    ny, nx = max(1, H // cell), max(1, W // cell)
    ch, cw = H // ny, W // nx
    x = torch.where(w > 0, img, torch.full_like(img, float("nan")))[:ny * ch, :nx * cw]
    blocks = x.reshape(ny, ch, nx, cw).permute(0, 2, 1, 3).reshape(ny, nx, ch * cw)
    med = torch.nanmedian(blocks, dim=-1).values
    for _ in range(2):
        mad = torch.nanmedian((blocks - med[..., None]).abs(), dim=-1).values * 1.4826
        clipped = torch.where((blocks - med[..., None]).abs() <= 3 * mad[..., None] + 1e-12, blocks,
                              torch.full_like(blocks, float("nan")))
        med = torch.nanmedian(clipped, dim=-1).values
    med = torch.nan_to_num(med, nan=float(torch.nanmedian(med)) if torch.isfinite(med).any() else 0.0)
    if ny == 1 and nx == 1:
        return med.expand(H, W).clone()
    return F.interpolate(med[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]


@dataclass
class SubtractionReport:
    masked_frac_bright: float = 0.0
    masked_frac_static_residual: float = 0.0
    masked_frac_cosmic: float = 0.0
    var_rescale: list = field(default_factory=list)
    eps_residual: float = 0.0
    seconds: float = 0.0


def subtract_static(cube: sb.Cube, *, device: str = "cpu", sky_cell: int = 64, bright_nsigma: float = 25.0,
                    residual_eps: float = 0.05, static_nsigma: float = 5.0, static_night_frac: float = 0.3,
                    cosmic_nsigma: float = 5.0, report: SubtractionReport | None = None) -> sb.Cube:
    """Remove sky, stars and galaxies; keep variance honest; mask what cannot be trusted.

    For every frame: subtract a mesh sky, then a template built as the median, over all *other*
    nights, of the per-night median images (so a mover never subtracts its own night; it only
    loses flux where its other-night positions overlap its current one, see the self-subtraction
    measurement in the tests/report). When the frame's seeing is worse than the template's, the
    template is blurred by the Gaussian that matches the two (assumes near-Gaussian cores); when
    it is better, the residual is absorbed by the variance term below.

    Returned variance: frame variance + template variance + (residual_eps * template)^2, then
    rescaled per frame so the robust scatter of the normalised residuals is 1. Pixels set to
    ``inf``: near static sources brighter than ``bright_nsigma`` per-frame sigma per pixel
    (dilated by 1.5 FWHM + a brightness-dependent halo), static positions whose per-night
    PSF-filtered residual exceeds ``static_nsigma`` on at least ``static_night_frac`` of nights,
    and sharp single-frame cosmic-ray hits (plus their 8 neighbours).
    """
    t0 = time.perf_counter()
    rep = report if report is not None else SubtractionReport()
    n, H, W = cube.data.shape
    nights = cube.nights()
    uniq = np.unique(nights)
    fwhm_pix = cube.fwhm_arcsec / cube.pixscale_arcsec

    data = _t(cube.data, device)
    var = _t(cube.var, device)
    finite = torch.isfinite(var) & torch.isfinite(data) & (var > 0)
    w = torch.where(finite, 1.0 / torch.where(finite, var, torch.ones_like(var)), torch.zeros_like(var))
    data = torch.where(finite, data, torch.zeros_like(data))

    # per-frame mesh sky
    for i in range(n):
        data[i] -= _mesh_sky(data[i], w[i], min(sky_cell, H, W))
        data[i] = torch.where(finite[i], data[i], torch.zeros_like(data[i]))

    # per-night medians (nan where no frame of the night covers the pixel)
    nan = torch.full((H, W), float("nan"), device=device)
    night_med = torch.empty((len(uniq), H, W), device=device)
    night_nfr = torch.empty((len(uniq), H, W), device=device)
    night_fwhm = np.empty(len(uniq))
    for k, nt in enumerate(uniq):
        idx = np.flatnonzero(nights == nt)
        x = torch.where(finite[idx], data[idx], nan)
        night_med[k] = torch.nanmedian(x, dim=0).values
        night_nfr[k] = finite[idx].sum(0).float()
        night_fwhm[k] = float(np.median(fwhm_pix[idx]))
    sig_med = float(torch.sqrt(torch.median(var[finite]))) if finite.any() else 1.0
    var_mean_pix = torch.where(finite, var, torch.zeros_like(var)).sum(0) / finite.sum(0).clamp(min=1)

    # all-night template, for the bright-source mask and the residual-variance term
    tmpl_all = torch.nanmedian(night_med, dim=0).values
    tmpl_all = torch.nan_to_num(tmpl_all, nan=0.0)
    bright = tmpl_all > bright_nsigma * sig_med
    r0 = int(np.ceil(1.5 * np.median(fwhm_pix)))
    mask_bright = _dilate(bright, r0)
    very = tmpl_all > 20 * bright_nsigma * sig_med  # halos and bleed wings of the brightest stars
    mask_bright |= _dilate(very, 4 * r0)

    out = torch.empty_like(data)
    out_var = torch.empty_like(var)
    eye = np.ones(len(uniq), bool)
    for k, nt in enumerate(uniq):
        others = eye.copy()
        others[k] = False
        if others.sum() == 0:
            tmpl = torch.zeros((H, W), device=device)
            tvar = torch.zeros((H, W), device=device)
            t_fwhm = float(night_fwhm[k])
        else:
            om = night_med[torch.as_tensor(others, device=device)]
            tmpl = torch.nan_to_num(torch.nanmedian(om, dim=0).values, nan=0.0)
            nfr = night_nfr[torch.as_tensor(others, device=device)].sum(0).clamp(min=1)
            tvar = (math.pi / 2) ** 2 * var_mean_pix / nfr  # median of medians efficiency
            t_fwhm = float(np.median(night_fwhm[others]))
        idx = np.flatnonzero(nights == nt)
        for i in idx:
            ti, tv = tmpl, tvar
            if fwhm_pix[i] > t_fwhm * 1.02:
                s = math.sqrt(max(fwhm_pix[i] ** 2 - t_fwhm ** 2, 1e-6)) / 2.3548
                g = _t(_gauss_kernel(s), device)
                ti = _fft_correlate(tmpl[None], g[None])[0]
                tv = tvar * float((g ** 2).sum())
            out[i] = data[i] - ti
            out_var[i] = var[i] + tv + (residual_eps * tmpl_all.clamp(min=0)) ** 2

    # cosmic rays: sharp single-frame positive outliers
    z = out * torch.rsqrt(torch.where(finite, out_var, torch.ones_like(out_var)))
    z = torch.where(finite, z, torch.zeros_like(z))
    nb = F.avg_pool2d(F.pad(z[:, None], (1, 1, 1, 1), mode="replicate"), 3, stride=1)[:, 0]
    nb = (nb * 9 - z) / 8
    cosmic = (z > cosmic_nsigma) & ((z - nb) > 0.5 * z)
    mask_cosmic = _dilate(cosmic, 1)

    # static residuals: per-night PSF-filtered S/N at fixed sky position
    stat_count = torch.zeros((H, W), device=device)
    for k, nt in enumerate(uniq):
        idx = np.flatnonzero(nights == nt)
        wi = torch.where(finite[idx] & ~mask_cosmic[idx], 1.0 / out_var[idx], torch.zeros_like(out_var[idx]))
        kern = _t(_psf_kernel(night_fwhm[k]), device)[None]
        num = _fft_correlate((out[idx] * wi).sum(0, keepdim=True), kern)[0]
        den = _fft_correlate(wi.sum(0, keepdim=True), kern ** 2)[0]
        snr = num / torch.sqrt(den.clamp(min=1e-30))
        stat_count += (snr.abs() > static_nsigma).float()
    need = max(2, int(np.ceil(static_night_frac * len(uniq))))
    mask_static = _dilate(stat_count >= need, r0) if len(uniq) >= 3 else torch.zeros_like(mask_bright)

    bad = (~finite) | mask_cosmic | mask_bright[None] | mask_static[None]
    # per-frame variance rescale from the robust scatter of the normalised residuals
    for i in range(n):
        good = ~bad[i]
        if good.sum() > 100:
            zi = (out[i] * torch.rsqrt(out_var[i]))[good]
            s = float(1.4826 * torch.median((zi - torch.median(zi)).abs()))
            s = max(s, 0.5)
            out_var[i] *= s * s
            rep.var_rescale.append(s)
        else:
            rep.var_rescale.append(float("nan"))
    out = torch.where(bad, torch.zeros_like(out), out)
    out_var = torch.where(bad, torch.full_like(out_var, float("inf")), out_var)

    rep.masked_frac_bright = float(mask_bright.float().mean())
    rep.masked_frac_static_residual = float(mask_static.float().mean())
    rep.masked_frac_cosmic = float(mask_cosmic.float().mean())
    rep.eps_residual = residual_eps
    rep.seconds = time.perf_counter() - t0
    return sb.Cube(out.cpu().numpy(), out_var.cpu().numpy(), cube.mjd, cube.fwhm_arcsec, cube.exposure_id,
                   cube.ra0, cube.dec0, cube.pixscale_arcsec, cube.band, cube.site)


# --------------------------------------------------------------------------------------------
# 2. Matched filter
# --------------------------------------------------------------------------------------------

def matched_filter(cube: sb.Cube, *, device: str = "cpu", as_numpy: bool = True):
    """Per-frame point-source matched filter: ``psi = (d / var) (x) P``, ``phi = (1 / var) (x) P^2``.

    P is the unit-flux Moffat (beta = 3) at the frame's FWHM. Along a track, ``sum(psi) / sum(phi)``
    is the optimal flux estimate and ``sum(psi) / sqrt(sum(phi))`` its signal-to-noise. Assumes the
    cube is already static-subtracted (``subtract_static``). Returns float32 arrays (n, ny, nx).
    """
    psi, phi = _matched_filter_t(cube, device)
    if as_numpy:
        return psi.cpu().numpy(), phi.cpu().numpy()
    return psi, phi


def _matched_filter_t(cube: sb.Cube, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    n, H, W = cube.data.shape
    fwhm_pix = cube.fwhm_arcsec / cube.pixscale_arcsec
    half = int(np.ceil(4 * fwhm_pix.max())) + 1
    psi = torch.empty((n, H, W), dtype=torch.float32, device=device)
    phi = torch.empty((n, H, W), dtype=torch.float32, device=device)
    chunk = max(1, int(2e8 // (4 * (H + 2 * half) * (W + 2 * half) * 6)))
    for s in range(0, n, chunk):
        sl = slice(s, min(n, s + chunk))
        v = _t(cube.var[sl], device)
        d = _t(cube.data[sl], device)
        ok = torch.isfinite(v) & torch.isfinite(d) & (v > 0)
        wgt = torch.where(ok, 1.0 / torch.where(ok, v, torch.ones_like(v)), torch.zeros_like(v))
        d = torch.where(ok, d, torch.zeros_like(d))
        ker = torch.stack([_t(_psf_kernel(f, half), device) for f in fwhm_pix[sl]])
        psi[sl] = _fft_correlate(d * wgt, ker)
        phi[sl] = _fft_correlate(wgt, ker * ker).clamp(min=0)
    return psi, phi


# --------------------------------------------------------------------------------------------
# 3. Trajectory model and trial grid
# --------------------------------------------------------------------------------------------

class TrackModel:
    """Exact tangent-plane track of a body moving linearly in barycentric space.

    With the cube's gnomonic basis (n, east, north) and reference epoch ``t_ref`` (window mid):
        xi(t)  = (xi0  + a_e dt - gamma dO_e(t)) / (1 - gamma dO_n(t))
        eta(t) = (eta0 + a_n dt - gamma dO_y(t)) / (1 - gamma dO_n(t))
    where dO = O(t) - O(t_ref) is the observer's barycentric displacement in that basis (AU),
    gamma = 1 / (line-of-sight distance at t_ref) in 1/AU and (a_e, a_n) = V_perp / distance in
    rad/yr. Neglected: the radial-velocity term (V_n / rho) dt in the denominator, orbital
    curvature and light-time variation over the window; ``tests/test_stackbaseline.py`` bounds the
    total model error against ``stackbench.ephemeris`` for random bound orbits.
    """

    def __init__(self, cube: sb.Cube):
        self.mjd = cube.mjd.copy()
        self.t_ref = 0.5 * (cube.mjd[0] + cube.mjd[-1])
        self.dt = (cube.mjd - self.t_ref) / DAYS_PER_YR
        self.basis = tangent_basis_vec(radec_to_vec(cube.ra0, cube.dec0))
        obs = observer_barycentric_au(cube.mjd, cube.site)
        self.o_ref = observer_barycentric_au(np.array([self.t_ref]), cube.site)[0]
        d = (obs - self.o_ref) @ self.basis.T
        self.dOn, self.dOe, self.dOy = d[:, 0], d[:, 1], d[:, 2]
        self.scale = ARCSEC_PER_RAD / cube.pixscale_arcsec  # pixels per radian
        ny, nx = cube.shape
        self.cx, self.cy = (nx - 1) / 2.0, (ny - 1) / 2.0

    def xy(self, x0, y0, a_e, a_n, gamma) -> tuple[np.ndarray, np.ndarray]:
        """Pixel positions at every frame; parameters broadcast, output has a trailing frame axis."""
        x0, y0, a_e, a_n, gamma = (np.asarray(v, float)[..., None] for v in (x0, y0, a_e, a_n, gamma))
        den = 1.0 - gamma * self.dOn
        xi = ((x0 - self.cx) / self.scale + a_e * self.dt - gamma * self.dOe) / den
        eta = ((y0 - self.cy) / self.scale + a_n * self.dt - gamma * self.dOy) / den
        return self.cx + xi * self.scale, self.cy + eta * self.scale

    def fit_linear(self, x, y, gamma) -> tuple[float, float, float, float]:
        """Least-squares (x0, y0, a_e, a_n) reproducing positions (x, y) at fixed gamma (linear in
        the parameters after multiplying through by the denominator)."""
        den = 1.0 - gamma * self.dOn
        ok = np.isfinite(x) & np.isfinite(y)
        A = np.column_stack([np.ones(ok.sum()), self.dt[ok]])
        bx = (x[ok] - self.cx) / self.scale * den[ok] + gamma * self.dOe[ok]
        by = (y[ok] - self.cy) / self.scale * den[ok] + gamma * self.dOy[ok]
        cxs, *_ = np.linalg.lstsq(A, bx, rcond=None)
        cys, *_ = np.linalg.lstsq(A, by, rcond=None)
        return (self.cx + cxs[0] * self.scale, self.cy + cys[0] * self.scale, cxs[1], cys[1])

    def r_au(self, x0, y0, gamma) -> np.ndarray:
        """Barycentric distance at t_ref of a body at reference pixel (x0, y0) and gamma."""
        xi, eta = (np.asarray(x0, float) - self.cx) / self.scale, (np.asarray(y0, float) - self.cy) / self.scale
        rho = 1.0 / np.asarray(gamma, float)
        Y = rho[..., None] * (self.basis[0] + xi[..., None] * self.basis[1] + eta[..., None] * self.basis[2])
        return np.linalg.norm(Y + self.o_ref, axis=-1)

    def parallax_nonlinearity_au(self) -> tuple[float, float]:
        """Max over epochs of |dO_perp - best linear fit| (AU) and the linear-fit rate (AU/yr)."""
        A = np.column_stack([np.ones_like(self.dt), self.dt])
        res, rate = [], []
        for comp in (self.dOe, self.dOy):
            c, *_ = np.linalg.lstsq(A, comp, rcond=None)
            res.append(comp - A @ c)
            rate.append(c[1])
        return float(np.max(np.hypot(*res))) if len(self.dt) > 2 else 0.0, float(np.hypot(*rate))


def bound_proper_motion_rad_yr(rho_au: float) -> float:
    """Largest |V_perp| / rho for a bound body at line-of-sight distance rho (barycentric r >= rho - 1)."""
    r = max(rho_au - 1.0, 1.0)
    return math.sqrt(2.0 * GM_BARY / r) / rho_au


@dataclass
class TrialGrid:
    gamma: np.ndarray   # (K,) 1/AU
    a_e: np.ndarray     # (K,) rad/yr
    a_n: np.ndarray     # (K,) rad/yr
    d_gamma: float
    d_a: float
    tol_arcsec: float
    n_gamma: int

    def __len__(self) -> int:
        return len(self.gamma)


def trial_grid(model: TrackModel, spec: sb.SearchSpec, fwhm_arcsec: float, *, tol_fwhm: float = 0.5,
               gamma_share: float = 0.4) -> TrialGrid:
    """Trials covering every bound orbit with r in [r_min, r_max] seen over the cube's window.

    Worst-case mismatch between a true track and the nearest trial (after the best reference
    position) is at most ``tol_fwhm * fwhm`` at the window ends: ``gamma_share`` of it from the
    distance step acting on the non-linear part of the parallax, the rest from the half-diagonal of
    the square proper-motion lattice times the half-window. Proper motion covers the disk of the
    bound speed at the near edge of each distance cell, plus the lattice half-diagonal and the
    shift of the best-fitting proper motion caused by snapping gamma.
    """
    tol = tol_fwhm * fwhm_arcsec / ARCSEC_PER_RAD
    T = float(np.max(np.abs(model.dt))) if len(model.dt) > 1 else 1e-6
    nl, rate = model.parallax_nonlinearity_au()
    g_lo, g_hi = 1.0 / (spec.r_max_au + 1.0), 1.0 / max(spec.r_min_au - 1.0, 1.5)
    dg_max = 2 * gamma_share * tol / nl if nl > 0 else np.inf
    n_g = max(1, int(np.ceil((g_hi - g_lo) / dg_max)))
    dg = (g_hi - g_lo) / n_g
    gam_c = g_lo + (np.arange(n_g) + 0.5) * dg
    da = 2 * (1 - gamma_share) * tol / (math.sqrt(2) * T)
    G, AE, AN = [], [], []
    for g in gam_c:
        vb = bound_proper_motion_rad_yr(1.0 / (g + dg / 2)) + da / math.sqrt(2) + 0.5 * dg * rate
        m = int(np.ceil(vb / da))
        i = np.arange(-m, m + 1) * da
        ae, an = np.meshgrid(i, i, indexing="ij")
        keep = np.hypot(ae, an) <= vb
        G.append(np.full(keep.sum(), g))
        AE.append(ae[keep])
        AN.append(an[keep])
    return TrialGrid(np.concatenate(G), np.concatenate(AE), np.concatenate(AN), dg, da,
                     tol * ARCSEC_PER_RAD, n_g)


# --------------------------------------------------------------------------------------------
# 4. Shift-and-stack engine
# --------------------------------------------------------------------------------------------

def _add_shifted(dst: torch.Tensor, src: torch.Tensor, oy: int, ox: int) -> None:
    """dst[..., oy + i, ox + j] += src[..., i, j] where both are in bounds."""
    Hd, Wd = dst.shape[-2:]
    Hs, Ws = src.shape[-2:]
    y0, x0 = max(oy, 0), max(ox, 0)
    y1, x1 = min(oy + Hs, Hd), min(ox + Ws, Wd)
    if y0 >= y1 or x0 >= x1:
        return
    dst[..., y0:y1, x0:x1] += src[..., y0 - oy:y1 - oy, x0 - ox:x1 - ox]


class _NightCache:
    """Memoised per-night partial sums keyed by the night's within-night integer shift pattern."""

    def __init__(self, pp: torch.Tensor, night_frames: list[np.ndarray], max_bytes: float):
        self.pp, self.night_frames, self.max_bytes = pp, night_frames, max_bytes
        self.store: OrderedDict = OrderedDict()
        self.bytes = 0
        self.hits = self.misses = 0

    def get(self, j: int, rel: np.ndarray) -> tuple[torch.Tensor, int]:
        key = (j, rel.tobytes())
        if key in self.store:
            self.store.move_to_end(key)
            self.hits += 1
            return self.store[key]
        self.misses += 1
        idx = self.night_frames[j]
        if len(idx) == 1 or not rel.any():
            img = self.pp[idx].sum(0) if len(idx) > 1 else self.pp[idx[0]]
            val = (img, 0)
        else:
            R = int(np.abs(rel).max())
            H, W = self.pp.shape[-2:]
            img = torch.zeros((2, H + 2 * R, W + 2 * R), dtype=self.pp.dtype, device=self.pp.device)
            for t, (ry, rx) in zip(idx, rel):
                _add_shifted(img, self.pp[t], R - int(ry), R - int(rx))
            val = (img, R)
        nb = val[0].numel() * 4
        if nb <= self.max_bytes:
            self.store[key] = val
            self.bytes += nb
            while self.bytes > self.max_bytes and self.store:
                _, (old, _) = self.store.popitem(last=False)
                self.bytes -= old.numel() * 4
        return val


def _stack_search(pp: torch.Tensor, nights: np.ndarray, sx: np.ndarray, sy: np.ndarray, margin: int,
                  min_phi: float, cache_bytes: float, progress=None) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Max over trials of the stack S/N at every reference position.

    ``pp`` is (n, 2, H, W) holding psi and phi; ``sx, sy`` (K, n) integer shifts (frame position
    minus reference position). Returns best S/N and best-trial maps of shape (H + 2M, W + 2M).
    """
    n, _, H, W = pp.shape
    M = margin
    uniq = np.unique(nights)
    night_frames = [np.flatnonzero(nights == u) for u in uniq]
    ref = [nf[len(nf) // 2] for nf in night_frames]
    cache = _NightCache(pp, night_frames, cache_bytes)
    best = torch.full((H + 2 * M, W + 2 * M), -np.inf, device=pp.device)
    best_k = torch.full((H + 2 * M, W + 2 * M), -1, dtype=torch.int32, device=pp.device)
    canvas = torch.zeros((2, H + 2 * M, W + 2 * M), device=pp.device)
    for k in range(sx.shape[0]):
        canvas.zero_()
        for j, nf in enumerate(night_frames):
            r = ref[j]
            rel = np.stack([sy[k, nf] - sy[k, r], sx[k, nf] - sx[k, r]], axis=1)
            img, R = cache.get(j, rel)
            _add_shifted(canvas, img, M - int(sy[k, r]) - R, M - int(sx[k, r]) - R)
        snr = canvas[0] * torch.rsqrt(canvas[1].clamp(min=min_phi))
        snr = torch.where(canvas[1] >= min_phi, snr, torch.full_like(snr, -np.inf))
        upd = snr > best
        best = torch.where(upd, snr, best)
        best_k = torch.where(upd, torch.full_like(best_k, k), best_k)
        if progress is not None and (k + 1) % 2000 == 0:
            progress(k + 1)
    return best, best_k, {"cache_hits": cache.hits, "cache_misses": cache.misses}


# --------------------------------------------------------------------------------------------
# 5. Refinement on the exact model
# --------------------------------------------------------------------------------------------

def _sample(maps_flat: torch.Tensor, H: int, W: int, x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Bilinear sample of psi/phi (2, n*H*W flattened per frame) at positions (..., n)."""
    n = x.shape[-1]
    x0 = torch.floor(x)
    y0 = torch.floor(y)
    fx, fy = x - x0, y - y0
    x0, y0 = x0.long(), y0.long()
    frame = torch.arange(n, device=x.device) * (H * W)
    psi = torch.zeros_like(x)
    phi = torch.zeros_like(x)
    for dy, dx, wgt in ((0, 0, (1 - fx) * (1 - fy)), (0, 1, fx * (1 - fy)), (1, 0, (1 - fx) * fy), (1, 1, fx * fy)):
        xx, yy = x0 + dx, y0 + dy
        ok = (xx >= 0) & (xx < W) & (yy >= 0) & (yy < H)
        idx = torch.where(ok, frame + yy.clamp(0, H - 1) * W + xx.clamp(0, W - 1), torch.zeros_like(xx))
        wv = torch.where(ok, wgt, torch.zeros_like(wgt))
        psi += wv * maps_flat[0][idx]
        phi += wv * maps_flat[1][idx]
    return psi, phi


class _Evaluator:
    def __init__(self, model: TrackModel, pp: torch.Tensor):
        self.m = model
        n, _, self.H, self.W = pp.shape
        self.flat = pp.permute(1, 0, 2, 3).reshape(2, -1)
        dev = pp.device
        self.dt = torch.as_tensor(model.dt, dtype=torch.float64, device=dev)
        self.dOn = torch.as_tensor(model.dOn, dtype=torch.float64, device=dev)
        self.dOe = torch.as_tensor(model.dOe, dtype=torch.float64, device=dev)
        self.dOy = torch.as_tensor(model.dOy, dtype=torch.float64, device=dev)

    def xy(self, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """p (..., 5) = x0, y0, a_e, a_n, gamma (float64) -> pixel positions (..., n)."""
        m = self.m
        g = p[..., 4:5]
        den = 1.0 - g * self.dOn
        xi = ((p[..., 0:1] - m.cx) / m.scale + p[..., 2:3] * self.dt - g * self.dOe) / den
        eta = ((p[..., 1:2] - m.cy) / m.scale + p[..., 3:4] * self.dt - g * self.dOy) / den
        return m.cx + xi * m.scale, m.cy + eta * m.scale

    def per_frame(self, p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x, y = self.xy(p)
        return _sample(self.flat, self.H, self.W, x.float(), y.float())

    def snr(self, p: torch.Tensor, min_phi: float) -> torch.Tensor:
        psi, phi = self.per_frame(p)
        S, Fh = psi.sum(-1), phi.sum(-1)
        return torch.where(Fh >= min_phi, S * torch.rsqrt(Fh.clamp(min=1e-30)), torch.full_like(S, -np.inf))


def _refine(ev: _Evaluator, p0: np.ndarray, steps: np.ndarray, min_phi: float, n_levels: int = 4,
            max_iter: int = 4, batch: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised coordinate pattern search maximising S/N over (x0, y0, a_e, a_n, gamma)."""
    dev = ev.flat.device
    out_p = np.empty_like(p0)
    out_s = np.empty(len(p0))
    for s in range(0, len(p0), batch):
        p = torch.as_tensor(p0[s:s + batch], dtype=torch.float64, device=dev)
        cur = ev.snr(p, min_phi)
        h = torch.as_tensor(steps, dtype=torch.float64, device=dev)
        for _ in range(n_levels):
            for _ in range(max_iter):
                delta = torch.cat([torch.diag(h), -torch.diag(h)])  # (10, 5)
                trial = p[:, None, :] + delta[None]
                sc = ev.snr(trial, min_phi)
                b = sc.argmax(1)
                bs = sc.gather(1, b[:, None])[:, 0]
                better = bs > cur + 1e-6
                if not better.any():
                    break
                p = torch.where(better[:, None], trial[torch.arange(len(p)), b], p)
                cur = torch.where(better, bs, cur)
            h = h / 2
        out_p[s:s + batch] = p.cpu().numpy()
        out_s[s:s + batch] = cur.cpu().numpy()
    return out_p, out_s


# --------------------------------------------------------------------------------------------
# Detector
# --------------------------------------------------------------------------------------------

@dataclass
class ShiftStackDetector:
    """Classical shift-and-stack over bound heliocentric trial orbits (``Detector`` protocol).

    ``detect`` returns every deduplicated local maximum whose refined, outlier-clipped stack S/N
    exceeds ``floor`` and that passes the per-night consistency and stamp-shape cuts (counts of
    what each cut removed are kept in ``last_diagnostics``). ``score`` is that S/N.
    """

    name: str = "shift_stack"
    device: str = "cpu"
    subtract: bool = True
    tol_fwhm: float = 0.5
    gamma_share: float = 0.4
    floor: float = 5.0
    max_peaks: int = 4000
    nms_radius_fwhm: float = 1.5
    min_coverage: float = 0.2          # minimum sum(phi) as a fraction of full-coverage sum(phi)
    margin_frac: float = 0.5           # reference grid extends this fraction of the max displacement
    max_margin_pix: int = 400
    clip_sigma: float = 4.0
    night_chi2_p: float = 1e-6         # per-night flux consistency cut (p-value), needs >= 3 nights
    shape_max: float = 0.8             # stamp-shape cut on the stacked profile at 1 FWHM offset
    cache_bytes: float = 2e9
    max_trials: int | None = None      # refuse (ValueError) grids larger than this
    verbose: bool = False
    last_diagnostics: dict = field(default_factory=dict, repr=False)

    # ---- public pieces -------------------------------------------------------------------
    def prepare(self, cube: sb.Cube) -> sb.Cube:
        return subtract_static(cube, device=self.device) if self.subtract else cube

    def grid(self, cube: sb.Cube, spec: sb.SearchSpec) -> tuple[TrackModel, TrialGrid]:
        model = TrackModel(cube)
        return model, trial_grid(model, spec, float(np.median(cube.fwhm_arcsec)), tol_fwhm=self.tol_fwhm,
                                 gamma_share=self.gamma_share)

    # ---- main entry ----------------------------------------------------------------------
    def detect(self, cube: sb.Cube, spec: sb.SearchSpec) -> list[sb.Candidate]:
        t_start = time.perf_counter()
        say = print if self.verbose else (lambda *a, **k: None)
        diag: dict = {"seconds": {}}
        t0 = time.perf_counter()
        sub = self.prepare(cube)
        diag["seconds"]["subtract"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        psi, phi = _matched_filter_t(sub, self.device)
        pp = torch.stack([psi, phi], 1)
        del psi, phi
        diag["seconds"]["matched_filter"] = time.perf_counter() - t0

        model, grid = self.grid(sub, spec)
        diag["n_trials"], diag["n_gamma"] = len(grid), grid.n_gamma
        diag["d_a_arcsec_day"] = grid.d_a * ARCSEC_PER_RAD / DAYS_PER_YR
        diag["d_gamma"] = grid.d_gamma
        if self.max_trials is not None and len(grid) > self.max_trials:
            raise ValueError(f"trial grid has {len(grid)} trials > max_trials={self.max_trials}")
        say(f"trials {len(grid)} ({grid.n_gamma} distances)")

        n, H, W = sub.data.shape
        xs, ys = model.xy(model.cx, model.cy, grid.a_e, grid.a_n, grid.gamma)  # (K, n)
        sx = np.rint(xs - model.cx).astype(np.int64)
        sy = np.rint(ys - model.cy).astype(np.int64)
        max_disp = int(max(np.abs(sx).max(), np.abs(sy).max()))
        M = int(min(np.ceil(self.margin_frac * max_disp), self.max_margin_pix))
        phi_med = np.array([float(torch.median(pp[i, 1][pp[i, 1] > 0])) if (pp[i, 1] > 0).any() else 0.0
                            for i in range(n)])
        min_phi = self.min_coverage * float(phi_med.sum())
        diag["margin_pix"], diag["max_displacement_pix"] = M, max_disp

        t0 = time.perf_counter()
        best, best_k, cinfo = _stack_search(pp, sub.nights(), sx, sy, M, min_phi, self.cache_bytes,
                                            progress=(lambda k: say(f"  trial {k}/{len(grid)}")))
        diag["seconds"]["stack"] = time.perf_counter() - t0
        diag.update(cinfo)

        # local maxima of the max-projected S/N
        fwhm_pix = float(np.median(sub.fwhm_arcsec)) / sub.pixscale_arcsec
        r = max(1, int(round(self.nms_radius_fwhm * fwhm_pix)))
        b = torch.nan_to_num(best, neginf=-1e9)
        pooled = F.max_pool2d(b[None, None], 2 * r + 1, stride=1, padding=r)[0, 0]
        peak_floor = self.floor - 1.0  # refinement can raise a peak by about a sigma
        is_pk = (b >= pooled) & (b > peak_floor)
        iy, ix = torch.nonzero(is_pk, as_tuple=True)
        vals = b[iy, ix]
        order = torch.argsort(vals, descending=True)[: self.max_peaks]
        iy, ix, vals = iy[order].cpu().numpy(), ix[order].cpu().numpy(), vals[order].cpu().numpy()
        ks = best_k[iy, ix].cpu().numpy()
        diag["n_peaks"] = int(is_pk.sum())
        diag["n_peaks_refined"] = len(iy)
        say(f"peaks above {peak_floor}: {diag['n_peaks']}, refining {len(iy)}")

        # initial exact-model parameters reproducing each peak's stacked (integer) track
        t0 = time.perf_counter()
        x_ref, y_ref = ix - M, iy - M
        p0 = np.empty((len(iy), 5))
        for c in range(len(iy)):
            k = ks[c]
            px = x_ref[c] + sx[k]
            py = y_ref[c] + sy[k]
            p0[c, :4] = model.fit_linear(px.astype(float), py.astype(float), grid.gamma[k])
            p0[c, 4] = grid.gamma[k]
        ev = _Evaluator(model, pp)
        steps = np.array([0.5, 0.5, grid.d_a / 2, grid.d_a / 2, max(grid.d_gamma / 2, 1e-9)])
        p, snr_ref = _refine(ev, p0, steps, min_phi) if len(p0) else (p0, np.empty(0))
        diag["seconds"]["refine"] = time.perf_counter() - t0

        cands = self._finalize(sub, model, ev, p, snr_ref, vals, min_phi, fwhm_pix, diag)
        diag["seconds"]["total"] = time.perf_counter() - t_start
        diag["n_candidates"] = len(cands)
        self.last_diagnostics = diag
        return cands

    # ---- cuts, dedup, output -------------------------------------------------------------
    def _finalize(self, sub, model, ev, p, snr_ref, snr_stack, min_phi, fwhm_pix, diag):
        cut = {"floor": 0, "night_chi2": 0, "shape": 0, "duplicate": 0}
        if len(p) == 0:
            diag["cuts"] = cut
            return []
        dev = ev.flat.device
        pt = torch.as_tensor(p, dtype=torch.float64, device=dev)
        psi, phi = ev.per_frame(pt)
        psi, phi = psi.double().cpu().numpy(), phi.double().cpu().numpy()
        use = phi > 0
        # outlier-robust stack: iteratively clip frames inconsistent with the stack flux
        for _ in range(3):
            S, Fh = (psi * use).sum(1), (phi * use).sum(1)
            f = S / np.maximum(Fh, 1e-30)
            with np.errstate(divide="ignore", invalid="ignore"):
                z = (psi / np.where(phi > 0, phi, 1.0) - f[:, None]) * np.sqrt(np.maximum(phi, 0))
            new = (phi > 0) & (np.abs(z) <= self.clip_sigma)
            if np.array_equal(new, use):
                break
            use = new
        S, Fh = (psi * use).sum(1), (phi * use).sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            score = np.where(Fh >= min_phi, S / np.sqrt(Fh), -np.inf)
        flux = S / np.maximum(Fh, 1e-30)

        # per-night flux consistency
        nights = sub.nights()
        uniq = np.unique(nights)
        Sn = np.stack([(psi * use)[:, nights == u].sum(1) for u in uniq], 1)
        Fn = np.stack([(phi * use)[:, nights == u].sum(1) for u in uniq], 1)
        okn = Fn > 0.05 * np.maximum(Fn.max(1, keepdims=True), 1e-30)
        with np.errstate(divide="ignore", invalid="ignore"):
            chi2 = np.where(okn, (Sn / np.where(okn, Fn, 1) - flux[:, None]) ** 2 * Fn, 0).sum(1)
            top_frac = np.where(S > 0, Sn.max(1) / S, np.nan)
        dof = okn.sum(1) - 1
        p_n = np.where(dof >= 2, stats.chi2.sf(chi2, np.maximum(dof, 1)), 1.0)

        # stamp shape: stacked S at +-1 FWHM offsets relative to the centre, against the PSF's own ratio
        offs = np.array([[fwhm_pix, 0], [-fwhm_pix, 0], [0, fwhm_pix], [0, -fwhm_pix]])
        side = np.zeros(len(p))
        for ox, oy in offs:
            q = p.copy()
            q[:, 0] += ox
            q[:, 1] += oy
            ps, _ = ev.per_frame(torch.as_tensor(q, dtype=torch.float64, device=dev))
            side += (ps.double().cpu().numpy() * use).sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            shape = np.where(S > 0, side / 4 / S, np.inf)

        keep = score > self.floor
        cut["floor"] = int((~keep).sum())
        bad_chi = keep & (p_n < self.night_chi2_p)
        cut["night_chi2"] = int(bad_chi.sum())
        keep &= ~bad_chi
        bad_shape = keep & (shape > self.shape_max)
        cut["shape"] = int(bad_shape.sum())
        keep &= ~bad_shape

        # dedup on predicted tracks: drop a candidate whose track is within 1.5 FWHM (median over
        # frames) of a higher-scoring kept one
        idx = np.flatnonzero(keep)
        idx = idx[np.argsort(-score[idx])]
        x, y = model.xy(p[idx, 0], p[idx, 1], p[idx, 2], p[idx, 3], p[idx, 4])
        kept: list[int] = []
        rad = 1.5 * fwhm_pix
        for a in range(len(idx)):
            dup = False
            for b in kept:
                if abs(p[idx[a], 0] - p[idx[b], 0]) < 50 * rad and abs(p[idx[a], 1] - p[idx[b], 1]) < 50 * rad:
                    if np.median(np.hypot(x[a] - x[b], y[a] - y[b])) < rad:
                        dup = True
                        break
            if dup:
                cut["duplicate"] += 1
            else:
                kept.append(a)
        diag["cuts"] = cut

        out = []
        rpd = ARCSEC_PER_RAD / DAYS_PER_YR
        for a in kept:
            c = idx[a]
            ra, dec = sub.pix_to_sky(x[a], y[a])
            r = float(model.r_au(p[c, 0], p[c, 1], p[c, 4]))
            fe = 1.0 / math.sqrt(Fh[c]) if Fh[c] > 0 else float("inf")
            meta = {"snr_stack": float(snr_stack[c]), "snr_refined_unclipped": float(snr_ref[c]),
                    "flux": float(flux[c]), "flux_err": fe,
                    "mag": float(sb.ZP_REF - 2.5 * np.log10(flux[c])) if flux[c] > 0 else float("nan"),
                    "x_ref": float(p[c, 0]), "y_ref": float(p[c, 1]), "t_ref_mjd": float(model.t_ref),
                    "a_e_arcsec_day": float(p[c, 2] * rpd), "a_n_arcsec_day": float(p[c, 3] * rpd),
                    "gamma": float(p[c, 4]), "n_frames_used": int(use[c].sum()),
                    "n_frames_clipped": int(((phi[c] > 0) & ~use[c]).sum()),
                    "n_nights_used": int(okn[c].sum()), "night_chi2": float(chi2[c]), "night_p": float(p_n[c]),
                    "top_night_frac": float(top_frac[c]), "shape_ratio": float(shape[c])}
            out.append(sb.Candidate(ra_deg=np.asarray(ra), dec_deg=np.asarray(dec), score=float(score[c]),
                                    r_au=r, meta=meta))
        return out
