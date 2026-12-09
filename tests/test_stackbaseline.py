import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from planet9 import stackbaseline as bl
from planet9 import stackbench as sb
from planet9.linker import random_bound_objects


def _season_cube(n_nights=20, step=3.0, per_night=15, size=64, start=59290.1, fwhm=1.0, seed=0):
    """Timing like the registered dev season (2021-03-17 .. 05-14), tiny pixels: geometry only."""
    return sb.synthetic_cube(size_pix=size, n_nights=n_nights, frames_per_night=per_night, night_step_days=step,
                             start_mjd=start, fwhm_arcsec=fwhm, seed=seed)


def _grid_mismatch_arcsec(model, grid, obj, cube):
    """Worst-case |nearest trial - true track| over frames (arcsec), plus the pure model error."""
    ra, dec = sb.ephemeris(obj, cube.mjd, cube.site)
    x, y = cube.sky_to_pix(ra, dec)
    pix = cube.pixscale_arcsec

    def track_err(g, ae=None, an=None):
        x0, y0, fe, fn = model.fit_linear(x, y, g)
        if ae is not None:
            # proper motion snapped to the lattice: refit only the reference position
            xm, ym = model.xy(model.cx, model.cy, ae, an, g)
            x0, y0 = model.cx + np.mean(x - xm), model.cy + np.mean(y - ym)
            xm, ym = model.xy(x0, y0, ae, an, g)
            return np.max(np.hypot(xm - x, ym - y)) * pix, (fe, fn)
        xm, ym = model.xy(x0, y0, fe, fn, g)
        return np.max(np.hypot(xm - x, ym - y)) * pix, (fe, fn)

    # model error: best continuous gamma and proper motion
    res = minimize_scalar(lambda g: track_err(g)[0], bounds=(0.5 / obj.r_au, 2.0 / obj.r_au), method="bounded",
                          options={"xatol": 1e-9})
    model_err, g_best = float(res.fun), float(res.x)
    # grid error: nearest gamma cell, then nearest lattice proper motion at that gamma
    gu = np.unique(grid.gamma)
    g_near = gu[np.argmin(np.abs(gu - g_best))]
    _, (fe, fn) = track_err(g_near)
    sel = grid.gamma == g_near
    j = np.argmin(np.hypot(grid.a_e[sel] - fe, grid.a_n[sel] - fn))
    grid_err, _ = track_err(g_near, grid.a_e[sel][j], grid.a_n[sel][j])
    return model_err, grid_err


@pytest.mark.parametrize("task", ["far", "near"])
def test_trial_grid_covers_random_bound_orbits(task):
    if task == "far":
        cube, spec = _season_cube(), sb.SearchSpec(150.0, 1500.0)
    else:
        cube, spec = _season_cube(n_nights=3), sb.SearchSpec(30.0, 100.0)
    fwhm = float(np.median(cube.fwhm_arcsec))
    model = bl.TrackModel(cube)
    grid = bl.trial_grid(model, spec, fwhm, tol_fwhm=0.5)
    rng = np.random.default_rng(5)
    r = np.exp(rng.uniform(np.log(spec.r_min_au), np.log(spec.r_max_au), 25))
    objs = random_bound_objects(25, r, 22.0, ra_deg=cube.ra0, dec_deg=cube.dec0, radius_deg=0.05,
                                mjd_ref=float(model.t_ref), seed=11)
    worst_model, worst_grid = 0.0, 0.0
    for o in objs:
        me, ge = _grid_mismatch_arcsec(model, grid, o, cube)
        worst_model, worst_grid = max(worst_model, me), max(worst_grid, ge)
    assert worst_model < 0.05 * fwhm, worst_model      # the linear-motion model itself is near exact
    assert worst_grid < 0.5 * fwhm, worst_grid         # registered tolerance: half a FWHM at the ends


# ---------------------------------------------------------------------------------------------
# detector on small synthetic cubes (SIMULATION on synthetic Gaussian noise)
# ---------------------------------------------------------------------------------------------

SPEC = sb.SearchSpec(600.0, 1500.0)


def _small_cube(size=128, seed=2, n_nights=6):
    return sb.synthetic_cube(size_pix=size, n_nights=n_nights, frames_per_night=4, night_step_days=2.0,
                             start_mjd=59290.1, seed=seed)


def _objs(cube, r, mag, radius_frac=0.05, seed=4, n=1):
    mid = 0.5 * (cube.mjd[0] + cube.mjd[-1])
    rad = cube.shape[0] * cube.pixscale_arcsec / 3600 * radius_frac
    return random_bound_objects(n, r, mag, ra_deg=cube.ra0, dec_deg=cube.dec0, radius_deg=rad, mjd_ref=mid, seed=seed)


def test_matched_filter_is_unit_normal_on_noise():
    cube = bl.subtract_static(_small_cube(size=128))
    psi, phi = bl.matched_filter(cube)
    z = (psi / np.sqrt(phi))[:, 20:-20, 20:-20]
    assert abs(z.mean()) < 0.02 and abs(z.std() - 1) < 0.03


def test_detects_injected_object_with_full_track():
    cube = _small_cube()
    objs = _objs(cube, 1000.0, 22.6)
    inj, truth = sb.inject_into_cube(cube, objs)
    det = bl.ShiftStackDetector()
    cands = det.detect(inj, SPEC)
    best, real = sb.match(cands, truth, inj)
    t = truth[objs[0].inj_id]
    assert len(t["frame"]) == cube.n_frames
    # ideal S/N on the exact track with the raw noise: flux * sqrt(sum P^2) / sigma * sqrt(n)
    P = bl._psf_kernel(cube.fwhm_arcsec[0] / cube.pixscale_arcsec)
    ideal = 10 ** (-0.4 * (22.6 - sb.ZP_REF)) * np.sqrt((P ** 2).sum()) / 20.0 * np.sqrt(cube.n_frames)
    assert best[objs[0].inj_id] > 0.8 * ideal, (best, ideal)
    c = cands[int(np.flatnonzero(real)[0])]
    assert c.ra_deg.shape == (cube.n_frames,) and np.all(np.isfinite(c.ra_deg))
    assert 600 < c.r_au < 1700
    assert {"snr_stack", "flux", "night_chi2", "shape_ratio", "n_nights_used"} <= set(c.meta)
    # scrambling the nights destroys the track
    null = det.detect(sb.scramble(inj, seed=1), SPEC)
    assert max([q.score for q in null], default=0) < 0.6 * best[objs[0].inj_id]


def test_partial_track_leaving_the_patch():
    cube = _small_cube()
    det = bl.ShiftStackDetector()
    mid = 0.5 * (cube.mjd[0] + cube.mjd[-1])
    # place a 700 AU object so it crosses the patch edge part-way through the window
    for seed in range(40):
        o = random_bound_objects(1, 700.0, 22.3, ra_deg=cube.ra0, dec_deg=cube.dec0, radius_deg=0.012,
                                 mjd_ref=mid, seed=seed)
        x, y = cube.sky_to_pix(*sb.ephemeris(o[0], cube.mjd))
        on = (x >= 0) & (x < 128) & (y >= 0) & (y < 128)
        if 0.5 <= on.mean() <= 0.75:
            break
    else:
        pytest.skip("no partial-track geometry found")
    inj, truth = sb.inject_into_cube(cube, o)
    best, _ = sb.match(det.detect(inj, SPEC), truth, inj)
    assert best[o[0].inj_id] > 8.0


def test_detect_runs_on_an_enhanced_cube():
    """The enhance-then-stack arm hands the detector a cube an Enhancer already changed."""
    class ScaleEnhancer:
        name = "scale"

        def enhance(self, cube):
            return sb.Cube(cube.data * 3.0, cube.var * 9.0, cube.mjd, cube.fwhm_arcsec, cube.exposure_id,
                           cube.ra0, cube.dec0, cube.pixscale_arcsec, cube.band, cube.site)

    cube = _small_cube()
    objs = _objs(cube, 900.0, 22.6, seed=7)
    inj, truth = sb.inject_into_cube(cube, objs)
    det = bl.ShiftStackDetector()
    b0, _ = sb.match(det.detect(inj, SPEC), truth, inj)
    b1, _ = sb.match(det.detect(ScaleEnhancer().enhance(inj), SPEC), truth, inj)
    assert b0[objs[0].inj_id] > 8 and b1[objs[0].inj_id] == pytest.approx(b0[objs[0].inj_id], rel=0.02)


def test_subtract_static_removes_stars_and_masks_the_bright_ones():
    cube = _small_cube(size=128)
    rng = np.random.default_rng(3)
    data = cube.data.copy()
    fw = np.linspace(0.85, 1.25, cube.n_frames)  # seeing varies frame to frame
    # ~2e4 sources per deg2 (r < 23.5) in this 34" patch, plus one very bright star
    stars = [(rng.uniform(10, 118), rng.uniform(10, 118), f) for f in 10 ** rng.uniform(3, 4.3, 7)]
    stars.append((64.0, 64.0, 3e6))
    for i in range(cube.n_frames):
        for x, y, f in stars:
            sb._add_source(data[i], x, y, f, fw[i] / cube.pixscale_arcsec)
    starry = sb.Cube(data, cube.var, cube.mjd, fw, cube.exposure_id, cube.ra0, cube.dec0, cube.pixscale_arcsec)
    rep = bl.SubtractionReport()
    sub = bl.subtract_static(starry, report=rep)
    assert np.all(~np.isfinite(sub.var[:, 64, 64]))          # bright star core masked in every frame
    good = np.isfinite(sub.var)
    z = sub.data[good] / np.sqrt(sub.var[good])
    assert abs(np.std(z) - 1) < 0.1 and np.abs(z).max() < 12   # what is left is noise
    # masking is concentrated on the bright star's halo; elsewhere almost everything is kept
    yy, xx = np.mgrid[:128, :128]
    far = np.hypot(xx - 64, yy - 64) > 40
    assert np.isfinite(sub.var).all(0)[far].mean() > 0.97


def test_self_subtraction_is_small_for_slow_far_objects():
    """SIMULATION: flux lost to the template for the slowest far-task objects (1500 AU) over the
    registered season timing, measured as sub(cube + object) - sub(cube) along the true track."""
    cube = sb.synthetic_cube(size_pix=80, n_nights=20, frames_per_night=3, night_step_days=3.0, start_mjd=59290.1,
                             seed=9)
    loss = bl.self_subtraction_loss(cube, 1500.0, n_objects=6, seed=1)
    assert loss["median"] < 0.1, loss
