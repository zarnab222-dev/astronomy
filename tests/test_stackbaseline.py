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
