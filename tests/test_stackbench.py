import numpy as np
import pytest

from planet9 import stackbench as sb
from planet9.linker import random_bound_objects


def _objects(cube, n, r_au, mag, seed=1):
    return random_bound_objects(n, r_au, mag, ra_deg=cube.ra0, dec_deg=cube.dec0, radius_deg=0.004,
                                mjd_ref=float(cube.mjd[0]), seed=seed)


def test_cube_pixel_sky_round_trip():
    cube = sb.synthetic_cube(size_pix=64)
    x = np.array([0.0, 10.5, 63.0])
    y = np.array([63.0, 20.25, 0.0])
    ra, dec = cube.pix_to_sky(x, y)
    x2, y2 = cube.sky_to_pix(ra, dec)
    assert np.allclose(x, x2, atol=1e-6) and np.allclose(y, y2, atol=1e-6)
    # x grows to the east, y to the north
    ra_c, dec_c = cube.pix_to_sky(31.5, 31.5)
    ra_e, dec_n = cube.pix_to_sky(41.5, 31.5)[0], cube.pix_to_sky(31.5, 41.5)[1]
    assert ra_e > ra_c and dec_n > dec_c


def test_injected_flux_and_true_track_match():
    # a 400 AU object drifts ~9 arcsec a day, so keep the arc short enough to stay on the patch
    cube = sb.synthetic_cube(size_pix=400, n_nights=3, night_step_days=1.0, sky=0.0, sky_sigma=1e-3)
    obj = _objects(cube, 1, 400.0, 22.0)
    injected, truth = sb.inject_into_cube(cube, obj)
    t = truth[obj[0].inj_id]
    assert len(t["frame"]) == cube.n_frames
    expect = 10 ** (-0.4 * (22.0 - sb.ZP_REF))
    assert injected.data[0].sum() == pytest.approx(expect, rel=0.02)
    ra, dec = sb.ephemeris(obj[0], cube.mjd)
    ra[3] = np.nan  # a prediction gap is allowed
    good = sb.Candidate(ra_deg=ra, dec_deg=dec, score=9.0)
    off = sb.Candidate(ra_deg=ra + 5 / 3600.0, dec_deg=dec, score=20.0)
    best, is_real = sb.match([off, good], truth, cube)
    assert best[obj[0].inj_id] == 9.0 and list(is_real) == [False, True]


def test_parallax_moves_a_distant_object_between_nights():
    cube = sb.synthetic_cube(n_nights=6, night_step_days=5.0)
    obj = _objects(cube, 1, 300.0, 22.0)[0]
    ra, dec = sb.ephemeris(obj, cube.mjd)
    step = np.hypot(np.diff(ra) * np.cos(np.radians(dec[0])), np.diff(dec)) * 3600
    nights = cube.nights()
    within = step[np.diff(nights) == 0]
    between = step[np.diff(nights) != 0]
    assert within.max() < 0.2 and between.min() > 2.0


def test_scramble_keeps_pixels_and_breaks_night_order():
    cube = sb.synthetic_cube(n_nights=6)
    null = sb.scramble(cube, seed=3)
    assert sorted(null.exposure_id) == sorted(cube.exposure_id)
    assert np.all(np.diff(null.mjd) >= 0)
    before = dict(zip(cube.exposure_id, cube.nights()))
    after = dict(zip(null.exposure_id, null.nights()))
    assert all(before[k] != after[k] for k in before)
    # frames that shared a night still share one
    for n in np.unique(cube.nights()):
        ids = cube.exposure_id[cube.nights() == n]
        assert len({after[i] for i in ids}) == 1
    i = list(null.exposure_id).index(cube.exposure_id[0])
    assert np.array_equal(null.data[i], cube.data[0])


def test_threshold_at_far_allows_the_stated_number_of_false_alarms():
    runs = [np.array([5.0, 3.0]), np.array([9.0]), np.array([4.0, 2.0, 1.0])]
    out = sb.threshold_at_far(runs, area_deg2_per_run=1.0, far_per_deg2=1.0)
    assert out["allowed_false"] == 3 and out["resolved"]
    assert sum((np.concatenate(runs) > out["threshold"])) == 3
    tiny = sb.threshold_at_far(runs, area_deg2_per_run=0.01, far_per_deg2=1.0)
    assert not tiny["resolved"] and tiny["threshold"] == 9.0


def test_fit_m50_recovers_a_known_curve():
    rng = np.random.default_rng(0)
    m = rng.uniform(22, 26, 4000)
    p = 0.95 / (1 + np.exp((m - 24.3) / 0.2))
    rec = rng.uniform(size=m.size) < p
    fit = sb.fit_m50(m, rec)
    assert fit["m50"] == pytest.approx(24.3, abs=0.05) and fit["plateau"] == pytest.approx(0.95, abs=0.03)
    rec_b = rng.uniform(size=m.size) < 0.95 / (1 + np.exp((m - 24.7) / 0.2))
    d = sb.delta_m50(m, rec, rec_b, n_boot=60)
    assert d["delta"] == pytest.approx(0.4, abs=0.08) and d["ci95"][0] > 0.2


def test_theoretical_gain_for_equal_frames():
    cube = sb.synthetic_cube(n_nights=5, frames_per_night=5)
    assert sb.theoretical_gain_mag(cube) == pytest.approx(1.25 * np.log10(25), abs=1e-6)
