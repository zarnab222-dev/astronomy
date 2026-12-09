"""Offline tests for the scalable linker. All fields here are SIMULATION (synthetic)."""
from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from planet9 import heliolinc
from planet9 import linker as L
from planet9.detections import DetectionTable

# Off-grid JPL Horizons DE441 vectors, Earth geocentre (399) wrt SSB (500@0), ICRF, TDB (JD, x, y, z AU).
HORIZONS_ROWS = [
    (2454832.500000000, -1.825893929808226E-01, 8.910013928036461E-01, 3.862441887440938E-01),
    (2458154.496527778, -7.060743776470546E-01, 6.356405200718793E-01, 2.754273496046294E-01),
    (2461404.315972222, -1.328081951880417E-01, 8.895665330494890E-01, 3.857010003457879E-01),
]


def _tdb_jd_to_utc_mjd(jd):
    m = jd - 2400000.5
    u = m
    for _ in range(3):
        u = u - (L.utc_to_tt_mjd(u) - m)
    return float(u)


def _field(ra=30.0, dec=10.0, ope=100.0, seed=1, **kw):
    exps = L.synthetic_exposures(ra, dec, seed=seed, **kw)
    noise = L.synthetic_noise_detections(exps, orphans_per_exposure=ope, seed=seed + 1)
    return exps, noise


def _recovered(links, inj_id):
    for lk in links:
        if lk.truth_label == f"INJ{inj_id}" and lk.truth_purity >= 0.9:
            return lk
    return None


# ------------------------------------------------------------------------------------------
# ephemeris / dynamics
# ------------------------------------------------------------------------------------------

def test_ephemeris_table_matches_horizons_offline():
    for jd, x, y, z in HORIZONS_ROWS:
        e = L.earth_barycentric_au(_tdb_jd_to_utc_mjd(jd))
        assert np.linalg.norm(e - np.array([x, y, z])) < 2e-8


def test_ephemeris_raises_outside_table():
    with pytest.raises(ValueError):
        L.earth_barycentric_au(70000.0)


def test_old_analytic_earth_is_not_good_enough():
    # documents why linker.py does not use heliolinc.earth_heliocentric_equatorial_au:
    # equinox-of-date longitudes treated as J2000 -> >4e-3 AU by 2026 (plus helio vs bary frame).
    jd, x, y, z = HORIZONS_ROWS[2]
    old = heliolinc.earth_heliocentric_equatorial_au(jd - 2400000.5)
    assert np.linalg.norm(old - np.array([x, y, z])) > 2e-3


@pytest.mark.skipif(os.environ.get("P9_LIVE") != "1", reason="network test; set P9_LIVE=1")
def test_ephemeris_live_horizons():
    params = {"format": "json", "COMMAND": "'399'", "OBJ_DATA": "'NO'", "MAKE_EPHEM": "'YES'",
              "EPHEM_TYPE": "'VECTORS'", "CENTER": "'500@0'", "START_TIME": "'2013-05-05 07:13'",
              "STOP_TIME": "'2013-05-06'", "STEP_SIZE": "'1 d'", "REF_PLANE": "'FRAME'", "REF_SYSTEM": "'ICRF'",
              "VEC_TABLE": "'1'", "OUT_UNITS": "'AU-D'", "CSV_FORMAT": "'YES'"}
    url = "https://ssd.jpl.nasa.gov/api/horizons.api?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "astro-archive-research/0.1"})
    with urllib.request.urlopen(req, timeout=60) as r:
        text = json.loads(r.read().decode())["result"]
    row = text.split("$$SOE")[1].split("$$EOE")[0].strip().splitlines()[0].split(",")
    jd, xyz = float(row[0]), np.array([float(v) for v in row[2:5]])
    assert np.linalg.norm(L.earth_barycentric_au(_tdb_jd_to_utc_mjd(jd)) - xyz) < 2e-8


def test_kepler_propagation_matches_numerical_integration():
    mu = L.GM_BARY
    x0 = np.array([38.0, 12.0, -5.0])
    v0 = np.array([-0.3, 0.9, 0.25])  # eccentric, near 40 AU

    def rhs(t, s):
        r = s[:3]
        return np.r_[s[3:], -mu * r / np.linalg.norm(r) ** 3]

    ts = np.linspace(-6, 6, 13)
    sol_f = solve_ivp(rhs, (0, 6), np.r_[x0, v0], t_eval=ts[ts >= 0], rtol=1e-12, atol=1e-14)
    sol_b = solve_ivp(rhs, (0, -6), np.r_[x0, v0], t_eval=ts[ts <= 0][::-1], rtol=1e-12, atol=1e-14)
    ref = np.vstack([sol_b.y[:3].T[::-1][:-1], sol_f.y[:3].T])
    got = L.kepler_propagate(x0, v0, ts)
    assert np.max(np.linalg.norm(got - ref, axis=1)) < 1e-8


# ------------------------------------------------------------------------------------------
# preprocessing
# ------------------------------------------------------------------------------------------

def test_stationary_removal_and_same_night_collapse():
    exps = L.synthetic_exposures(150.0, 5.0, seed=11, nights_per_season=12, n_years=3, visits_per_night=3)
    noise = L.synthetic_noise_detections(exps, orphans_per_exposure=30, n_stars=400, n_same_night_bursts=25, seed=12)
    # a slow distant body observed on consecutive nights must survive the stationary cut
    mjd_ref = float(np.median(exps.mjd))
    obj = L.random_bound_objects(1, 1400.0, 19.0, ra_deg=150.0, dec_deg=5.0, radius_deg=0.2, mjd_ref=mjd_ref,
                                 seed=13, vt_frac_range=(0.3, 0.3))
    inj = L.inject_synthetic_objects(exps, obj, seed=14)
    tab = L.merge_detection_tables([noise, inj])
    obs = L.prepare_observations(tab, L.LinkConfig())
    truth = np.asarray(tab.extra["truth"])
    kinds = [truth[obs.members[obs.members_ptr[i]]] for i in range(len(obs))]
    kinds = np.array(kinds)
    n_star_rows = int(np.sum(truth == "star"))
    assert n_star_rows > 3000
    assert np.sum(kinds == "star") < 0.01 * n_star_rows  # stars gone
    # each burst (one position, all visits of one night) collapses to exactly one night-detection
    assert np.sum(kinds == "burst") == 25
    # the injected body keeps one night-detection per detected night
    inj_nights = len(np.unique(L.night_keys(inj.mjd, np.asarray(inj.extra["obs_code"]))))
    assert np.sum(kinds == "INJ0") >= inj_nights - 1
    # every collapsed row maps back to input rows exactly once
    assert len(obs.members) == len(np.unique(obs.members))


def test_same_night_burst_cannot_form_multi_night_link():
    exps, noise = _field(ope=20, seed=21, n_years=3)
    # a fast "object" crossing many positions within ONE night: 40 detections on a line
    t0 = float(exps.mjd[10])
    k = np.arange(40)
    burst = DetectionTable(det_id=[f"B{i}" for i in k], ra_deg=30.0 + 1e-4 * k, dec_deg=10.0 + 5e-5 * k,
                           mjd=t0 + k * 0.003, mag=np.full(40, 20.0), mag_err=np.full(40, 0.02), band=["r"] * 40,
                           exposure_id=[""] * 40, survey="synthetic",
                           extra={"truth": np.full(40, "burst"), "obs_code": np.full(40, "F51")})
    tab = L.merge_detection_tables([noise, burst])
    links = L.link(tab, L.LinkConfig(r_min_au=150, min_nights=3, max_rms_arcsec=1.5))
    for lk in links:
        rows = lk.det_index
        n_burst = int(np.sum(np.asarray(tab.extra["truth"])[rows] == "burst"))
        assert n_burst <= 1


# ------------------------------------------------------------------------------------------
# recovery
# ------------------------------------------------------------------------------------------

def test_recovery_inside_realistic_noise():
    exps, noise = _field(ope=150, seed=31)  # ~1.6e4 orphans over 4 yr
    mjd_ref = float(np.median(exps.mjd))
    objs = L.random_bound_objects(3, [250.0, 520.0, 950.0], 21.0, ra_deg=30.0, dec_deg=10.0, radius_deg=0.3,
                                  mjd_ref=mjd_ref, seed=32)
    inj = L.inject_synthetic_objects(exps, objs, seed=33)
    tab = L.merge_detection_tables([noise, inj])
    assert len(tab) > 1.5e4
    diag: dict = {}
    links = L.link(tab, L.LinkConfig(r_min_au=150), diagnostics=diag)
    for o in objs:
        lk = _recovered(links, o.inj_id)
        assert lk is not None, f"object at {o.r_au:.0f} AU not recovered"
        assert abs(lk.r_au - o.r_au) < max(4 * lk.r_err_au, 0.01 * o.r_au)
        assert lk.n_nights >= 30
        assert lk.chi2 / lk.dof < 2.0
    # no chance link survives a chi2 cut at this density
    noise_links = [lk for lk in links if lk.n_injected == 0 and lk.chi2 / lk.dof < 3]
    assert len(noise_links) == 0


def test_recovery_small_r_known_tno_regime():
    exps, noise = _field(ope=15, seed=41, n_years=4)
    mjd_ref = float(np.median(exps.mjd))
    objs = L.random_bound_objects(2, [45.0, 90.0], 20.0, ra_deg=30.0, dec_deg=10.0, radius_deg=0.05,
                                  mjd_ref=mjd_ref, seed=42, vt_frac_range=(0.15, 0.25))
    inj = L.inject_synthetic_objects(exps, objs, seed=43)
    tab = L.merge_detection_tables([noise, inj])
    links = L.link(tab, L.LinkConfig(r_min_au=40, r_max_au=200))
    for o in objs:
        lk = _recovered(links, o.inj_id)
        assert lk is not None, f"object at {o.r_au:.0f} AU not recovered"
        assert abs(lk.r_au - o.r_au) / o.r_au < 0.01
        assert abs(lk.rdot_au_yr - float(np.dot(o.x0, o.v0) / np.linalg.norm(o.x0))) < 0.05


@pytest.mark.parametrize("ra,dec", [(0.15, -3.0), (359.9, 20.0), (210.0, 80.0), (45.0, -86.0)])
def test_ra_wrap_and_high_declination(ra, dec):
    exps, noise = _field(ra=ra, dec=dec, ope=40, seed=51, n_years=3, site="W84" if dec < 0 else "F51")
    assert (np.any(noise.ra_deg > 359.0) and np.any(noise.ra_deg < 1.0)) or abs(dec) > 60
    mjd_ref = float(np.median(exps.mjd))
    objs = L.random_bound_objects(2, [300.0, 800.0], 20.5, ra_deg=ra, dec_deg=dec, radius_deg=0.2, mjd_ref=mjd_ref,
                                  seed=52)
    tab = L.merge_detection_tables([noise, L.inject_synthetic_objects(exps, objs, seed=53)])
    links = L.link(tab, L.LinkConfig(r_min_au=150))
    for o in objs:
        lk = _recovered(links, o.inj_id)
        assert lk is not None
        assert abs(lk.r_au - o.r_au) / o.r_au < 0.01


def test_agreement_with_old_prototype_on_tiny_case():
    exps = L.synthetic_exposures(60.0, 15.0, seed=61, n_years=3, nights_per_season=3, visits_per_night=1)
    mjd_ref = float(np.median(exps.mjd))
    obj = L.random_bound_objects(1, 420.0, 19.0, ra_deg=60.0, dec_deg=15.0, radius_deg=0.05, mjd_ref=mjd_ref, seed=62,
                                 vt_frac_range=(0.6, 0.6), rdot_frac=0.0)
    inj = L.inject_synthetic_objects(exps, obj, L.InjectionModel(p_max=1.0), seed=63)
    noise = L.synthetic_noise_detections(exps, orphans_per_exposure=8, seed=64)
    tab = L.merge_detection_tables([noise, inj])
    old_dets = [heliolinc.ArchivalDetection(det_id=str(tab.det_id[i]), ra_deg=float(tab.ra_deg[i]),
                                            dec_deg=float(tab.dec_deg[i]), mjd=float(tab.mjd[i]),
                                            is_injected=bool(tab.extra["injected"][i])) for i in range(len(tab))]
    old = heliolinc.link_orphan_detections(old_dets, r_min_au=150, r_max_au=800, min_detections=5,
                                           residual_tol_arcsec=3.0)
    # ~3 nights per season: seeds must span seasons, so use one window over the whole baseline and
    # a pair budget covering a year of motion (cheap here because the field is tiny)
    sparse = L.LinkConfig(r_min_au=150, r_max_au=800, min_nights=5, season_max_days=5000,
                          pair_radius_budget_arcsec=1500)
    new = L.link(tab, sparse)
    old_best = next(c for c in old if c.n_injected_members >= 5)
    new_best = _recovered(new, 0)
    assert new_best is not None
    assert set(old_best.detection_ids) == set(new_best.det_ids)
    # the prototype's analytic heliocentric Earth is off by ~5e-3 AU (equinox of date, Sun-SSB offset),
    # so only rough agreement in r is expected
    assert abs(old_best.best_r_au - new_best.r_au) / new_best.r_au < 0.15
    assert abs(new_best.r_au - obj[0].r_au) / obj[0].r_au < 0.01


# ------------------------------------------------------------------------------------------
# false-alarm nulls
# ------------------------------------------------------------------------------------------

def test_nulls_reproduce_chance_rate_on_pure_noise():
    # pure noise: every link is a chance alignment, so real-geometry and null counts must agree
    # (min_nights=3 so that there are ~100 chance links to compare)
    exps, noise = _field(ope=150, seed=71, n_years=4)
    cfg = L.LinkConfig(r_min_au=250, r_max_au=1000, min_nights=3, max_rms_arcsec=1.5, search_rms_max_arcsec=1.5)
    obs = L.prepare_observations(noise, cfg)
    n_real = len(L.link(noise, cfg, _obs=obs))
    nulls = [L.false_alarm_null(noise, cfg, kind="parallax_flip", obs=obs),
             L.false_alarm_null(noise, cfg, kind="parallax_rotate", n_realizations=2, obs=obs),
             L.false_alarm_null(noise, cfg, kind="night_shuffle", n_realizations=2, seed=3, obs=obs)]
    null_counts = np.concatenate([n.counts(3) for n in nulls])
    mu = null_counts.mean()
    assert mu >= 50, null_counts
    # Poisson: each count ~ mu +/- sqrt(mu); allow 3 sigma on the real count and on each null
    assert abs(n_real - mu) < 3 * np.sqrt(mu), (n_real, null_counts)
    assert np.all(np.abs(null_counts - mu) < 3 * np.sqrt(mu) + 3), null_counts
    table = nulls[1].rate_table()
    assert table["per_deg2"].shape == (8, 4)
    assert np.all(np.diff(table["per_deg2"][:, -1]) <= 0)  # monotone in n_nights
    # documented failure mode: phase-shifting the Earth orbit changes the parallax pattern and
    # inflates the chance rate, so it is NOT a valid null
    bad = L.false_alarm_null(noise, cfg, kind="_ecliptic_phase", n_realizations=2, obs=obs).counts(3)[0]  # 120 deg
    assert bad > mu + 4 * np.sqrt(mu), (bad, mu)


def test_search_is_equivariant_under_rotation_about_line_of_sight():
    # the parallax_rotate null is only valid if rotating the observer by +a gives exactly the same links
    # as rotating the detections by -a (regression: an x-only prediction variance broke this 2x)
    from dataclasses import replace
    exps, noise = _field(ope=60, seed=75, n_years=4)
    cfg = L.LinkConfig(r_min_au=250, r_max_au=1000, min_nights=3, max_rms_arcsec=1.5)
    obs = L.prepare_observations(noise, cfg)
    grid = L._search_grid(obs, cfg)
    a, n = np.radians(90.0), obs.basis[0]
    s = L._rotate_about(obs.s_hat, n, -a)
    xg, yg = L.gnomonic(s, obs.basis)
    la = L.link(noise, cfg, _obs=replace(obs, s_hat=s, xg=xg, yg=yg), _grid=grid)
    lb = L.link(noise, cfg, _obs=replace(obs, obs_pos=L._rotate_about(obs.obs_pos, n, a)), _grid=grid)
    assert len(la) > 5
    assert {tuple(l.obs_index) for l in la} == {tuple(l.obs_index) for l in lb}


def test_nulls_do_not_link_real_objects():
    exps, noise = _field(ope=30, seed=81, n_years=4)
    mjd_ref = float(np.median(exps.mjd))
    objs = L.random_bound_objects(3, [200.0, 450.0, 900.0], 20.0, ra_deg=30.0, dec_deg=10.0, radius_deg=0.3,
                                  mjd_ref=mjd_ref, seed=82)
    tab = L.merge_detection_tables([noise, L.inject_synthetic_objects(exps, objs, seed=83)])
    cfg = L.LinkConfig(r_min_au=150)
    for kind, n in (("parallax_flip", 1), ("parallax_rotate", 2), ("night_shuffle", 2)):
        res = L.false_alarm_null(tab, cfg, kind=kind, n_realizations=n, seed=5)
        for links in res.links:
            assert all(lk.n_injected < cfg.min_nights for lk in links), kind
    real = L.link(tab, cfg)
    assert all(_recovered(real, o.inj_id) is not None for o in objs)


def test_threshold_from_null():
    lk = lambda n, rms: L.Link(det_ids=(), det_index=np.zeros(0, int), obs_index=np.zeros(0, int), n_nights=n,
                               n_detections=n, time_span_days=0, mjd_ref=0, r_au=1, r_err_au=0, rdot_au_yr=0,
                               rdot_err_au_yr=0, ra_deg=0, dec_deg=0, x_arcsec=0, y_arcsec=0, vx_arcsec_yr=0,
                               vy_arcsec_yr=0, v_over_v_circ=0, bound=True, rms_arcsec=rms, chi2=0, dof=1,
                               mag_median={}, mag_chi2_dof=0)
    res = L.NullResult(kind="test", area_deg2=1.0, diagnostics=[],
                       links=[[lk(5, 0.5)] * 40 + [lk(6, 0.5)] * 3, [lk(5, 0.4)] * 38 + [lk(7, 0.9)]])
    assert res.counts(5).tolist() == [43, 39]
    assert res.counts(6).tolist() == [3, 1]
    # 0 links at >= 8 nights over 2 deg^2 -> 90% upper limit 2.30/2 = 1.15 per deg^2
    assert res.threshold_n_nights(1.2) == 8
    assert res.threshold_n_nights(1e-3) is None


# ------------------------------------------------------------------------------------------
# injection model
# ------------------------------------------------------------------------------------------

def test_injection_detection_probability_and_labels():
    exps = L.synthetic_exposures(80.0, 20.0, seed=91, maglim_mean=22.0, maglim_sd=0.01, bands=("r",))
    mjd_ref = float(np.median(exps.mjd))
    fr = []
    for m in (20.0, 22.0, 23.0):
        objs = L.random_bound_objects(20, 500.0, m, ra_deg=80.0, dec_deg=20.0, radius_deg=0.1, mjd_ref=mjd_ref, seed=92)
        inj = L.inject_synthetic_objects(exps, objs, seed=93)
        assert np.all(inj.extra["injected"])
        fr.append(len(inj) / (20 * len(exps)))
        if len(inj):
            assert np.all(np.asarray(inj.extra["pos_err_arcsec"]) > 0)
    assert fr[0] > 0.85 and 0.3 < fr[1] < 0.65 and fr[2] < 0.05
    bright = L.inject_synthetic_objects(exps, L.random_bound_objects(5, 500.0, 19.0, ra_deg=80.0, dec_deg=20.0,
                                                                     radius_deg=0.1, mjd_ref=mjd_ref, seed=94))
    faint = L.inject_synthetic_objects(exps, L.random_bound_objects(5, 500.0, 21.9, ra_deg=80.0, dec_deg=20.0,
                                                                    radius_deg=0.1, mjd_ref=mjd_ref, seed=94))
    assert np.median(faint.extra["pos_err_arcsec"]) > 3 * np.median(bright.extra["pos_err_arcsec"])


def test_injection_recovery_helper():
    exps, noise = _field(ope=40, seed=101, n_years=4)
    res = L.injection_recovery(noise, exps, r_values=[300.0, 800.0], mag_values=[20.0, 23.5], n_per_cell=3,
                               config=L.LinkConfig(r_min_au=150), seed=7)
    assert res["injected"].sum() == 12
    assert res["completeness"][:, 0].min() >= 2 / 3  # bright
    assert res["completeness"][:, 1].max() == 0.0  # 1.5 mag below the limit: undetected
    assert res["empirical_tag"].startswith("simulation")
    for r_fit, r_err, r_true in res["r_fit"].values():
        assert abs(r_fit - r_true) / r_true < 0.02


# ------------------------------------------------------------------------------------------
# scaling
# ------------------------------------------------------------------------------------------

def test_scaling_benchmark_bound():
    exps, noise = _field(ope=300, seed=111, n_years=4)  # ~3.3e4 orphans, ~1.4 deg^2, 4 yr
    t = time.perf_counter()
    diag: dict = {}
    L.link(noise, L.LinkConfig(r_min_au=150), diagnostics=diag)
    dt = time.perf_counter() - t
    assert diag["n_obs"] > 3e4
    assert dt < 60.0, diag
