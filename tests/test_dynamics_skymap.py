"""Tests for planet9.dynamics and planet9.skymap.

Every dynamical number asserted here is a SIMULATION check of the code against exact Keplerian
results, closed-form secular theory, or an independent integration; none is a measurement.
"""

from __future__ import annotations

import json
import math
import time

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from planet9 import dynamics as dyn
from planet9 import skymap as sky
from planet9.catalog import TNOObject, filter_sample, load_catalog
from planet9.dynamics import (
    GIANT_PLANET_J2_AU2,
    GM_SUN,
    Planet9Params,
    analytical_j2_precession,
    cartesian_to_elements,
    elements_to_cartesian,
    integrate_cartesian_nbody,
    integrate_etno_under_p9,
    solve_kepler_elliptic,
)

VALID_CLASSES = {
    dyn.CLASS_ANTI_ALIGNED,
    dyn.CLASS_ALIGNED,
    dyn.CLASS_CIRCULATION,
    dyn.CLASS_UNSTABLE,
    dyn.CLASS_UNRESOLVED,
}


def make_tno(a, e, i, om, w, ma=0.0, name="synthetic") -> TNOObject:
    return TNOObject(
        pdes=name, full_name=name, a=a, e=e, i=i, q=a * (1.0 - e), ad=a * (1.0 + e),
        om=om % 360.0, w=w % 360.0, ma=ma % 360.0, epoch_jd=2461200.5,
        H=None, data_arc_days=None, n_obs_used=None, condition_code=None,
        first_obs=None, last_obs=None, orbit_class="TNO",
    )


def unwrap_deg(x):
    return np.rad2deg(np.unwrap(np.deg2rad(np.asarray(x, dtype=float))))


def angdiff(a, b):
    return abs(float(dyn.wrap_180(a - b)))


@pytest.fixture(scope="module")
def catalog():
    objects, _ = load_catalog()
    return objects


@pytest.fixture(scope="module")
def etno_sample(catalog):
    # Multi-opposition detached sample; a > 230 AU keeps 2023 KQ14 (heliocentric a = 247.6 AU).
    return filter_sample(
        catalog, a_min=230.0, q_min=40.0, i_max=40.0, max_condition_code=5, min_arc_days=365
    )


@pytest.fixture(scope="module")
def posterior(etno_sample):
    return dyn.infer_p9_posterior(etno_sample, n_samples=4000, seed=42)


@pytest.fixture(scope="module")
def search_map(posterior):
    return sky.generate_search_map(posterior)


# --------------------------------------------------------------------------------------------
# Keplerian math
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("e", [0.0, 0.1, 0.5, 0.9, 0.98, 0.99])
def test_kepler_solver_residual(e):
    M = np.concatenate([np.linspace(-10.0, 10.0, 4001), [1e-12, 1e-8, 1e-4, math.pi, -math.pi, 2 * math.pi]])
    E = solve_kepler_elliptic(M, e)
    assert E.shape == M.shape
    assert np.max(np.abs(E - e * np.sin(E) - M)) < 1e-12
    # scalar path returns a float on the same revolution as M
    E_scalar = solve_kepler_elliptic(7.3, e)
    assert isinstance(E_scalar, float)
    assert abs(E_scalar - e * math.sin(E_scalar) - 7.3) < 1e-12
    assert abs(E_scalar - 7.3) <= e + 1e-12


def test_kepler_solver_rejects_unbound():
    with pytest.raises(ValueError):
        solve_kepler_elliptic(1.0, 1.0)


def test_elements_cartesian_round_trip():
    rng = np.random.default_rng(7)
    n = 500
    a = rng.uniform(30.0, 2000.0, n)
    e = rng.uniform(0.0, 0.98, n)
    inc = rng.uniform(0.5, 179.5, n)
    om, w, M = (rng.uniform(0.0, 360.0, n) for _ in range(3))
    r, v = elements_to_cartesian(a, e, inc, om, w, M)
    a2, e2, i2, om2, w2, M2 = cartesian_to_elements(r, v)
    assert np.max(np.abs(a2 / a - 1.0)) < 1e-10
    assert np.max(np.abs(e2 - e)) < 1e-10
    assert np.max(np.abs(i2 - inc)) < 1e-9
    for got, want in ((om2, om), (w2, w), (M2, M)):
        assert np.max(np.abs(dyn.wrap_180(got - want))) < 1e-6
    # and back to the same state vector
    r3, v3 = elements_to_cartesian(a2, e2, i2, om2, w2, M2)
    assert np.max(np.abs(r3 - r) / np.linalg.norm(r, axis=1, keepdims=True)) < 1e-9
    assert np.max(np.abs(v3 - v) / np.linalg.norm(v, axis=1, keepdims=True)) < 1e-9


def test_elements_to_cartesian_known_points():
    a, e = 100.0, 0.6
    r, v = elements_to_cartesian(a, e, 0.0, 0.0, 0.0, 0.0)
    assert np.allclose(r, [a * (1 - e), 0.0, 0.0], atol=1e-12)
    assert np.allclose(v, [0.0, math.sqrt(GM_SUN / a * (1 + e) / (1 - e)), 0.0], atol=1e-12)
    r, _ = elements_to_cartesian(a, e, 0.0, 0.0, 0.0, 180.0)
    assert np.allclose(r, [-a * (1 + e), 0.0, 0.0], atol=1e-9)
    # 1 AU circular orbit: speed 2 pi AU/yr
    _, v = elements_to_cartesian(1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert math.isclose(float(np.linalg.norm(v)), 2.0 * math.pi, rel_tol=1e-14)


def test_planet9_params_conventions_match_catalog():
    p9 = Planet9Params(m_earth=6.0, a=500.0, e=0.3, i=17.0, om=100.0, w=310.0)
    tno = make_tno(500.0, 0.3, 17.0, 100.0, 310.0)
    assert p9.varpi == pytest.approx(50.0)
    assert p9.pole_vector == pytest.approx(tno.pole_vector)
    assert p9.q == pytest.approx(350.0) and p9.ad == pytest.approx(650.0)
    # pole is the direction of r x v
    r, v = elements_to_cartesian(p9.a, p9.e, p9.i, p9.om, p9.w, 33.0)
    h = np.cross(r, v)
    assert np.allclose(h / np.linalg.norm(h), p9.pole_vector, atol=1e-12)


# --------------------------------------------------------------------------------------------
# Direct N-body cross-checks
# --------------------------------------------------------------------------------------------


def test_cartesian_kepler_conserves_energy_and_angular_momentum():
    a, e = 300.0, 0.85
    r0, v0 = elements_to_cartesian(a, e, 20.0, 50.0, 110.0, 5.0)
    period = a ** 1.5
    res = integrate_cartesian_nbody(r0, v0, 20.0 * period, n_out=401)
    assert res.success
    assert np.max(np.abs(res.energy / res.energy[0] - 1.0)) < 1e-9
    h0 = res.h_vec[0]
    assert np.max(np.linalg.norm(res.h_vec - h0, axis=1)) / np.linalg.norm(h0) < 1e-9
    assert res.energy[0] == pytest.approx(-GM_SUN / (2.0 * a), rel=1e-12)
    assert np.max(np.abs(res.a / a - 1.0)) < 1e-8
    assert np.max(np.abs(res.e - e)) < 1e-9


def test_giant_planet_j2_constant():
    expected = 0.5 * sum(
        dyn.GIANT_PLANET_SEMI_MAJOR_AXIS_AU[k] ** 2 / dyn.SUN_TO_PLANET_MASS_RATIO[k]
        for k in ("Jupiter", "Saturn", "Uranus", "Neptune")
    )
    assert GIANT_PLANET_J2_AU2 == pytest.approx(expected, rel=1e-14)
    assert 0.055 < GIANT_PLANET_J2_AU2 < 0.060  # ~0.0573 AU^2


def test_nbody_j2_precession_matches_analytic():
    a, e, inc = 60.0, 0.3, 20.0
    r0, v0 = elements_to_cartesian(a, e, inc, 40.0, 70.0, 0.0)
    period = a ** 1.5
    n_per = 60
    res = integrate_cartesian_nbody(
        r0, v0, n_per * period, j2_au2=GIANT_PLANET_J2_AU2, n_out=n_per * 64 + 1
    )
    assert res.success
    d_om, d_w, d_varpi = analytical_j2_precession(a, e, inc)
    slope_om = np.polyfit(res.t_yr, np.deg2rad(unwrap_deg(res.om)), 1)[0]
    slope_w = np.polyfit(res.t_yr, np.deg2rad(unwrap_deg(res.w)), 1)[0]
    assert slope_om == pytest.approx(d_om, rel=0.01)
    assert slope_w == pytest.approx(d_w, rel=0.01)
    assert slope_om + slope_w == pytest.approx(d_varpi, rel=0.01)
    assert d_om < 0.0 < d_w  # node regresses, apse advances at low inclination
    # J2 is conservative and axisymmetric: energy and h_z are integrals of the motion
    assert np.max(np.abs(res.energy / res.energy[0] - 1.0)) < 1e-9
    assert np.max(np.abs(res.h_vec[:, 2] / res.h_vec[0, 2] - 1.0)) < 1e-9


def test_secular_j2_matches_analytic_and_conserves_e_i():
    a, e, inc = 300.0, 0.8, 25.0
    tno = make_tno(a, e, inc, 40.0, 70.0)
    massless = Planet9Params(m_earth=0.0, a=500.0, e=0.3, i=15.0, om=0.0, w=0.0)
    duration_myr = 200.0
    res = integrate_etno_under_p9(tno, massless, duration_myr=duration_myr, frame="heliocentric", n_out=101)
    d_om, d_w, _ = analytical_j2_precession(a, e, inc)
    t_yr = res.t_myr * 1e6
    assert np.polyfit(t_yr, np.deg2rad(unwrap_deg(res.om)), 1)[0] == pytest.approx(d_om, rel=1e-6)
    assert np.polyfit(t_yr, np.deg2rad(unwrap_deg(res.w)), 1)[0] == pytest.approx(d_w, rel=1e-6)
    assert np.max(np.abs(res.e - e)) < 1e-8
    assert np.max(np.abs(res.i - inc)) < 1e-6
    assert np.all(res.a == a)


def test_heliocentric_indirect_term_matches_barycentric_three_body():
    """Heliocentric + indirect term must reproduce an independent barycentric integration."""
    p9 = Planet9Params(m_earth=300.0, a=400.0, e=0.3, i=25.0, om=40.0, w=70.0)
    mu, mu9 = GM_SUN, p9.gm
    m9_anom0 = 30.0
    n9 = math.sqrt((mu + mu9) / p9.a ** 3)
    r0, v0 = elements_to_cartesian(90.0, 0.3, 15.0, 10.0, 60.0, 20.0)
    duration = 5000.0

    def relative_state(t):
        return elements_to_cartesian(p9.a, p9.e, p9.i, p9.om, p9.w, m9_anom0 + math.degrees(n9 * t), mu=mu + mu9)

    def rhs(t, y):
        rel, _ = relative_state(t)
        sun = -mu9 / (mu + mu9) * rel
        planet = mu / (mu + mu9) * rel
        ds, dp = y[:3] - sun, y[:3] - planet
        acc = -mu * ds / np.linalg.norm(ds) ** 3 - mu9 * dp / np.linalg.norm(dp) ** 3
        return np.concatenate([y[3:], acc])

    rel0, vrel0 = relative_state(0.0)
    y0 = np.concatenate([r0 - mu9 / (mu + mu9) * rel0, v0 - mu9 / (mu + mu9) * vrel0])
    sol = solve_ivp(rhs, (0.0, duration), y0, method="DOP853", rtol=1e-12, atol=1e-12)
    rel_end, _ = relative_state(duration)
    r_helio_ref = sol.y[:3, -1] + mu9 / (mu + mu9) * rel_end

    res = integrate_cartesian_nbody(r0, v0, duration, p9=p9, p9_mean_anomaly_deg=m9_anom0, n_out=3)
    assert np.linalg.norm(res.r[-1] - r_helio_ref) < 1e-6
    # Dropping the indirect term would be wrong by ~ mu9/r9^2 * t^2/2, i.e. more than 1 AU here.
    assert 0.5 * mu9 / p9.ad ** 2 * duration ** 2 > 1.0


def test_secular_planet9_matches_direct_nbody():
    """Softened Gauss-wire averaging reproduces direct N-body secular rates off resonance.

    Period ratio (400/90)^1.5 = 9.37 sits between the 9:1 and 10:1 commensurabilities. (At
    a = 100 AU the exact 8:1 resonance shifts the N-body apsidal rate by ~25 %, which the secular
    model cannot represent; that is the documented limitation, not a bug.)
    """
    p9 = Planet9Params(m_earth=300.0, a=400.0, e=0.3, i=25.0, om=40.0, w=70.0)
    a, e, inc, om, w, ma = 90.0, 0.3, 15.0, 10.0, 60.0, 20.0
    p9_period = 2.0 * math.pi / math.sqrt((GM_SUN + p9.gm) / p9.a ** 3)
    n_periods, per = 36, 400
    duration = n_periods * p9_period
    r0, v0 = elements_to_cartesian(a, e, inc, om, w, ma)
    nb = integrate_cartesian_nbody(
        r0, v0, duration, j2_au2=GIANT_PLANET_J2_AU2, p9=p9, n_out=n_periods * per + 1, rtol=1e-10, atol=1e-10
    )
    sec = integrate_etno_under_p9(
        make_tno(a, e, inc, om, w, ma), p9, duration_myr=duration / 1e6,
        n_out=2 * n_periods + 1, frame="heliocentric", softening_au=1.0,
    )
    assert nb.success
    for name in ("om", "w", "i", "e"):
        y_nb, y_sec = getattr(nb, name), getattr(sec, name)
        if name in ("om", "w"):
            y_nb, y_sec = unwrap_deg(y_nb), unwrap_deg(y_sec)
        # Average the osculating N-body elements over the first and last Planet Nine period to
        # remove the periodic terms, then compare the mean rate between the window centres.
        rate_nb = (y_nb[-per:].mean() - y_nb[:per].mean()) / (duration - p9_period)
        rate_sec = (y_sec[-2] - y_sec[1]) / (duration - p9_period)
        assert rate_nb == pytest.approx(rate_sec, rel=0.01), name
    assert sec.energy_rel_drift < 1e-9


# --------------------------------------------------------------------------------------------
# Secular integrator on real objects
# --------------------------------------------------------------------------------------------


def test_barycentric_reduction_reproduces_literature_sedna(catalog):
    sedna = dyn.find_landmarks(catalog)["Sedna"]
    bary = dyn.to_barycentric(sedna)
    # Published barycentric orbit: a ~ 506 AU, q ~ 76.2 AU (heliocentric osculating a is ~7 % off).
    assert 500.0 < bary.a < 512.0
    assert bary.q == pytest.approx(76.2, abs=0.5)
    assert angdiff(bary.varpi, sedna.varpi) < 1.0
    assert abs(bary.i - sedna.i) < 0.2


def test_secular_conservation_under_planet9(catalog):
    sedna = dyn.find_landmarks(catalog)["Sedna"]
    p9 = Planet9Params(m_earth=6.0, a=500.0, e=0.3, i=17.0, om=100.0, w=150.0)
    res = integrate_etno_under_p9(sedna, p9, duration_myr=1000.0, n_out=401)
    assert res.classification in VALID_CLASSES
    assert np.ptp(res.a) == 0.0                       # semi-major axis is fixed by construction
    assert res.energy_rel_drift < 1e-6                # averaged Hamiltonian is conserved
    assert res.energy_drift_over_exchange < 1e-4      # ... to a small fraction of the J2 <-> P9 exchange
    assert res.constraint_error < 1e-5                # e.j = 0 and e^2 + j^2 = 1
    assert np.ptp(res.e) > 0.01                       # and the orbit genuinely evolves
    assert np.allclose(res.q, res.a * (1.0 - res.e))
    assert np.allclose(res.delta_varpi, dyn.wrap_180(res.varpi - p9.varpi))
    assert res.metadata["quadrature_resolved"] is True
    json.dumps(res.to_dict())


def test_default_horizon_is_reported_as_unresolved(catalog):
    sedna = dyn.find_landmarks(catalog)["Sedna"]
    p9 = Planet9Params(m_earth=6.0, a=500.0, e=0.3, i=17.0, om=100.0, w=150.0)
    res = integrate_etno_under_p9(sedna, p9)  # 5 Myr << one apsidal cycle
    assert res.t_myr[-1] == pytest.approx(5.0)
    assert res.classification == dyn.CLASS_UNRESOLVED
    assert res.resolved is False


def test_twenty_etnos_run_in_under_five_seconds(etno_sample):
    p9 = Planet9Params(m_earth=6.0, a=500.0, e=0.3, i=17.0, om=100.0, w=150.0)
    batch = (etno_sample * 2)[:20]
    assert len(batch) == 20
    start = time.perf_counter()
    results = [integrate_etno_under_p9(obj, p9) for obj in batch]
    elapsed = time.perf_counter() - start
    assert elapsed < 5.0, f"20 eTNOs took {elapsed:.2f} s"
    assert all(r.classification in VALID_CLASSES for r in results)


def test_classify_apsidal_behavior_synthetic():
    t = np.linspace(0.0, 6.0 * math.pi, 600)
    q_ok = np.full_like(t, 60.0)
    e_ok = np.full_like(t, 0.8)

    anti = dyn.classify_apsidal_behavior(dyn.wrap_180(180.0 + 40.0 * np.sin(t)), q_ok, e_ok)
    assert anti["classification"] == dyn.CLASS_ANTI_ALIGNED
    assert abs(abs(anti["libration_center_deg"]) - 180.0) < 1.0
    assert anti["libration_amplitude_deg"] == pytest.approx(40.0, abs=0.5)

    aligned = dyn.classify_apsidal_behavior(25.0 * np.sin(t), q_ok, e_ok)
    assert aligned["classification"] == dyn.CLASS_ALIGNED
    assert abs(aligned["libration_center_deg"]) < 1.0

    circ = dyn.classify_apsidal_behavior(dyn.wrap_180(60.0 * t), q_ok, e_ok)
    assert circ["classification"] == dyn.CLASS_CIRCULATION

    drift = dyn.classify_apsidal_behavior(170.0 + 2.0 * t, q_ok, e_ok)  # monotonic, < 360 deg
    assert drift["classification"] == dyn.CLASS_UNRESOLVED and drift["resolved"] is False

    q_bad = q_ok.copy()
    q_bad[300] = 29.0
    assert dyn.classify_apsidal_behavior(25.0 * np.sin(t), q_bad, e_ok)["classification"] == dyn.CLASS_UNSTABLE
    e_bad = e_ok.copy()
    e_bad[-1] = 1.0
    assert dyn.classify_apsidal_behavior(25.0 * np.sin(t), q_ok, e_bad)["classification"] == dyn.CLASS_UNSTABLE


def test_orbit_moid_known_geometries():
    # coplanar concentric circles: MOID is the radial gap
    inner = make_tno(100.0, 0.0, 0.0, 0.0, 0.0)
    moid, r9 = dyn.orbit_moid(inner, 150.0, 0.0, 0.0, 0.0, 0.0)
    assert moid[0] == pytest.approx(50.0, abs=1e-6) and r9[0] == pytest.approx(150.0)
    # perpendicular circles of equal radius intersect on the node line
    moid, _ = dyn.orbit_moid(inner, 100.0, 0.0, 90.0, 30.0, 0.0)
    assert moid[0] < 1e-3
    # brute-force comparison on random eccentric, inclined pairs
    rng = np.random.default_rng(3)
    n = 40
    a9, e9 = rng.uniform(250, 650, n), rng.uniform(0.1, 0.55, n)
    i9, om9, w9 = rng.uniform(5, 30, n), rng.uniform(0, 360, n), rng.uniform(0, 360, n)
    tno = make_tno(506.0, 0.85, 11.9, 144.4, 311.3)
    moid, _ = dyn.orbit_moid(tno, a9, e9, i9, om9, w9)
    E = np.linspace(0.0, 2.0 * math.pi, 1500, endpoint=False)
    A1, B1, C1 = (x[0] for x in dyn._ellipse_coefficients(tno.a, tno.e, tno.i, tno.om, tno.w))
    p1 = np.cos(E)[:, None] * A1 + np.sin(E)[:, None] * B1 + C1
    A9, B9, C9 = dyn._ellipse_coefficients(a9, e9, i9, om9, w9)
    for k in range(n):
        p9 = np.cos(E)[:, None] * A9[k] + np.sin(E)[:, None] * B9[k] + C9[k]
        d2 = np.sum(p1 * p1, axis=1)[:, None] + np.sum(p9 * p9, axis=1)[None, :] - 2.0 * p1 @ p9.T
        brute = math.sqrt(max(float(d2.min()), 0.0))
        assert moid[k] <= brute + 1e-6          # refined search is never worse than the grid
        assert moid[k] > brute - 5.0            # and agrees to within the brute-force grid spacing


# --------------------------------------------------------------------------------------------
# Coordinates, photometry, survey masks
# --------------------------------------------------------------------------------------------


def test_ecliptic_to_equatorial_landmarks():
    ra, dec = sky.ecliptic_to_equatorial(0.0, 0.0)                     # vernal equinox
    assert abs(dyn.wrap_180(ra)) < 1e-9 and abs(dec) < 1e-9
    ra, dec = sky.ecliptic_to_equatorial(90.0, 0.0)                    # summer solstice
    assert ra == pytest.approx(90.0, abs=1e-9) and dec == pytest.approx(23.4392911, abs=1e-9)
    ra, dec = sky.ecliptic_to_equatorial(0.0, 90.0)                    # north ecliptic pole
    assert ra == pytest.approx(270.0, abs=1e-6) and dec == pytest.approx(66.5607089, abs=1e-9)
    ra, dec = sky.ecliptic_to_equatorial(270.0, 0.0)                   # winter solstice
    assert ra == pytest.approx(270.0, abs=1e-9) and dec == pytest.approx(-23.4392911, abs=1e-9)
    ra, dec = sky.ecliptic_to_equatorial(np.array([0.0, 90.0]), np.array([0.0, 0.0]))
    assert ra.shape == (2,) and dec[1] == pytest.approx(23.4392911)


def test_equatorial_to_galactic_landmarks():
    l, b = sky.equatorial_to_galactic(266.405, -28.936)                # Galactic centre
    assert abs(dyn.wrap_180(l)) < 0.01 and abs(b) < 0.01
    _, b = sky.equatorial_to_galactic(192.8595, 27.1283)               # north Galactic pole
    assert b > 89.99
    l, b = sky.equatorial_to_galactic(86.405, 28.936)                  # anticentre
    assert l == pytest.approx(180.0, abs=0.01) and abs(b) < 0.01
    m = sky.EQUATORIAL_TO_GALACTIC_MATRIX
    assert np.allclose(m @ m.T, np.eye(3), atol=1e-12)
    assert np.linalg.det(m) == pytest.approx(1.0, abs=1e-12)


def test_aphelion_dwell_time_follows_keplers_second_law():
    e, a, n = 0.5, 500.0, 200_000
    p9 = Planet9Params(m_earth=6.0, a=a, e=e, i=15.0, om=100.0, w=150.0)
    M = np.random.default_rng(11).uniform(0.0, 360.0, n)
    obs = sky.predict_p9_observables(p9, M)
    frac = float(np.mean(obs["r_au"] > a))
    expected = 0.5 + e / math.pi
    sigma = math.sqrt(expected * (1.0 - expected) / n)
    assert abs(frac - expected) < 4.0 * sigma
    assert obs["r_au"].min() >= p9.q - 1e-9 and obs["r_au"].max() <= p9.ad + 1e-9
    # time-averaged distance of a Kepler orbit is a (1 + e^2 / 2)
    assert float(np.mean(obs["r_au"])) == pytest.approx(a * (1.0 + e * e / 2.0), rel=3e-3)


def test_predict_p9_observables_photometry_and_motion():
    p9 = Planet9Params(m_earth=6.0, a=500.0, e=0.0, i=0.0, om=0.0, w=0.0)
    obs = sky.predict_p9_observables(p9, 40.0, albedo=0.5)
    assert float(obs["r_au"]) == pytest.approx(500.0)
    assert float(obs["ecl_lon_deg"]) == pytest.approx(40.0) and abs(float(obs["ecl_lat_deg"])) < 1e-9
    diameter_km = 2.0 * sky.EARTH_RADIUS_KM * 3.0
    h_v = 5.0 * math.log10(1329.0 / (diameter_km * math.sqrt(0.5)))
    assert float(obs["V_mag"]) == pytest.approx(h_v + 5.0 * math.log10(500.0 * 499.0), abs=1e-9)
    assert 20.0 < float(obs["V_mag"]) < 21.0
    # coplanar circular orbit at opposition: rate = (v_earth - v_p9) / (r - 1)
    rate = (2.0 * math.pi - 2.0 * math.pi / math.sqrt(500.0)) / 499.0
    assert float(obs["mu_arcsec_per_hr"]) == pytest.approx(rate * sky.ARCSEC_PER_RAD / sky.HOURS_PER_YEAR, rel=1e-9)
    assert 0.2 < float(obs["mu_arcsec_per_hr"]) < 0.4
    # brighter when closer, when more reflective, and when more massive
    ecc = Planet9Params(m_earth=6.0, a=500.0, e=0.4, i=15.0, om=100.0, w=150.0)
    v = sky.predict_p9_observables(ecc, np.array([0.0, 180.0]))["V_mag"]
    assert v[0] < v[1]
    assert float(sky.predict_p9_observables(ecc, 180.0, albedo=0.7)["V_mag"]) < v[1]
    heavy = Planet9Params(m_earth=10.0, a=500.0, e=0.4, i=15.0, om=100.0, w=150.0)
    assert float(sky.predict_p9_observables(heavy, 180.0)["V_mag"]) < v[1]
    assert float(sky.p9_radius_earth(6.0)) == pytest.approx(3.0)


def test_p_detect_and_survey_masks():
    assert float(sky.p_detect(21.5, 21.5)) == pytest.approx(0.5)
    assert float(sky.p_detect(19.0, 21.5)) > 0.999 and float(sky.p_detect(24.0, 21.5)) < 1e-3
    assert float(sky.p_detect(18.0, -np.inf)) == 0.0
    grid = np.linspace(18.0, 25.0, 50)
    assert np.all(np.diff(sky.p_detect(grid, 21.5)) < 0.0)             # smooth and monotonic

    ps1, ztf, des = sky.SURVEYS
    assert (ps1.name, ztf.name, des.name) == ("Pan-STARRS1", "ZTF", "DES")
    assert float(ps1.limiting_magnitude(10.0, 20.0, 60.0)) == pytest.approx(21.5)
    assert float(ps1.limiting_magnitude(10.0, -40.0, 60.0)) == -np.inf        # south of -30
    assert float(ps1.limiting_magnitude(10.0, 20.0, 0.0)) == pytest.approx(19.0)   # mid-plane: -2.5
    assert float(ps1.limiting_magnitude(10.0, 20.0, 14.999)) == pytest.approx(20.0, abs=1e-3)
    assert float(ztf.limiting_magnitude(10.0, 20.0, 60.0)) == pytest.approx(20.5)
    assert float(ztf.limiting_magnitude(10.0, 20.0, 13.0)) == pytest.approx(20.5)  # plane band is |b| < 12
    assert float(des.limiting_magnitude(30.0, -40.0, -60.0)) == pytest.approx(23.0)
    assert float(des.limiting_magnitude(330.0, -40.0, -60.0)) == pytest.approx(23.0)
    assert float(des.limiting_magnitude(200.0, -40.0, -60.0)) == -np.inf      # outside RA range
    assert float(des.limiting_magnitude(30.0, 20.0, -60.0)) == -np.inf        # north of +5
    assert float(des.limiting_magnitude(30.0, -40.0, 10.0)) == -np.inf        # inside |b| < 20

    # independent combination: 1 - prod(1 - p_k)
    ra, dec, b, v = 30.0, -20.0, -60.0, 21.0
    p = [float(sky.p_detect(v, s.limiting_magnitude(ra, dec, b))) for s in sky.SURVEYS]
    combined = float(sky.exclusion_probability(ra, dec, b, v))
    assert combined == pytest.approx(1.0 - np.prod([1.0 - x for x in p]))
    assert combined >= max(p)
    assert float(sky.exclusion_probability(200.0, -60.0, -40.0, 18.0)) == 0.0  # no survey covers it


# --------------------------------------------------------------------------------------------
# Posterior and search map
# --------------------------------------------------------------------------------------------


def test_posterior_recovers_planted_orientation_synthetic():
    """SYNTHETIC recovery: eTNOs planted anti-aligned to varpi_9 = 250 deg, poles toward Omega = 100 deg."""
    rng = np.random.default_rng(5)
    n = 30
    a = rng.uniform(400.0, 900.0, n)
    q = rng.uniform(50.0, 80.0, n)
    varpi = 70.0 + rng.normal(0.0, 25.0, n)
    om = 100.0 + rng.normal(0.0, 15.0, n)
    inc = np.clip(18.0 + rng.normal(0.0, 4.0, n), 2.0, 40.0)
    etnos = [
        make_tno(a[k], 1.0 - q[k] / a[k], inc[k], om[k], varpi[k] - om[k], name=f"synthetic-{k}") for k in range(n)
    ]
    res = dyn.infer_p9_posterior(etnos, n_samples=20_000, seed=1, frame="heliocentric", run_audit=False)
    assert angdiff(res.quantiles["varpi"]["circular_mean"], 250.0) < 25.0
    assert angdiff(res.quantiles["om"]["circular_mean"], 100.0) < 30.0
    assert res.quantiles["varpi"]["resultant_length"] > 0.5
    assert res.libration_audit == []
    # a featureless sample must not produce a confident apsidal direction
    flat = [
        make_tno(a[k], 1.0 - q[k] / a[k], inc[k], 360.0 * k / n, (137.5 * k) % 360.0, name=f"flat-{k}")
        for k in range(n)
    ]
    res_flat = dyn.infer_p9_posterior(flat, n_samples=20_000, seed=1, frame="heliocentric", run_audit=False)
    assert res_flat.quantiles["varpi"]["resultant_length"] < res.quantiles["varpi"]["resultant_length"]


def test_infer_p9_posterior_end_to_end(posterior, etno_sample):
    res = posterior
    n = 4000
    assert res.metadata["empirical_status"] == "simulation / model-dependent inference"
    assert res.metadata["n_etnos"] == len(etno_sample) >= 10
    assert res.weights.shape == (n,) and np.all(res.weights >= 0.0)
    assert float(np.sum(res.weights)) == pytest.approx(1.0)
    assert 1.0 <= res.ess <= n
    assert res.ess == pytest.approx(1.0 / float(np.sum(res.weights ** 2)))
    assert np.all(np.isfinite(res.log_likelihood))
    assert np.allclose(sum(res.log_likelihood_terms.values()), res.log_likelihood)

    for name, (lo, hi) in dyn.P9_PRIOR_BOUNDS.items():
        assert res.samples[name].shape == (n,)
        assert res.samples[name].min() >= lo and res.samples[name].max() <= hi
    assert np.allclose(res.samples["q"], res.samples["a"] * (1.0 - res.samples["e"]))
    assert np.allclose(res.samples["ad"], res.samples["a"] * (1.0 + res.samples["e"]))
    assert np.allclose(res.samples["varpi"], (res.samples["om"] + res.samples["w"]) % 360.0)

    for name in ("m_earth", "a", "e", "i", "om", "w", "varpi", "q", "ad"):
        qd = res.quantiles[name]
        assert {"p16", "p50", "p84"} <= set(qd)
        assert qd["minus"] >= 0.0 and qd["plus"] >= 0.0
    for name in ("m_earth", "a", "e", "i", "q", "ad"):
        qd = res.quantiles[name]
        assert qd["p16"] <= qd["p50"] <= qd["p84"]

    k_map = int(np.argmax(res.log_likelihood))
    assert res.map_params == res.params_at(k_map)
    assert res.map_log_likelihood == pytest.approx(float(res.log_likelihood[k_map]))
    assert res["ess"] == res.ess
    assert len(res.resample(5, seed=0)) == 5

    present = dyn.find_landmarks(etno_sample)
    assert {"Sedna", "2012 VP113", "Leleakuhonua", "2023 KQ14", "2017 OF201", "2021 RR205"} <= set(present)
    audited = {row["landmark"]: row for row in res.libration_audit}
    assert set(audited) == set(present)
    for row in audited.values():
        assert row["classification"] in VALID_CLASSES
        assert row["duration_myr"] <= res.metadata["audit_duration_myr"] + 1e-9
        assert row["energy_rel_drift"] < 1e-5
        assert row["quadrature_resolved"] is True
        assert row["empirical_status"] == "simulation / model-dependent inference"
        if row["classification"] == dyn.CLASS_UNSTABLE:
            assert row["q_min_au"] < dyn.NEPTUNE_CROSSING_Q_AU + 1e-6
        else:
            assert row["q_min_au"] >= dyn.NEPTUNE_CROSSING_Q_AU

    json.dumps(res.to_summary_dict())
    assert "samples" in res.to_summary_dict(include_samples=True)


def test_posterior_is_reproducible_and_seed_dependent(etno_sample):
    a = dyn.infer_p9_posterior(etno_sample, n_samples=500, seed=3, run_audit=False)
    b = dyn.infer_p9_posterior(etno_sample, n_samples=500, seed=3, run_audit=False)
    c = dyn.infer_p9_posterior(etno_sample, n_samples=500, seed=4, run_audit=False)
    assert np.array_equal(a.weights, b.weights)
    assert not np.array_equal(a.samples["a"], c.samples["a"])


def test_generate_search_map_end_to_end(posterior, search_map):
    m = search_map
    assert m.metadata["empirical_status"] == "simulation / model-dependent inference"
    assert "not raw pixel-level" in m.metadata["mask_disclaimer"]
    assert 0.0 < m.excluded_fraction < 1.0
    assert m.excluded_fraction + m.surviving_fraction == pytest.approx(1.0)
    assert set(m.per_survey_excluded_fraction) == {"Pan-STARRS1", "ZTF", "DES"}
    assert max(m.per_survey_excluded_fraction.values()) <= m.excluded_fraction + 1e-12
    assert m.excluded_fraction <= sum(m.per_survey_excluded_fraction.values()) + 1e-12

    assert m.ra_edges[0] == 0.0 and m.ra_edges[-1] == 360.0 and len(m.ra_edges) == 25
    assert m.dec_edges[0] == -90.0 and m.dec_edges[-1] == 90.0 and len(m.dec_edges) == 19
    assert m.prior_grid.shape == m.surviving_grid.shape == (18, 24)
    assert float(m.prior_grid.sum()) == pytest.approx(1.0)
    assert float(m.surviving_grid.sum()) == pytest.approx(m.surviving_fraction)
    assert np.all(m.surviving_grid <= m.prior_grid + 1e-15)

    assert set(m.albedo_sensitivity) == {"0.3", "0.5", "0.7"}
    exc = [m.albedo_sensitivity[k]["excluded_fraction"] for k in ("0.3", "0.5", "0.7")]
    assert exc[0] < exc[1] < exc[2]                      # brighter planet -> more of it excluded
    assert exc[1] == pytest.approx(m.excluded_fraction)

    assert 1 <= len(m.tiles) <= 12
    masses = [t.prob_mass_surviving for t in m.tiles]
    assert masses == sorted(masses, reverse=True)
    assert [t.rank for t in m.tiles] == list(range(1, len(m.tiles) + 1))
    for t in m.tiles:
        assert 0.0 < t.prob_mass_surviving <= t.prob_mass_unmasked + 1e-15
        assert 0.0 <= t.ra_center_deg <= 360.0 and -90.0 <= t.dec_center_deg <= 90.0
        assert -90.0 <= t.gal_lat_deg <= 90.0
        assert 100.0 < t.median_r_au < 1100.0
        assert 15.0 < t.median_V_mag < 27.0
        assert 0.05 < t.median_motion_arcsec_hr < 1.5
        assert ("Rubin LSST" in t.recommended_facility) == (
            t.dec_center_deg < 10.0 or "northern-ecliptic" in t.recommended_facility
        )
        k_dec = int(np.searchsorted(m.dec_edges, t.dec_center_deg) - 1)
        k_ra = int(np.searchsorted(m.ra_edges, t.ra_center_deg) - 1)
        assert m.surviving_grid[k_dec, k_ra] == pytest.approx(t.prob_mass_surviving)

    summary = m.to_summary_dict()
    text = json.dumps(summary)
    back = json.loads(text)
    for key in ("ra_edges", "dec_edges", "prior_grid", "surviving_grid", "tiles", "albedo_sensitivity"):
        assert key in back
    assert len(back["prior_grid"]) == 18 and len(back["prior_grid"][0]) == 24

    again = sky.generate_search_map(posterior)
    assert again.excluded_fraction == m.excluded_fraction      # seeded -> reproducible


def test_recommend_facility_rules():
    assert sky.recommend_facility(-25.0, 45.0, 21.0) == "Rubin LSST"
    assert "shift-and-stack" in sky.recommend_facility(-25.0, 45.0, 24.6)
    assert "DECam" in sky.recommend_facility(-25.0, 5.0, 21.0)
    assert "NIR" in sky.recommend_facility(35.0, -3.0, 21.0)
    assert sky.recommend_facility(45.0, 40.0, 21.0) == "Subaru HSC"
    assert sky.recommend_facility(15.0, 40.0, 21.0).startswith("Subaru HSC")
