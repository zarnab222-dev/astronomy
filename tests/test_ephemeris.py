"""Tests for heliocentric->barycentric element conversion and the Cassini tidal-quadrupole model."""

from __future__ import annotations

import math

import numpy as np
import pytest

from planet9.catalog import DEFAULT_DATA_PATH, TNOObject, load_catalog
from planet9.ephemeris import (
    AU_PER_DAY_TO_M_S,
    CASSINI_MODEL_TAG,
    GM_SUN_AU3_D2,
    GM_SUN_AU3_YR2,
    M_EARTH_SUN,
    MU_BARY_AU3_D2,
    OBLIQUITY_J2000_DEG,
    barycentric_shift_diagnostics,
    cassini_ephemeris_loglike,
    cassini_range_residual_meters,
    cassini_residual_analysis,
    convert_catalog_to_barycentric,
    elements_to_state,
    evaluate_ephemeris_sky_grid,
    exclusion_probability,
    from_barycentric_tno,
    r_min_au,
    saturn_tidal_acceleration,
    solve_kepler,
    ssb_offset,
    state_to_elements,
    tidal_tensor,
    to_barycentric_tno,
)


def _tno(pdes: str, a: float, e: float, i: float, om: float, w: float, ma: float, epoch: float = 2461200.5) -> TNOObject:
    return TNOObject(
        pdes=pdes, full_name=pdes, a=a, e=e, i=i, q=a * (1 - e), ad=a * (1 + e),
        om=om, w=w, ma=ma, epoch_jd=epoch, H=6.0, data_arc_days=3000, n_obs_used=60,
        condition_code=2, first_obs=None, last_obs=None, orbit_class="TNO",
    )


@pytest.fixture(scope="module")
def catalog() -> list[TNOObject]:
    if not DEFAULT_DATA_PATH.exists():
        pytest.skip("cached JPL catalog not present")
    objs, _ = load_catalog(refresh=False)
    return objs


# ---------------------------------------------------------------- two-body / frame tests

@pytest.mark.parametrize("e", [0.0, 0.3, 0.85, 0.98, 0.9995])
def test_kepler_solver_residual(e: float) -> None:
    for m in np.linspace(-7.0, 7.0, 57):
        ecc = solve_kepler(float(m), e)
        assert abs(ecc - e * math.sin(ecc) - m) < 1e-12


def test_elements_state_round_trip_elliptic_and_hyperbolic() -> None:
    cases = [
        (250.0, 0.73, 11.0, 72.0, 198.7, 356.6),
        (543.7, 0.8599, 11.93, 144.51, 311.1, 358.6),
        (40.0, 0.05, 2.0, 10.0, 20.0, 180.0),
        (-500.0, 1.02, 30.0, 200.0, 45.0, 0.3),
    ]
    for a, e, i, om, w, ma in cases:
        r, v = elements_to_state(a, e, i, om, w, ma, GM_SUN_AU3_D2)
        el = state_to_elements(r, v, GM_SUN_AU3_D2)
        assert el.a == pytest.approx(a, rel=1e-10)
        assert el.e == pytest.approx(e, abs=1e-12)
        assert el.i == pytest.approx(i, abs=1e-9)
        assert (el.om - om + 180) % 360 - 180 == pytest.approx(0.0, abs=1e-8)
        assert (el.w - w + 180) % 360 - 180 == pytest.approx(0.0, abs=1e-8)
        assert (el.ma - ma + 180) % 360 - 180 == pytest.approx(0.0, abs=1e-8)


def test_ssb_offset_physical_range_1990_2030() -> None:
    jds = np.linspace(2447892.5, 2462502.5, 600)  # 1990-01-01 .. 2030-01-01
    r = np.array([np.linalg.norm(ssb_offset(jd)[0]) for jd in jds])
    v = np.array([np.linalg.norm(ssb_offset(jd)[1]) for jd in jds]) * AU_PER_DAY_TO_M_S
    # The Sun passes within ~0.0003 AU of the SSB in early 1990 (Jupiter opposite Saturn+Uranus+Neptune),
    # so a hard 0.001 AU lower bound would be unphysical; check the envelope instead.
    assert r.max() <= 0.012 and r.max() > 0.008
    assert np.mean(r >= 0.001) > 0.9
    assert r.min() < 0.001 and 1989.5 < 2000.0 + (jds[np.argmin(r)] - 2451545.0) / 365.25 < 1991.0
    assert v.min() >= 8.0 and v.max() <= 18.0


def test_ssb_offset_matches_de405_sun_at_j2000() -> None:
    # DE405 barycentric Sun at J2000 (ICRF equatorial): (-7.137e-3, -2.644e-3, -9.21e-4) AU.
    r_ssb, _ = ssb_offset(2451545.0)
    eps = math.radians(OBLIQUITY_J2000_DEG)
    rot = np.array([[1, 0, 0], [0, math.cos(eps), -math.sin(eps)], [0, math.sin(eps), math.cos(eps)]])
    sun_eq = -(rot @ r_ssb)
    np.testing.assert_allclose(sun_eq, [-7.137e-3, -2.644e-3, -9.21e-4], atol=3e-5)


def test_barycentric_round_trip() -> None:
    obj = _tno("synthetic", 400.0, 0.85, 18.0, 110.0, 300.0, 3.0)
    bary = to_barycentric_tno(obj)
    back = from_barycentric_tno(bary)
    assert back.a == pytest.approx(obj.a, rel=1e-9)
    assert back.e == pytest.approx(obj.e, abs=1e-11)
    assert back.i == pytest.approx(obj.i, abs=1e-9)
    assert back.varpi == pytest.approx(obj.varpi, abs=1e-8)
    assert back.ma == pytest.approx(obj.ma, abs=1e-8)
    assert bary.pdes == obj.pdes and bary.epoch_jd == obj.epoch_jd
    # barycentric state is exactly hel - ssb offset
    r_b, v_b = elements_to_state(bary.a, bary.e, bary.i, bary.om, bary.w, bary.ma, MU_BARY_AU3_D2)
    r_h, v_h = elements_to_state(obj.a, obj.e, obj.i, obj.om, obj.w, obj.ma, GM_SUN_AU3_D2)
    r_ssb, v_ssb = ssb_offset(obj.epoch_jd)
    np.testing.assert_allclose(r_b, r_h - r_ssb, atol=1e-10)
    np.testing.assert_allclose(v_b, v_h - v_ssb, atol=1e-14)


def test_catalog_conversion_on_real_jpl_data(catalog: list[TNOObject]) -> None:
    assert len(catalog) == 1832
    bary = convert_catalog_to_barycentric(catalog)
    assert len(bary) == len(catalog)
    for b in bary:
        assert all(math.isfinite(x) for x in (b.a, b.e, b.i, b.q, b.om, b.w, b.ma))
        assert 0.0 < b.e < 1.0
    dq = np.array([b.q - h.q for h, b in zip(catalog, bary)])
    assert np.median(np.abs(dq)) < 0.1
    assert np.quantile(np.abs(dq), 0.95) < 0.5
    high = [(h, b) for h, b in zip(catalog, bary) if h.a > 250.0]
    frac = np.array([abs(b.a - h.a) / h.a for h, b in high])
    assert np.median(frac) > 0.01  # >1% shift typical for a > 250 AU
    lo = [(h, b) for h, b in zip(catalog, bary) if h.a < 60.0]
    assert np.median([abs(b.a - h.a) / h.a for h, b in lo]) < 0.01


def test_2023_kq14_and_landmarks(catalog: list[TNOObject]) -> None:
    diag = barycentric_shift_diagnostics(catalog)
    lm = diag["landmarks"]
    kq = lm["2023 KQ14 (Ammonite)"]
    assert kq["a_hel"] < 250.0 < kq["a_bary"]
    assert 250.0 < kq["a_bary"] < 255.0  # published barycentric a ~ 252 AU
    assert abs(kq["dq"]) < 0.2
    assert "2023 KQ14" in {r["pdes"] for r in diag["boundary_crossers"]}
    sedna = lm["Sedna"]
    assert 495.0 < sedna["a_bary"] < 515.0  # barycentric Sedna a ~ 506 AU
    assert abs(sedna["dq"]) < 0.1 and abs(sedna["dvarpi"]) < 0.5
    vp = lm["2012 VP113"]
    assert 255.0 < vp["a_bary"] < 270.0
    assert diag["n_unbound_bary"] == 0
    assert diag["detached"]["max_abs_dq_au"] < 0.5


# ---------------------------------------------------------------- tidal quadrupole tests

def test_tidal_scaling_trace_and_eigenstructure() -> None:
    u = np.array([0.3, -0.5, 0.81])
    u /= np.linalg.norm(u)
    r_sat = np.array([9.0, 2.0, -0.3])
    a1, a1_ms2 = saturn_tidal_acceleration(r_sat, 6.0, 400.0, u)
    a2, _ = saturn_tidal_acceleration(r_sat, 12.0, 800.0, u)
    np.testing.assert_allclose(a2, a1 * 2.0 / 8.0, rtol=1e-13)  # exact m / r^3 scaling
    np.testing.assert_allclose(a1_ms2, a1 * 1.495978707e11 / (365.25 * 86400.0) ** 2, rtol=1e-13)

    T = tidal_tensor(6.0, 400.0, u)
    assert abs(np.trace(T)) < 1e-15 * np.abs(T).max() * 10  # divergence-free field
    np.testing.assert_allclose(T, T.T, atol=0)

    k = GM_SUN_AU3_YR2 * 6.0 * M_EARTH_SUN / 400.0**3
    rs = 9.537
    along, _ = saturn_tidal_acceleration(rs * u, 6.0, 400.0, u)
    np.testing.assert_allclose(along, 2.0 * k * rs * u, rtol=1e-12)  # radial stretching
    perp = np.cross(u, [0.0, 0.0, 1.0])
    perp /= np.linalg.norm(perp)
    across, _ = saturn_tidal_acceleration(rs * perp, 6.0, 400.0, u)
    np.testing.assert_allclose(across, -k * rs * perp, rtol=1e-12, atol=1e-22)  # transverse compression


def test_cassini_residual_linear_scaling_and_absorption() -> None:
    base = cassini_residual_analysis(6.0, 400.0, 90.0, -10.0)
    scaled = cassini_residual_analysis(9.0, 400.0 * 1.5 ** (1 / 3), 90.0, -10.0)  # m/r^3 unchanged
    assert scaled.sigma_range_m == pytest.approx(base.sigma_range_m, rel=1e-10)
    double = cassini_range_residual_meters(12.0, 400.0, 90.0, -10.0)
    assert double == pytest.approx(2.0 * base.sigma_range_m, rel=1e-10)
    far = cassini_range_residual_meters(6.0, 800.0, 90.0, -10.0)
    assert far == pytest.approx(base.sigma_range_m / 8.0, rel=1e-10)
    # orbital-element refit absorbs most of the raw displacement (~10x or more)
    assert base.sigma_range_m < base.raw_rms_m / 5.0
    for basis in ("stm", "harmonic"):
        for obs in ("earth_range", "radial"):
            res = cassini_residual_analysis(6.0, 400.0, 30.0, 5.0, observable=obs, fit_basis=basis)
            assert res.sigma_range_m < res.raw_rms_m
    assert base.tag == CASSINI_MODEL_TAG


def test_cassini_residual_magnitudes() -> None:
    for r9 in (300.0, 400.0, 450.0):
        for lon, lat in ((90.0, 0.0), (60.0, -15.0), (200.0, 20.0)):
            s = cassini_range_residual_meters(6.0, r9, lon, lat)
            assert 5.0 < s < 500.0, (r9, lon, lat, s)
    assert cassini_range_residual_meters(6.0, 1500.0, 90.0, 0.0) < 1.0
    grid_far = evaluate_ephemeris_sky_grid(m_earth=6.0, r_9_au=1500.0)
    assert np.median(grid_far["sigma_range_m"]) < 1.0
    assert grid_far["sigma_range_m"].max() < 3.0


def test_loglike_exclusion_and_sky_grid() -> None:
    near = cassini_ephemeris_loglike(6.0, 250.0, 90.0, 0.0)
    far = cassini_ephemeris_loglike(6.0, 1500.0, 90.0, 0.0)
    assert near < far <= 0.0 and far > -0.01
    assert exclusion_probability(6.0, 250.0, 90.0, 0.0) > 0.95
    assert exclusion_probability(6.0, 1500.0, 90.0, 0.0) < 0.05

    grid = evaluate_ephemeris_sky_grid(m_earth=6.0, r_9_au=400.0, ra_step_deg=15.0, dec_step_deg=10.0)
    assert grid["sigma_range_m"].shape == (19, 24) == grid["r_min_au"].shape
    assert grid["tag"] == CASSINI_MODEL_TAG
    # r_min is exactly where sigma crosses 30 m: sigma(r_min) = 30
    ra, dec = 45.0, 20.0
    rmin = float(r_min_au(ra, dec, 6.0))
    eps = math.radians(OBLIQUITY_J2000_DEG)
    x, y, z = (math.cos(math.radians(dec)) * math.cos(math.radians(ra)),
               math.cos(math.radians(dec)) * math.sin(math.radians(ra)), math.sin(math.radians(dec)))
    ye, ze = math.cos(eps) * y + math.sin(eps) * z, -math.sin(eps) * y + math.cos(eps) * z
    lon, lat = math.degrees(math.atan2(ye, x)), math.degrees(math.asin(ze))
    assert cassini_range_residual_meters(6.0, rmin, lon, lat) == pytest.approx(30.0, rel=1e-8)
    # antipodal symmetry of a quadrupole
    assert float(r_min_au(ra + 180.0, -dec, 6.0)) == pytest.approx(rmin, rel=1e-9)
    # heavier planet must sit farther out
    assert np.all(evaluate_ephemeris_sky_grid(m_earth=10.0)["r_min_au"] > grid["r_min_au"])
