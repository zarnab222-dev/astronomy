import io
import json
import math
import urllib.error

import numpy as np
import pytest
from scipy.integrate import quad

from planet9 import infrared as ir


def _sb_integral_ratio(m_earth, r_au, bond_albedo=0.45, delta_au=None):
    radius_earth, t_eff = ir.ice_giant_radius_and_teff(m_earth, r_au, bond_albedo)
    delta = r_au if delta_au is None else delta_au
    nu_peak = 5.879e10 * t_eff  # Wien peak of B_nu, Hz

    def integrand(log_nu):
        nu = math.exp(log_nu)
        wavelength_um = ir.C_LIGHT / nu * 1e6
        return float(ir.thermal_flux_density_jy(m_earth, r_au, wavelength_um, bond_albedo, delta_au)) * ir.JY * nu

    lo, hi = math.log(nu_peak * 1e-6), math.log(nu_peak * 60.0)
    numeric, _ = quad(integrand, lo, hi, points=[math.log(nu_peak)], epsabs=0.0, epsrel=1e-12, limit=500)
    expected = ir.SIGMA_SB * t_eff**4 * (radius_earth * ir.R_EARTH_M / (delta * ir.AU_M)) ** 2
    return numeric / expected


@pytest.mark.parametrize("m_earth,r_au,delta_au", [(6.0, 400.0, None), (10.0, 250.0, 249.0), (5.0, 800.0, None)])
def test_stefan_boltzmann_conservation(m_earth, r_au, delta_au):
    assert abs(_sb_integral_ratio(m_earth, r_au, delta_au=delta_au) - 1.0) < 1e-4


def test_planck_limits_and_overflow_safety():
    T = 42.0
    nu_rj = 1e8
    rj = 2.0 * nu_rj**2 * ir.K_BOLTZMANN * T / ir.C_LIGHT**2
    assert ir.planck_B_nu(nu_rj, T) == pytest.approx(rj, rel=1e-5)
    nu = 1e14
    x = ir.H_PLANCK * nu / (ir.K_BOLTZMANN * T)
    assert x > 100
    wien = 2.0 * ir.H_PLANCK * nu**3 / ir.C_LIGHT**2 * math.exp(-x)
    assert ir.planck_B_nu(nu, T) == pytest.approx(wien, rel=1e-12)
    with np.errstate(all="raise"):
        extreme = ir.planck_B_nu(np.array([1e15, 1e17]), np.array([1.0, 1.0]))
    assert np.all(np.isfinite(extreme)) and np.all(extreme == 0.0)
    assert ir.planck_B_nu(1e12, 0.0) == 0.0


def test_flux_scales_exactly_as_inverse_square_of_observer_distance():
    f1 = ir.thermal_flux_density_jy(6.0, 400.0, 2000.0, delta_au=300.0)
    f2 = ir.thermal_flux_density_jy(6.0, 400.0, 2000.0, delta_au=600.0)
    assert f1 / f2 == pytest.approx(4.0, rel=1e-12)


def test_flux_scales_as_inverse_square_in_heliocentric_distance_when_t_int_dominates():
    # bond albedo 1 => T_eq = 0 => T_eff = T_int exactly; r^-2 is exact at every wavelength.
    for wl in (25.5, 90.0, 2000.0):
        f300 = ir.thermal_flux_density_jy(6.0, 300.0, wl, bond_albedo=1.0)
        f600 = ir.thermal_flux_density_jy(6.0, 600.0, wl, bond_albedo=1.0)
        assert f300 / f600 == pytest.approx(4.0, rel=1e-12)
    # default albedo: solar heating perturbs mm flux by < 1% beyond 300 AU.
    f300 = ir.thermal_flux_density_jy(6.0, 300.0, 2000.0)
    f600 = ir.thermal_flux_density_jy(6.0, 600.0, 2000.0)
    assert f300 / f600 == pytest.approx(4.0, rel=1e-2)
    # reflected light, by contrast, falls as r^-4.
    r300 = ir.reflected_flux_density_jy(6.0, 300.0, 3.4)
    r600 = ir.reflected_flux_density_jy(6.0, 600.0, 3.4)
    assert r300 / r600 == pytest.approx(16.0, rel=1e-12)


def test_teff_monotone_in_mass_and_converges_to_t_int():
    masses = np.linspace(2.0, 20.0, 40)
    teffs = [ir.ice_giant_radius_and_teff(m, 400.0).t_eff_k for m in masses]
    assert np.all(np.diff(teffs) > 0)
    radii = [ir.ice_giant_radius_earth(m) for m in masses]
    assert np.all(np.diff(radii) > 0)
    for m in (5.0, 10.0):
        t_int = ir.internal_temperature_k(m)
        gaps = [ir.ice_giant_radius_and_teff(m, r).t_eff_k - t_int for r in (100.0, 1e3, 1e4, 1e6)]
        assert np.all(np.diff(gaps) < 0) and gaps[0] > 0 and gaps[-1] / t_int < 1e-9
        # gap ~ T_eq^4 / (4 T_int^3) ~ r^-2 asymptotically: x100 smaller per decade in r
        assert gaps[2] / gaps[3] == pytest.approx(1e4, rel=1e-3)
    assert ir.internal_temperature_k(5.0) == pytest.approx(40.0)
    assert ir.internal_temperature_k(10.0) == pytest.approx(47.0)
    assert ir.ice_giant_radius_earth(5.0) == pytest.approx(3.0)
    assert ir.ice_giant_radius_earth(10.0) == pytest.approx(3.7)
    # solar T_eq sanity: 278.6 K * (1-A)^0.25 at 1 AU (full redistribution)
    assert ir.equilibrium_temperature_k(1.0, 0.0) == pytest.approx(278.6, abs=0.5)


def test_fiducial_fluxes_against_literature_scales():
    m, r = 6.0, 400.0
    _, t_eff = ir.ice_giant_radius_and_teff(m, r)
    assert 41.0 < t_eff < 43.0
    f150_mjy = ir.thermal_flux_density_jy(m, r, ir.FACILITIES["ACT_150"].wavelength_um) * 1e3
    assert 1.0 < f150_mjy < 10.0  # ~9.5 mJy: below ACT's 30-60 mJy, well above CMB-S4's 1-2 mJy
    assert f150_mjy < ir.FACILITIES["ACT_150"].limit_5sigma_mjy
    assert f150_mjy > ir.FACILITIES["CMBS4_150"].limit_5sigma_mjy
    # AKARI 90 um sits near the 42 K B_nu peak (~120 um): exact blackbody gives ~0.44 Jy, i.e.
    # O(100 mJy - 1 Jy), NOT 10-100 mJy. Still just below the ~0.55 Jy FIS limit at 400 AU.
    f90_mjy = ir.thermal_flux_density_jy(m, r, 90.0) * 1e3
    assert 100.0 < f90_mjy < 1000.0
    assert f90_mjy < ir.FACILITIES["AKARI_90"].limit_5sigma_mjy


def test_max_detectable_distance():
    r_s4 = ir.max_detectable_distance_au(6.0, "CMB-S4")
    r_act = ir.max_detectable_distance_au(6.0, "ACT")
    r_akari = ir.max_detectable_distance_au(6.0, "AKARI 90um")
    r_w4 = ir.max_detectable_distance_au(6.0, "WISE W4")
    r_miri = ir.max_detectable_distance_au(6.0, "JWST MIRI")
    r_spt = ir.max_detectable_distance_au(6.0, "SPT-3G")
    assert r_w4 < r_act < r_akari < r_spt < r_s4 < r_miri
    # at r_max the facility sees exactly 5 sigma
    fac = ir.resolve_facility("CMB-S4")
    assert ir.thermal_flux_density_jy(6.0, r_s4, fac.wavelength_um) * 1e3 == pytest.approx(fac.limit_5sigma_mjy, rel=1e-9)
    # r^-2 law: 4x deeper => 2x farther (exact with T_eq = 0); optical r^-4 would give sqrt(2)
    r1 = ir.max_detectable_distance_au(6.0, "CMBS4_150", bond_albedo=1.0, limit_5sigma_mjy=2.0)
    r4 = ir.max_detectable_distance_au(6.0, "CMBS4_150", bond_albedo=1.0, limit_5sigma_mjy=0.5)
    assert r4 / r1 == pytest.approx(2.0, rel=1e-8)
    assert ir.max_detectable_distance_au(6.0, "CMBS4_150", r_max_au=500.0) == math.inf
    assert math.isnan(ir.max_detectable_distance_au(6.0, "WISE_W3"))
    with pytest.raises(KeyError):
        ir.resolve_facility("Hubble")


def test_evaluate_multiband_detectability_is_strict_json():
    out = ir.evaluate_multiband_detectability(6.0, 400.0)
    text = json.dumps(out, allow_nan=False)
    back = json.loads(text)
    assert back["empirical_tag"] == "simulation / blackbody thermal cooling model (Fortney et al. 2016 scaling)"
    assert set(back["bands"]) == set(ir.FACILITIES)
    for band in back["bands"].values():
        assert band["snr"] == pytest.approx(5.0 * band["ratio_to_limit"])
        assert band["detectable_5sigma"] == (band["ratio_to_limit"] >= 1.0)
    assert "CMBS4_150" in back["detectable_by"] and "JWST_MIRI_F2550W" in back["detectable_by"]
    assert "ACT_150" not in back["detectable_by"]
    w1 = back["bands"]["WISE_W1"]
    assert w1["flux_reflected_mjy"] > w1["flux_thermal_mjy"]  # Wien tail is negligible at 3.4 um
    assert back["bands"]["ACT_150"]["flux_reflected_mjy"] == 0.0
    # optional non-equilibrium W1/W2 mode raises 3-5 um thermal flux via a brightness temperature
    hot = ir.evaluate_multiband_detectability(6.0, 400.0, w1w2_brightness_temperature_k=120.0)
    assert hot["bands"]["WISE_W2"]["flux_thermal_mjy"] > 1e6 * max(back["bands"]["WISE_W2"]["flux_thermal_mjy"], 1e-300)
    assert hot["bands"]["ACT_150"]["flux_total_mjy"] == back["bands"]["ACT_150"]["flux_total_mjy"]
    json.dumps(hot, allow_nan=False)


class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_irsa_allwise_query_success_and_cache(monkeypatch):
    ir._cached_allwise_count.cache_clear()
    calls = []

    def fake_urlopen(request, timeout):
        calls.append(request.full_url)
        return _FakeResponse(b"n\n42\n")

    monkeypatch.setattr(ir.urllib.request, "urlopen", fake_urlopen)
    out = ir.query_irsa_allwise_count(10.0, -20.0, 30.0)
    again = ir.query_irsa_allwise_count(10.0, -20.0, 30.0)
    assert out["ok"] and out["count"] == 42 and again["count"] == 42
    assert len(calls) == 1 and calls[0].startswith(ir.IRSA_TAP_SYNC_URL)
    assert "allwise_p3as_psd" in out["adql"]
    ir._cached_allwise_count.cache_clear()


def test_irsa_allwise_query_offline_fallback(monkeypatch):
    ir._cached_allwise_count.cache_clear()

    def offline(request, timeout):
        raise urllib.error.URLError("no network")

    monkeypatch.setattr(ir.urllib.request, "urlopen", offline)
    out = ir.query_irsa_allwise_count(10.0, -20.0)
    assert out["ok"] is False and out["count"] is None and "URLError" in out["error"]
    json.dumps(out)
    with pytest.raises(ValueError):
        ir.query_irsa_allwise_count(10.0, 95.0)
    ir._cached_allwise_count.cache_clear()
