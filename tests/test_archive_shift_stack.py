"""Tests for the shift-and-stack detector (synthetic benchmark simulation) and archive helpers."""

from __future__ import annotations

import json
import math
import time
import urllib.error

import numpy as np
import pytest

from planet9 import archive
from planet9.archive import (
    ArchiveUnavailableError,
    build_observing_manifest,
    cone_area_sq_deg,
    galactic_to_icrs,
    icrs_to_galactic,
    query_gaia_stellar_density,
)
from planet9.shift_stack import (
    FWHM_PER_SIGMA,
    SYNTHETIC_TAG,
    benchmark_completeness_vs_crowding,
    estimated_depth_gain_mag,
    matched_filter_snr,
    max_velocity_grid_step,
    parallactic_velocity_arcsec_per_hr,
    shift_and_stack_search,
    simulate_multi_epoch_stack,
)

PSF_SIGMA = 1.5
BASELINE_HR = 6.0
DV = max_velocity_grid_step(FWHM_PER_SIGMA * PSF_SIGMA, BASELINE_HR)  # pix/hr, Nyquist step
VX_GRID = 1.2 + DV * np.arange(-4, 5)  # 9 x 9 velocity grid
VY_GRID = 0.5 + DV * np.arange(-4, 5)
VX_TRUE = 1.2 + 0.3 * DV  # deliberately off-node
VY_TRUE = 0.5 - 0.2 * DV


# ---------------------------------------------------------------------------
# kinematics
# ---------------------------------------------------------------------------


def test_parallactic_velocity_r400_opposition():
    v = parallactic_velocity_arcsec_per_hr(400.0)
    # ~148/r shorthand = 0.370"/hr; exact circular geometry includes the body's own orbital
    # motion and the 1 AU offset: 147.8 * (1 - 400**-0.5) / 399 = 0.352"/hr.
    assert abs(v - 0.37) < 0.025
    assert v == pytest.approx(147.8 * (1 - 400**-0.5) / 399.0, rel=2e-3)
    # exact rates span 0.237-0.474"/hr over r = 600-300 AU (148/r gives 0.247-0.493)
    assert 0.22 < parallactic_velocity_arcsec_per_hr(600.0) < v < parallactic_velocity_arcsec_per_hr(300.0) < 0.50
    # near quadrature the reflex motion nearly cancels (stationary point region)
    assert parallactic_velocity_arcsec_per_hr(400.0, 90.0) < 0.1 * v


def test_velocity_grid_step_and_depth_gain():
    assert max_velocity_grid_step(1.0, 4.0) == pytest.approx(0.125)
    # smear at the grid half-step over the full baseline stays <= 0.5 FWHM
    assert max_velocity_grid_step(1.0, 4.0) * 4.0 <= 0.5 + 1e-12
    assert estimated_depth_gain_mag(16) == pytest.approx(1.505, abs=1e-3)


# ---------------------------------------------------------------------------
# shift-and-stack recovery (synthetic benchmark simulation)
# ---------------------------------------------------------------------------


def test_shift_and_stack_recovers_subthreshold_mover():
    """Ensemble of 10 realizations: snr_single = 2.0, 16 frames, field stars + cosmic rays.

    Per-realization velocity precision is noise-limited: the Cramer-Rao bound at stacked SNR ~8
    is ~0.5 Nyquist grid step (1 sigma per axis), so "<= 1 step on both axes" cannot hold in
    every realization even for an ideal estimator. The test asserts ensemble behavior plus the
    strict criterion in at least half the realizations.
    """
    rows = []
    for seed in range(10):
        sim = simulate_multi_epoch_stack(
            star_density_per_sq_deg=2.0e5, cosmic_ray_rate=2.0, snr_single_frame=2.0,
            vx_pix_hr=VX_TRUE, vy_pix_hr=VY_TRUE, baseline_hr=BASELINE_HR, seed=seed,
        )
        assert sim.metadata["tag"] == SYNTHETIC_TAG
        # invisible in single frames: median per-frame matched-filter SNR at the true track
        mf = matched_filter_snr(sim.frames, PSF_SIGMA, sim.variance)
        track = [sim.truth_position(t) for t in sim.times_hr]
        single = np.nanmedian([mf[i, int(round(y)), int(round(x))] for i, (x, y) in enumerate(track)])
        assert single < 3.5

        res = shift_and_stack_search(sim.frames, sim.times_hr, VX_GRID, VY_GRID, PSF_SIGMA, 3.5, variance=sim.variance)
        xt, yt = sim.truth_position(res.t_ref_hr)
        pos_err = math.hypot(res.x - xt, res.y - yt)
        rows.append((pos_err, abs(res.vx - VX_TRUE) / DV, abs(res.vy - VY_TRUE) / DV, res.snr_stacked, res.elapsed_s))
    a = np.array(rows)
    strict = (a[:, 0] <= 1.0) & (a[:, 1] <= 1.0) & (a[:, 2] <= 1.0) & (a[:, 3] > 6.0)

    assert np.all(a[:, 0] <= 1.5), "top detection must be the injected source in every realization"
    assert np.all(a[:, 3] > 5.5)
    assert np.median(a[:, 0]) <= 1.0
    assert np.median(a[:, 1]) <= 1.0 and np.median(a[:, 2]) <= 1.0
    assert np.median(a[:, 3]) > 6.0
    assert strict.sum() >= 5
    assert a[:, 4].max() < 1.0, "48x48x16 cube over a 9x9 velocity grid must search in < 1 s"


def test_cosmic_rays_do_not_trigger_false_detections():
    sim = simulate_multi_epoch_stack(
        star_density_per_sq_deg=0.0, cosmic_ray_rate=4.0, cosmic_ray_counts=(50.0, 500.0),
        snr_single_frame=None, baseline_hr=BASELINE_HR, seed=7,
    )
    frames = sim.frames.copy()
    # adversarial: bright single-pixel hits placed exactly along a grid-velocity track
    dt = sim.times_hr - sim.times_hr.mean()
    for i in (2, 7, 12):
        frames[i, int(round(24 + VY_GRID[4] * dt[i])), int(round(24 + VX_GRID[4] * dt[i]))] += 400.0 * 30.0

    naive = shift_and_stack_search(frames, sim.times_hr, VX_GRID, VY_GRID, PSF_SIGMA, None,
                                   variance=sim.variance, local_noise=False)
    robust = shift_and_stack_search(frames, sim.times_hr, VX_GRID, VY_GRID, PSF_SIGMA, 3.5, variance=sim.variance)
    assert naive.snr_stacked > 8.0, "the threat is real: an unclipped mean stack fires on cosmic rays"
    assert robust.snr_stacked < 5.5
    assert not [c for c in robust.candidates if c["snr_stacked"] >= 5.5]

    # with a real mover present, the cosmic rays must not outrank it
    sim2 = simulate_multi_epoch_stack(
        star_density_per_sq_deg=0.0, cosmic_ray_rate=4.0, cosmic_ray_counts=(50.0, 500.0),
        snr_single_frame=2.5, vx_pix_hr=VX_TRUE, vy_pix_hr=VY_TRUE, baseline_hr=BASELINE_HR, seed=8,
    )
    res = shift_and_stack_search(sim2.frames, sim2.times_hr, VX_GRID, VY_GRID, PSF_SIGMA, 3.5, variance=sim2.variance)
    xt, yt = sim2.truth_position(res.t_ref_hr)
    assert math.hypot(res.x - xt, res.y - yt) <= 1.5
    assert [c for c in res.candidates if c["snr_stacked"] >= 5.5][1:] == []


def test_benchmark_completeness_vs_crowding_fast_and_valid():
    t0 = time.perf_counter()
    out = benchmark_completeness_vs_crowding(snr_values=(1.0, 3.0), n_trials=2, n_null_trials=1)
    assert time.perf_counter() - t0 < 30.0
    assert out["tag"] == SYNTHETIC_TAG
    assert set(out["fields"]) == {"high_latitude_|b|>25", "galactic_plane_|b|<10"}
    for f in out["fields"].values():
        assert f["expected_stars_per_patch"] >= 0
        for row in f["results"]:
            assert 0.0 <= row["recovery_fraction"] <= 1.0
            assert 0.0 <= row["detected_any_velocity_fraction"] <= 1.0
            assert row["recovery_fraction"] <= row["detected_any_velocity_fraction"]
            assert row["v_mag_equivalent"] > 22.0
        assert 0.0 <= f["null"]["false_alarm_cube_fraction"] <= 1.0
    # reproducible
    again = benchmark_completeness_vs_crowding(snr_values=(1.0, 3.0), n_trials=2, n_null_trials=1)
    assert json.dumps(again["fields"], sort_keys=True) == json.dumps(out["fields"], sort_keys=True)  # NaN-safe


# ---------------------------------------------------------------------------
# archive helpers (offline)
# ---------------------------------------------------------------------------


def test_galactic_roundtrip_and_cap_area():
    l, b = icrs_to_galactic(192.85948, 27.12825)  # North Galactic Pole
    assert b == pytest.approx(90.0, abs=1e-3)
    l, b = icrs_to_galactic(266.40499, -28.93617)  # Galactic centre
    assert (l + 180) % 360 - 180 == pytest.approx(0.0, abs=0.01) and b == pytest.approx(0.0, abs=0.01)
    ra, dec = galactic_to_icrs(30.0, 10.0)
    assert icrs_to_galactic(ra, dec) == pytest.approx((30.0, 10.0), abs=1e-9)
    assert cone_area_sq_deg(5.0) == pytest.approx(math.pi * (5 / 60) ** 2, rel=1e-4)


def test_gaia_density_fallback_cache_and_offline(monkeypatch, tmp_path):
    calls = []

    def fake_tap(endpoint, adql, timeout):
        calls.append(endpoint)
        if endpoint == archive.ESA_GAIA_TAP:
            raise urllib.error.URLError("esa down")
        return [{"n": "785"}]

    monkeypatch.setattr(archive, "_tap_sync_csv", fake_tap)
    monkeypatch.setattr(archive, "MIN_REQUEST_INTERVAL_S", 0.0)
    d = query_gaia_stellar_density(10.0, 20.0, radius_arcmin=5.0, cache_dir=tmp_path)
    assert calls == [archive.ESA_GAIA_TAP, archive.VIZIER_TAP]
    assert d["stars_per_sq_deg"] == pytest.approx(785 / cone_area_sq_deg(5.0))
    assert d["crowding_regime"] == "moderate"
    assert d["provenance"]["tag"].startswith("measurement: Gaia DR3 via CDS VizieR")
    assert d["provenance"]["failed_attempts"][0]["service"] == "esa"
    again = query_gaia_stellar_density(10.0, 20.0, radius_arcmin=5.0, cache_dir=tmp_path)
    assert again["provenance"]["cached"] is True and len(calls) == 2

    def offline(endpoint, adql, timeout):
        raise urllib.error.URLError("no route to host")

    monkeypatch.setattr(archive, "_tap_sync_csv", offline)
    with pytest.raises(ArchiveUnavailableError) as ei:
        query_gaia_stellar_density(11.0, 20.0, cache_dir=tmp_path)
    assert ei.value.network_error is True

    def malformed(endpoint, adql, timeout):
        raise archive.ArchiveError("TAP returned XML, not CSV")

    monkeypatch.setattr(archive, "_tap_sync_csv", malformed)
    with pytest.raises(ArchiveUnavailableError) as ei:
        query_gaia_stellar_density(12.0, 20.0, cache_dir=tmp_path)
    assert ei.value.network_error is False


TILES = [
    {"ra_center_deg": 30.0, "dec_center_deg": 5.0, "median_V_mag": 22.8, "median_motion_arcsec_hr": 0.40, "gal_lat_deg": -54.0, "score": 0.9},
    {"ra_center_deg": 100.0, "dec_center_deg": 22.0, "median_V_mag": 23.6, "median_motion_arcsec_hr": 0.33, "gal_lat_deg": 7.0, "score": 0.8},
    {"ra_center_deg": 60.0, "dec_center_deg": 15.0, "median_V_mag": 24.0, "median_motion_arcsec_hr": 0.27, "gal_lat_deg": -27.0, "score": 0.7},
    {"ra_center_deg": 80.0, "dec_center_deg": 20.0, "median_V_mag": 23.0, "median_motion_arcsec_hr": 0.45, "gal_lat_deg": -11.0, "score": 0.6},
]


def test_build_observing_manifest_offline():
    def fake_density(ra, dec, radius_arcmin, g_max, use_cache):
        if ra == 60.0:
            raise ArchiveUnavailableError("offline", [], network_error=True)
        dens = 2.0e5 if ra == 100.0 else 2.0e3
        return {"stars_per_sq_deg": dens, "crowding_regime": archive.crowding_regime(dens),
                "provenance": {"tag": "measurement: ESA Gaia DR3 TAP (mock)"}}

    m = build_observing_manifest(TILES, top_n=3, density_fn=fake_density)
    assert [t["rank"] for t in m["tiles"]] == [1, 2, 3] and m["n_input_tiles"] == 4
    t1, t2, t3 = m["tiles"]
    assert t1["crowding"]["crowding_regime"] == "sparse"
    assert t2["crowding"]["crowding_regime"] == "crowded_galactic_plane" and "crowded" in t2["notes"]
    assert t3["crowding"] is None and "offline" in t3["crowding_error"]  # blank, not guessed
    for t in m["tiles"]:
        ss = t["shift_stack"]
        assert ss["tag"].startswith("prediction")
        assert ss["n_exposures"] >= 4 and ss["baseline_hr"] > 0 and ss["n_velocity_trials"] >= 1
        assert ss["estimated_depth_gain_mag"] == pytest.approx(1.25 * math.log10(ss["n_exposures"]))
        assert ss["n_velocity_steps_per_axis"] % 2 == 1
        assert ss["velocity_step_arcsec_hr"] * ss["baseline_hr"] == pytest.approx(0.5)  # 0.5 FWHM, FWHM=1"
        urls = t["archive_urls"]
        assert set(urls) >= {"legacy_surveys_dr10_viewer", "panstarrs1_cutout", "esasky", "irsa_finderchart"}
        assert all(u.startswith("https://") for u in urls.values())
        assert f"{t['ra_center_deg']:.6f}" in urls["legacy_surveys_dr10_viewer"]
    # fainter tile needs more exposures and gains more depth
    assert t2["shift_stack"]["n_exposures"] > t1["shift_stack"]["n_exposures"]
    assert t2["shift_stack"]["stacked_m5"] > t1["shift_stack"]["stacked_m5"]


# ---------------------------------------------------------------------------
# live integration (real network): skip only on connectivity failure
# ---------------------------------------------------------------------------


def test_live_gaia_density_plane_vs_high_latitude(tmp_path):
    out = {}
    for label, (l, b) in {"plane": (30.0, 0.0), "high_lat": (30.0, 80.0)}.items():
        ra, dec = galactic_to_icrs(l, b)
        try:
            out[label] = query_gaia_stellar_density(ra, dec, radius_arcmin=3.0, timeout=30.0, use_cache=False, cache_dir=tmp_path)
        except ArchiveUnavailableError as exc:
            if exc.network_error:
                pytest.skip(f"Gaia TAP services unreachable: {exc.attempts}")
            raise
    plane, high = out["plane"], out["high_lat"]
    print(f"\nlive Gaia DR3 G<20.5: plane {plane['stars_per_sq_deg']:.0f}/deg^2 ({plane['n_stars']} in 3'), "
          f"b=80 {high['stars_per_sq_deg']:.0f}/deg^2 ({high['n_stars']}) via {plane['provenance']['service']}")
    assert plane["provenance"]["tag"].startswith("measurement:")
    assert abs(plane["gal_lat_deg"]) < 0.01 and high["gal_lat_deg"] == pytest.approx(80.0, abs=0.01)
    assert plane["stars_per_sq_deg"] > 10.0 * high["stars_per_sq_deg"]
    assert plane["crowding_regime"] == "crowded_galactic_plane"
    assert high["crowding_regime"] == "sparse"
