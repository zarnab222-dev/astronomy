"""Tests for JPL SBDB catalog parsing and empirical eTNO clustering diagnostics."""

from __future__ import annotations

import math
import numpy as np
import pytest

from planet9.catalog import TNOObject, filter_sample, load_catalog
from planet9.clustering import (
    axial_circular_stats,
    circular_stats,
    kuiper_v_statistic,
    leave_one_out_influence,
    pole_clustering_stats,
    run_cut_sensitivity_suite,
    selection_bias_null_test,
)


def _make_tno(
    pdes: str,
    *,
    a: float = 300.0,
    e: float = 0.85,
    i: float = 15.0,
    om: float = 100.0,
    w: float = 320.0,
    cc: int = 2,
) -> TNOObject:
    q = a * (1.0 - e)
    ad = a * (1.0 + e)
    return TNOObject(
        pdes=pdes,
        full_name=pdes,
        a=a,
        e=e,
        i=i,
        q=q,
        ad=ad,
        om=om % 360.0,
        w=w % 360.0,
        ma=0.0,
        epoch_jd=2461200.5,
        H=5.0,
        data_arc_days=2000,
        n_obs_used=50,
        condition_code=cc,
        first_obs="2015-01-01",
        last_obs="2025-01-01",
        orbit_class="TNO",
    )


def test_circular_stats_exact_known_cases() -> None:
    # Identical angles -> R_bar == 1, mean == angle
    st = circular_stats([60.0, 60.0, 60.0, 60.0])
    assert math.isclose(st["R_bar"], 1.0, abs_tol=1e-12)
    assert math.isclose(st["mean_deg"], 60.0, abs_tol=1e-12)

    # Evenly spaced angles -> R_bar == 0
    st_unif = circular_stats([0.0, 90.0, 180.0, 270.0])
    assert math.isclose(st_unif["R_bar"], 0.0, abs_tol=1e-12)
    assert st_unif["rayleigh_p_uniform"] > 0.99

    # Wrap-around mean near 0/360
    st_wrap = circular_stats([355.0, 5.0, 358.0, 2.0])
    assert st_wrap["mean_deg"] < 1.0 or st_wrap["mean_deg"] > 359.0
    assert st_wrap["R_bar"] > 0.99


def test_von_mises_kappa_recovery() -> None:
    rng = np.random.default_rng(123)
    true_kappa = 3.5
    draws = np.rad2deg(rng.vonmises(mu=math.radians(70.0), kappa=true_kappa, size=20_000)) % 360.0
    st = circular_stats(draws)
    assert abs(st["mean_deg"] - 70.0) < 1.0
    assert abs(st["von_mises_kappa"] - true_kappa) < 0.15


def test_pole_vector_and_perihelion_geometry() -> None:
    # Inclined orbit with i=30, Omega=90, w=0 -> ascending node at +y, pole leans toward +x
    obj = _make_tno("TEST", i=30.0, om=90.0, w=0.0)
    hx, hy, hz = obj.pole_vector
    assert math.isclose(hx, 0.5, abs_tol=1e-12)
    assert math.isclose(hy, 0.0, abs_tol=1e-12)
    assert math.isclose(hz, math.sqrt(3.0) / 2.0, abs_tol=1e-12)
    # Pole and perihelion vectors must always be orthogonal
    px, py, pz = obj.perihelion_unit_vector
    dot = hx * px + hy * py + hz * pz
    assert abs(dot) < 1e-12
    assert math.isclose(math.hypot(px, py, pz), 1.0, abs_tol=1e-12)


def test_pole_clustering_recovers_mean_plane() -> None:
    objs = [_make_tno(f"P{k}", i=20.0, om=120.0, w=k * 30.0) for k in range(10)]
    ps = pole_clustering_stats(objs)
    assert math.isclose(ps["mean_plane_i_deg"], 20.0, abs_tol=1e-9)
    assert math.isclose(ps["mean_plane_om_deg"], 120.0, abs_tol=1e-9)
    assert math.isclose(ps["pole_R_bar"], 1.0, abs_tol=1e-9)


def test_selection_bias_null_distinguishes_survey_bias_from_real_clustering() -> None:
    rng = np.random.default_rng(7)
    # Case 1: Both background and sample share the SAME biased survey distribution around 60 deg
    bg_angles = np.rad2deg(rng.vonmises(math.radians(60.0), 1.2, size=800)) % 360.0
    sample_biased_only = np.rad2deg(rng.vonmises(math.radians(60.0), 1.2, size=25)) % 360.0
    bg_objs = [_make_tno(f"BG{k}", a=80.0, om=0.0, w=float(ang)) for k, ang in enumerate(bg_angles)]
    s1_objs = [_make_tno(f"S1_{k}", a=300.0, om=0.0, w=float(ang)) for k, ang in enumerate(sample_biased_only)]

    res_biased = selection_bias_null_test(s1_objs, bg_objs, n_mc=2000, seed=1)
    # Against uniform null it looks clustered, but against background survey null it does NOT!
    assert res_biased["p_varpi_uniform_mc"] < 0.05
    assert res_biased["p_varpi_bg_R_mc"] > 0.15

    # Case 2: Sample is tightly clustered at 60 deg (kappa=4.0) much stronger than background
    sample_strong = np.rad2deg(rng.vonmises(math.radians(60.0), 4.0, size=25)) % 360.0
    s2_objs = [_make_tno(f"S2_{k}", a=300.0, om=0.0, w=float(ang)) for k, ang in enumerate(sample_strong)]
    res_strong = selection_bias_null_test(s2_objs, bg_objs, n_mc=2000, seed=1)
    assert res_strong["p_varpi_bg_R_mc"] < 0.01


def test_leave_one_out_identifies_anti_aligned_outlier() -> None:
    objs = [_make_tno(f"C{k}", om=0.0, w=60.0 + k) for k in range(8)]
    objs.append(_make_tno("OUTLIER", om=0.0, w=240.0))
    loo = leave_one_out_influence(objs)
    assert loo[0]["pdes"] == "OUTLIER"
    assert float(loo[0]["delta_R_bar_when_removed"]) > 0.1


def test_kuiper_v_bounds() -> None:
    v_clustered = kuiper_v_statistic([10.0, 11.0, 12.0, 13.0, 14.0])
    v_uniform = kuiper_v_statistic([0.0, 72.0, 144.0, 216.0, 288.0])
    assert v_clustered > 0.85
    assert v_uniform < 0.25


def test_axial_circular_stats_detects_bimodal_antipodal_clusters() -> None:
    angles = [60.0, 62.0, 58.0, 240.0, 242.0, 238.0]
    uni = circular_stats(angles)
    ax = axial_circular_stats(angles)
    assert uni["R_bar"] < 0.05
    assert ax["R2_bar"] > 0.99
    assert abs(ax["axis_deg_mod180"] - 60.0) < 1.0


def test_live_cached_catalog_and_sensitivity_suite() -> None:
    objs, prov = load_catalog(refresh=False)
    assert len(objs) > 1000
    assert "NASA/JPL" in str(prov.get("source", ""))
    sednoids = filter_sample(objs, a_min=150.0, q_min=50.0)
    pdes_set = {o.pdes for o in sednoids}
    assert "90377" in pdes_set  # Sedna
    assert "2012 VP113" in pdes_set
    assert "2023 KQ14" in pdes_set  # Ammonite

    suite = run_cut_sensitivity_suite(objs, n_mc=2000, seed=42)
    assert "detached_a250_q40_cc5" in suite["cuts"]
    assert suite["background_proxy"]["n"] > 1000
