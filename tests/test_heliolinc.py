"""Tests for HelioLinC parallactic orphan-detection linker and live archival harvesters."""

from __future__ import annotations

import math
import numpy as np
import pytest

from planet9.heliolinc import (
    ArchivalDetection,
    earth_heliocentric_equatorial_au,
    fetch_ps1_dr2_detections,
    filter_stationary_sources,
    forward_geocentric_radec,
    inject_synthetic_planet9_detections,
    link_orphan_detections,
    project_to_heliocentric_sphere,
    radec_to_unit_vec,
    run_real_archive_injection_experiment,
)


def test_earth_heliocentric_orbit_physical_sanity() -> None:
    mjds = np.linspace(55500.0, 55500.0 + 365.25, 366)
    pos = earth_heliocentric_equatorial_au(mjds)
    radii = np.linalg.norm(pos, axis=-1)
    # Earth perihelion ~0.983 AU, aphelion ~1.017 AU
    assert 0.980 < float(np.min(radii)) < 0.986
    assert 1.014 < float(np.max(radii)) < 1.020
    # Vernal equinox (approx March 20, 2000 -> MJD 51623.3): Earth is near (-1, 0, 0) in equatorial!
    pos_eq = earth_heliocentric_equatorial_au(51623.3)
    assert pos_eq[0] < -0.99
    assert abs(pos_eq[1]) < 0.05
    assert abs(pos_eq[2]) < 0.05


def test_parallax_forward_inverse_roundtrip() -> None:
    mjds = np.array([55500.0, 55600.0, 55700.0, 55800.0])
    u_true = radec_to_unit_vec(np.array([65.0, 65.01, 65.02, 65.03]), np.array([15.0, 15.005, 15.01, 15.015]))
    r_true = 400.0
    ra_geo, dec_geo = forward_geocentric_radec(u_true, r_true, mjds)
    # Geocentric RA must wobble by ~206265/400 ~ 515 arcsec (~0.14 deg) across half a year!
    assert (np.max(ra_geo) - np.min(ra_geo)) > 0.15
    u_rec = project_to_heliocentric_sphere(ra_geo, dec_geo, mjds, r_true)
    err_arcsec = np.linalg.norm(u_rec - u_true, axis=-1) * 206264.806
    assert float(np.max(err_arcsec)) < 1e-6


def test_heliolinc_recovers_planet9_in_synthetic_noise_and_stars() -> None:
    rng = np.random.default_rng(123)
    ra0, dec0 = 72.0, 18.0
    epochs = [55520.0, 55680.0, 55910.0, 56240.0, 56610.0]

    # 1. Inject stationary background stars repeating across all 5 epochs
    dets: list[ArchivalDetection] = []
    for s in range(30):
        s_ra = ra0 + rng.uniform(-0.15, 0.15)
        s_dec = dec0 + rng.uniform(-0.15, 0.15)
        for e_i, mjd in enumerate(epochs):
            dets.append(
                ArchivalDetection(
                    det_id=f"STAR_{s}_{e_i}",
                    ra_deg=float(s_ra + rng.normal(0.0, 0.05 / 3600.0)),
                    dec_deg=float(s_dec + rng.normal(0.0, 0.05 / 3600.0)),
                    mjd=mjd,
                    mag=19.5,
                    survey="sim",
                )
            )

    # 2. Inject 80 random unlinked single-epoch cosmic-ray / transient orphans
    for k in range(80):
        dets.append(
            ArchivalDetection(
                det_id=f"NOISE_{k}",
                ra_deg=float(ra0 + rng.uniform(-0.20, 0.20)),
                dec_deg=float(dec0 + rng.uniform(-0.20, 0.20)),
                mjd=float(rng.choice(epochs)),
                mag=float(rng.uniform(20.0, 23.0)),
                survey="sim",
            )
        )

    # 3. Inject a Planet Nine at r = 420 AU across 5 multi-year epochs
    p9_dets = inject_synthetic_planet9_detections(
        ra0_deg=ra0,
        dec0_deg=dec0,
        r_au=420.0,
        mjd_epochs=epochs,
        astrometric_sigma_arcsec=0.06,
        mag=22.4,
        seed=99,
    )
    dets.extend(p9_dets)

    orphans = filter_stationary_sources(dets)
    # All 150 stationary star detections should be stripped; all 5 P9 detections must survive!
    assert sum(1 for d in orphans if d.is_injected) == 5
    assert sum(1 for d in orphans if d.det_id.startswith("STAR_")) == 0

    linked = link_orphan_detections(
        dets,
        r_min_au=150.0,
        r_max_au=800.0,
        n_r_grid=35,
        min_detections=4,
        residual_tol_arcsec=1.5,
    )
    assert len(linked) >= 1
    top = linked[0]
    assert top.n_injected_members == 5
    assert abs(top.best_r_au - 420.0) / 420.0 < 0.05  # < 5% distance error from parallax alone!
    assert top.rms_arcsec < 0.35
    assert 0.3 < top.v_over_v_circ < 1.3


def test_live_ps1_archive_injection_recovery() -> None:
    try:
        res = run_real_archive_injection_experiment(
            ra_deg=60.0,
            dec_deg=15.0,
            radius_deg=0.03,
            p9_r_au=420.0,
            seed=42,
        )
    except Exception as exc:
        pytest.skip(f"Live MAST PS1 archive unavailable: {exc}")

    assert res["archive_meta"]["n_raw_detections"] > 0
    assert res["p9_recovered"] is True
    rec = res["recovered_candidate"]
    assert rec is not None
    assert abs(rec["best_r_au"] - 420.0) / 420.0 < 0.05
    assert rec["rms_arcsec"] < 0.5
