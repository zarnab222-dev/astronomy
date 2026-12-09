"""Regression tests for failures found when the linker first met real PS1 fields."""
import csv
from pathlib import Path

import numpy as np

from planet9 import linker as L
from planet9.detections import DetectionTable
from planet9.mining import CONTROL_CONFIG

FIXTURE = Path(__file__).parent / "fixtures" / "mining" / "sedna_ps1dr2_detections.csv"


def _real_sedna_table() -> tuple[DetectionTable, np.ndarray]:
    """MEASUREMENT: Sedna's 53 PS1 DR2 detections that pass the orphan + quality cuts (labelled
    against JPL Horizons, 26 nights, 2010-2014) plus the four detections at the extreme corners
    of the 3 deg^2 control field."""
    with FIXTURE.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    col = lambda k: np.array([float(r[k]) for r in rows])
    table = DetectionTable(
        det_id=[r["det_id"] for r in rows], ra_deg=col("ra_deg"), dec_deg=col("dec_deg"), mjd=col("mjd_utc_mid"),
        mag=col("mag"), mag_err=col("mag_err"), band=[r["band"] for r in rows], exposure_id=[""] * len(rows),
        survey="ps1dr2", extra={"ra_err_arcsec": col("ra_err_arcsec"), "dec_err_arcsec": col("dec_err_arcsec")})
    return table, col("is_sedna").astype(bool)


def test_real_sedna_links_when_not_alone_in_the_field():
    # First contact with real data: Sedna linked when its detections were the only input but
    # vanished as soon as four far-away detections were added. Its seeds sit 0.8-2 yr from the
    # reference epoch, where the extension stage predicted with an updated d(1/r)/dt that the
    # fit had not used (several arcsec at r < 100 AU), so seeds lost their own nights.
    table, is_sedna = _real_sedna_table()
    links = L.link(table, CONTROL_CONFIG)
    assert len(links) == 1
    link = links[0]
    assert set(link.det_ids) == set(table.det_id[is_sedna])
    assert link.n_nights == 26
    assert abs(link.r_au - 86.8) < 0.2  # Horizons: 86.75 AU mid-arc
    assert link.rms_arcsec < 0.15


def _wide_field_with_sedna_like_object(seed: int = 3):
    """SIMULATION: an 87 AU object crossing ~2.5 deg in 4.5 yr inside a 1.8 deg-radius field
    with a sparse PS1-like cadence and uniform noise on every exposure."""
    exp = L.synthetic_exposures(53.5, 6.9, start_mjd=55400.0, n_years=4.5, nights_per_season=7,
                                fov_radius_deg=1.8, maglim_mean=22.0, maglim_sd=0.2, seed=seed)
    mjd_ref = float(np.median(exp.mjd))
    obj = L.random_bound_objects(1, 87.0, 20.3, ra_deg=53.5, dec_deg=6.9, radius_deg=0.2, mjd_ref=mjd_ref, seed=seed)
    inj = L.inject_synthetic_objects(exp, obj, seed=seed)
    noise = L.synthetic_noise_detections(exp, orphans_per_exposure=120.0, seed=seed)
    return L.merge_detection_tables([noise, inj]), inj


def test_small_r_object_is_recovered_across_a_wide_field():
    # Control-regime recovery when the object crosses degrees of a field that is full of noise.
    table, inj = _wide_field_with_sedna_like_object()
    n_true_nights = len(np.unique(L.night_keys(inj.mjd, np.full(len(inj), "F51"))))
    assert n_true_nights >= 12
    links = L.link(table, CONTROL_CONFIG)
    best = max(links, key=lambda l: l.n_injected, default=None)
    assert best is not None
    assert best.n_injected == best.n_detections  # pure
    assert best.n_nights >= 0.9 * n_true_nights
    assert abs(best.r_au - 87.0) < 1.5 and best.rms_arcsec < 0.5
    assert sum(1 for l in links if l.n_injected == 0 and l.n_nights >= 7) == 0


def test_night_jacobian_plane_matches_per_detection_jacobian():
    # The parallax Jacobian varies by a few percent across a multi-degree field; the per-night
    # plane must track it to well under the link tolerance for a typical 1e-4 /AU offset.
    table, _ = _wide_field_with_sedna_like_object()
    obs = L.prepare_observations(table, CONTROL_CONFIG)
    members = [np.flatnonzero(obs.night == n) for n in range(len(obs.night_t))]
    gamma, h = 1.0 / 87.0, 1e-7
    x, y = L._project(obs, gamma, 0.0, obs.obs_pos)
    xp, yp = L._project(obs, gamma + h, 0.0, obs.obs_pos)
    planes = L._night_jacobian_planes(obs, gamma, 0.0, obs.obs_pos, members, h)
    worst_plane = worst_mean = 0.0
    for n, m in enumerate(members):
        for c, (j, p0) in enumerate((((xp - x) / h, x), ((yp - y) / h, y))):
            pred = planes[n, c, 0] + planes[n, c, 1] * x[m] + planes[n, c, 2] * y[m]
            worst_plane = max(worst_plane, float(np.abs(pred - j[m]).max()))
            worst_mean = max(worst_mean, float(np.abs(j[m].mean() - j[m]).max()))
    assert worst_plane * 1e-4 < 0.1  # arcsec
    assert worst_plane < 0.2 * worst_mean
