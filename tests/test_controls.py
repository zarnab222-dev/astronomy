"""Offline tests for planet9.controls (HTTP mocked; fixture = real Sedna PS1 rows + Horizons reply).

Live checks run only with P9_LIVE=1.
"""
import gzip
import json
import os
from pathlib import Path
import shutil
import urllib.error

import numpy as np
import pytest

from planet9 import controls as C
from planet9.detections import DetectionTable

FIX = Path(__file__).parent / "fixtures" / "controls"
LIVE = os.environ.get("P9_LIVE") == "1"


@pytest.fixture
def offline(monkeypatch):
    def boom(url, timeout):
        raise AssertionError(f"network access in offline test: {url[:120]}")
    monkeypatch.setattr(C, "transport", boom)


# ---------------------------------------------------------------------------
# time scales
# ---------------------------------------------------------------------------


def test_leap_seconds_and_obstime_conversion():
    assert C.tai_minus_utc(55000.0) == 34.0
    assert C.tai_minus_utc(56108.99) == 34.0 and C.tai_minus_utc(56109.0) == 35.0
    t = np.array([56000.0, 56500.0])
    np.testing.assert_allclose(C.ps1_obstime_to_utc_mjd(t, scale="UTC", is_midpoint=True), t)
    np.testing.assert_allclose((t - C.ps1_obstime_to_utc_mjd(t, scale="TAI", is_midpoint=True)) * 86400,
                               [34.0, 35.0], atol=1e-4)
    np.testing.assert_allclose((C.ps1_obstime_to_utc_mjd(t, 45.0, scale="UTC", is_midpoint=False) - t) * 86400,
                               [22.5, 22.5], atol=1e-4)
    with pytest.raises(ValueError):
        C.ps1_obstime_to_utc_mjd(t, scale="TT")


def test_night_split_at_local_noon():
    # 05:00 UTC and 15:00 UTC on the same MJD are the same Hawaii night; 23:00 UTC starts the next.
    n = C.ps1_night([56000.0 + 5 / 24, 56000.0 + 15 / 24, 56000.0 + 23 / 24])
    assert n[0] == n[1] and n[2] == n[1] + 1


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------


def test_angsep_and_tangent_offsets():
    assert C.angsep_deg(10.0, 0.0, 10.0, 1.0) == pytest.approx(1.0)
    xi, eta = C.tangent_offsets_arcsec(10.0 + 1 / 3600 / np.cos(np.radians(30)), 30.0, 10.0, 30.0)
    assert xi == pytest.approx(1.0, abs=1e-3) and abs(eta) < 1e-3


@pytest.mark.parametrize("box", [(10.0, 12.0, -5.0, -3.5), (359.2, 0.6, 40.0, 41.2), (100.0, 100.3, 70.0, 70.4)])
def test_tile_box_covers_box(box):
    r = 0.1
    centres = np.array(C.tile_box(*box, r))
    rng = np.random.default_rng(1)
    span = (box[1] - box[0]) % 360
    ra = (box[0] + rng.uniform(0, span, 4000)) % 360
    dec = rng.uniform(box[2], box[3], 4000)
    d = C.angsep_deg(ra[:, None], dec[:, None], centres[None, :, 0], centres[None, :, 1]).min(axis=1)
    assert d.max() <= r


def test_path_box_wraps_ra():
    b = C.path_box(np.array([359.5, 0.5]), np.array([0.0, 0.2]), 0.1)
    # RA margin is 0.1 / cos(0.3 deg)
    assert b[0] == pytest.approx(359.4, abs=1e-4) and b[1] == pytest.approx(0.6, abs=1e-4)
    assert C._in_box(np.array([0.0, 180.0]), np.array([0.1, 0.1]), *b).tolist() == [True, False]


# ---------------------------------------------------------------------------
# Horizons
# ---------------------------------------------------------------------------


def _horizons_fixture() -> dict:
    return json.loads((FIX / "horizons_sedna_tlist.json").read_text())


def test_parse_horizons_fixture():
    eph = C._parse_horizons(_horizons_fixture()["result"], "90377")
    assert len(eph) >= 5
    assert np.all((eph.r_au > 80) & (eph.r_au < 95))
    assert np.all(np.isfinite(eph.ra_deg)) and np.all(np.isfinite(eph.vmag))
    assert np.all(eph.ra_3sigma < 1.0)
    assert np.all(eph.rate_arcsec_hr < 5.0)


def test_horizons_at_times_chunks_and_caches(tmp_path, monkeypatch):
    calls = []
    body = json.dumps(_horizons_fixture()).encode()
    eph_all = C._parse_horizons(_horizons_fixture()["result"], "90377")

    def fake(url, timeout):
        calls.append(url)
        return body
    monkeypatch.setattr(C, "transport", fake)
    times = eph_all.mjd_utc
    C.horizons_at_times("90377", times, cache_dir=tmp_path, chunk=3)
    n_chunks = -(-len(np.unique(np.round(times, 8))) // 3)
    assert len(calls) == n_chunks
    assert all("TIME_TYPE=UT" in u and "F51" in u and "TLIST" in u for u in calls)
    C.horizons_at_times("90377", times, cache_dir=tmp_path, chunk=3)
    assert len(calls) == n_chunks  # second pass served from the cache


def test_horizons_error_raises(monkeypatch):
    monkeypatch.setattr(C, "transport", lambda url, t: json.dumps({"result": "No matches found."}).encode())
    with pytest.raises(C.ControlsError):
        C.horizons_at_times("nonexistent", [56000.0], cache_dir=None)


def test_interpolation_matches_exact_rows():
    eph = C._parse_horizons(_horizons_fixture()["result"], "90377")
    ra, dec = eph.interpolate(eph.mjd_utc)
    assert np.max(C.angsep_deg(ra, dec, eph.ra_deg, eph.dec_deg)) * 3600 < 1e-6


# ---------------------------------------------------------------------------
# HTTP retry
# ---------------------------------------------------------------------------


def test_http_backoff_on_503_then_success(monkeypatch):
    seq = iter([urllib.error.HTTPError("u", 503, "busy", {}, None), b"ok"])

    def fake(url, timeout):
        x = next(seq)
        if isinstance(x, Exception):
            raise x
        return x
    monkeypatch.setattr(C, "transport", fake)
    monkeypatch.setattr(C.time, "sleep", lambda s: None)
    assert C.http_get("http://x", "mast") == b"ok"


def test_http_400_is_not_retried(monkeypatch):
    n = []

    def fake(url, timeout):
        n.append(1)
        raise urllib.error.HTTPError("u", 400, "bad", {}, None)
    monkeypatch.setattr(C, "transport", fake)
    with pytest.raises(C.ControlsError):
        C.http_get("http://x", "mast")
    assert len(n) == 1


# ---------------------------------------------------------------------------
# MAST PS1
# ---------------------------------------------------------------------------


def _fixture_csv() -> bytes:
    return gzip.decompress((FIX / "ps1_sedna_rows.csv.gz").read_bytes())


def test_parse_ps1_csv_and_table():
    rows = C._parse_ps1_csv(_fixture_csv(), C.PS1_COLUMNS)
    n = len(rows["detectID"])
    assert n > 50 and rows["detectID"].dtype == np.int64
    t = C.ps1_rows_to_table(rows)
    assert isinstance(t, DetectionTable) and len(t) == n
    assert set(t.band) <= set("grizy")
    good = rows["psfFlux"] > 0
    np.testing.assert_allclose(t.mag[good], -2.5 * np.log10(rows["psfFlux"][good] / 3631.0))
    assert np.all(t.exposure_id == (rows["imageID"] // 100).astype(str))
    for k in ("infoFlag", "infoFlag2", "infoFlag3", "psfQfPerfect", "objID"):
        assert k in t.extra


def test_ps1_cone_splits_saturated_pages_by_time(monkeypatch):
    # a fake MAST that holds 10 rows at distinct times and caps pages at 4 rows
    header = ",".join(C.PS1_COLUMNS)
    times = np.linspace(55100, 56900, 10)

    def fake(url, timeout):
        import urllib.parse as up
        q = dict(up.parse_qsl(up.urlsplit(url).query))
        lo, hi = float(q.get("obsTime.gte", -1e9)), float(q.get("obsTime.lte", 1e9))
        sel = [k for k, t in enumerate(times) if lo <= t <= hi]
        if len(sel) > 4:
            sel = sel[:4]
        lines = [header]
        for k in sel:
            vals = {c: "0" for c in C.PS1_COLUMNS}
            vals.update(detectID=str(1000 + k), obsTime=f"{times[k]:.6f}", filterID="2", psfFlux="1e-5")
            lines.append(",".join(vals[c] for c in C.PS1_COLUMNS))
        return ("\n".join(lines) + "\n").encode()
    monkeypatch.setattr(C, "transport", fake)
    monkeypatch.setattr(C, "MAST_PAGESIZE", 4)
    rows = C.ps1_cone(10.0, 0.0, 0.1, cache_dir=None)
    assert sorted(rows["detectID"].tolist()) == list(range(1000, 1010))


def test_plan_path_windows_cover_every_visible_grid_point():
    eph = C._parse_horizons(_horizons_fixture()["result"], "90377")
    # synthesise a dense daily track by interpolation
    t = np.arange(eph.mjd_utc.min(), eph.mjd_utc.max(), 1.0)
    ra, dec = eph.interpolate(t)
    n = len(t)
    track = C.Ephemeris("x", t, ra, dec, np.interp(t, eph.mjd_utc, eph.rate_ra_cosdec),
                        np.interp(t, eph.mjd_utc, eph.rate_dec), np.full(n, 21.0), np.full(n, 87.0),
                        np.full(n, 87.0), np.full(n, 120.0))
    wins = C.plan_path_windows(track, max_span_deg=0.03)
    for k in range(n):
        inside = [w for w in wins if w.mjd_min <= t[k] <= w.mjd_max
                  and C.angsep_deg(ra[k], dec[k], w.ra_deg, w.dec_deg) <= w.radius_deg - 0.02]
        assert inside, f"grid point {k} not covered with margin"


# ---------------------------------------------------------------------------
# labelling on real data (offline, fixture as cache)
# ---------------------------------------------------------------------------


def _fixture_cache(tmp_path) -> Path:
    cache = tmp_path / "cache"
    shutil.copytree(FIX / "cache", cache)
    return cache


def test_label_path_on_real_sedna_rows(tmp_path, offline):
    rows = C._parse_ps1_csv(_fixture_csv(), C.PS1_COLUMNS)
    meta = json.loads((FIX / "meta.json").read_text())
    coarse = C._parse_horizons(_horizons_fixture()["result"], "90377")
    lab, epochs, exact = C.label_path(rows, "90377", match_radius_arcsec=meta["match_radius_arcsec"],
                                      coarse=coarse, cache_dir=_fixture_cache(tmp_path))
    assert int(lab["truth"].sum()) == meta["n_truth"]
    assert sum(e.detected for e in epochs) == meta["n_truth"]
    assert len(epochs) == meta["n_frames"]
    assert np.nanmax(lab["truth_sep_arcsec"][lab["truth"]]) < meta["match_radius_arcsec"]
    # one truth per frame at most
    frames = rows["imageID"][lab["truth"]] // 100
    assert len(np.unique(frames)) == len(frames)
    assert C.chance_match_expectation(epochs, meta["match_radius_arcsec"]) < 0.5

    table = C.label_field(rows, {"detectID": rows["detectID"], **lab}, "90377")
    assert table.extra["truth"].sum() == meta["n_truth"]
    beh = C.objid_behaviour(rows, lab["truth"], table.mjd)
    assert beh["n_truth"] == meta["n_truth"]
    q = C.quality_comparison(rows, lab["truth"], ~lab["truth"])
    assert q["n_truth"] == meta["n_truth"] and "psfQfPerfect" in q["scalars"]


# ---------------------------------------------------------------------------
# scoring and stats
# ---------------------------------------------------------------------------


def _toy_table() -> DetectionTable:
    n = 10
    mjd = 56000.3 + np.array([0, 0.01, 1, 1.01, 2, 2.01, 3, 3.01, 3.02, 3.03])
    truth = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0], bool)
    return DetectionTable([f"d{i}" for i in range(n)], np.zeros(n), np.zeros(n), mjd, np.full(n, 21.0),
                          np.full(n, 0.1), ["r"] * n, ["e"] * n, survey="t", extra={"truth": truth})


def test_score_recovery():
    t = _toy_table()
    s = C.score_recovery([{"d0", "d2", "d4", "d6"}, {"d1", "d7"}], t)
    assert s.recovered and s.best_link == 0 and s.purity == 0.75 and s.completeness == pytest.approx(0.5)
    assert s.n_true == 6 and s.n_true_nights == 3 and s.n_link_true_nights == 3
    s2 = C.score_recovery([{"d0", "d1", "d6", "d7", "d8"}], t)  # only one night of truth
    assert not s2.recovered and s2.n_link_true_nights == 1
    s3 = C.score_recovery([], t)
    assert not s3.recovered and s3.best_link == -1


def test_efficiency_table_and_wilson():
    eps = [{"covered": True, "detected": k < 3, "pred_vmag": 21.2, "band": "r"} for k in range(4)]
    eps += [{"covered": False, "detected": False, "pred_vmag": 21.2, "band": "r"}]
    tab = C.efficiency_table(eps, [21.0, 21.5])
    assert tab == [{"band": "r", "v_lo": 21.0, "v_hi": 21.5, "covered": 4, "detected": 3, "efficiency": 0.75,
                    "ci68": list(C.wilson_interval(3, 4))}]
    lo, hi = C.wilson_interval(3, 4)
    assert lo < 0.75 < hi


def test_observing_seasons_split_on_elongation():
    t = np.arange(0.0, 400.0)
    elong = 100 + 80 * np.cos(2 * np.pi * t / 365.25)  # dips below 45 around t ~ 180
    n = len(t)
    eph = C.Ephemeris("x", t + 56000, 10 + 0.001 * t, np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n),
                      np.zeros(n), np.zeros(n), elong)
    seasons = C.observing_seasons(eph)
    assert len(seasons) == 2 and seasons[0].mjd_max < seasons[1].mjd_min


# ---------------------------------------------------------------------------
# live (opt-in)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not LIVE, reason="set P9_LIVE=1 for live network tests")
def test_live_eris_horizons_and_ps1(tmp_path):
    eph = C.horizons_at_times("136199", [55852.4310769], cache_dir=tmp_path)
    assert 96 < eph.r_au[0] < 97 and 18 < eph.vmag[0] < 19.5
    rows = C.ps1_cone(float(eph.ra_deg[0]), float(eph.dec_deg[0]), 2 / 3600, 55852.43, 55852.44, cache_dir=tmp_path)
    sep = C.angsep_deg(rows["ra"], rows["dec"], eph.ra_deg[0], eph.dec_deg[0]) * 3600
    assert len(sep) >= 1 and sep.min() < 0.5
