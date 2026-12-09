"""NSC DR2 harvester tests. Offline by default (HTTP mocked, fixtures are real archive rows
captured 2026-12-08 at RA 150-150.25, Dec 2-2.25); live checks only with P9_LIVE=1."""
from __future__ import annotations

import os
import urllib.parse
from pathlib import Path

import numpy as np
import pytest

from planet9 import nsc
from planet9.detections import DetectionTable, ExposureTable

FIX = Path(__file__).parent / "fixtures" / "nsc"
ORPHANS = (FIX / "orphans_150_2.csv").read_text(encoding="utf-8")
EXPOSURES = (FIX / "exposures_150_2.csv").read_text(encoding="utf-8")
LIVE = os.environ.get("P9_LIVE") == "1"


class FakeHTTP:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, url, *, headers, timeout, data=None):
        self.calls.append((url, dict(headers), data))
        r = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(r, Exception):
            raise r
        status, body, hdrs = r if len(r) == 3 else (*r, {})
        return status, body.encode() if isinstance(body, str) else body, hdrs


@pytest.fixture
def fake(monkeypatch):
    def install(*responses):
        f = FakeHTTP(responses)
        monkeypatch.setattr(nsc, "_http", f)
        return f
    return install


def test_query_sql_request_shape_and_cache(fake, tmp_path):
    f = fake((200, "x\n1\n"))
    assert nsc.query_sql("SELECT 1 AS x", cache_dir=tmp_path) == "x\n1\n"
    url, headers, _ = f.calls[0]
    q = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query, keep_blank_values=True)
    assert url.startswith("https://datalab.noirlab.edu/query/query?")
    assert q["sql"] == ["SELECT 1 AS x"] and q["async"] == ["False"] and q["ofmt"] == ["csv"]
    assert headers["X-DL-AuthToken"] == "anonymous.0.0.anon_access"
    assert headers["User-Agent"] == "astro-archive-research/0.1"
    assert nsc.query_sql("SELECT 1 AS x", cache_dir=tmp_path) == "x\n1\n"
    assert len(f.calls) == 1  # second call served from disk


def test_server_error_raises_without_retry(fake, tmp_path):
    f = fake((200, "Error in query(). Try checking that you are logged in."))
    with pytest.raises(nsc.DataLabError, match="logged in"):
        nsc.query_sql("SELECT 1", cache_dir=tmp_path, backoff=0)
    assert len(f.calls) == 1
    f = fake((400, "Error: The specified query has invalid syntax"))
    with pytest.raises(nsc.DataLabError):
        nsc.query_sql("SELEC 1", cache_dir=None, backoff=0)
    assert not list(tmp_path.glob("*.csv"))  # failures are never cached


def test_transient_errors_retried(fake):
    f = fake((503, "busy"), TimeoutError("slow"), (200, "x\n2\n"))
    assert nsc.query_sql("SELECT 2 AS x", cache_dir=None, backoff=0) == "x\n2\n"
    assert len(f.calls) == 3
    fake((502, "down"))
    with pytest.raises(RuntimeError, match="after 2 attempts"):
        nsc.query_sql("SELECT 3", cache_dir=None, retries=1, backoff=0)


def test_tap_async_uws_flow(fake):
    job = "https://datalab.noirlab.edu/tap/async/abc"
    f = fake((303, "", {"Location": job}), (303, "", {"Location": job}), (200, "EXECUTING"),
             (200, "COMPLETED"), (200, "a\n1\n"))
    assert nsc.query_adql_async("SELECT TOP 1 a FROM t", poll=0, cache_dir=None, backoff=0) == "a\n1\n"
    assert [c[0] for c in f.calls] == [
        "https://datalab.noirlab.edu/tap/async", f"{job}/phase", f"{job}/phase", f"{job}/phase",
        f"{job}/results/result"]
    assert f.calls[1][2] == b"PHASE=RUN"


def test_parse_csv_types_and_blanks():
    cols = nsc.parse_csv("id,mag,band\n1_2,21.5,g\n1_3,,r\n")
    assert cols["id"].dtype.kind == "U" and cols["band"].tolist() == ["g", "r"]
    assert cols["mag"][0] == 21.5 and np.isnan(cols["mag"][1])
    assert nsc.parse_csv("") == {}


def test_exposure_table_conventions():
    cols = nsc.parse_csv(EXPOSURES)
    exp = nsc.exposures_from_columns(cols)
    assert isinstance(exp, ExposureTable) and len(exp) == len(cols["exposure"]) > 0
    # archive mjd is exposure start (== dateobs); contract wants midpoint
    np.testing.assert_allclose(exp.mjd - cols["mjd"], cols["exptime"] / 2 / 86400)
    np.testing.assert_allclose(exp.maglim, cols["depth10sig"] + 2.5 * np.log10(2))
    assert set(exp.fov_radius_deg[exp.extra["instrument"] == "c4d"]) == {1.15}
    assert set(exp.band) <= {"u", "g", "r", "i", "z", "Y", "VR"}


def test_orphan_sql_has_indexed_predicate_and_cuts():
    sql = nsc.orphan_sql(150.0, 150.25, 2.0, 2.25, max_ndet=2, max_deltamjd=0.2)
    assert "q3c_poly_query(o.ra, o.dec, ARRAY[150.0,2.0, 150.25,2.0, 150.25,2.25, 150.0,2.25])" in sql
    assert "m.objectid = o.id" in sql and "o.ndet <= 2" in sql and "o.deltamjd < 0.2" in sql
    assert "m.flags <= 0" in sql and "e.fwhm" in sql


def test_harvest_orphans_from_fixture(fake, tmp_path):
    f = fake((200, ORPHANS))
    det = nsc.harvest_orphans(150.0, 150.5, 2.0, 2.25, tile_deg=0.25, cache_dir=None)
    assert len(f.calls) == 2  # two tiles; identical payload is de-duplicated by measid
    cols = nsc.parse_csv(ORPHANS)
    assert isinstance(det, DetectionTable) and len(det) == len(np.unique(cols["measid"]))
    assert det.extra["objectid"].dtype.kind == "U" and "_" in det.extra["objectid"][0]
    assert np.all(det.extra["ndet"] <= 3) and np.all(det.extra["deltamjd"] < 0.3)
    assert np.all(det.extra["flags"] == 0)
    np.testing.assert_allclose(det.mjd - det.extra["mjd_start"], det.extra["exptime"] / 2 / 86400)
    assert np.all(np.isfinite(det.mag)) and set(det.band) <= {"u", "g", "r", "i", "z", "Y", "VR"}
    exp = nsc.exposures_from_columns(nsc.parse_csv(EXPOSURES))
    assert set(det.exposure_id) <= set(exp.exposure_id)
    assert len(nsc.exposures_for(det, exp)) == len(np.unique(det.exposure_id))
    path = det.save(tmp_path / "d.npz")
    back = DetectionTable.load(path)
    assert back.survey == "NSC DR2" and np.array_equal(back.extra["objectid"], det.extra["objectid"])
    dens = nsc.orphan_density(det, 0.0625)
    assert dens["n_sources"] == len(np.unique(det.extra["objectid"]))
    assert dens["sources_per_deg2"] == pytest.approx(dens["n_sources"] / 0.0625)


def test_harvest_orphans_empty(fake):
    fake((200, "objectid,measid\n"))
    det = nsc.harvest_orphans(10.0, 10.1, 0.0, 0.1, cache_dir=None)
    assert len(det) == 0 and "objectid" in det.extra


def test_night_id_flips_at_local_noon():
    # CTIO local noon ~ 16:43 UT: 16:00 and 23:00 UT belong to different nights,
    # 23:00 UT and 08:00 UT next day to the same night.
    m = 58000.0
    n = nsc.night_id([m + 16 / 24, m + 23 / 24, m + 1 + 8 / 24], ["c4d"] * 3)
    assert n[0] != n[1] and n[1] == n[2]


def test_galactic_reference_points():
    l, b = nsc.galactic([192.85948, 266.40499], [27.12825, -28.93617])
    assert b[0] == pytest.approx(90, abs=1e-3)
    assert l[1] == pytest.approx(0, abs=1e-2) or l[1] == pytest.approx(360, abs=1e-2)
    assert b[1] == pytest.approx(0, abs=1e-2)


def _synthetic_exposures(mjds, ra=37.9, dec=15.5, band="r", maglim=23.5):
    """SYNTHETIC exposures for geometry/bookkeeping tests only."""
    n = len(mjds)
    return ExposureTable(
        exposure_id=[f"syn{i}" for i in range(n)], mjd=mjds, ra_deg=np.full(n, ra),
        dec_deg=np.full(n, dec), fov_radius_deg=np.full(n, 1.15), band=[band] * n,
        maglim=np.full(n, maglim), survey="synthetic",
        extra={"instrument": np.full(n, "c4d"), "night": nsc.night_id(mjds, ["c4d"] * n)})


def test_coverage_summary_counts_nights_and_baseline():
    # 6 nights over 400 d, two exposures on the first night -> 7 exposures, 6 nights;
    # gaps 170 d and 190 d exceed 120 d -> 3 seasons
    mjds = np.array([58000.1, 58000.15, 58001.1, 58030.1, 58200.1, 58390.1, 58400.1])
    s = nsc.coverage_summary(_synthetic_exposures(mjds))
    r = nsc.coverage_at(s, 37.9, 15.5)
    assert r["n_exp"] == 7 and r["n_nights"] == 6 and r["n_nights_r"] == 6
    assert r["baseline_days"] == 400 and r["n_seasons"] == 3 and r["linkable"]
    assert r["median_maglim_r"] == pytest.approx(23.5) and r["n_nights_deep"] == 6
    far = nsc.coverage_at(s, 200.0, -40.0)
    assert far["n_exp"] == 0 and not far["linkable"]
    assert s["area"].sum() == pytest.approx(41252.96, rel=1e-4)


def test_best_cells_excludes_des_deep_and_low_latitude():
    mjds = 58000.1 + np.arange(10) * 50.0
    exp = ExposureTable.concat([
        _synthetic_exposures(mjds, ra=36.45, dec=-4.6),        # DES X3: excluded
        _synthetic_exposures(mjds[:6], ra=266.4, dec=-28.9),   # Galactic centre: excluded
        _synthetic_exposures(mjds[:7], ra=150.5, dec=2.5),
    ])
    s = nsc.coverage_summary(exp)
    best = list(nsc.iter_cells(s, nsc.best_cells(s, 1)))[0]
    assert best["ra_lo"] <= 150.5 < best["ra_hi"] and best["n_nights"] == 7


@pytest.mark.skipif(not LIVE, reason="live archive test; set P9_LIVE=1")
def test_live_anonymous_query_and_orphan_tile(tmp_path):
    cols = nsc.query_columns(
        "SELECT exposure, mjd, dateobs, exptime FROM nsc_dr2.exposure "
        "WHERE exposure = 'c4d_121115_004631_ooi_z_a1'", cache_dir=tmp_path)
    assert cols["exptime"][0] == 330
    assert cols["mjd"][0] == pytest.approx(56246.0 + (46 * 60 + 31.932217) / 86400, abs=1e-7)
    det = nsc.harvest_orphans(150.0, 150.05, 2.0, 2.05, cache_dir=tmp_path)
    assert len(det) > 0 and np.all(det.extra["deltamjd"] < 0.3)
