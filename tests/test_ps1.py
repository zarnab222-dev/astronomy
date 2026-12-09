"""Offline tests for the PS1 DR2 harvester. The fixture holds 614 verbatim MAST CSV rows
(RA 37.500-37.535, Dec 15.000-15.035) cut from the 2026-12-08 pilot harvest; synthetic
tables are marked as such. Live API tests run only with P9_LIVE=1."""
from __future__ import annotations

import gzip
import io
import json
import math
import os
import threading
import time
import urllib.error
import urllib.parse
from pathlib import Path

import numpy as np
import pytest

from planet9 import ps1
from planet9.detections import DetectionTable

FIXTURE = Path(__file__).parent / "fixtures" / "ps1" / "ps1_dr2_ra37.50_dec15.00_2arcmin.csv.gz"
FIX_BOX = ps1.Box(37.50, 37.535, 15.00, 15.035)


@pytest.fixture(scope="module")
def fixture_text() -> str:
    return gzip.decompress(FIXTURE.read_bytes()).decode()


@pytest.fixture(scope="module")
def raw(fixture_text):
    return ps1.parse_csv(fixture_text, ps1.DEFAULT_COLUMNS)


# --------------------------------------------------------------------------- fake MAST
class FakeMast:
    """Emulates the MAST detection endpoints over a fixed set of raw CSV rows: cone +
    range filters, /count.json, columns, pagesize/page/sort_by, and an unsorted order that
    changes on every call (as the live API does)."""

    def __init__(self, text: str, *, truncate_unsorted: int | None = None, fail_first: int = 0,
                 fail_code: int = 503, delay: float = 0.0):
        lines = text.strip("\n").split("\n")
        self.header = lines[0].split(",")
        self.rows = lines[1:]
        cols = ps1.parse_csv(text)
        self.ra, self.dec, self.ids = cols["ra"], cols["dec"], cols["detectID"]
        self.truncate_unsorted = truncate_unsorted
        self.fail_left = fail_first
        self.fail_code = fail_code
        self.delay = delay
        self.urls: list[str] = []
        self.lock = threading.Lock()
        self.inflight = 0
        self.max_inflight = 0
        self.rng = np.random.default_rng(0)

    def _select(self, q: dict) -> np.ndarray:
        m = ps1.angular_sep_deg(float(q["ra"]), float(q["dec"]), self.ra, self.dec) <= float(q["radius"])
        ops = {"gte": np.greater_equal, "gt": np.greater, "lte": np.less_equal, "lt": np.less}
        for k, v in q.items():
            if "." in k:
                col, op = k.split(".")
                m &= ops[op]({"ra": self.ra, "dec": self.dec}[col], float(v))
        return np.flatnonzero(m)

    def __call__(self, url: str, timeout: float) -> bytes:
        with self.lock:
            self.urls.append(url)
            self.inflight += 1
            self.max_inflight = max(self.max_inflight, self.inflight)
            fail = self.fail_left > 0
            self.fail_left -= int(fail)
        try:
            if self.delay:
                time.sleep(self.delay)
            if fail:
                raise urllib.error.HTTPError(url, self.fail_code, "fake", {}, None)
            parts = urllib.parse.urlsplit(url)
            q = dict(urllib.parse.parse_qsl(parts.query))
            idx = self._select(q)
            if parts.path.endswith("/count.json"):
                return json.dumps({"info": [{"name": "count"}], "data": [[int(len(idx))]]}).encode()
            if q.get("sort_by") == "detectID":
                idx = idx[np.argsort(self.ids[idx])]
            else:
                with self.lock:
                    idx = self.rng.permutation(idx)
            ps = int(q.get("pagesize", 10**9))
            page = int(q.get("page", 1))
            idx = idx[(page - 1) * ps: page * ps]
            if self.truncate_unsorted and "sort_by" not in q:
                idx = idx[: self.truncate_unsorted]
            want = q["columns"].strip("[]").split(",")
            pos = [self.header.index(c) for c in want]
            out = [",".join(want)]
            for i in idx:
                f = self.rows[i].split(",")
                out.append(",".join(f[p] for p in pos))
            return ("\n".join(out) + "\n").encode()
        finally:
            with self.lock:
                self.inflight -= 1


def _client(fake, **kw) -> ps1.MastClient:
    return ps1.MastClient(opener=fake, sleep=lambda s: None, **kw)


# --------------------------------------------------------------------------- parsing
def test_parse_fixture_types_and_sentinels(raw):
    assert len(raw["detectID"]) == 614
    assert raw["detectID"].dtype == np.int64 and raw["objID"].dtype == np.int64
    assert raw["detectID"].min() > 2**53  # would lose precision as float64
    assert len(np.unique(raw["detectID"])) == 614
    assert raw["psfFlux"].dtype == np.float64
    assert not np.any(raw["psfFlux"] == -999.0)  # sentinel mapped to nan
    assert np.isnan(raw["psfFlux"]).sum() == 5
    assert set(np.unique(raw["filterID"])) <= {1, 2, 3, 4, 5}


def test_parse_ragged_row_is_truncation():
    with pytest.raises(ps1.HarvestError):
        ps1.parse_csv("detectID,ra,dec\n1,2.0,3.0\n4,5.0\n")
    with pytest.raises(ps1.HarvestError):
        ps1.parse_csv("")
    empty = ps1.parse_csv("detectID,ra,dec\n")
    assert len(empty["detectID"]) == 0 and empty["detectID"].dtype == np.int64


def test_time_conversion():
    assert ps1.tai_minus_utc(56108.9) == 34.0 and ps1.tai_minus_utc(56109.1) == 35.0
    t = np.array([55500.25, 56500.25, -999.0])
    utc = ps1.obstime_to_utc_mid(t)
    np.testing.assert_allclose((t[:2] - utc[:2]) * 86400.0, [34.0, 35.0], atol=1e-4)
    assert np.isnan(utc[2])
    # Haleakala: 06:00 and 14:00 UTC are the same night; next 06:00 UTC is the next night.
    n = ps1.night_index(np.array([56000.25, 56000.583, 56001.25]))
    assert n[0] == n[1] and n[2] == n[0] + 1


def test_flux_to_abmag():
    mag, err = ps1.flux_to_abmag(np.array([3631.0, 1e-5, -1.0, np.nan]), np.array([363.1, 1e-6, 1.0, 1.0]))
    np.testing.assert_allclose(mag[0], 0.0, atol=1e-12)
    np.testing.assert_allclose(mag[1], 8.9 + 12.5, atol=0.01)  # 10 uJy ~ 21.4 AB
    np.testing.assert_allclose(err[:2], [0.10857362, 0.10857362], rtol=1e-6)
    assert np.isnan(mag[2:]).all() and np.isnan(err[2:]).all()


def test_detection_table_from_fixture(raw):
    t = ps1.to_detection_table(raw)
    assert isinstance(t, DetectionTable) and len(t) == 614 and t.survey == "ps1_dr2"
    assert set(np.unique(t.band)) <= set("grizy")
    i = 0
    np.testing.assert_allclose(t.mjd[i], raw["obsTime"][i] - ps1.tai_minus_utc(raw["obsTime"][i]) / 86400.0, atol=1e-9)
    assert t.exposure_id[i] == f"ps1_{raw['imageID'][i] // 100}"
    for k in ("infoFlag", "infoFlag2", "infoFlag3", "psfQfPerfect", "objID", "night", "frame_id", "obs_time_tai"):
        assert k in t.extra
    # all detections of one frame share a single obsTime
    fr = t.extra["frame_id"]
    for f in np.unique(fr):
        assert np.ptp(t.mjd[fr == f]) == 0.0


# --------------------------------------------------------------------------- planning
def test_plan_cells_partition_box_with_ra_wrap():
    box = ps1.Box(359.6, 0.5, -1.0, 0.2)
    cells = ps1.plan_cells(box, 0.25)
    assert all(c.radius <= ps1.MAX_RADIUS_DEG for c in cells)
    rng = np.random.default_rng(3)
    ra = (359.6 + rng.uniform(0, box.ra_width, 5000)) % 360.0
    dec = rng.uniform(-1.0, 0.2, 5000)
    hits = np.zeros(len(ra), int)
    for c in cells:
        in_rng = (ra >= c.ra_lo) & ((ra <= c.ra_hi) if c.ra_hi_inclusive else (ra < c.ra_hi))
        in_rng &= (dec >= c.dec_lo) & ((dec <= c.dec_hi) if c.dec_hi_inclusive else (dec < c.dec_hi))
        assert np.all(ps1.angular_sep_deg(c.ra, c.dec, ra[in_rng], dec[in_rng]) <= c.radius)
        hits += in_rng
    assert np.all(hits == 1)  # every point in exactly one cell
    assert box.contains(np.array([359.7, 0.1, 1.0]), np.array([0.0, 0.0, 0.0])).tolist() == [True, True, False]


def test_box_centred_area_and_cone_cells():
    b = ps1.Box.centred(37.5, 15.0, 1.0)
    assert abs(b.area_deg2() - 1.0) < 1e-9
    cone = ps1.Cone(10.0, 80.0, 0.6)
    cells = ps1.plan_cells(cone, 0.3)
    rng = np.random.default_rng(1)
    r = 0.6 * np.sqrt(rng.uniform(0, 1, 2000))
    th = rng.uniform(0, 2 * np.pi, 2000)
    dec = 80.0 + r * np.sin(th)
    ra = 10.0 + r * np.cos(th) / np.cos(np.radians(dec))
    inside = cone.contains(ra, dec)
    covered = np.zeros(len(ra), bool)
    for c in cells:
        covered |= (ra >= c.ra_lo) & (ra <= c.ra_hi) & (dec >= c.dec_lo) & (dec <= c.dec_hi)
    assert covered[inside].all()
    with pytest.raises(ValueError):
        ps1.plan_cells(ps1.Box(0, 10, 0, 2), cell_deg=2.0)


# --------------------------------------------------------------------------- harvesting
def test_harvest_matches_truth_without_paging(fixture_text, raw, tmp_path):
    fake = FakeMast(fixture_text)
    res = ps1.harvest(FIX_BOX, client=_client(fake), cell_deg=0.02, pad_arcsec=0.0, cache_dir=tmp_path)
    truth = np.sort(raw["detectID"][FIX_BOX.contains(raw["ra"], raw["dec"])])
    np.testing.assert_array_equal(res.raw["detectID"], truth)
    assert res.stats["n_cells_paged"] == 0
    assert res.stats["n_rows_fetched"] == len(truth)  # range filters: no overlap between cells
    assert res.stats["n_requests"] == 2 * res.stats["n_cells"]  # count + one page each


def test_harvest_pages_when_count_exceeds_pagesize(fixture_text, raw, tmp_path):
    fake = FakeMast(fixture_text)
    res = ps1.harvest(FIX_BOX, client=_client(fake), cell_deg=0.02, pagesize=37, pad_arcsec=0.0, cache_dir=tmp_path)
    truth = np.sort(raw["detectID"][FIX_BOX.contains(raw["ra"], raw["dec"])])
    np.testing.assert_array_equal(res.raw["detectID"], truth)
    assert res.stats["n_cells_paged"] == res.stats["n_cells"]
    assert all("sort_by=detectID" in u for u in fake.urls if ".csv?" in u)


def test_silent_truncation_falls_back_to_sorted_paging(fixture_text, raw):
    fake = FakeMast(fixture_text, truncate_unsorted=50)  # server returns 50 rows, count says more
    cell = ps1.Cell(37.5175, 15.0175, 0.03, 37.50, 37.535, 15.00, 15.035, True, True)
    r = ps1.fetch_cell(cell, _client(fake), pagesize=10_000)
    assert r.paged and r.n_rows == r.count == 614


def test_inconsistent_paging_raises(fixture_text):
    class Lossy(FakeMast):
        def __call__(self, url, timeout):
            body = super().__call__(url, timeout)
            if "page=2" in url:  # drop the last row of page 2
                body = b"\n".join(body.rstrip(b"\n").split(b"\n")[:-1]) + b"\n"
            return body

    cell = ps1.Cell(37.5175, 15.0175, 0.03, 37.50, 37.535, 15.00, 15.035, True, True)
    with pytest.raises(ps1.HarvestError):
        ps1.fetch_cell(cell, _client(Lossy(fixture_text)), pagesize=200)


def test_dedupe_by_detect_id(raw):
    both = {k: np.concatenate([v, v[:100]]) for k, v in raw.items()}
    d = ps1.dedupe(both)
    assert len(d["detectID"]) == 614 and np.all(np.diff(d["detectID"]) > 0)


def test_cache_resume_makes_no_requests(fixture_text, tmp_path):
    fake = FakeMast(fixture_text)
    first = ps1.harvest(FIX_BOX, client=_client(fake), cell_deg=0.02, pagesize=40, cache_dir=tmp_path)
    fake2 = FakeMast(fixture_text)
    second = ps1.harvest(FIX_BOX, client=_client(fake2), cell_deg=0.02, pagesize=40, cache_dir=tmp_path)
    assert fake2.urls == [] and second.stats["n_cells_from_cache"] == second.stats["n_cells"]
    np.testing.assert_array_equal(first.raw["detectID"], second.raw["detectID"])
    # a partially fetched cell (pages present, no meta.json) reuses the saved pages
    metas = list((tmp_path / "cells").glob("*/meta.json"))
    metas[0].unlink()
    fake3 = FakeMast(fixture_text)
    ps1.harvest(FIX_BOX, client=_client(fake3), cell_deg=0.02, pagesize=40, cache_dir=tmp_path)
    assert [u for u in fake3.urls if ".csv?" in u] == [] and len(fake3.urls) == 1  # just the count


def test_retry_backoff_and_concurrency_bound(fixture_text):
    sleeps: list[float] = []
    fake = FakeMast(fixture_text, fail_first=2, delay=0.01)
    client = ps1.MastClient(opener=fake, sleep=sleeps.append, backoff_s=1.0, max_concurrency=10)
    res = ps1.harvest(FIX_BOX, client=client, cell_deg=0.01, max_workers=10)
    assert sleeps == [1.0, 2.0] or sorted(sleeps) == [1.0, 1.0]
    assert client.n_retries == 2 and fake.max_inflight <= 3
    assert len(res.raw["detectID"]) == FIX_BOX.contains(*(lambda r: (r["ra"], r["dec"]))(ps1.parse_csv(fixture_text))).sum()

    hard = FakeMast(fixture_text, fail_first=1, fail_code=400)
    with pytest.raises(ps1.HarvestError):
        _client(hard).count({"ra": "37.5", "dec": "15", "radius": "0.01"})
    always = FakeMast(fixture_text, fail_first=100)
    with pytest.raises(ps1.HarvestError):
        _client(always, retries=2).count({"ra": "37.5", "dec": "15", "radius": "0.01"})


# --------------------------------------------------------------------------- quality cuts
def _synthetic(n: int, **extra) -> DetectionTable:
    """SYNTHETIC detections at a common position/epoch unless overridden."""
    base = dict(psfFlux=np.full(n, 1e-5), psfFluxErr=np.full(n, 1e-6), psfQfPerfect=np.full(n, 0.99),
                psfChiSq=np.full(n, 1.0), infoFlag=np.zeros(n, np.int64), infoFlag2=np.zeros(n, np.int64),
                infoFlag3=np.zeros(n, np.int64), objID=np.arange(1, n + 1, dtype=np.int64))
    base.update(extra)
    ra = base.pop("ra", np.full(n, 30.0))
    dec = base.pop("dec", np.full(n, 10.0))
    mjd = base.pop("mjd", np.full(n, 56000.3))
    band = base.pop("band", np.full(n, "r"))
    eid = base.pop("exposure_id", np.full(n, "ps1_1"))
    mag, err = ps1.flux_to_abmag(base["psfFlux"], base["psfFluxErr"])
    return DetectionTable(np.arange(n).astype(str), ra, dec, mjd, mag, err, band, eid, "synthetic", base)


def test_quality_cuts_each_reason():
    n = 9
    t = _synthetic(
        n,
        psfFlux=np.array([1e-5, 4e-6, -1, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5]),
        psfQfPerfect=np.array([0.99, 0.99, 0.99, 0.5, 0.99, 0.99, 0.99, 0.99, 0.99]),
        infoFlag=np.array([0, 0, 0, 0, ps1.INFO_FLAG["CR_LIMIT"], 0, 0, 0, ps1.INFO_FLAG["PAIR"]], np.int64),
        infoFlag2=np.array([0, 0, 0, 0, 0, ps1.INFO_FLAG2["ON_BURNTOOL"], 0, 0, 0], np.int64),
        infoFlag3=np.array([0, 0, 0, 0, 0, 0, ps1.INFO_FLAG3["ARTIFACT"], ps1.INFO_FLAG3["POOR_ASTROM"], 0], np.int64),
        psfChiSq=np.array([1, 1, 1, 1, 1, 1, 1, 1, 50.0]),
    )
    m = ps1.quality_cuts(t)
    assert list(m) == list(ps1.CUT_ORDER)
    assert m["snr"].tolist() == [True, False, False] + [True] * 6
    assert not m["flux_valid"][2] and not m["psf_qf_perfect"][3] and not m["info_flag"][4]
    assert not m["info_flag2"][5] and not m["info_flag3"][6] and not m["psf_chisq"][8]
    assert m["info_flag3"][7] and m["info_flag"][8]  # POOR_ASTROM and PAIR are not cut
    assert ps1.quality_mask(t).tolist() == [True] + [False] * 6 + [True, False]
    loose = ps1.QualityCuts(snr_min=3.0, psf_chisq_max=100.0, bad_info_flag3=0)
    assert ps1.quality_mask(t, loose).tolist() == [True, True, False, False, False, False, True, True, True]


def test_default_flag_masks_match_docs():
    assert ps1.DEFAULT_BAD_INFO_FLAG & 0x4000  # EXT_LIMIT
    assert ps1.DEFAULT_BAD_INFO_FLAG & ps1.INFO_FLAG["POOR"] == 0
    assert ps1.DEFAULT_BAD_INFO_FLAG3 == 0x2000


# --------------------------------------------------------------------------- orphans
def test_select_orphans_synthetic():
    """SYNTHETIC: static star (one objID, 2 nights); static source split into two objIDs on
    different nights; a split source whose second objID is multi-night; and a slow mover
    (one objID per night, TTI pair each night, 7"/day)."""
    a = 1 / 3600.0
    ra = [30.0, 30.0,                      # star objID 1 nights 0,1
          31.0, 31.0 + 0.3 * a,            # split: objID 2 night 0, objID 3 night 2
          32.0, 32.0, 32.0 + 0.4 * a,      # objID 4 nights 0,1 ; objID 5 night 3 near it
          33.0, 33.0, 33.0 + 7 * a, 33.0 + 7 * a, 33.0 + 14 * a]   # mover objIDs 6,7,8
    n = len(ra)
    mjd = np.array([56000.3, 56001.3, 56000.3, 56002.3, 56000.3, 56001.3, 56003.3,
                    56000.30, 56000.31, 56001.30, 56001.31, 56002.30])
    obj = np.array([1, 1, 2, 3, 4, 4, 5, 6, 6, 7, 7, 8], np.int64)
    t = _synthetic(n, ra=np.array(ra), dec=np.full(n, 10.0), mjd=mjd, objID=obj)
    res = ps1.select_orphans(t, min_sep_days=0, min_other_nights=1)  # legacy any-other-night rule
    assert res.stages["single_night_objid"].tolist() == [False, False, True, True, False, False, True] + [True] * 5
    assert res.stages["no_static_match"].tolist() == [False, False, True, True, False, False, False] + [True] * 5
    assert res.mask.tolist() == [False] * 7 + [True] * 5
    mult = ps1.orphan_multiplicity(t, res.mask)
    assert mult == {"n_objects": 3, "n_single": 1, "n_multi": 2, "n_det_in_multi": 4}


def test_select_orphans_fixture_invariants(raw):
    t = ps1.to_detection_table(raw)
    for kw, max_span in (({"min_sep_days": 0, "min_other_nights": 1}, 0), ({}, ps1.ORPHAN_MIN_SEP_DAYS - 1)):
        res = ps1.select_orphans(t, **kw)
        s = res.stages
        assert s["no_cross_night_match"].sum() <= s["no_static_match"].sum() <= s["single_night_objid"].sum() < len(t)
        orph = res.mask
        obj, night = t.extra["objID"], t.extra["night"]
        for o in np.unique(obj[orph]):  # every orphan objID spans < the static gap, no non-orphan rows
            nights = night[obj == o]
            assert nights.max() - nights.min() <= max_span and orph[obj == o].all()
        assert 0.2 < orph.mean() < 0.6  # pilot: ~34% of detections are single-night


# --------------------------------------------------------------------------- exposures
def test_build_exposures_recovers_synthetic_depth():
    """SYNTHETIC exposure: sky-limited flux error sigma -> m5 = -2.5 log10(5 sigma / 3631);
    static stars detected with a known logistic completeness (m50=21.0, eff=0.8)."""
    rng = np.random.default_rng(7)
    sigma = 1.2e-6
    m5_true = -2.5 * math.log10(5 * sigma / 3631.0)
    nstar = 3000
    star_mag = rng.uniform(16.0, 22.5, nstar)
    star_ra = 30.0 + rng.uniform(0, 0.5, nstar)
    star_dec = 10.0 + rng.uniform(0, 0.5, nstar)
    rows = {k: [] for k in ("ra", "dec", "mjd", "obj", "flux", "eid", "band")}
    nights = [56000.3, 56001.3, 56002.3, 56005.3]
    for k, t0 in enumerate(nights):  # reference epochs: everything detected
        for i in range(nstar):
            rows["ra"].append(star_ra[i]); rows["dec"].append(star_dec[i]); rows["mjd"].append(t0)
            rows["obj"].append(i + 1); rows["flux"].append(3631 * 10 ** (-0.4 * star_mag[i]))
            rows["eid"].append(f"ps1_{k}"); rows["band"].append("r")
    p = 0.8 / (1 + np.exp((star_mag - 21.0) / 0.2))
    det = rng.uniform(size=nstar) < p
    det_test_half = det & (star_ra < 30.25)  # test exposure only covers half the field
    for i in np.flatnonzero(det_test_half):
        rows["ra"].append(star_ra[i]); rows["dec"].append(star_dec[i]); rows["mjd"].append(56010.3)
        rows["obj"].append(i + 1); rows["flux"].append(3631 * 10 ** (-0.4 * star_mag[i]))
        rows["eid"].append("ps1_test"); rows["band"].append("r")
    n = len(rows["ra"])
    flux = np.array(rows["flux"])
    ferr = np.sqrt(sigma**2 + (0.02 * flux) ** 2)
    t = _synthetic(n, ra=np.array(rows["ra"]), dec=np.array(rows["dec"]), mjd=np.array(rows["mjd"]),
                   objID=np.array(rows["obj"], np.int64), psfFlux=flux, psfFluxErr=ferr,
                   exposure_id=np.array(rows["eid"]), band=np.array(rows["band"]))
    t.extra["frame_id"] = np.zeros(n, np.int64)
    region = ps1.Box(30.0, 30.5, 10.0, 10.5)
    exps, cov = ps1.build_exposures(t, region=region, cell_arcmin=4.0)
    i = int(np.flatnonzero(exps.exposure_id == "ps1_test")[0])
    assert abs(exps.maglim[i] - m5_true) < 0.03  # 2% flux-error floor inflates sigma slightly
    x = exps.extra
    assert abs(x["m50_recovery"][i] - 21.0) < 0.1 and abs(x["recovery_eff"][i] - 0.8) < 0.05
    assert 0.1 < x["covered_area_deg2"][i] < 0.15  # ~half of a 0.25 deg^2 field (cell-quantised)
    assert exps.extra["footprint_clipped"].all() and exps.fov_radius_deg[i] < 0.5
    assert cov.covered("ps1_test", np.array([30.1, 30.45]), np.array([10.2, 10.2])).tolist() == [True, False]
    assert cov.covered("nope", np.array([30.1]), np.array([10.2])).tolist() == [False]
    # turnover sits brighter than the 5-sigma limit for this completeness curve
    assert x["m_turnover"][i] < exps.maglim[i]


def test_exposures_and_report_on_fixture(raw, tmp_path):
    t = ps1.to_detection_table(raw)
    t.extra["in_core"] = np.ones(len(t), bool)
    q = ps1.quality_mask(t)
    exps, cov = ps1.build_exposures(t, quality=q, region=FIX_BOX)
    assert len(exps) == len(np.unique(t.extra["frame_id"]))
    assert set(exps.band) <= set("grizy")
    assert np.all(exps.extra["n_det"] >= exps.extra["n_det_quality"])
    back = ps1.Coverage.load(cov.save(tmp_path / "cov.npz"))
    np.testing.assert_array_equal(back.keys, cov.keys)
    orph = ps1.select_orphans(t)
    rep = ps1.density_report(t, orph, exps, np.ones(len(t), bool), FIX_BOX.area_deg2())
    steps = list(rep["quality_steps"])
    assert steps == ["orphans", *ps1.CUT_ORDER]
    ns = [rep["quality_steps"][k]["n"] for k in steps]
    assert all(a >= b for a, b in zip(ns, ns[1:]))
    json.dumps(rep)


def test_fit_recovery_degenerate():
    assert all(math.isnan(v) for v in ps1.fit_recovery(np.arange(10.0), np.ones(10, bool)))
    assert math.isnan(ps1.m5_from_flux_err(np.array([np.nan, -1.0])))
    assert math.isnan(ps1.mag_turnover(np.array([20.0, 21.0])))


# --------------------------------------------------------------------------- live
live = pytest.mark.skipif(os.environ.get("P9_LIVE") != "1", reason="set P9_LIVE=1 for live MAST tests")


@live
def test_live_small_cone_complete(tmp_path):
    client = ps1.MastClient()
    cone = ps1.Cone(37.5, 15.0, 0.02)
    res = ps1.harvest(cone, client=client, cell_deg=0.02, pagesize=200, pad_arcsec=0.0, cache_dir=tmp_path)
    n_server = client.count({"ra": "37.5", "dec": "15.0", "radius": "0.02"})
    # server cone vs client-side cone trim can differ by a few boundary rows
    assert abs(res.stats["n_rows_core"] - n_server) <= max(3, 0.002 * n_server)
    assert res.stats["n_cells_paged"] >= 1
