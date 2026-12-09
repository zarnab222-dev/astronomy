"""Review round 1: data-selection and completeness fixes. Offline; all inputs SYNTHETIC unless noted."""
from __future__ import annotations

import math

import numpy as np
import pytest

from planet9 import controls, linker as L, mining, nsc, ps1
from planet9.detections import DetectionTable, ExposureTable


# --------------------------------------------------------------------------- A: NSC ndet cut
def test_nsc_single_night_object_with_ten_exposures_passes_orphan_predicate():
    # one object, 10 exposures in one night (deltamjd 0.1 d): the old default (ndet <= 3) dropped it
    assert not nsc.orphan_object_mask([10], [0.1], [0], max_ndet=3)[0]
    assert nsc.orphan_object_mask([10], [0.1], [0])[0]
    assert not nsc.orphan_object_mask([10], [1.2], [0])[0]  # spans nights: still not an orphan
    sql = nsc.orphan_sql(150.0, 150.25, 2.0, 2.25)
    assert "o.ndet <=" not in sql and "o.deltamjd < 0.3" in sql


def test_nsc_harvest_keeps_many_detection_object(monkeypatch):
    head = ("objectid,ndet,deltamjd,o_class_star,o_flags,o_fwhm,measid,ra,dec,raerr,decerr,mjd,filter,mag_auto,"
            "magerr_auto,mag_aper2,magerr_aper2,exposure,ccdnum,x,y,fwhm,class_star,asemi,bsemi,theta,kron_radius,"
            "flags,exptime,exp_fwhm,depth10sig,instrument\n")
    rows = "".join(f"1_{k},{n},{dm},0.9,0,1.0,m{k}_{j},150.1,2.1,0.02,0.02,{57000.1 + 0.01 * j},r,22.0,0.1,22.0,0.1,"
                   f"e{j},1,1,1,1.0,0.9,1,1,0,3.5,0,90,1.0,23.5,c4d\n"
                   for k, n, dm in ((0, 10, 0.1), (1, 4, 0.5)) for j in range(n))
    monkeypatch.setattr(nsc, "_http", lambda url, **kw: (200, (head + rows).encode(), {}))
    det = nsc.harvest_orphans(150.0, 150.25, 2.0, 2.25, cache_dir=None)
    assert len(det) == 10 and set(det.extra["objectid"]) == {"1_0"}  # deltamjd 0.5 object re-cut client-side


# --------------------------------------------------------------------------- B: PS1 orphan rule
def _stationary_point_track(r_au=1500.0, n_nights=5, seed=3):
    """SYNTHETIC: a bound 1500 AU orbit observed from F51 on consecutive nights centred on the day
    its daily sky motion is smallest (a stationary point), two visits 20 min apart per night."""
    obj = L.random_bound_objects(1, r_au, 20.0, ra_deg=37.5, dec_deg=15.0, radius_deg=0.1, mjd_ref=56500.0,
                                 seed=seed)[0]
    days = np.floor(56300.0 + np.arange(0, 365)) + 0.45  # ~local midnight at Haleakala
    def pos(t):
        d = L.astrometric_directions(obj.x0, obj.v0, obj.mjd_tt_ref, L.utc_to_tt_mjd(t), L.observer_barycentric_au(t, "F51"))
        return d / np.linalg.norm(d, axis=1, keepdims=True)
    u = pos(days)
    rate = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", u[1:], u[:-1]), -1, 1))) * 3600
    k = int(np.argmin(rate))
    t = np.concatenate([[d, d + 20 / 1440] for d in days[k - n_nights // 2:k - n_nights // 2 + n_nights]])
    ra, dec = L.vec_to_radec(pos(t))
    return t, ra, dec, rate[k]


def _ps1_table(ra, dec, mjd, obj):
    n = len(ra)
    return DetectionTable(det_id=[f"d{i}" for i in range(n)], ra_deg=ra, dec_deg=dec, mjd=mjd, mag=np.full(n, 20.0),
                          mag_err=np.full(n, 0.05), band=["r"] * n, exposure_id=[f"e{i}" for i in range(n)],
                          survey="ps1_dr2", extra={"objID": np.asarray(obj, np.int64)})


def test_1500au_object_near_stationary_point_survives_orphan_selection():
    t, ra, dec, rate = _stationary_point_track()
    assert rate < 1.0  # arcsec/day: the docstring's ">~2 arcsec/day beyond 250 AU" is false here
    nights = ps1.night_index(t)
    # worst case for IPP association: one objID for the whole track; plus per-night objIDs
    for obj in (np.full(len(t), 77), 100 + nights - nights.min()):
        dets = _ps1_table(ra, dec, t, obj)
        legacy = ps1.select_orphans(dets, min_sep_days=0, min_other_nights=1).mask
        assert not legacy.all()  # reproduces the loss on the old rule
        assert ps1.select_orphans(dets).mask.all()


def test_static_source_still_rejected_with_gap():
    a = 1 / 3600
    mjd = np.array([56000.4, 56001.4, 56060.4, 56400.4])
    # star with one objID over 400 d; split star with single-night objIDs 60 d apart; a star seen
    # only on two nights 1 d apart (survives the gap rule by design: the measured trade-off)
    ra = np.r_[np.full(4, 30.0), 31.0, 31.0 + 0.3 * a, 32.0, 32.0 + 0.2 * a]
    dets = _ps1_table(ra, np.full(8, 10.0), np.r_[mjd, 56000.4, 56060.4, 56000.4, 56001.4], [1, 1, 1, 1, 2, 3, 4, 5])
    assert ps1.select_orphans(dets).mask.tolist() == [False] * 6 + [True, True]


def test_completeness_filter_applies_orphan_selection_to_injections():
    a = 1 / 3600
    raw = _ps1_table(np.full(3, 30.0), np.full(3, 10.0), np.array([56000.4, 56100.4, 56400.4]), [9, 9, 9])
    keep = mining.ps1_injection_filter(raw)
    t, ra, dec, _ = _stationary_point_track()
    inj = _ps1_table(np.r_[30.0 + 0.2 * a, ra], np.r_[10.0, dec], np.r_[56200.4, t], np.zeros(len(t) + 1))
    assert keep(inj).tolist() == [False] + [True] * len(t)  # on a static star: lost; slow mover: kept


# --------------------------------------------------------------------------- C: injection geometry
def _one_exposure(ra=37.5, dec=15.0, fov=1.0, mjd=56500.0):
    return ExposureTable(exposure_id=["ps1_1"], mjd=[mjd], ra_deg=[ra], dec_deg=[dec], fov_radius_deg=[fov], band=["r"],
                         maglim=[30.0], survey="synthetic", extra={"obs_code": np.array(["F51"])})


def test_injection_uses_coverage_map_not_disk():
    exp = _one_exposure()
    objs = L.random_bound_objects(40, 500.0, 18.0, ra_deg=37.5, dec_deg=15.0, radius_deg=0.8, mjd_ref=56500.0, seed=1)
    model = L.InjectionModel(p_max=1.0)
    disk = L.inject_synthetic_objects(exp, objs, model, seed=0)
    assert len(disk) == 40
    # measured footprint: only the cells holding the first 10 objects' positions are covered
    cell = 4 / 60
    keys = np.unique(ps1.Coverage.cell_keys(disk.ra_deg[:10], disk.dec_deg[:10], cell))
    cov = ps1.Coverage(cell, np.array(["ps1_1"]), np.array([0, len(keys)]), keys)
    got = L.inject_synthetic_objects(exp, objs, model, seed=0, coverage=cov)
    assert set(got.extra["inj_id"]) >= set(range(10)) and len(got) < 20
    assert np.all(np.isin(ps1.Coverage.cell_keys(got.ra_deg, got.dec_deg, cell), keys))
    empty = ps1.Coverage(cell, np.array(["other"]), np.array([0, 1]), keys[:1])
    assert len(L.inject_synthetic_objects(exp, objs, model, coverage=empty)) == 0


@pytest.mark.parametrize("box", [ps1.Box(37.0, 38.0, 14.5, 15.5), ps1.Box(359.5, 0.5, -0.5, 0.5)])
def test_box_placement_uniform_in_box(box):
    objs = L.random_bound_objects(400, 500.0, 20.0, ra_deg=0.0, dec_deg=0.0, radius_deg=0.1, mjd_ref=56500.0,
                                  seed=2, box=box)
    geo = np.array([o.x0 for o in objs]) - L.earth_barycentric_au(56500.0)
    ra, dec = L.vec_to_radec(geo)
    assert box.contains(ra, dec).all()
    dra = (ra - box.ra_min) % 360.0
    assert dra.min() < 0.1 * box.ra_width and dra.max() > 0.9 * box.ra_width  # spread over the box
    assert np.ptp(dec) > 0.8


def test_injection_recovery_box_drops_rows_outside(monkeypatch):
    exp = L.synthetic_exposures(37.5, 15.0, n_years=2, nights_per_season=8, fov_radius_deg=1.5, seed=1)
    bg = L.synthetic_noise_detections(exp, orphans_per_exposure=5, seed=1)
    box = ps1.Box(37.4, 37.6, 14.9, 15.1)  # small: fast 150 AU objects leave it
    monkeypatch.setattr(L, "link", lambda table, config, diagnostics=None: [])
    res = L.injection_recovery(bg, exp, r_values=[150.0], mag_values=[18.0], n_per_cell=10, box=box,
                               model=L.InjectionModel(p_max=1.0), inj_filter=lambda t: np.ones(len(t), bool))
    rows = res["n_inj_rows"]
    assert rows["in_box"] < rows["observed"] and rows["selected"] == rows["in_box"]
    res = L.injection_recovery(bg, exp, r_values=[150.0], mag_values=[18.0], n_per_cell=10, box=box,
                               inj_filter=lambda t: np.zeros(len(t), bool))
    assert res["n_inj_rows"]["selected"] == 0 and res["detectable"].sum() == 0


def _stub_injection(calls):
    def fake(orphans, exposures, *, r_values, mag_values, n_per_cell, config, model, seed, **kw):
        calls.append((model.colors, kw))
        shape = (len(r_values), len(mag_values))
        return {"injected": np.full(shape, n_per_cell), "detectable": np.full(shape, n_per_cell),
                "recovered": np.zeros(shape, int), "n_links_without_injection": 0, "n_inj_rows": {}}
    return fake


def test_completeness_reports_named_color_templates_without_changing_default(monkeypatch):
    calls = []
    monkeypatch.setattr(mining, "injection_recovery", _stub_injection(calls))
    model = L.InjectionModel()
    out = mining.completeness(None, None, model, r_values=(500,), mag_values=(21.5,), n_per_cell=2, seeds=(1,),
                              color_templates=["methane_blue"])
    assert calls[0][0] == model.colors and calls[1][0] == mining.COLOR_TEMPLATES["methane_blue"]
    assert out["model"]["colors"] == model.colors and set(out["by_color_template"]) == {"methane_blue"}
    blue = dict(mining.COLOR_TEMPLATES["methane_blue"])  # band - r from g-r=0.2, r-i=-0.3, r-z=-0.8, r-y=-1.0
    assert blue == {"g": 0.2, "r": 0.0, "i": 0.3, "z": 0.8, "y": 1.0}
    assert mining.COLOR_TEMPLATES["red_default"] == L.InjectionModel().colors


# --------------------------------------------------------------------------- D: like-with-like distance
def test_true_barycentric_r_at_reference_epoch():
    from planet9.ephemeris import ssb_offset
    obj = L.random_bound_objects(1, 87.0, 20.0, ra_deg=30.0, dec_deg=5.0, radius_deg=0.1, mjd_ref=56000.0,
                                 seed=5, rdot_frac=1.0)[0]
    t = np.sort(55100.0 + np.random.default_rng(0).uniform(0, 1800, 40))
    obs = L.observer_barycentric_au(t, "F51")
    d = L.astrometric_directions(obj.x0, obj.v0, obj.mjd_tt_ref, L.utc_to_tt_mjd(t), obs)
    x = obs + d  # barycentric position at emission time
    eps = math.radians(23.4392911)
    sun = np.array([(lambda v: (v[0], math.cos(eps) * v[1] - math.sin(eps) * v[2],
                                math.sin(eps) * v[1] + math.cos(eps) * v[2]))(-ssb_offset(jd)[0]) for jd in t + 2400000.5])
    r_helio = np.linalg.norm(x - sun, axis=1)
    ra, dec = L.vec_to_radec(d)
    n = len(t)
    field = DetectionTable(det_id=[f"t{i}" for i in range(n)], ra_deg=ra, dec_deg=dec, mjd=t, mag=np.full(n, 20.0),
                           mag_err=np.full(n, 0.1), band=["r"] * n, exposure_id=[""] * n, survey="ps1",
                           extra={"truth": np.ones(n, bool), "pred_r_au": r_helio})
    t_ref = 55400.0  # away from the median epoch, as a link's reference epoch can be
    want = float(np.linalg.norm(L.kepler_propagate(obj.x0, obj.v0, [(L.utc_to_tt_mjd(t_ref) - obj.mjd_tt_ref) / 365.25])[0]))
    assert mining.true_barycentric_r_au(field, t_ref) == pytest.approx(want, abs=2e-3)
    assert abs(np.median(r_helio) - want) > 0.02  # the old comparison quantity is off by more


# --------------------------------------------------------------------------- E: exact intervals
def test_exact_intervals():
    np.testing.assert_allclose(mining.clopper_pearson(0, 10), [0.0, 0.30850], atol=1e-4)
    np.testing.assert_allclose(mining.clopper_pearson(10, 10), [0.69150, 1.0], atol=1e-4)
    np.testing.assert_allclose(mining.clopper_pearson(5, 10), [0.18709, 0.81291], atol=1e-4)
    np.testing.assert_allclose(mining.poisson_interval(0), [0.0, 3.68888], atol=1e-4)
    np.testing.assert_allclose(mining.poisson_interval(5), [1.62349, 11.66833], atol=1e-4)
    assert mining.clopper_pearson(np.zeros((2, 3)), np.full((2, 3), 4)).shape == (2, 3, 2)


def test_results_json_carry_intervals(monkeypatch):
    calls = []
    monkeypatch.setattr(mining, "injection_recovery", _stub_injection(calls))
    out = mining.completeness(None, None, L.InjectionModel(), r_values=(200, 500), mag_values=(21.0,), n_per_cell=4,
                              seeds=(1, 2))
    ci = np.asarray(out["completeness_ci95_clopper_pearson"])
    assert ci.shape == (2, 1, 2)
    np.testing.assert_allclose(ci[0, 0], mining.clopper_pearson(0, 8))

    class FakeNull:
        n_realizations = 3
        links = [[], [], []]
        def counts(self, k):
            return np.array([2, 0, 1]) if k <= 5 else np.zeros(3, int)
    monkeypatch.setattr(mining, "link", lambda *a, **k: [])
    monkeypatch.setattr(mining, "false_alarm_null", lambda *a, **k: FakeNull())
    orph = DetectionTable(det_id=[], ra_deg=[], dec_deg=[], mjd=[], mag=[], mag_err=[], band=[], exposure_id=[])
    res, _ = mining.mine(orph, area_deg2=2.0, null_kinds=("parallax_rotate",))
    row = res["nulls"]["parallax_rotate"]["per_deg2"]["5"]
    assert row["rate"] == pytest.approx(3 / 6)
    np.testing.assert_allclose(row["ci95_poisson"], mining.poisson_interval(3) / 6)


# --------------------------------------------------------------------------- F: small fixes
def test_controls_csv_maps_sentinel_to_nan():
    cols = ("detectID", "psfQfPerfect", "psfChiSq")
    out = controls._parse_ps1_csv(b"detectID,psfQfPerfect,psfChiSq\n1,-999,2.5\n2,0.9,-999.0\n", cols)
    assert np.isnan(out["psfQfPerfect"][0]) and np.isnan(out["psfChiSq"][1]) and out["psfChiSq"][0] == 2.5


def test_nsc_box_crossing_ra_zero():
    tiles = nsc._tiles(359.5, 0.5, -0.25, 0.25, 0.25)
    assert all(0.0 <= a < b <= 360.0 for a, b, _, _ in tiles)
    width = sum(b - a for a, b, c, d in tiles if c == -0.25)
    assert width == pytest.approx(1.0)
    sql = nsc.orphan_sql(359.5, 0.5, -0.25, 0.25)
    assert "ARRAY[359.5,-0.25, 360.0,-0.25" in sql and "ARRAY[0.0,-0.25, 0.5,-0.25" in sql and " OR " in sql
