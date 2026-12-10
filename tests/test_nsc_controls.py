"""Offline tests for the NSC known-object controls: labelling, coverage, selection-loss accounting.
All rows here are synthetic fixtures (no network)."""
import math

import numpy as np
import pytest

from planet9 import controls, nsc
from planet9 import nsc_controls as C
from planet9.detections import DetectionTable


def _eph(mjd, ra, dec, rate_ra=3.0, rate_dec=0.0, r=50.0, v=21.0, name="X"):
    n = len(mjd)
    f = lambda x: np.full(n, float(x))
    return controls.Ephemeris(name, np.asarray(mjd, float), np.asarray(ra, float), np.asarray(dec, float),
                              f(rate_ra), f(rate_dec), f(v), f(r), f(r - 1), f(150.0))


def _cols(**kw):
    n = len(kw["measid"])
    base = {"objectid": np.array([f"o{i}" for i in range(n)]), "ndet": np.ones(n), "deltamjd": np.zeros(n),
            "o_flags": np.zeros(n), "flags": np.zeros(n), "fwhm": np.ones(n), "exp_fwhm": np.ones(n),
            "magerr_auto": np.full(n, 0.05), "mag_auto": np.full(n, 21.0), "raerr": np.full(n, 0.03),
            "decerr": np.full(n, 0.03), "filter": np.full(n, "r"), "instrument": np.full(n, "c4d"),
            "exptime": np.full(n, 90.0)}
    base.update({k: np.asarray(v) for k, v in kw.items()})
    return base


def _offset(ra0, dec0, dx_arcsec, dy_arcsec):
    """Point displaced by (dx along +RA*cos dec, dy along +Dec) arcsec from (ra0, dec0)."""
    return ra0 + dx_arcsec / 3600 / math.cos(math.radians(dec0)), dec0 + dy_arcsec / 3600


def test_label_meas_both_conventions_and_one_truth_per_exposure():
    # Object moving +RA at 36"/hr (0.01"/s); exposures of 90 s and 200 s. The measured centroid
    # is the mid-exposure place, so offsets from the start-time place are +rate*exptime/2 along.
    rate = 36.0
    t0 = np.array([57000.10, 57000.20])
    exptime = np.array([90.0, 200.0])
    tm = t0 + exptime / 2 / 86400
    ra0, dec0 = 30.0, -20.0
    # place at mid time; start-time place lies rate*exptime/2 behind it
    ra_mid = np.array([ra0, ra0 + 0.01])
    shift = rate / 3600 * exptime / 2
    ra_start = ra_mid - shift / 3600 / math.cos(math.radians(dec0))
    eph_start = {"W84": _eph(t0, ra_start, [dec0] * 2, rate_ra=rate)}
    eph_mid = {"W84": _eph(tm, ra_mid, [dec0] * 2, rate_ra=rate)}
    # exposure A: the object (0.1" across-track) and a neighbour 0.6" away; exposure B: object only,
    # plus a far star (30")
    pa = _offset(ra_mid[0], dec0, 0.0, 0.1)
    pn = _offset(ra_mid[0], dec0, 0.0, 0.7)
    pb = _offset(ra_mid[1], dec0, 0.05, 0.0)
    pf = _offset(ra_mid[1], dec0, 30.0, 0.0)
    cols = _cols(measid=np.array(["a", "n", "b", "f"]), exposure=np.array(["A", "A", "B", "B"]),
                 ra=np.array([pa[0], pn[0], pb[0], pf[0]]), dec=np.array([pa[1], pn[1], pb[1], pf[1]]),
                 mjd=np.r_[t0[0], t0[0], t0[1], t0[1]], exptime=np.r_[exptime[0], exptime[0], exptime[1], exptime[1]])
    lab = C.label_meas(cols, eph_start, eph_mid, match_arcsec=1.0)
    assert lab["truth"].tolist() == [True, False, True, False]
    np.testing.assert_allclose(lab["sep_mid"][[0, 2]], [0.1, 0.05], atol=2e-3)
    np.testing.assert_allclose(lab["along_start"][[0, 2]], rate / 3600 * exptime / 2 + [0.0, 0.05], atol=2e-3)
    np.testing.assert_allclose(lab["cross_start"][0], 0.1, atol=2e-3)  # +Dec is left of +RA motion
    np.testing.assert_allclose(lab["along_mid"][[0, 2]], [0.0, 0.05], atol=2e-3)
    # with the start-time convention the 200 s exposure (1" behind) falls outside a 0.9" radius
    lab_s = C.label_meas(cols, eph_start, eph_mid, match_arcsec=0.9, convention="start")
    assert lab_s["truth"].tolist() == [True, False, False, False]


def test_label_meas_radius_grows_with_horizons_uncertainty():
    t = np.array([57000.1])
    e = _eph(t, [10.0], [0.0])
    e.ra_3sigma, e.dec_3sigma = np.array([0.6]), np.array([0.8])  # 1.0" 3-sigma
    p = _offset(10.0, 0.0, 1.5, 0.0)
    cols = _cols(measid=np.array(["a"]), exposure=np.array(["A"]), ra=np.array([p[0]]), dec=np.array([p[1]]),
                 mjd=t - 45 / 86400)
    lab = C.label_meas(cols, {}, {"W84": e}, match_arcsec=1.0)
    assert lab["truth"].tolist() == [True] and lab["match_radius_arcsec"][0] == pytest.approx(2.0)
    e.ra_3sigma, e.dec_3sigma = np.array([30.0]), np.array([40.0])
    far = _offset(10.0, 0.0, 6.0, 0.0)
    cols["ra"], cols["dec"] = np.array([far[0]]), np.array([far[1]])
    lab = C.label_meas(cols, {}, {"W84": e}, match_arcsec=1.0)
    assert not lab["truth"].any() and lab["match_radius_arcsec"][0] == 5.0  # capped


def test_label_meas_missing_ephemeris_rows_are_not_matches():
    cols = _cols(measid=np.array(["a"]), exposure=np.array(["A"]), ra=np.array([10.0]), dec=np.array([0.0]),
                 mjd=np.array([57000.0]))
    lab = C.label_meas(cols, {}, {}, match_arcsec=1.0)
    assert not lab["truth"].any() and np.isnan(lab["sep_mid"]).all()


def test_exposure_coverage_counts_measurements_near_the_place():
    cols = {"exposure": np.array(["A"] * 3 + ["B"] * 2 + ["C"])}
    sep = np.array([10.0, 20.0, 59.0, 5.0, 61.0, 0.2])
    truth = np.array([False] * 5 + [True])
    cov = C.exposure_coverage(cols, sep, truth, ["A", "B", "C", "D"])
    assert cov.tolist() == [True, False, True, False]


def test_orphan_cut_mirror_uses_orphan_sql_defaults_and_null_fails():
    d = C._orphan_defaults()
    assert d == {"max_deltamjd": 0.3, "max_flags": 0, "fwhm_ratio": (0.75, 1.75), "max_magerr": 0.25}
    sql = nsc.orphan_sql(0, 1, 0, 1)
    assert "o.deltamjd < 0.3" in sql and "m.magerr_auto <= 0.25" in sql and "0.75 * e.fwhm" in sql
    cols = _cols(measid=np.array(list("abcdefg")),
                 deltamjd=np.array([0.1, 400.0, 0.1, 0.1, 0.1, 0.1, np.nan]),
                 o_flags=np.array([0, 0, 2, 0, 0, 0, 0]), flags=np.array([0, 3, 0, 1, 0, 0, 0]),
                 fwhm=np.array([1.0, 1.0, 1.0, 1.0, 0.5, 1.0, 1.0]),
                 magerr_auto=np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.3, 0.1]))
    f = C.orphan_cut_failures(cols)
    assert f["kept"].tolist() == [True, False, False, False, False, False, False]
    assert f["deltamjd"].tolist() == [False, True, False, False, False, False, True]
    assert f["flags"].tolist() == [False, True, False, True, False, False, False]
    # boundaries are those of the SQL (inclusive <= on flags/magerr/fwhm ratio, strict < on deltamjd)
    edge = _cols(measid=np.array(["x", "y", "z", "w"]), deltamjd=np.array([0.3, 0.2999, 0.1, 0.1]),
                 fwhm=np.array([1.0, 1.75, 0.75, 1.0]), magerr_auto=np.array([0.1, 0.1, 0.1, 0.25]))
    assert C.orphan_cut_failures(edge)["kept"].tolist() == [False, True, True, True]


def test_selection_losses_attribute_first_failing_cut_and_check_server():
    cols = _cols(measid=np.array(list("abcde")), deltamjd=np.array([0.1, 900.0, 900.0, 0.1, 0.1]),
                 flags=np.array([0, 0, 4, 4, 0]), magerr_auto=np.array([0.1, 0.1, 0.1, 0.1, 0.5]))
    truth = np.array([True, True, True, True, False])
    nights = np.array([1, 1, 2, 3, 4])
    out = C.selection_losses(cols, truth, nights, harvested_ids={"a", "d"})
    assert out["n_true_all_meas"] == 4 and out["n_true_nights_all_meas"] == 3
    assert out["n_true_orphan_selected"] == 1 and out["n_true_nights_orphan_selected"] == 1
    assert out["lost_first_cut"] == {"deltamjd": 2, "o_flags": 0, "flags": 1, "fwhm_ratio": 0, "magerr": 0}
    assert out["fail_each_cut"]["flags"] == 2
    assert out["n_true_in_harvest"] == 2 and out["mirror_vs_server_disagree"] == 1  # "d" should not be there


def test_time_convention_fit_recovers_start_and_mid():
    rng = np.random.default_rng(1)
    n = 400
    rate = rng.uniform(0.5, 4.0, n) * rng.choice([-1, 1], n)  # arcsec/hr, signed along-track
    rate = np.abs(rate)
    exptime = rng.choice([60.0, 90.0, 200.0, 400.0], n)
    group = rng.integers(0, 5, n)
    c = np.array([0.05, -0.1, 0.0, 0.2, 0.03])[group]
    sig = np.full(n, 0.01)
    for beta, delta in ((1.0, 0.0), (0.0, 0.0), (1.0, 35.0)):
        y = c + delta * rate / 3600 + beta * rate / 3600 * exptime / 2 + rng.normal(0, 0.01, n)
        res = C.time_convention_fit(y, rate, exptime, group, sig)
        assert abs(res["beta"] - beta) < 5 * res["beta_err"] + 0.02
        assert abs(res["delta_s"] - delta) < 5 * res["delta_err_s"] + 1.0


def test_time_convention_report_pools_controls_per_instrument():
    rng = np.random.default_rng(2)
    res = []
    for des in ("A", "B"):
        n = 60
        rate = rng.uniform(1, 4, n)
        et = rng.choice([90.0, 300.0], n)
        mjd = np.r_[np.full(30, 57000.0), np.full(30, 57400.0)] + rng.uniform(0, 50, n)
        along = rate / 3600 * et / 2 + rng.normal(0, 0.005, n)
        res.append({"designation": des, "truth_detections": {
            "mjd": mjd, "instrument": np.full(n, "c4d"), "along_start": along, "along_mid": along - rate / 3600 * et / 2,
            "cross_mid": np.zeros(n), "rate_arcsec_hr": rate, "exptime": et, "raerr": np.full(n, 0.005),
            "decerr": np.full(n, 0.005)}})
    rep = C.time_convention_report(res)
    assert rep["all"]["n_groups"] == 4
    assert abs(rep["c4d"]["fit"]["beta"] - 1.0) < 0.1
    assert abs(rep["c4d"]["median_along_mid"]) < 0.01


def test_intra_night_tracklets_and_exposure_fraction():
    # SIMULATION: 6 movers at 30-60"/hr seen in 5 exposures of 30-600 s, centroid at mid-exposure,
    # mjd recorded at exposure start; plus random static-free noise detections
    rng = np.random.default_rng(3)
    t0 = 57000.1 + np.array([0.0, 0.01, 0.025, 0.05, 0.08])
    et = np.array([30.0, 600.0, 90.0, 300.0, 45.0])
    ra, dec, t, e, ex, sig = [], [], [], [], [], []
    for k in range(6):
        r0, d0 = 150.2 + 0.1 * k, 2.2 + 0.05 * k
        vr, vd = rng.uniform(-60, 60), rng.uniform(20, 40)  # arcsec/hr
        for j in range(5):
            h = (t0[j] - t0[0]) * 24 + et[j] / 2 / 3600
            ra.append(r0 + vr * h / 3600 / math.cos(math.radians(d0)) + rng.normal(0, 0.02) / 3600)
            dec.append(d0 + vd * h / 3600 + rng.normal(0, 0.02) / 3600)
            t.append(t0[j]); e.append(et[j]); ex.append(f"E{j}"); sig.append(0.02)
    for _ in range(100):
        j = rng.integers(0, 5)
        ra.append(rng.uniform(150.0, 151.0)); dec.append(rng.uniform(2.0, 3.0))
        t.append(t0[j]); e.append(et[j]); ex.append(f"E{j}"); sig.append(0.02)
    tr = C.intra_night_tracklets(ra, dec, t, ex, np.zeros(len(t), int), e)
    good = [k for k in tr if len(k) == 5]
    assert len(good) == 6
    fit = C.exposure_time_fraction_fit(ra, dec, t, e, sig, good)
    assert fit["f_1sigma"][0] <= 0.5 <= fit["f_1sigma"][1]
    assert fit["chi2_at_f0"] > fit["chi2_at_f0.5"] + 100


def test_along_cross_sign_convention():
    a, c = C.along_cross_arcsec(*_offset(10.0, 0.0, 1.0, 0.0), 10.0, 0.0, 0.0, 5.0)
    assert abs(a) < 1e-6 and abs(c + 1.0) < 1e-6  # moving north, +RA (east) is to the right
    a, c = C.along_cross_arcsec(*_offset(10.0, 0.0, 0.0, 2.0), 10.0, 0.0, 0.0, 5.0)
    assert abs(a - 2.0) < 1e-6 and abs(c) < 1e-6


def test_union_area_and_seasons():
    assert C.union_area_deg2([(10.0, 11.0, -0.5, 0.5)]) == pytest.approx(1.0, rel=0.03)
    two = C.union_area_deg2([(10.0, 11.0, -0.5, 0.5), (10.5, 11.5, -0.5, 0.5)])
    assert two == pytest.approx(1.5, rel=0.03)
    assert C.union_area_deg2([(359.5, 0.5, -0.5, 0.5)]) == pytest.approx(1.0, rel=0.03)
    assert C.seasons_from_times([10.0, 20.0, 400.0, 410.0], gap_days=120, pad_days=1) == [(9.0, 21.0), (399.0, 411.0)]


def test_corridor_boxes_cover_track_and_stay_narrow():
    ra = np.linspace(10.0, 12.0, 201)
    dec = np.linspace(-5.0, -4.0, 201)
    boxes = C.corridor_boxes(ra, dec, segment_deg=0.5, margin_deg=0.1)
    assert 4 <= len(boxes) <= 6
    for r, d in zip(ra, dec):
        assert any(controls._in_box(np.array([r]), np.array([d]), *b)[0] for b in boxes)
    whole = controls.box_area_deg2(controls.path_box(ra, dec, 0.1))
    assert C.union_area_deg2(boxes) < 0.6 * whole


def test_label_field_rows_and_blind_drop_labels():
    from planet9.mining import nsc_orphans
    n = 3
    field = DetectionTable(det_id=np.array(["1", "2", "3"]), ra_deg=np.zeros(n), dec_deg=np.zeros(n),
                           mjd=np.full(n, 57000.0), mag=np.full(n, 21.0), mag_err=np.full(n, 0.1),
                           band=np.full(n, "r"), exposure_id=np.full(n, "e"), survey="NSC DR2",
                           extra={"raerr": np.full(n, 0.03), "decerr": np.full(n, 0.03),
                                  "instrument": np.array(["c4d", "k4m", "ksb"])})
    lab = C.label_field_rows(field, {"2": {"pred_r_au": 50.0, "pred_vmag": 21.0}})
    assert lab.extra["truth"].tolist() == [False, True, False]
    assert np.isnan(lab.extra["pred_r_au"][0]) and lab.extra["pred_r_au"][1] == 50.0
    blind = nsc_orphans(lab)
    assert set(blind.extra) == {"ra_err_arcsec", "dec_err_arcsec", "obs_code"}
    assert blind.extra["obs_code"].tolist() == ["W84", "695", "695"]


def test_night_meas_sql_has_no_quality_cuts():
    sql = C.night_meas_sql(10.0, -5.0, 0.03, 57000.0, 57000.5)
    assert "q3c_radial_query(o.ra, o.dec, 10.0000000, -5.0000000, 0.030000)" in sql
    assert "m.mjd > 57000.000000 AND m.mjd < 57000.500000" in sql
    for cut in ("deltamjd <", "flags <=", "magerr_auto <=", "* e.fwhm"):
        assert cut not in sql


def test_night_queries_grouping_keeps_one_time_interval_per_night():
    cov = {"instrument": np.array(["c4d"] * 4 + ["k4m"]), "night": np.array([1, 1, 5, 40, 41]),
           "pred_ra": np.array([10.0, 10.001, 10.02, 11.0, 11.0]), "pred_dec": np.zeros(5),
           "mjd_start": np.array([1.1, 1.2, 5.1, 40.1, 41.1]), "exptime": np.full(5, 90.0)}
    mask = np.ones(5, bool)
    assert len(C.night_queries(cov, mask)) == 4
    g = C.night_queries(cov, mask, group_deg=0.05)
    assert [q["night"] for q in g] == [[1, 5], 40, 41]
    assert g[0]["radius_deg"] > 0.01 + 89 / 3600
    sql = C.night_meas_sql(g[0]["ra"], g[0]["dec"], g[0]["radius_deg"], g[0]["mjd_lo"], g[0]["mjd_hi"])
    assert sql.count("m.mjd >") == 2 and " OR " in sql


def test_fetch_night_meas_keeps_errors_apart(monkeypatch, tmp_path):
    calls = []

    def fake_query(sql, **kw):
        calls.append(sql)
        if "57001" in sql:
            raise RuntimeError("Data Lab request failed")
        if "57002" in sql:
            return "measid,ra\n"
        return "measid,ra\nm1,10.0\n"
    monkeypatch.setattr(nsc, "query_sql", fake_query)
    qs = [{"instrument": "c4d", "night": k, "ra": 10.0, "dec": 0.0, "radius_deg": 0.03,
           "mjd_lo": 57000.0 + k, "mjd_hi": 57000.2 + k} for k in range(3)]
    ok, err = C.fetch_night_meas(qs, cache_dir=tmp_path)
    assert [e["night"] for e in err] == [1]
    assert sorted(o["night"] for o in ok) == [0, 2]
    assert C.concat_cols([o["cols"] for o in ok])["measid"].tolist() == ["m1"]


def test_two_body_track_matches_kepler_geometry():
    orb = {"a": 50.0, "e": 0.0, "i": 0.0, "om": 0.0, "w": 0.0, "ma": 0.0, "epoch": 2457000.5, "H": 5.0}
    earth = np.zeros((1, 3))
    tr = C.two_body_track(orb, np.array([57000.0]), earth)
    assert tr["r"][0] == pytest.approx(50.0) and tr["delta"][0] == pytest.approx(50.0)
    assert tr["v"][0] == pytest.approx(5.0 + 5 * math.log10(2500.0))


def test_truth_window_nights_cadence_loss():
    # 7 nights spread 1-2 per season cannot seed a link (seed_min_nights = 3)
    sparse = np.array([57055.36, 57509.2, 57511.34, 57780.35, 57850.35, 58530.3, 58640.2])
    w = C.truth_window_nights(sparse)
    assert w["n_nights"] == 7 and not w["seedable"] and w["max_window_nights"] < w["seed_min_nights"]
    # several detections on one night count once; three nights inside a fortnight can seed
    dense = np.array([57000.1, 57000.12, 57004.1, 57012.1, 57300.1])
    w = C.truth_window_nights(dense)
    assert w["n_nights"] == 4 and w["max_window_nights"] == 3 and w["seedable"]
    assert C.truth_window_nights(np.array([]))["seedable"] is False
