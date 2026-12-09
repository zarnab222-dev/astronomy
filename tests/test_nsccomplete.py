"""NSC DR2 injection completeness pieces. Offline; every input is SYNTHETIC."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.spatial import cKDTree

from planet9 import linker as L
from planet9 import nsccomplete as C
from planet9.ps1 import Box


def _square(ra, dec, half, order=(0, 1, 2, 3)):
    """Corners of a small square CCD (deg); ``order`` scrambles the vertex order."""
    c = 1 / math.cos(math.radians(dec))
    vr = [ra - half * c, ra + half * c, ra + half * c, ra - half * c]
    vd = [dec - half, dec - half, dec + half, dec + half]
    return [vr[k] for k in order], [vd[k] for k in order]


def _chips(specs):
    """specs: (exposure, ccdnum, ra, dec, half, band, maglim, instrument, order)."""
    cols = {k: [] for k in C.CHIP_COLUMNS}
    for e, n, ra, dec, half, band, ml, inst, order in specs:
        vr, vd = _square(ra, dec, half, order)
        row = {"exposure": e, "instrument": inst, "ccdnum": n, "ra": ra % 360, "dec": dec, "mjd": 57000.0,
               "exptime": 90.0, "filter": band, "fwhm": 1.0, "depth10sig": ml - C.nsc.FIVE_FROM_TEN_SIGMA}
        row.update({f"vertex_ra{k + 1}": vr[k] % 360 for k in range(4)})
        row.update({f"vertex_dec{k + 1}": vd[k] for k in range(4)})
        for k in C.CHIP_COLUMNS:
            cols[k].append(row[k])
    return C.ChipTable.from_columns({k: np.asarray(v) for k, v in cols.items()})


# --------------------------------------------------------------------------- CCD footprint
@pytest.mark.parametrize("ra0,dec0", [(150.0, 2.0), (359.98, -30.0), (40.0, 70.0)])
def test_point_in_ccd_polygon_respects_chip_gap(ra0, dec0):
    half, gap = 0.05, 0.02
    step = (2 * half + gap) / math.cos(math.radians(dec0))
    chips = _chips([("e1", 1, ra0, dec0, half, "r", 23.0, "c4d", (2, 0, 3, 1)),
                    ("e1", 2, ra0 + step, dec0, half, "r", 23.0, "c4d", (3, 2, 1, 0)),
                    ("e2", 1, ra0 + step, dec0, half, "g", 23.0, "c4d", (0, 1, 2, 3))])
    c = 1 / math.cos(math.radians(dec0))
    ra = np.array([ra0, ra0 + (half + gap / 2) * c, ra0 + step, ra0 + 3 * step, ra0 + 0.049 * c, ra0 + 0.051 * c]) % 360
    dec = np.full(len(ra), dec0)
    p, chip = C.ChipTable.covering_pairs(chips, ra, dec)
    got = sorted(zip(p.tolist(), [f"{chips.exposure[k]}/{chips.ccdnum[k]}" for k in chip]))
    # point 0 on e1/1; 1 in the gap; 2 on e1/2 and e2/1; 3 off every CCD; 4 just inside e1/1's edge; 5 just outside
    assert got == [(0, "e1/1"), (2, "e1/2"), (2, "e2/1"), (4, "e1/1")]
    # per-exposure lookup used by the injection
    g = chips._geometry()
    exp_row = {e: i for i, e in enumerate(g["exp_ids"])}
    u = L.radec_to_vec(ra, dec)
    q, cc = chips.chips_at_exposure(np.full(len(ra), exp_row["e1"]), u)
    assert sorted(zip(q.tolist(), chips.ccdnum[cc].tolist())) == [(0, 1), (2, 2), (4, 1)]


def test_inscribed_circle_overstates_ccd_coverage():
    # the motivating failure: a point inside the exposure's circle but in a chip gap is not covered
    chips = _chips([("e1", 1, 10.0, 0.0, 0.05, "r", 23.0, "c4d", (0, 1, 2, 3)),
                    ("e1", 2, 10.12, 0.0, 0.05, "r", 23.0, "c4d", (0, 1, 2, 3))])
    p, _ = chips.covering_pairs([10.06], [0.0])
    assert len(p) == 0


# --------------------------------------------------------------------------- detection curve
def _calibration_fixture(m50=-0.2, width=0.25, eff=0.9, p_flag=0.05, n_star=3000, seed=4):
    rng = np.random.default_rng(seed)
    specs = []
    for k in range(12):  # 12 exposures, one big CCD each, depths 22.5..23.6, two instruments
        inst = "c4d" if k % 2 == 0 else "k4m"
        specs.append((f"e{k}", 1, 150.0, 2.0, 0.2, "r", 22.5 + 0.1 * k, inst, (0, 1, 2, 3)))
    chips = _chips(specs)
    ra = 150.0 + rng.uniform(-0.15, 0.15, n_star)
    dec = 2.0 + rng.uniform(-0.15, 0.15, n_star)
    rmag = rng.uniform(18.0, 25.0, n_star)
    stars = {"id": np.array([f"s{i}" for i in range(n_star)]), "ra": ra, "dec": dec, "rmag": rmag,
             "gmag": np.full(n_star, np.nan)}
    meas = {k: [] for k in ("objectid", "exposure", "flags", "fwhm", "exp_fwhm", "magerr_auto")}
    for e in range(len(chips)):
        dm = rmag - chips.maglim[e]
        p = eff / (1 + np.exp((dm - m50) / width))
        u = rng.uniform(0, 1, n_star)
        passed = u < p
        flagged = (u >= p) & (u < p + p_flag)
        for i in np.flatnonzero(passed | flagged):
            meas["objectid"].append(stars["id"][i]); meas["exposure"].append(chips.exposure[e])
            meas["flags"].append(2 if flagged[i] else 0); meas["fwhm"].append(1.0); meas["exp_fwhm"].append(1.0)
            meas["magerr_auto"].append(0.1)
    # one extra failing measurement: too broad -> STATUS_FAIL, never a pass
    return chips, stars, {k: np.asarray(v) for k, v in meas.items()}


def test_detection_curve_fit_recovers_rolloff_and_flag_rate():
    chips, stars, meas = _calibration_fixture()
    pairs = C.star_chip_pairs(stars, meas, chips)
    assert len(pairs["dm"]) == 12 * len(stars["id"])  # every star on every CCD, r band only
    model, rep = C.calibrate_detection(pairs)
    m50, w, eff = model.curves["all"]
    assert m50 == pytest.approx(-0.2, abs=0.05) and w == pytest.approx(0.25, abs=0.05) and eff == pytest.approx(0.9, abs=0.02)
    assert set(model.curves) == {"all", "c4d", "k4m"}
    # flagged rate where the pass curve is ~0 is the full p_flag; where it is ~eff, min(p_flag, 1 - eff)
    pp, pf, px = model.probabilities(np.array(["c4d", "c4d"]), np.array([-4.0, 2.0]))
    assert pf[1] == pytest.approx(0.05, abs=0.02) and pf[0] == pytest.approx(0.05, abs=0.02)
    assert pp[0] == pytest.approx(0.9, abs=0.02) and pp[1] < 0.01
    assert rep["instruments"]["all"]["max_abs_binned_minus_model_n50"] < 0.05
    assert rep["instruments"]["c4d"]["per_exposure_fits"]["n_fitted"] == 6


def test_measurement_status_mirrors_orphan_sql_cuts():
    st = C.meas_status([0, 0, 0, 0, 1], [1.0, 0.7, 1.8, 1.0, 1.0], [1.0] * 5, [0.1, 0.1, 0.1, 0.3, 0.1])
    assert st.tolist() == [C.STATUS_PASS, C.STATUS_FAIL, C.STATUS_FAIL, C.STATUS_FAIL, C.STATUS_FLAGGED]


def test_fit_rejects_curve_without_rolloff():
    chips, stars, meas = _calibration_fixture(m50=10.0)  # every star detected: no roll-off in range
    with pytest.raises(ValueError):
        C.calibrate_detection(C.star_chip_pairs(stars, meas, chips))


# --------------------------------------------------------------------------- catalogue association
def _u(ra, dec):
    return L.radec_to_vec(np.asarray(ra, float), np.asarray(dec, float))


def test_detection_on_static_object_is_absorbed_with_its_cluster():
    a = 1 / 3600
    absorber = cKDTree(_u([10.0], [0.0]))
    # night 1: two exposures 0.5" apart (one cluster) whose first sits 0.6" from a static object
    # night 2: far from anything; night 3: 1.5" from the static object (outside r = 1")
    ra = np.array([10.0 + 0.6 * a, 10.0 + 1.1 * a, 10.1, 10.0 - 1.5 * a])
    mjd = np.array([57000.10, 57000.11, 57001.1, 57002.1])
    st = np.full(4, C.STATUS_PASS)
    keep, lost = C.catalogue_filter(np.zeros(4, int), _u(ra, np.zeros(4)), mjd, st, absorber, 1.0)
    assert keep.tolist() == [False, False, True, True]
    assert lost["absorbed"] == 2


def test_slow_mover_merging_across_nights_is_not_an_orphan():
    a = 1 / 3600
    # 0.4"/day: consecutive nights chain into one object spanning 2 days -> deltamjd cut removes it
    ra = 20.0 + 0.4 * a * np.arange(3)
    keep, lost = C.catalogue_filter(np.zeros(3, int), _u(ra, np.zeros(3)), 57000.1 + np.arange(3.0),
                                    np.full(3, C.STATUS_PASS), None, 1.0)
    assert not keep.any() and lost["multi_night_cluster"] == 3
    # 45 AU-like 3"/hour: same-night detections 20 min apart are separate objects, both kept
    ra = 20.0 + np.array([0.0, 1.0]) * a
    keep, _ = C.catalogue_filter(np.zeros(2, int), _u(ra, np.zeros(2)), 57000.1 + np.array([0, 20 / 1440]),
                                 np.full(2, C.STATUS_PASS), None, 1.0)
    assert keep.all()


def test_flagged_member_kills_its_cluster_only():
    a = 1 / 3600
    ra = 30.0 + np.array([0.0, 0.3, 50.0]) * a
    st = np.array([C.STATUS_PASS, C.STATUS_FLAGGED, C.STATUS_PASS])
    keep, lost = C.catalogue_filter(np.zeros(3, int), _u(ra, np.zeros(3)), np.full(3, 57000.1) + [0, 0.01, 0.02],
                                    st, None, 1.0)
    assert keep.tolist() == [False, False, True] and lost["flagged_member"] == 1
    # a present-but-failing (unflagged) neighbour does not poison the cluster
    st[1] = C.STATUS_FAIL
    keep, _ = C.catalogue_filter(np.zeros(3, int), _u(ra, np.zeros(3)), np.full(3, 57000.1), st, None, 1.0)
    assert keep.tolist() == [True, False, True]


def test_association_radius_measured_from_exclusion_hole():
    rng = np.random.default_rng(0)
    n = 20000
    ra, dec = rng.uniform(150, 150.2, n), rng.uniform(2, 2.2, n)
    tree = cKDTree(_u(ra, dec))
    # single-night objects: random positions, but never within 1.2" of an existing object
    cand_ra, cand_dec = rng.uniform(150, 150.2, 20000), rng.uniform(2, 2.2, 20000)
    d = tree.query(_u(cand_ra, cand_dec))[0] * L.ARCSEC_PER_RAD
    ok = d > 1.2
    objs = {"ra": np.r_[ra, cand_ra[ok]], "dec": np.r_[dec, cand_dec[ok]],
            "deltamjd": np.r_[np.full(n, 400.0), np.zeros(ok.sum())]}
    res = C.measure_association_radius(objs)
    assert res["r_assoc_arcsec"] == pytest.approx(1.2, abs=0.15)


# --------------------------------------------------------------------------- recovery rule
def test_score_links_uses_purity_and_night_rule():
    class Lk:
        def __init__(self, rows):
            self.det_index = np.asarray(rows)
    inj_id = np.array([0, 0, 0, 0, 0, -1, 1, 1, 1, 1, -1, -1])
    nights = np.array([1, 2, 3, 4, 5, 6, 1, 2, 3, 4, 5, 6])
    links = [Lk([0, 1, 2, 3, 4, 5]),   # 5/6 pure, 5 nights -> object 0 recovered
             Lk([6, 7, 8, 9, 10, 11])]  # 4/6 pure -> object 1 not recovered
    assert C.score_links(links, inj_id, nights, 5) == {0}
    assert C.score_links(links[:1], inj_id, nights, 6) == set()


def test_colour_map_maps_nsc_Y_and_drops_undefined_bands():
    red = C.color_map("red_default")
    assert red["Y"] == red["y"] == -0.35 and "u" not in red and red["VR"] == 0.1
    assert "VR" not in C.color_map("methane_blue")
