import numpy as np
import pytest

from planet9.detections import DetectionTable, ExposureTable


def _dets(n: int, offset: int = 0) -> DetectionTable:
    k = np.arange(n) + offset
    return DetectionTable(
        det_id=[f"d{i}" for i in k],
        ra_deg=10.0 + 0.001 * k,
        dec_deg=-5.0 + 0.002 * k,
        mjd=56000.0 + k,
        mag=np.where(k % 2 == 0, 21.5, np.nan),
        mag_err=np.full(n, 0.1),
        band=["r"] * n,
        exposure_id=[f"e{i // 2}" for i in k],
        survey="test",
        extra={"flag": k.astype(np.int64)},
    )


def test_roundtrip_select_concat(tmp_path):
    t = _dets(5)
    back = DetectionTable.load(t.save(tmp_path / "sub" / "t.npz"))
    assert len(back) == 5 and back.survey == "test"
    for name in ("ra_deg", "dec_deg", "mjd", "mag", "mag_err"):
        np.testing.assert_array_equal(getattr(back, name), getattr(t, name))
    assert list(back.det_id) == list(t.det_id) and list(back.exposure_id) == list(t.exposure_id)
    assert back.extra["flag"].dtype == np.int64

    sub = t.select(t.mjd >= 56003.0)
    assert list(sub.det_id) == ["d3", "d4"] and list(sub.extra["flag"]) == [3, 4]
    assert list(t.select([4, 0]).det_id) == ["d4", "d0"]

    both = DetectionTable.concat([t, _dets(3, offset=5)])
    assert len(both) == 8 and both.survey == "test" and both.det_id[-1] == "d7"


def test_shape_validation():
    with pytest.raises(ValueError):
        DetectionTable(["a", "b"], [1.0], [1.0, 2.0], [1.0, 2.0], [1.0, 2.0], [1.0, 2.0], ["r", "r"], ["", ""])
    with pytest.raises(ValueError):
        _dets(3).__class__.concat([_dets(2), DetectionTable(["a"], [1.0], [1.0], [1.0], [1.0], [1.0], ["r"], [""])])


def test_exposure_table_roundtrip(tmp_path):
    e = ExposureTable(["e0", "e1"], [56000.0, 56001.0], [10.0, 10.1], [-5.0, -5.0], [1.5, 1.5], ["r", "i"], [21.8, np.nan], survey="test")
    back = ExposureTable.load(e.save(tmp_path / "e.npz"))
    assert list(back.exposure_id) == ["e0", "e1"] and np.isnan(back.maglim[1]) and back.maglim[0] == 21.8
