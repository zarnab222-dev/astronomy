import numpy as np

from planet9 import stackbench as sb
from planet9 import stackrun as sr


class _FakeDetector:
    """Finds planted objects brighter than ``limit`` (score falls with magnitude) and always
    reports a few noise candidates, so thresholds and matching are exercised end to end."""

    name = "fake"

    def __init__(self, limit):
        self.limit = limit
        self.planted = []

    def detect(self, cube, spec):
        rng = np.random.default_rng(int(cube.mjd.sum() * 1e3) % (2 ** 32))
        out = []
        for _ in range(3):
            x, y = rng.uniform(0, cube.shape[1]), rng.uniform(0, cube.shape[0])
            ra, dec = cube.pix_to_sky(np.full(cube.n_frames, x), np.full(cube.n_frames, y))
            out.append(sb.Candidate(ra, dec, score=float(rng.uniform(3, 5))))
        for obj in self.planted:
            if obj.mag_r < self.limit:
                ra, dec = sb.ephemeris(obj, cube.mjd)
                out.append(sb.Candidate(ra, dec, score=6.0 + (self.limit - obj.mag_r), meta={"truth": obj.inj_id}))
        return out


class _Halver:
    name = "halver"

    def rescore(self, cube, candidates):
        # demotes every noise candidate and keeps real ones: lets the threshold drop
        return np.array([c.score if c.score >= 6.0 else c.score - 2.5 for c in candidates])


def test_evaluate_scores_all_arms_on_the_same_objects():
    base = sb.synthetic_cube(size_pix=400, n_nights=4, night_step_days=1.0, frames_per_night=3)
    det = _FakeDetector(limit=24.0)
    spec = sb.SearchSpec(400.0, 1500.0)

    def injector(objs):
        det.planted = list(objs)
        return sb.inject_into_cube(base, objs)[0]

    arms = sr.make_arms(det, spec, rescorer=_Halver())
    out = sr.evaluate(base, injector, arms, spec, mag_range=(22.0, 26.0), n_realizations=6, n_per_realization=40,
                      n_null=5, far_per_deg2=1.0, n_boot=20)
    b, c = out["arms"]["baseline"], out["arms"]["stack_then_classify"]
    assert b["n_objects"] == c["n_objects"] > 100
    assert abs(b["fit"]["m50"] - 24.0) < 0.15
    assert c["threshold"]["threshold"] < b["threshold"]["threshold"]
    assert abs(c["delta_vs_baseline"]["delta"]) < 0.15  # fake detector has a hard limit either way
    assert len(out["objects"]["mag_r"]) == b["n_objects"]
