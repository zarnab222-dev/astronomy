"""Runner for the stack-vs-cv benchmark: every arm sees the same cubes and the same scoring.

An *arm* is any callable ``cube -> list[Candidate]`` (see ``make_arms``). ``evaluate`` sets each
arm's threshold on scrambled copies of the un-injected cube, then scores recovery of the same
injected objects for all arms. All recovery numbers it returns are SIMULATION on whatever
background the cubes carry (measured background for archive cubes, synthetic for test cubes).
"""
from __future__ import annotations

import time
from typing import Callable, Mapping, Sequence

import numpy as np

from . import stackbench as sb
from .linker import SyntheticObject, random_bound_objects

Arm = Callable[[sb.Cube], list]


def make_arms(detector: sb.Detector, spec: sb.SearchSpec, *, enhancer: sb.Enhancer | None = None,
              rescorer: sb.Rescorer | None = None) -> dict[str, Arm]:
    """The registered arms. The baseline's candidates are computed once per cube and shared with
    the rescoring arm, so the two differ only by the rescorer."""
    cache: dict[int, list] = {}

    def baseline(cube: sb.Cube) -> list:
        key = id(cube)
        if key not in cache:
            cache.clear()
            cache[key] = detector.detect(cube, spec)
        return cache[key]

    arms: dict[str, Arm] = {"baseline": baseline}
    if enhancer is not None:
        arms["enhance_then_stack"] = lambda cube: detector.detect(enhancer.enhance(cube), spec)
    if rescorer is not None:
        def rescored(cube: sb.Cube) -> list:
            cands = baseline(cube)
            scores = np.asarray(rescorer.rescore(cube, cands), float)
            if scores.shape != (len(cands),):
                raise ValueError("rescorer must return one score per candidate")
            return [sb.Candidate(c.ra_deg, c.dec_deg, float(s), c.r_au, c.meta) for c, s in zip(cands, scores)]
        arms["stack_then_classify"] = rescored
    return arms


def truth_on_cube(cube: sb.Cube, objects: Sequence[SyntheticObject]) -> dict:
    """True positions of injected objects on the frames where they fall on a usable cube pixel."""
    ny, nx = cube.shape
    truth = {}
    for obj in objects:
        ra, dec = sb.ephemeris(obj, cube.mjd, cube.site)
        x, y = cube.sky_to_pix(ra, dec)
        ix, iy = np.round(x).astype(int), np.round(y).astype(int)
        on = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        fr = np.flatnonzero(on)
        fr = fr[np.isfinite(cube.var[fr, iy[fr], ix[fr]])]
        truth[obj.inj_id] = {"frame": fr, "ra": ra[fr], "dec": dec[fr], "mag_r": obj.mag_r, "r_au": obj.r_au,
                             "frac_on_patch": len(fr) / cube.n_frames}
    return truth


def draw_objects(cube: sb.Cube, spec: sb.SearchSpec, n: int, mag_range: tuple[float, float], seed: int,
                 id_offset: int = 0) -> list[SyntheticObject]:
    """SIMULATION: bound orbits, log-uniform in distance, uniform in magnitude, placed at the
    window's mid-epoch within the circle that circumscribes the patch."""
    rng = np.random.default_rng(seed)
    r = np.exp(rng.uniform(np.log(spec.r_min_au), np.log(spec.r_max_au), n))
    mag = rng.uniform(mag_range[0], mag_range[1], n)
    ny, nx = cube.shape
    radius = 0.5 * np.hypot(nx, ny) * cube.pixscale_arcsec / 3600.0
    return random_bound_objects(n, r, mag, ra_deg=cube.ra0, dec_deg=cube.dec0, radius_deg=radius,
                                mjd_ref=float(0.5 * (cube.mjd[0] + cube.mjd[-1])), seed=seed, id_offset=id_offset)


def evaluate(base_cube: sb.Cube, injector: Callable[[Sequence[SyntheticObject]], sb.Cube],
             arms: Mapping[str, Arm], spec: sb.SearchSpec, *, mag_range: tuple[float, float],
             n_realizations: int, n_per_realization: int, n_null: int, far_per_deg2: float = 1.0,
             min_frac_on_patch: float = 0.25, stay_frac: float = 0.9, seed: int = 0, n_boot: int = 1000,
             log: Callable[[str], None] | None = None) -> dict:
    """Score every arm on the same nulls and the same injected objects.

    ``injector(objects)`` returns the cube with those objects planted (for archive data:
    ``to_cube(stackbench.inject(frames, objects)[0], ...)``). Objects on the patch for less than
    ``min_frac_on_patch`` of the frames are not scored. ``stay_frac`` defines the "stays on the
    patch" subset used for the baseline gate.
    """
    say = log or (lambda s: None)
    out: dict = {"empirical_tag": "simulation", "spec": {"r_min_au": spec.r_min_au, "r_max_au": spec.r_max_au},
                 "n_frames": base_cube.n_frames, "area_deg2": base_cube.area_deg2, "far_per_deg2": far_per_deg2,
                 "theoretical_gain_mag": sb.theoretical_gain_mag(base_cube), "arms": {}, "seconds": {}}
    secs = {k: 0.0 for k in arms}

    null_scores = {k: [] for k in arms}
    for s in range(n_null):
        null = sb.scramble(base_cube, seed=seed * 100003 + s)
        for name, arm in arms.items():
            t0 = time.perf_counter()
            null_scores[name].append(np.array([c.score for c in arm(null)], float))
            secs[name] += time.perf_counter() - t0
        say(f"null {s + 1}/{n_null}")
    thr = {k: sb.threshold_at_far(v, base_cube.area_deg2, far_per_deg2) for k, v in null_scores.items()}

    mags, r_au, frac, best = [], [], [], {k: [] for k in arms}
    for k in range(n_realizations):
        objs = draw_objects(base_cube, spec, n_per_realization, mag_range, seed=seed * 7919 + k,
                            id_offset=k * n_per_realization)
        cube = injector(objs)
        truth = truth_on_cube(cube, objs)
        keep = [i for i, t in truth.items() if t["frac_on_patch"] >= min_frac_on_patch]
        truth = {i: truth[i] for i in keep}
        mags += [truth[i]["mag_r"] for i in keep]
        r_au += [truth[i]["r_au"] for i in keep]
        frac += [truth[i]["frac_on_patch"] for i in keep]
        for name, arm in arms.items():
            t0 = time.perf_counter()
            b, _ = sb.match(arm(cube), truth, cube)
            secs[name] += time.perf_counter() - t0
            best[name] += [b[i] for i in keep]
        say(f"injection {k + 1}/{n_realizations}: {len(mags)} scored objects")

    mags, r_au, frac = np.array(mags), np.array(r_au), np.array(frac)
    stays = frac >= stay_frac
    rec = {k: np.array(v) > thr[k]["threshold"] for k, v in best.items()}
    for name in arms:
        entry = {"threshold": thr[name], "n_objects": int(len(mags)), "n_recovered": int(rec[name].sum()),
                 "fit": sb.fit_m50(mags, rec[name]) if len(mags) else None,
                 "fit_stays_on_patch": sb.fit_m50(mags[stays], rec[name][stays]) if stays.any() else None}
        if name != "baseline" and "baseline" in rec and len(mags):
            entry["delta_vs_baseline"] = sb.delta_m50(mags, rec["baseline"], rec[name], n_boot=n_boot, seed=seed)
        out["arms"][name] = entry
    out["objects"] = {"mag_r": mags.tolist(), "r_au": r_au.tolist(), "frac_on_patch": frac.tolist(),
                      "recovered": {k: v.tolist() for k, v in rec.items()},
                      "best_score": {k: [float(x) if np.isfinite(x) else None for x in v] for k, v in best.items()}}
    out["seconds"] = secs
    return out
