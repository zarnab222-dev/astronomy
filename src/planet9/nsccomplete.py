"""Injection-recovery completeness for NSC DR2 orphan linking, through the whole pipeline.

What a synthetic object goes through, in order (each step from measured NSC DR2 inputs):

1. **CCD footprint.** Positions at every exposure mid-epoch; an epoch counts only if the place
   falls inside one CCD's four-corner polygon from ``nsc_dr2.chip`` (gaps and missing chips are
   therefore losses).
2. **Detection draw.** Per (object, CCD) the outcome is one of: a measurement passing the
   ``nsc.orphan_sql`` measurement cuts; a measurement with SExtractor flags != 0; an unflagged
   measurement failing the fwhm-ratio / magerr cuts; nothing. The probabilities are functions of
   ``band mag - CCD 5-sigma depth`` measured on static stars of the same field
   (``calibrate_detection``; the pass curve is the ``ps1.fit_recovery`` logistic).
3. **Catalogue association.** NSC builds objects by positional clustering. Every measurement of
   the mover (passing or not) is clustered friends-of-friends with radius ``r_assoc``, together
   with the real catalogue objects of the field. A cluster touching a catalogue object is
   absorbed (lost). A cluster spanning >= 0.3 d (``orphan_sql``'s deltamjd cut; e.g. a very
   distant object near its stationary point whose nightly positions overlap) is lost. A cluster
   holding any flagged measurement fails ``o.flags <= 0`` and is lost. ``r_assoc`` is measured
   as the exclusion hole around catalogue objects in the distribution of single-night objects
   (``measure_association_radius``); the clustering algorithm itself is an assumption.
4. **Noise.** ``raerr``, ``decerr`` and ``magerr_auto`` are copied from a real orphan
   measurement of the same instrument at the same ``mag - depth``; positions and magnitudes are
   scattered by them.
5. **Linking.** Rows outside the searched box are dropped; the rest are merged into the real
   orphans and ``linker.link`` runs with the caller's ``LinkConfig``. Recovered: one link holds
   >= min_nights nights of the object and >= 80% of its rows are that object (the rule of
   ``linker.injection_recovery``, used by ``mining.completeness`` for PS1).

Empirical tags: detection curves, association radius, absorber density and noise pools are
MEASUREMENT; completeness is SIMULATION on that measured background.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

from . import linker as L
from . import nsc
from .detections import DetectionTable, ExposureTable
from .mining import COLOR_TEMPLATES, CONTROL_CONFIG, P9_CONFIG, clopper_pearson, nsc_orphans
from .ps1 import Box, fit_recovery

DEFAULT_CACHE_DIR = nsc.DEFAULT_CACHE_DIR.parent / "nsc_complete"
ARCSEC = 1.0 / 3600.0
MAX_DELTAMJD = 0.3  # orphan_sql default
FWHM_RATIO = (0.75, 1.75)  # orphan_sql default
MAX_MAGERR = 0.25  # orphan_sql default
STATUS_NONE, STATUS_FLAGGED, STATUS_FAIL, STATUS_PASS = 0, 1, 2, 3
LOST_KEYS = ("absorbed", "multi_night_cluster", "flagged_member", "clusters", "clusters_multi_member", "present_rows")
# object-table magnitude column per NSC filter name
BAND_MAG_COLUMN = {"u": "umag", "g": "gmag", "r": "rmag", "i": "imag", "z": "zmag", "Y": "ymag", "VR": "vrmag"}
INSTRUMENT_SITE = {"c4d": "W84", "k4m": "695", "ksb": "695"}


# --------------------------------------------------------------------------- queries
_TRANSIENT = ("too many clients", "JDBC", "could not connect", "timeout", "Timeout", "temporarily")


def query(sql: str, cache_dir: Path | str | None, *, timeout: float = 600, tries: int = 8) -> dict[str, np.ndarray]:
    """``nsc.query_columns`` that also retries the server's transient refusals (the database
    answers 'too many clients' under load; ``nsc`` treats every server error as final)."""
    for k in range(tries):
        try:
            return nsc.query_columns(sql, cache_dir=cache_dir, timeout=timeout)
        except nsc.DataLabError as e:
            if k == tries - 1 or not any(s in str(e) for s in _TRANSIENT):
                raise
            time.sleep(min(30.0 * 2 ** k, 600.0))
    raise AssertionError("unreachable")


def _poly(ra_lo, ra_hi, dec_lo, dec_hi, ra="o.ra", dec="o.dec") -> str:
    return (f"q3c_poly_query({ra}, {dec}, ARRAY[{ra_lo},{dec_lo}, {ra_hi},{dec_lo}, {ra_hi},{dec_hi}, "
            f"{ra_lo},{dec_hi}])")


def _box_where(box: Box, ra="o.ra", dec="o.dec") -> str:
    if box.ra_min > box.ra_max:
        return f"({_poly(box.ra_min, 360.0, box.dec_min, box.dec_max, ra, dec)} OR " \
               f"{_poly(0.0, box.ra_max, box.dec_min, box.dec_max, ra, dec)})"
    return _poly(box.ra_min, box.ra_max, box.dec_min, box.dec_max, ra, dec)


def _tile_boxes(box: Box, tile_deg: float) -> list[Box]:
    return [Box(*t) for t in nsc._tiles(box.ra_min, box.ra_max, box.dec_min, box.dec_max, tile_deg)]


def _concat_cols(parts: Sequence[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    parts = [p for p in parts if p and len(next(iter(p.values()))) > 0]
    if not parts:
        return {}
    return {k: np.concatenate([np.asarray(p[k]) for p in parts]) for k in parts[0]}


# --------------------------------------------------------------------------- CCD footprints
CHIP_COLUMNS = ("exposure", "instrument", "ccdnum", "ra", "dec", "mjd", "exptime", "filter", "fwhm", "depth10sig",
                "vertex_ra1", "vertex_ra2", "vertex_ra3", "vertex_ra4",
                "vertex_dec1", "vertex_dec2", "vertex_dec3", "vertex_dec4")
# half-diagonal upper bounds (deg) used only to pad chip queries
CHIP_PAD_DEG = 0.45


def chip_sql(box: Box) -> str:
    return f"SELECT {', '.join(CHIP_COLUMNS)} FROM nsc_dr2.chip AS c WHERE {_box_where(box, 'c.ra', 'c.dec')}"


@dataclass
class ChipTable:
    """One row per CCD of an exposure (``nsc_dr2.chip``). ``maglim`` is the CCD 5-sigma limit
    (10-sigma depth + 2.5 log10 2, as ``nsc.exposures_from_columns``); ``mjd`` the exposure
    mid-epoch (chip ``mjd`` is the start, as ``exposure.mjd``)."""

    exposure: np.ndarray
    instrument: np.ndarray
    ccdnum: np.ndarray
    band: np.ndarray
    mjd: np.ndarray
    ra: np.ndarray
    dec: np.ndarray
    vra: np.ndarray  # (n, 4)
    vdec: np.ndarray  # (n, 4)
    maglim: np.ndarray
    fwhm: np.ndarray
    _geom: dict = field(default_factory=dict, repr=False, compare=False)

    def __len__(self) -> int:
        return len(self.exposure)

    @classmethod
    def from_columns(cls, c: Mapping[str, np.ndarray]) -> "ChipTable":
        if not c:
            z = np.zeros(0)
            return cls(z.astype(str), z.astype(str), z.astype(int), z.astype(str), z, z, z, np.zeros((0, 4)),
                       np.zeros((0, 4)), z, z)
        return cls(
            exposure=np.asarray(c["exposure"]).astype(str), instrument=np.asarray(c["instrument"]).astype(str),
            ccdnum=np.asarray(c["ccdnum"], float).astype(int), band=np.asarray(c["filter"]).astype(str),
            mjd=np.asarray(c["mjd"], float) + np.asarray(c["exptime"], float) / 2.0 / 86400.0,
            ra=np.asarray(c["ra"], float), dec=np.asarray(c["dec"], float),
            vra=np.column_stack([np.asarray(c[f"vertex_ra{k}"], float) for k in range(1, 5)]),
            vdec=np.column_stack([np.asarray(c[f"vertex_dec{k}"], float) for k in range(1, 5)]),
            maglim=np.asarray(c["depth10sig"], float) + nsc.FIVE_FROM_TEN_SIGMA, fwhm=np.asarray(c["fwhm"], float))

    def select(self, idx) -> "ChipTable":
        return ChipTable(*(getattr(self, f.name)[idx] for f in dataclasses.fields(self) if f.name != "_geom"))

    def save(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{f.name: getattr(self, f.name) for f in dataclasses.fields(self) if f.name != "_geom"})
        return path

    @classmethod
    def load(cls, path) -> "ChipTable":
        with np.load(path, allow_pickle=False) as z:
            return cls(**{f.name: z[f.name] for f in dataclasses.fields(cls) if f.name != "_geom"})

    # -- geometry
    def _geometry(self):
        if not self._geom:
            n = len(self)
            cen = L.radec_to_vec(self.ra, self.dec).reshape(n, 3)
            ref = np.where(np.abs(cen[:, 2:3]) < 0.999, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
            e = np.cross(ref, cen)
            e /= np.linalg.norm(e, axis=1, keepdims=True)
            nn = np.cross(cen, e)
            corners = L.radec_to_vec(self.vra, self.vdec)  # (n, 4, 3)
            d = np.einsum("nkj,nj->nk", corners, cen)
            x = np.einsum("nkj,nj->nk", corners, e) / d
            y = np.einsum("nkj,nj->nk", corners, nn) / d
            # order the corners counter-clockwise about their centroid (input order is not trusted)
            ang = np.arctan2(y - y.mean(axis=1, keepdims=True), x - x.mean(axis=1, keepdims=True))
            o = np.argsort(ang, axis=1)
            x, y = np.take_along_axis(x, o, 1), np.take_along_axis(y, o, 1)
            cosr = np.min(d, axis=1)  # cos of the largest centre-corner angle
            self._geom.update(cen=cen, e=e, n=nn, qx=x, qy=y, cosr=cosr)
            ex, inv = np.unique(self.exposure, return_inverse=True)
            order = np.argsort(inv, kind="stable")
            self._geom.update(exp_ids=ex, exp_order=order,
                              exp_ptr=np.r_[0, np.cumsum(np.bincount(inv, minlength=len(ex)))])
        return self._geom

    def contains(self, chip: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Is unit vector ``u[k]`` inside CCD ``chip[k]``'s corner polygon (gnomonic, convex)?"""
        g = self._geometry()
        chip = np.asarray(chip, int)
        d = np.einsum("kj,kj->k", u, g["cen"][chip])
        ok = d >= g["cosr"][chip] - 1e-12
        with np.errstate(divide="ignore", invalid="ignore"):
            px = np.einsum("kj,kj->k", u, g["e"][chip]) / d
            py = np.einsum("kj,kj->k", u, g["n"][chip]) / d
        qx, qy = g["qx"][chip], g["qy"][chip]
        for a in range(4):
            b = (a + 1) % 4
            cross = (qx[:, b] - qx[:, a]) * (py - qy[:, a]) - (qy[:, b] - qy[:, a]) * (px - qx[:, a])
            ok &= cross >= 0
        return ok & (d > 0)

    def covering_pairs(self, ra, dec) -> tuple[np.ndarray, np.ndarray]:
        """All (point, chip) pairs where the chip polygon contains the point (any exposure)."""
        g = self._geometry()
        u = L.radec_to_vec(np.atleast_1d(ra), np.atleast_1d(dec)).reshape(-1, 3)
        rmax = float(np.arccos(np.clip(g["cosr"].min(), -1, 1))) if len(self) else 0.0
        tree = cKDTree(g["cen"])
        hits = tree.query_ball_point(u, 2 * math.sin(rmax / 2) + 1e-9)
        lens = np.fromiter((len(h) for h in hits), int, len(hits))
        p = np.repeat(np.arange(len(u)), lens)
        c = np.fromiter((j for h in hits for j in h), int, int(lens.sum()))
        ok = self.contains(c, u[p])
        return p[ok], c[ok]

    def chips_at_exposure(self, exp_index: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For query k (exposure row ``exp_index[k]`` of ``exp_ids``, direction ``u[k]``): the CCD
        containing it, as (query index, chip index) pairs."""
        g = self._geometry()
        ptr, order = g["exp_ptr"], g["exp_order"]
        cnt = ptr[exp_index + 1] - ptr[exp_index]
        q = np.repeat(np.arange(len(exp_index)), cnt)
        start = np.repeat(ptr[exp_index], cnt)
        offs = np.arange(len(q)) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        chip = order[start + offs]
        ok = self.contains(chip, u[q])
        return q[ok], chip[ok]


def fetch_chips(box: Box, cache_dir=DEFAULT_CACHE_DIR, tile_deg: float = 0.5) -> ChipTable:
    """CCDs whose centre lies within ``CHIP_PAD_DEG`` of ``box`` (every CCD that can overlap it)."""
    big = box.padded(CHIP_PAD_DEG)
    parts = [query(chip_sql(t), cache_dir) for t in _tile_boxes(big, tile_deg)]
    cols = _concat_cols(parts)
    chips = ChipTable.from_columns(cols)
    key = np.char.add(chips.exposure, np.char.mod("_%d", chips.ccdnum))
    _, first = np.unique(key, return_index=True)
    return chips.select(np.sort(first))


# --------------------------------------------------------------------------- detection calibration
STAR_COLUMNS = "o.id, o.ra, o.dec, o.ndet, o.deltamjd, o.class_star, o.fwhm, o.flags, " + \
               ", ".join(f"o.{c}" for c in BAND_MAG_COLUMN.values())


def star_where(box: Box, min_ndet: int = 5, min_deltamjd: float = 30.0, min_class_star: float = 0.8) -> str:
    return (f"{_box_where(box)} AND o.ndet >= {int(min_ndet)} AND o.deltamjd >= {float(min_deltamjd)} "
            f"AND o.class_star >= {float(min_class_star)}")


def star_sql(box: Box, **kw) -> str:
    return f"SELECT {STAR_COLUMNS} FROM nsc_dr2.object AS o WHERE {star_where(box, **kw)}"


def star_meas_sql(box: Box, **kw) -> str:
    return ("SELECT m.objectid, m.exposure, m.ccdnum, m.ra, m.dec, m.raerr, m.decerr, m.mag_auto, m.magerr_auto, "
            "m.flags, m.fwhm, e.fwhm AS exp_fwhm FROM nsc_dr2.object AS o "
            "JOIN nsc_dr2.meas AS m ON m.objectid = o.id JOIN nsc_dr2.exposure AS e ON e.exposure = m.exposure "
            f"WHERE {star_where(box, **kw)}")


def meas_status(flags, fwhm, exp_fwhm, magerr, *, fwhm_ratio=FWHM_RATIO, max_magerr=MAX_MAGERR) -> np.ndarray:
    """STATUS_PASS if a measurement passes ``orphan_sql``'s measurement cuts, STATUS_FLAGGED if
    flags != 0, else STATUS_FAIL."""
    flags, fwhm, ef, me = (np.asarray(a, float) for a in (flags, fwhm, exp_fwhm, magerr))
    passed = (flags <= 0) & (fwhm >= fwhm_ratio[0] * ef) & (fwhm <= fwhm_ratio[1] * ef) & (me <= max_magerr)
    return np.where(passed, STATUS_PASS, np.where(flags > 0, STATUS_FLAGGED, STATUS_FAIL)).astype(np.int8)


def star_chip_pairs(stars: Mapping[str, np.ndarray], meas: Mapping[str, np.ndarray], chips: ChipTable,
                    *, min_mag: float = 17.0) -> dict[str, np.ndarray]:
    """Every (static star, covering CCD) pair with the star's mean magnitude in the CCD's band:
    ``dm`` = mag - CCD maglim and the best measurement status on that exposure (none if absent)."""
    sid = np.asarray(stars["id"]).astype(str)
    p, c = chips.covering_pairs(stars["ra"], stars["dec"])
    band = chips.band[c]
    mag = np.full(len(p), np.nan)
    for b, col in BAND_MAG_COLUMN.items():
        m = band == b
        if m.any() and col in stars:
            mag[m] = np.asarray(stars[col], float)[p[m]]
    keep = np.isfinite(mag) & (mag < 50) & (mag >= min_mag) & np.isfinite(chips.maglim[c])
    p, c, mag = p[keep], c[keep], mag[keep]
    status = np.zeros(len(p), np.int8)
    if meas and len(meas.get("objectid", ())):
        st = meas_status(meas["flags"], meas["fwhm"], meas["exp_fwhm"], meas["magerr_auto"])
        mk = np.char.add(np.char.add(np.asarray(meas["objectid"]).astype(str), "|"),
                         np.asarray(meas["exposure"]).astype(str))
        # best status per (object, exposure)
        order = np.lexsort((-st, mk))
        mk, st = mk[order], st[order]
        first = np.r_[True, mk[1:] != mk[:-1]]
        mk, st = mk[first], st[first]
        pk = np.char.add(np.char.add(sid[p], "|"), chips.exposure[c])
        pos = np.searchsorted(mk, pk)
        pos = np.minimum(pos, len(mk) - 1)
        hit = mk[pos] == pk
        status[hit] = st[pos[hit]]
    return {"star": p, "chip": c, "mag": mag, "dm": mag - chips.maglim[c], "status": status,
            "instrument": chips.instrument[c], "exposure": chips.exposure[c], "band": band[keep]}


@dataclass(frozen=True)
class NscDetectionModel:
    """Per instrument (key 'all' = pooled fallback): pass probability
    eff / (1 + exp((dm - m50) / width)) with dm = band mag - CCD 5-sigma limit, and binned
    unconditional probabilities that the CCD holds a flagged measurement or an unflagged one
    failing the fwhm / magerr cuts."""

    curves: Mapping[str, tuple[float, float, float]]
    bin_edges: tuple[float, ...]
    p_flagged: Mapping[str, tuple[float, ...]]
    p_fail: Mapping[str, tuple[float, ...]]

    def _key(self, inst: str, table: Mapping) -> str:
        return inst if inst in table else "all"

    def probabilities(self, inst: np.ndarray, dm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        inst = np.asarray(inst).astype(str)
        dm = np.asarray(dm, float)
        pp, pf, px = np.zeros(len(dm)), np.zeros(len(dm)), np.zeros(len(dm))
        edges = np.asarray(self.bin_edges)
        b = np.clip(np.searchsorted(edges, dm, side="right") - 1, 0, len(edges) - 2)
        for i in np.unique(inst):
            m = inst == i
            m50, w, eff = self.curves[self._key(i, self.curves)]
            pp[m] = eff / (1 + np.exp(np.clip((dm[m] - m50) / w, -50, 50)))
            pf[m] = np.asarray(self.p_flagged[self._key(i, self.p_flagged)])[b[m]]
            px[m] = np.asarray(self.p_fail[self._key(i, self.p_fail)])[b[m]]
        total = pp + pf + px
        scale = np.where(total > 1, 1 / np.maximum(total, 1e-12), 1.0)
        return pp * scale, pf * scale, px * scale

    def draw(self, rng: np.random.Generator, inst, dm) -> np.ndarray:
        pp, pf, px = self.probabilities(inst, dm)
        u = rng.uniform(0, 1, len(pp))
        return np.where(u < pp, STATUS_PASS, np.where(u < pp + pf, STATUS_FLAGGED,
                                                      np.where(u < pp + pf + px, STATUS_FAIL, STATUS_NONE))).astype(np.int8)

    def to_dict(self) -> dict:
        return {"curves": {k: dict(zip(("m50_minus_maglim", "width", "plateau"), v)) for k, v in self.curves.items()},
                "bin_edges": list(self.bin_edges), "p_flagged": {k: list(v) for k, v in self.p_flagged.items()},
                "p_present_failing_cuts": {k: list(v) for k, v in self.p_fail.items()}}


def calibrate_detection(pairs: Mapping[str, np.ndarray], *, bin_edges=tuple(np.arange(-5.0, 2.51, 0.5)),
                        min_pairs_exposure: int = 40, max_width: float = 1.0) -> tuple[NscDetectionModel, dict]:
    """MEASUREMENT: fit the detection model to (star, CCD) pairs and report how well one curve
    describes different exposures and instruments."""
    dm, st, inst, ex = (np.asarray(pairs[k]) for k in ("dm", "status", "instrument", "exposure"))
    edges = np.asarray(bin_edges, float)
    curves, pfl, pfa, report = {}, {}, {}, {"instruments": {}}
    groups = {"all": np.ones(len(dm), bool)}
    for i in np.unique(inst):
        groups[str(i)] = inst == i
    for name, m in groups.items():
        fit = fit_recovery(dm[m], st[m] == STATUS_PASS)
        if not np.all(np.isfinite(fit)) or not (-2.0 < fit[0] < 2.0 and fit[1] < max_width):
            # no roll-off near the CCD limit (seen for 90Prime at 170, 35): not a usable curve
            report["instruments"][f"{name}_rejected"] = {"n_pairs": int(m.sum()), "fit": list(map(float, fit))}
            continue
        curves[name] = fit
        b = np.clip(np.searchsorted(edges, dm[m], side="right") - 1, 0, len(edges) - 2)
        n = np.bincount(b, minlength=len(edges) - 1).astype(float)
        nf = np.bincount(b, weights=(st[m] == STATUS_FLAGGED), minlength=len(edges) - 1)
        nx = np.bincount(b, weights=(st[m] == STATUS_FAIL), minlength=len(edges) - 1)
        npass = np.bincount(b, weights=(st[m] == STATUS_PASS), minlength=len(edges) - 1)
        tot_f, tot_x = nf.sum() / max(n.sum(), 1), nx.sum() / max(n.sum(), 1)
        pfl[name] = tuple(np.where(n >= 20, nf / np.maximum(n, 1), tot_f).tolist())
        pfa[name] = tuple(np.where(n >= 20, nx / np.maximum(n, 1), tot_x).tolist())
        m50, w, eff = fit
        centres = 0.5 * (edges[1:] + edges[:-1])
        model = eff / (1 + np.exp((centres - m50) / w))
        frac = np.where(n > 0, npass / np.maximum(n, 1), np.nan)
        good = n >= 50
        # per-exposure m50 scatter with width and plateau held at the group fit
        ex_m = ex[m]
        per = []
        for e in np.unique(ex_m):
            k = ex_m == e
            if k.sum() < min_pairs_exposure:
                continue
            f = fit_recovery(dm[m][k], st[m][k] == STATUS_PASS)
            if np.all(np.isfinite(f)):
                per.append(f)
        per = np.asarray(per) if per else np.zeros((0, 3))
        report["instruments"][name] = {
            "n_pairs": int(m.sum()), "n_exposures": int(len(np.unique(ex_m))),
            "m50_minus_maglim": m50, "width": w, "plateau": eff,
            "binned": {"dm_centre": centres.tolist(), "n": n.astype(int).tolist(), "frac_pass": frac.tolist(),
                       "model_pass": model.tolist(), "frac_flagged": (nf / np.maximum(n, 1)).tolist(),
                       "frac_present_failing": (nx / np.maximum(n, 1)).tolist()},
            "max_abs_binned_minus_model_n50": float(np.nanmax(np.abs(frac - model)[good])) if good.any() else None,
            "per_exposure_fits": {
                "n_fitted": int(len(per)),
                "m50_median": float(np.median(per[:, 0])) if len(per) else None,
                "m50_iqr": (np.percentile(per[:, 0], [25, 75]).tolist() if len(per) else None),
                "m50_std": float(np.std(per[:, 0])) if len(per) else None,
                "width_median": float(np.median(per[:, 1])) if len(per) else None,
                "plateau_median": float(np.median(per[:, 2])) if len(per) else None,
                "plateau_iqr": (np.percentile(per[:, 2], [25, 75]).tolist() if len(per) else None)}}
    if "all" not in curves:
        raise ValueError("detection calibration failed: no roll-off in the pooled star sample")
    return NscDetectionModel(curves, tuple(edges.tolist()), pfl, pfa), report


# --------------------------------------------------------------------------- association
def objects_sql(box: Box) -> str:
    return f"SELECT o.ra, o.dec, o.deltamjd, o.ndet FROM nsc_dr2.object AS o WHERE {_box_where(box)}"


def fetch_objects(box: Box, cache_dir=DEFAULT_CACHE_DIR, tile_deg: float = 0.25) -> dict[str, np.ndarray]:
    return _concat_cols([query(objects_sql(t), cache_dir) for t in _tile_boxes(box, tile_deg)])


def measure_association_radius(objects: Mapping[str, np.ndarray], *, max_deltamjd: float = MAX_DELTAMJD,
                               bins_arcsec=np.arange(0.0, 4.01, 0.1), seed: int = 0) -> dict:
    """MEASUREMENT: nearest-neighbour distance of single-night catalogue objects to multi-night
    catalogue objects, divided by the same for random positions. NSC merges a new measurement
    into an existing object (or never deblends it) inside some radius, so the ratio is ~0 there.
    ``r_assoc_arcsec`` = where the ratio first reaches 0.5 (linear interpolation)."""
    ra, dec = np.asarray(objects["ra"], float), np.asarray(objects["dec"], float)
    u = L.radec_to_vec(ra, dec)
    single = np.asarray(objects["deltamjd"], float) < max_deltamjd
    tree = cKDTree(u[~single])  # multi-night (static) objects
    d_s = tree.query(u[single], k=1)[0] * L.ARCSEC_PER_RAD
    rng = np.random.default_rng(seed)
    lo, hi = np.percentile(ra, [1, 99]), np.percentile(dec, [1, 99])
    n_r = 200_000
    ur = L.radec_to_vec(rng.uniform(*lo, n_r), np.degrees(np.arcsin(rng.uniform(*np.sin(np.radians(hi)), n_r))))
    d_r = tree.query(ur, k=1)[0] * L.ARCSEC_PER_RAD
    hs, _ = np.histogram(d_s, bins_arcsec)
    hr, _ = np.histogram(d_r, bins_arcsec)
    ratio = (hs / max(len(d_s), 1)) / np.maximum(hr / n_r, 1e-12)
    ratio = np.where(hr > 0, ratio, np.nan)
    c = 0.5 * (bins_arcsec[1:] + bins_arcsec[:-1])
    k = np.flatnonzero(np.nan_to_num(ratio) >= 0.5)
    if len(k) == 0:
        r = float("nan")
    elif k[0] == 0:
        r = float(c[0])
    else:
        j = k[0]
        r = float(c[j - 1] + (0.5 - ratio[j - 1]) * (c[j] - c[j - 1]) / (ratio[j] - ratio[j - 1]))
    return {"r_assoc_arcsec": r, "n_objects": int(len(ra)), "n_single_night": int(single.sum()),
            "bin_centre_arcsec": c.tolist(), "ratio_single_night_to_random": ratio.tolist(),
            "frac_random_within_r": float(np.mean(d_r < r)) if np.isfinite(r) else None}


def catalogue_filter(inj_id: np.ndarray, u: np.ndarray, mjd: np.ndarray, status: np.ndarray,
                     absorbers: cKDTree | None, r_assoc_arcsec: float, *,
                     max_deltamjd: float = MAX_DELTAMJD) -> tuple[np.ndarray, dict]:
    """Which present injected measurements end up as orphan rows. ``u`` unit vectors; rows with
    status NONE are ignored. Friends-of-friends (radius ``r_assoc``) clusters each object's
    present measurements; a cluster is lost if any member lies within ``r_assoc`` of a catalogue
    object (absorbed), if it spans >= ``max_deltamjd`` days, or if any member is flagged. Kept:
    members with STATUS_PASS of surviving clusters. Returns (mask, counts of lost rows by cause)."""
    n = len(inj_id)
    keep = np.zeros(n, bool)
    lost = {"absorbed": 0, "multi_night_cluster": 0, "flagged_member": 0}
    present = np.flatnonzero(status != STATUS_NONE)
    if len(present) == 0:
        return keep, lost
    chord = 2 * math.sin(math.radians(r_assoc_arcsec / 3600.0) / 2)
    # clusters never join different objects (they are placed far apart); pairs within each object
    up = u[present]
    # separate objects in a 4th coordinate so one KD-tree handles all
    pts = np.column_stack([up, inj_id[present].astype(float) * 10.0])
    pairs = cKDTree(pts).query_pairs(chord, output_type="ndarray")
    if len(pairs):
        g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(present),) * 2)
        comp = connected_components(g, directed=False)[1]
    else:
        comp = np.arange(len(present))
    absorbed_row = np.zeros(len(present), bool)
    if absorbers is not None and absorbers.n > 0:
        d, _ = absorbers.query(up, k=1, distance_upper_bound=chord * (1 + 1e-9))
        absorbed_row = np.isfinite(d)
    nc = comp.max() + 1
    absorbed = np.bincount(comp, weights=absorbed_row, minlength=nc) > 0
    flagged = np.bincount(comp, weights=(status[present] == STATUS_FLAGGED), minlength=nc) > 0
    t = mjd[present]
    tmin = np.full(nc, np.inf)
    tmax = np.full(nc, -np.inf)
    np.minimum.at(tmin, comp, t)
    np.maximum.at(tmax, comp, t)
    multi = (tmax - tmin) >= max_deltamjd
    bad = absorbed | multi | flagged
    is_pass = status[present] == STATUS_PASS
    keep[present[is_pass & ~bad[comp]]] = True
    lost["absorbed"] = int((is_pass & absorbed[comp]).sum())
    lost["multi_night_cluster"] = int((is_pass & ~absorbed[comp] & multi[comp]).sum())
    lost["flagged_member"] = int((is_pass & ~absorbed[comp] & ~multi[comp] & flagged[comp]).sum())
    size = np.bincount(comp, minlength=nc)
    lost["clusters"] = int(nc)
    lost["clusters_multi_member"] = int((size > 1).sum())
    lost["present_rows"] = int(len(present))
    return keep, lost


# --------------------------------------------------------------------------- noise
@dataclass
class NoisePool:
    """Real orphan measurements' (dm, raerr, decerr, magerr) per instrument, sorted by dm."""

    by_inst: dict

    @classmethod
    def from_orphans(cls, det: DetectionTable, chips: ChipTable | None = None) -> "NoisePool":
        x = det.extra
        maglim = np.asarray(x["depth10sig"], float) + nsc.FIVE_FROM_TEN_SIGMA
        if chips is not None and len(chips) and "ccdnum" in x:
            key = np.char.add(chips.exposure, np.char.mod("_%d", chips.ccdnum))
            o = np.argsort(key)
            dk = np.char.add(det.exposure_id.astype(str), np.char.mod("_%d", np.asarray(x["ccdnum"], float).astype(int)))
            pos = np.minimum(np.searchsorted(key[o], dk), len(o) - 1)
            hit = key[o][pos] == dk
            cm = chips.maglim[o][pos]
            maglim = np.where(hit & np.isfinite(cm), cm, maglim)
        dm = det.mag - maglim
        inst = np.asarray(x["instrument"]).astype(str)
        cols = np.column_stack([dm, np.asarray(x["raerr"], float), np.asarray(x["decerr"], float), det.mag_err])
        ok = np.all(np.isfinite(cols), axis=1)
        out = {}
        for i in np.unique(inst[ok]):
            c = cols[ok & (inst == i)]
            out[str(i)] = c[np.argsort(c[:, 0])]
        out["all"] = cols[ok][np.argsort(cols[ok][:, 0])]
        return cls(out)

    def draw(self, rng: np.random.Generator, inst: np.ndarray, dm: np.ndarray, half_width: float = 0.15) -> np.ndarray:
        """(raerr, decerr, magerr) rows copied from a random real orphan of the same instrument
        with |dm - dm_real| <= half_width (the nearest-in-dm rows if the window is empty)."""
        out = np.zeros((len(dm), 3))
        inst = np.asarray(inst).astype(str)
        for i in np.unique(inst):
            m = np.flatnonzero(inst == i)
            pool = self.by_inst.get(i)
            if pool is None or len(pool) < 50:
                pool = self.by_inst["all"]
            lo = np.searchsorted(pool[:, 0], dm[m] - half_width)
            hi = np.searchsorted(pool[:, 0], dm[m] + half_width)
            empty = hi <= lo
            near = np.clip(np.searchsorted(pool[:, 0], dm[m]), 0, len(pool) - 1)
            lo = np.where(empty, np.maximum(near - 5, 0), lo)
            hi = np.where(empty, np.minimum(near + 5, len(pool)), hi)
            pick = lo + np.floor(rng.uniform(0, 1, len(m)) * (hi - lo)).astype(int)
            out[m] = pool[np.minimum(pick, len(pool) - 1), 1:]
        return out

    def summary(self) -> dict:
        res = {}
        for k, p in self.by_inst.items():
            res[k] = {"n": int(len(p))}
            for lo, hi in ((-3, -2), (-1, -0.5), (-0.5, 0), (0, 0.5)):
                s = p[(p[:, 0] >= lo) & (p[:, 0] < hi)]
                if len(s):
                    res[k][f"dm_{lo}_{hi}"] = {"n": int(len(s)), "median_raerr": float(np.median(s[:, 1])),
                                               "median_magerr": float(np.median(s[:, 3]))}
        return res


# --------------------------------------------------------------------------- environment
@dataclass
class CellEnvironment:
    """Everything measured about a searched box that the injection needs."""

    box: Box
    chips: ChipTable
    model: NscDetectionModel
    r_assoc_arcsec: float
    absorbers: np.ndarray  # (n, 3) unit vectors of catalogue objects
    noise: NoisePool
    report: dict

    @property
    def absorber_tree(self) -> cKDTree:
        if not hasattr(self, "_tree"):
            self._tree = cKDTree(self.absorbers) if len(self.absorbers) else None
        return self._tree


def _calibration_box(box: Box, chips: ChipTable, target_pairs: float = 3.0e5, side_range=(0.15, 1.0)) -> Box:
    """Central sub-box sized so (stars x covering CCDs) stays ~``target_pairs`` (deep fields
    have thousands of exposures)."""
    n_exp = max(len(np.unique(chips.exposure)), 1)
    side = float(np.clip(math.sqrt(target_pairs / (3000.0 * n_exp)), *side_range))
    rc = (box.ra_min + box.ra_width / 2) % 360.0
    dc = 0.5 * (box.dec_min + box.dec_max)
    side = min(side, box.dec_max - box.dec_min)
    return Box.centred(rc, dc, side)


def build_environment(box: Box, orphans_raw: DetectionTable, *, cache_dir=DEFAULT_CACHE_DIR,
                      calib_box: Box | None = None, log=print) -> CellEnvironment:
    """Query (cached) and measure: CCDs, static-star detection curves, catalogue objects and the
    association radius, orphan noise pools."""
    t0 = time.perf_counter()
    chips = fetch_chips(box, cache_dir)
    log(f"chips: {len(chips)} CCDs on {len(np.unique(chips.exposure))} exposures ({time.perf_counter() - t0:.0f}s)")
    cb = calib_box or _calibration_box(box, chips)
    stars = query(star_sql(cb), cache_dir)
    meas = query(star_meas_sql(cb), cache_dir)
    pairs = star_chip_pairs(stars, meas, chips)
    model, cal = calibrate_detection(pairs)
    cal.update(calibration_box=dataclasses.asdict(cb), n_stars=int(len(stars.get("id", ()))),
               n_star_meas=int(len(meas.get("objectid", ()))))
    log(f"calibration: {cal['n_stars']} stars, {len(pairs['dm'])} star-CCD pairs ({time.perf_counter() - t0:.0f}s)")
    objs = fetch_objects(box.padded(5 * ARCSEC), cache_dir)
    assoc = measure_association_radius(objs)
    log(f"objects: {assoc['n_objects']}, r_assoc {assoc['r_assoc_arcsec']:.2f} arcsec ({time.perf_counter() - t0:.0f}s)")
    noise = NoisePool.from_orphans(orphans_raw, chips)
    absorbers = L.radec_to_vec(objs["ra"], objs["dec"]).reshape(-1, 3)
    report = {"empirical_tag": "measurement", "n_chips": len(chips), "n_exposures": int(len(np.unique(chips.exposure))),
              "detection_calibration": cal, "association": assoc,
              "absorber_density_per_deg2": assoc["n_objects"] / box.padded(5 * ARCSEC).area_deg2(),
              "noise_pool": noise.summary(), "build_seconds": round(time.perf_counter() - t0, 1)}
    return CellEnvironment(box, chips, model, assoc["r_assoc_arcsec"], absorbers, noise, report)


# --------------------------------------------------------------------------- injection
def color_map(template: str) -> dict[str, float]:
    """band - r per NSC filter name. NSC's 'Y' takes the template's 'y'. NSC filters the
    template does not define (u always; VR for methane_blue) are treated as not observable."""
    cols = dict(COLOR_TEMPLATES[template])
    out = dict(cols)
    if "y" in cols and "Y" not in cols:
        out["Y"] = cols["y"]
    return out


def simulate_rows(env: CellEnvironment, objs: Sequence[L.SyntheticObject], *, colors: Mapping[str, float],
                  seed: int, min_nights: int) -> tuple[DetectionTable, dict]:
    """SIMULATION: steps 1-4 for ``objs``. Returns the orphan rows (inside the box) as a
    DetectionTable with ``extra`` raerr/decerr/instrument/inj_id and per-object stage counts."""
    rng = np.random.default_rng(seed)
    chips = env.chips
    g = chips._geometry()
    exp_ids = g["exp_ids"]
    first = g["exp_order"][g["exp_ptr"][:-1]]
    e_mjd = chips.mjd[first]
    e_inst = chips.instrument[first]
    sites = np.array([INSTRUMENT_SITE.get(i, "500") for i in e_inst])
    obs = L.observer_barycentric_au(e_mjd, sites)
    tt = L.utc_to_tt_mjd(e_mjd)
    rows = []
    stage = {k: np.zeros(len(objs), int) for k in ("nights_on_ccd", "nights_detected", "nights_catalogued", "nights_in_box")}
    lost_tot = {k: np.zeros(len(objs), int) for k in LOST_KEYS}
    for k, o in enumerate(objs):
        d = L.astrometric_directions(o.x0, o.v0, o.mjd_tt_ref, tt, obs)
        u = d / np.linalg.norm(d, axis=1, keepdims=True)
        # prefilter: exposures whose CCDs could hold this place
        q, c = chips.chips_at_exposure(np.arange(len(exp_ids)), u)
        if len(q) == 0:
            continue
        band = chips.band[c]
        col = np.array([colors.get(str(b), np.nan) for b in band])
        ok = np.isfinite(col)
        q, c, col = q[ok], c[ok], col[ok]
        if len(q) == 0:
            continue
        nk = L.night_keys(e_mjd[q], sites[q])
        stage["nights_on_ccd"][k] = len(np.unique(nk))
        mag = o.mag_r + col
        dm = mag - chips.maglim[c]
        status = env.model.draw(rng, chips.instrument[c], dm)
        stage["nights_detected"][k] = len(np.unique(nk[status == STATUS_PASS]))
        present = status != STATUS_NONE
        q, c, mag, dm, status, nk = q[present], c[present], mag[present], dm[present], status[present], nk[present]
        if len(q) == 0:
            continue
        err = env.noise.draw(rng, chips.instrument[c], dm)
        uu = u[q]
        b = L.tangent_basis_vec(uu.mean(axis=0))
        un = uu + (rng.normal(0, 1, len(q)) * err[:, 0] / L.ARCSEC_PER_RAD)[:, None] * b[1] \
            + (rng.normal(0, 1, len(q)) * err[:, 1] / L.ARCSEC_PER_RAD)[:, None] * b[2]
        un /= np.linalg.norm(un, axis=1, keepdims=True)
        keep, lost = catalogue_filter(np.zeros(len(q), int), un, e_mjd[q], status, env.absorber_tree, env.r_assoc_arcsec)
        for kk in lost_tot:
            lost_tot[kk][k] = lost.get(kk, 0)
        stage["nights_catalogued"][k] = len(np.unique(nk[keep]))
        ra, dec = L.vec_to_radec(un[keep])
        inb = env.box.contains(ra, dec)
        stage["nights_in_box"][k] = len(np.unique(nk[keep][inb]))
        sel = np.flatnonzero(keep)[inb]
        if len(sel) == 0:
            continue
        cc = c[sel]
        rows.append({"ra": ra[inb], "dec": dec[inb], "mjd": e_mjd[q[sel]], "mag": mag[sel] + rng.normal(0, 1, len(sel)) * err[sel, 2],
                     "magerr": err[sel, 2], "band": chips.band[cc], "exposure": chips.exposure[cc],
                     "raerr": err[sel, 0], "decerr": err[sel, 1], "instrument": chips.instrument[cc],
                     "inj_id": np.full(len(sel), o.inj_id)})
    if rows:
        cat = {key: np.concatenate([r[key] for r in rows]) for key in rows[0]}
    else:
        cat = {key: np.zeros(0) for key in ("ra", "dec", "mjd", "mag", "magerr", "raerr", "decerr")}
        cat.update(band=np.zeros(0, str), exposure=np.zeros(0, str), instrument=np.zeros(0, str), inj_id=np.zeros(0, int))
    n = len(cat["ra"])
    tab = DetectionTable(det_id=np.array([f"INJ{cat['inj_id'][i]}_{i}" for i in range(n)], dtype=str), ra_deg=cat["ra"],
                         dec_deg=cat["dec"], mjd=cat["mjd"], mag=cat["mag"], mag_err=cat["magerr"], band=cat["band"],
                         exposure_id=cat["exposure"], survey=nsc.SURVEY,
                         extra={"raerr": cat["raerr"], "decerr": cat["decerr"], "instrument": cat["instrument"].astype(str),
                                "inj_id": cat["inj_id"].astype(np.int64)})
    return tab, {"stage_nights": stage, "rows_lost": lost_tot}


def _minimal(det: DetectionTable, inj_id: np.ndarray | None = None) -> DetectionTable:
    extra = {"raerr": np.asarray(det.extra["raerr"], float), "decerr": np.asarray(det.extra["decerr"], float),
             "instrument": np.asarray(det.extra["instrument"]).astype(str),
             "inj_id": (np.asarray(inj_id, np.int64) if inj_id is not None else -np.ones(len(det), np.int64))}
    return DetectionTable(**{c: getattr(det, c) for c in det._columns}, survey=det.survey, extra=extra)


def score_links(links: Sequence[L.Link], inj_id: np.ndarray, night_key: np.ndarray, min_nights: int,
                min_purity: float = 0.8) -> set[int]:
    """Injected objects recovered, by the rule of ``linker.injection_recovery``: a link holding
    >= ``min_nights`` nights of the object with >= ``min_purity`` of its rows from it."""
    found: set[int] = set()
    for lk in links:
        ids = inj_id[lk.det_index]
        vals, cnt = np.unique(ids[ids >= 0], return_counts=True)
        if not len(vals):
            continue
        best = int(vals[np.argmax(cnt)])
        if (cnt.max() / len(ids) >= min_purity and best not in found
                and len(np.unique(night_key[lk.det_index[ids == best]])) >= min_nights):
            found.add(best)
    return found


def nsc_completeness(orphans_raw: DetectionTable, box: Box, config: L.LinkConfig, env: CellEnvironment, *,
                     r_values: Sequence[float], mag_values: Sequence[float], n_per_point: int = 20,
                     n_per_run: int = 4, color_template: str = "red_default", seed: int = 1, log=print) -> dict:
    """SIMULATION: completeness on an (r, mag) grid for one searched box (cell or block).

    ``orphans_raw``: the box's harvest (``nsc.harvest_orphans`` output, all cuts applied).
    Each link run injects ``n_per_run`` objects per grid point; runs repeat until
    ``n_per_point`` objects per point. Output keys follow ``mining.completeness``."""
    colors = color_map(color_template)
    shape = (len(r_values), len(mag_values))
    tot = {k: np.zeros(shape, int) for k in ("injected", "on_ccd", "detected", "catalogued", "detectable", "recovered")}
    base = _minimal(orphans_raw)
    mjd_ref = float(np.median(env.chips.mjd))
    n_runs = int(math.ceil(n_per_point / n_per_run))
    per_run = []
    lost_rows = {k: np.zeros(len(r_values), int) for k in LOST_KEYS}  # per distance
    r_fit = []
    for run in range(n_runs):
        t0 = time.perf_counter()
        objs, cell_of = [], {}
        for i, r in enumerate(r_values):
            for j, m in enumerate(mag_values):
                new = L.random_bound_objects(n_per_run, r, m, ra_deg=0.0, dec_deg=0.0, radius_deg=0.0, mjd_ref=mjd_ref,
                                             seed=(seed * 1000003 + run) * 7919 + i * 1009 + j, id_offset=len(objs), box=box)
                for o in new:
                    cell_of[o.inj_id] = (i, j)
                objs.extend(new)
        inj, info = simulate_rows(env, objs, colors=colors, seed=seed * 7777 + run, min_nights=config.min_nights)
        for kk in lost_rows:
            for o in objs:
                lost_rows[kk][cell_of[o.inj_id][0]] += info["rows_lost"][kk][o.inj_id]
        table = DetectionTable.concat([base, inj]) if len(inj) else base
        inj_id = np.asarray(table.extra["inj_id"], np.int64)
        blind = nsc_orphans(table)
        diag: dict = {}
        links = L.link(blind, config, diagnostics=diag)
        keys = L.night_keys(np.asarray(blind.mjd), L._site_codes(blind))
        found = score_links(links, inj_id, keys, config.min_nights)
        for o in objs:
            ij = cell_of[o.inj_id]
            tot["injected"][ij] += 1
            for name, st in (("on_ccd", "nights_on_ccd"), ("detected", "nights_detected"),
                             ("catalogued", "nights_catalogued"), ("detectable", "nights_in_box")):
                tot[name][ij] += int(info["stage_nights"][st][o.inj_id] >= config.min_nights)
            if o.inj_id in found:
                tot["recovered"][ij] += 1
        fitted: set[int] = set()
        for lk in links:  # links are sorted best first: one distance fit per recovered object
            ids = inj_id[lk.det_index]
            if (ids >= 0).any():
                best = int(np.bincount(ids[ids >= 0]).argmax())
                if best in found and best not in fitted:
                    fitted.add(best)
                    o = objs[best]
                    rt = float(np.linalg.norm(L.kepler_propagate(o.x0, o.v0, [(lk.state[2] - o.mjd_tt_ref) / L.DAYS_PER_YR])[0]))
                    r_fit.append((float(lk.r_au), float(lk.r_err_au), rt))
        per_run.append({"run": run, "n_inj_rows": len(inj), "n_links": len(links),
                        "n_links_without_injection": sum(1 for lk in links if not (inj_id[lk.det_index] >= 0).any()),
                        "n_recovered": len(found), "seconds": round(time.perf_counter() - t0, 1),
                        "link_seconds": round(diag.get("total_seconds", float("nan")), 1)})
        log(f"run {run + 1}/{n_runs}: {per_run[-1]}")
    inj = tot["injected"]
    return {
        "empirical_tag": "simulation (synthetic bound orbits through measured NSC DR2 CCD footprints, detection "
                         "curves, catalogue association and noise, linked with the real orphans)",
        "r_values_au": list(r_values), "r_mag_values": list(mag_values), "color_template": color_template,
        "colors_band_minus_r": colors, "config": dataclasses.asdict(config),
        "box": dataclasses.asdict(box), "box_area_deg2": box.area_deg2(),
        "model": {**env.model.to_dict(), "r_assoc_arcsec": env.r_assoc_arcsec},
        "geometry": {"placement": "box", "footprint": "nsc_dr2.chip CCD polygons",
                     "orphan_selection_on_injections": "catalogue association (FoF r_assoc), deltamjd < 0.3, o.flags <= 0, "
                                                       "measurement cuts via the detection draw"},
        "n_per_cell": n_per_run * n_runs, **{k: v.tolist() for k, v in tot.items()},
        "stage_definitions": {
            "on_ccd": f"objects with >= min_nights nights on a CCD in a band the colour template defines",
            "detected": "... with >= min_nights nights holding a measurement passing the orphan_sql cuts",
            "catalogued": "... after association / deltamjd / object-flag losses",
            "detectable": "... after dropping rows outside the box (linker input)"},
        "catalogue_rows_by_distance": {k: v.tolist() for k, v in lost_rows.items()},
        "catalogue_rows_definitions": {"absorbed": "passing rows lost: cluster within r_assoc of a catalogue object",
                                       "multi_night_cluster": "passing rows lost: own measurements chained over >= 0.3 d",
                                       "flagged_member": "passing rows lost: cluster holds a flagged measurement",
                                       "clusters": "same-object FoF clusters (NSC objects the mover makes)",
                                       "clusters_multi_member": "clusters holding > 1 measurement",
                                       "present_rows": "measurements present (any status)"},
        "completeness": (tot["recovered"] / np.maximum(inj, 1)).tolist(),
        "completeness_ci95_clopper_pearson": clopper_pearson(tot["recovered"], inj).tolist(),
        "linker_efficiency": (tot["recovered"] / np.maximum(tot["detectable"], 1)).tolist(),
        "links_without_injection_per_run": [p["n_links_without_injection"] for p in per_run],
        "injected_rows_per_run": [p["n_inj_rows"] for p in per_run], "runs": per_run,
        "r_fit_au": {"fit_r_err_true": r_fit[:500]},
    }


# --------------------------------------------------------------------------- driver
NEAR_CONFIG = dataclasses.replace(CONTROL_CONFIG, r_max_au=150.0)
BANDS = {"near": (NEAR_CONFIG, (50.0, 90.0, 140.0)), "far": (P9_CONFIG, (200.0, 500.0, 1000.0))}


def load_or_harvest(box: Box, path: Path | None, cache_dir) -> DetectionTable:
    if path is not None and Path(path).exists():
        return DetectionTable.load(path)
    # nsc.harvest_orphans, one tile at a time through ``query`` (retries the server's refusals)
    tables = []
    for t in nsc._tiles(box.ra_min, box.ra_max, box.dec_min, box.dec_max, 0.25):
        cols = query(nsc.orphan_sql(*t), cache_dir)
        if cols and len(cols.get("measid", ())):
            tables.append(nsc.detections_from_columns(cols))
    det = DetectionTable.concat(tables) if tables else nsc._empty_detections()
    _, first = np.unique(det.det_id, return_index=True)
    det = det.select(np.sort(first))
    det = det.select(nsc.orphan_object_mask(det.extra["ndet"], det.extra["deltamjd"], det.extra["o_flags"]))
    if path is not None:
        det.save(path)
    return det


def _json(obj) -> str:
    return json.dumps(obj, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else
                      (float(o) if isinstance(o, np.floating) else str(o)))


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--name", required=True)
    p.add_argument("--box", type=float, nargs=4, required=True, metavar=("RA_MIN", "RA_MAX", "DEC_MIN", "DEC_MAX"))
    p.add_argument("--orphans", type=Path, help="harvest npz (harvested and saved here if missing)")
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--bands", nargs="+", default=["near", "far"], choices=sorted(BANDS))
    p.add_argument("--mags", type=float, nargs="+", default=list(np.arange(20.0, 23.51, 0.5)))
    p.add_argument("--n-per-point", type=int, default=20)
    p.add_argument("--n-per-run", type=int, default=4)
    p.add_argument("--color-template", default="red_default", choices=sorted(COLOR_TEMPLATES))
    p.add_argument("--env-only", action="store_true")
    p.add_argument("--out-dir", type=Path, default=Path("results/wide"))
    a = p.parse_args(argv)
    box = Box(*a.box)
    orph = load_or_harvest(box, a.orphans, a.cache_dir)
    print(f"{a.name}: {len(orph)} orphan measurements")
    env = build_environment(box, orph, cache_dir=a.cache_dir)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / f"nsc_env_{a.name}.json").write_text(_json({"name": a.name, "box": dataclasses.asdict(box),
                                                             "n_orphan_meas": len(orph), **env.report,
                                                             "model": env.model.to_dict(),
                                                             "r_assoc_arcsec": env.r_assoc_arcsec}), encoding="utf-8")
    if a.env_only:
        return
    for band in a.bands:
        cfg, dists = BANDS[band]
        res = nsc_completeness(orph, box, cfg, env, r_values=dists, mag_values=a.mags, n_per_point=a.n_per_point,
                               n_per_run=a.n_per_run, color_template=a.color_template)
        res.update(name=a.name, band=band, orphans=str(a.orphans), n_orphan_meas=len(orph))
        (a.out_dir / f"nsc_completeness_{a.name}_{band}.json").write_text(_json(res), encoding="utf-8")


if __name__ == "__main__":
    main()
