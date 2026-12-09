"""Is a moving-object candidate already known? (Skydex checklist, section 1.)

Two independent services are asked where every catalogued Solar System body was at the
candidate's own observed places and times:

* IMCCE SkyBoT cone search (``ssp.imcce.fr``), orbits from the Lowell ``astorb`` file;
* the Minor Planet Center's MPChecker (``minorplanetcenter.net/cgi-bin/mpcheck.cgi``), the MPC's
  own orbit catalogue, including one-opposition and comet orbits.

The JPL Small-Body Identification API is wired in as an optional third source (``jpl_sb_ident``);
its exact second pass took longer than three minutes per query when tried on 2026-12-09, so it is
off by default.

Three rules from the checklist are built in:

* a lookup that failed is ``error``, never ``clear``; a track is only ``clear`` when every query
  of every source answered;
* a candidate matches a known object when the *same* designation lies within ``match_arcsec`` of
  the track at two or more epochs (one epoch if only one was asked), so a main-belt asteroid
  drifting through one cone is not a match;
* :func:`positive_control` asks the same query path about a detection of an object that is known,
  and must come back ``match`` before a ``clear`` on anything else is believed.

Positions must be *observed* (topocentric) places. A barycentric fit direction is off by up to
the parallax (0.66 deg at 87 AU) and will miss the object.

Not covered here, and to be stated as not done in any write-up: the MPC isolated tracklet file,
and objects whose catalogue orbit is too uncertain to predict a place (MPChecker places are
"quick look" positions from elements at the nearest 40-day epoch).
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import json
import math
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Sequence

USER_AGENT = "astro-archive-research/0.1"
SKYBOT_URL = "https://ssp.imcce.fr/webservices/skybot/api/conesearch.php"
JPL_IDENT_URL = "https://ssd-api.jpl.nasa.gov/sb_ident.api"
MPCHECKER_URL = "https://minorplanetcenter.net/cgi-bin/mpcheck.cgi"


@dataclasses.dataclass
class Hit:
    name: str
    sep_arcsec: float
    kind: str = ""
    vmag: float | None = None
    pos_err_arcsec: float | None = None


@dataclasses.dataclass
class Lookup:
    source: str
    status: str                      # "hits" | "empty" | "error"
    ra_deg: float
    dec_deg: float
    mjd_utc: float
    radius_arcmin: float
    hits: list[Hit] = dataclasses.field(default_factory=list)
    detail: str = ""
    checked_utc: str = ""


def _get(url: str, timeout: float, retries: int = 2, data: bytes | None = None) -> str:
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, data=data, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", "replace")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last = exc
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"{type(last).__name__}: {last}")


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sexagesimal_to_deg(text: str, hours: bool) -> float:
    parts = text.replace(":", " ").split()
    sign = -1.0 if parts[0].startswith("-") else 1.0
    a, b, c = (abs(float(parts[0])), float(parts[1]), float(parts[2]))
    return sign * (a + b / 60 + c / 3600) * (15.0 if hours else 1.0)


def _sep_arcsec(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    r1, d1, r2, d2 = map(math.radians, (ra1, dec1, ra2, dec2))
    h = math.sin((d2 - d1) / 2) ** 2 + math.cos(d1) * math.cos(d2) * math.sin((r2 - r1) / 2) ** 2
    return math.degrees(2 * math.asin(min(1.0, math.sqrt(h)))) * 3600


def skybot_cone(ra_deg: float, dec_deg: float, mjd_utc: float, *, radius_arcmin: float = 10.0,
                site: str = "500", timeout: float = 60.0) -> Lookup:
    """Every catalogued body within the cone at that time, as seen from MPC site ``site``."""
    out = Lookup("skybot", "error", ra_deg, dec_deg, mjd_utc, radius_arcmin, checked_utc=_now())
    url = SKYBOT_URL + "?" + urllib.parse.urlencode({
        "-ep": f"{mjd_utc + 2400000.5:.6f}", "-ra": f"{ra_deg:.6f}", "-dec": f"{dec_deg:.6f}",
        "-rd": f"{radius_arcmin / 60:.5f}", "-mime": "text", "-output": "basic", "-loc": site})
    try:
        text = _get(url, timeout)
    except RuntimeError as exc:
        out.detail = str(exc)
        return out
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    flag = next((ln for ln in lines if ln.startswith("# Flag:")), None)
    if flag is None:
        out.detail = "no flag line in reply: " + text[:120].replace("\n", " ")
        return out
    code = flag.split(":")[1].strip()
    if code not in ("0", "1"):          # -1 is SkyBoT's own error flag
        out.detail = "SkyBoT flag " + code
        return out
    for ln in lines:
        if ln.startswith("#") or "|" not in ln:
            continue
        p = [x.strip() for x in ln.split("|")]
        if len(p) < 8:
            continue
        try:
            ra, dec = _sexagesimal_to_deg(p[2], True), _sexagesimal_to_deg(p[3], False)
            vmag = float(p[5]) if p[5] not in ("", "-") else None
            err = float(p[6]) if p[6] not in ("", "-") else None
        except (ValueError, IndexError):
            out.detail = "unparsed row: " + ln[:80]
            return out
        name = (p[0] + " " + p[1]).strip() if p[0] not in ("", "-") else p[1]
        out.hits.append(Hit(name, _sep_arcsec(ra_deg, dec_deg, ra, dec), p[4], vmag, err))
    if code == "1" and not out.hits:
        out.detail = "flag 1 but no rows parsed"
        return out
    out.hits.sort(key=lambda h: h.sep_arcsec)
    out.status = "hits" if out.hits else "empty"
    return out


def _jpl_angle(deg: float, hours: bool) -> str:
    v = abs(deg) / (15.0 if hours else 1.0)
    a = int(v)
    b = int((v - a) * 60)
    c = (v - a - b / 60) * 3600
    sign = "M" if (deg < 0 and not hours) else ""
    return f"{sign}{a:02d}-{b:02d}-{c:05.2f}"


def jpl_ident(ra_deg: float, dec_deg: float, mjd_utc: float, *, radius_arcmin: float = 10.0,
              site: str = "500", timeout: float = 180.0) -> Lookup:
    """Same question to JPL: bodies inside a square field of half-width ``radius_arcmin``."""
    out = Lookup("jpl_sb_ident", "error", ra_deg, dec_deg, mjd_utc, radius_arcmin, checked_utc=_now())
    when = dt.datetime(1858, 11, 17, tzinfo=dt.timezone.utc) + dt.timedelta(days=mjd_utc)
    half = radius_arcmin / 60
    url = JPL_IDENT_URL + "?" + urllib.parse.urlencode({
        "sb-kind": "a", "mpc-code": site, "obs-time": when.strftime("%Y-%m-%d_%H:%M:%S"),
        "fov-ra-center": _jpl_angle(ra_deg, True), "fov-dec-center": _jpl_angle(dec_deg, False),
        "fov-ra-hwidth": f"{half:.4f}", "fov-dec-hwidth": f"{half:.4f}",
        "two-pass": "true", "mag-required": "false"})
    try:
        payload = json.loads(_get(url, timeout))
    except (RuntimeError, json.JSONDecodeError) as exc:
        out.detail = str(exc)[:200]
        return out
    if "n_second_pass" not in payload and "data_second_pass" not in payload:
        out.detail = "unexpected reply: " + json.dumps(payload)[:200]
        return out
    fields = payload.get("fields_second", [])
    try:
        i_name, i_ra, i_dec = (fields.index(k) for k in ("Object name", "Astrometric RA (hh:mm:ss)",
                                                           "Astrometric Dec (dd mm'ss\")"))
    except ValueError:
        if payload.get("n_second_pass", 0) == 0 and not payload.get("data_second_pass"):
            out.status = "empty"
            return out
        out.detail = "unexpected fields: " + json.dumps(fields)[:200]
        return out
    i_mag = fields.index("Visual magnitude (V)") if "Visual magnitude (V)" in fields else None
    for row in payload.get("data_second_pass", []):
        try:
            ra = _sexagesimal_to_deg(row[i_ra], True)
            dec = _sexagesimal_to_deg(row[i_dec].replace("'", " ").replace('"', " "), False)
        except (ValueError, IndexError):
            out.detail = "unparsed row: " + json.dumps(row)[:120]
            return out
        vmag = None
        if i_mag is not None:
            try:
                vmag = float(str(row[i_mag]).rstrip("NTL"))
            except ValueError:
                vmag = None
        out.hits.append(Hit(str(row[i_name]).strip(), _sep_arcsec(ra_deg, dec_deg, ra, dec), "", vmag))
    out.hits.sort(key=lambda h: h.sep_arcsec)
    out.status = "hits" if out.hits else "empty"
    return out


_MPC_ROW = re.compile(r"^(?P<name>.{5,26}?)\s+(?P<ra>\d\d \d\d \d\d\.\d)\s+(?P<dec>[+-]\d\d \d\d \d\d)\s+(?P<v>\d+\.\d)?")


def mpchecker(ra_deg: float, dec_deg: float, mjd_utc: float, *, radius_arcmin: float = 10.0,
              site: str = "500", timeout: float = 90.0, vmag_limit: float = 26.0) -> Lookup:
    """MPC MPChecker: catalogued minor planets and comets within the cone, brighter than ``vmag_limit``."""
    out = Lookup("mpchecker", "error", ra_deg, dec_deg, mjd_utc, radius_arcmin, checked_utc=_now())
    day0 = dt.datetime(1858, 11, 17, tzinfo=dt.timezone.utc) + dt.timedelta(days=math.floor(mjd_utc))
    h = ra_deg / 15.0
    hh, mm = int(h), int((h - int(h)) * 60)
    ss = (h - hh - mm / 60) * 3600
    a = abs(dec_deg)
    dd, dm = int(a), int((a - int(a)) * 60)
    ds = (a - dd - dm / 60) * 3600
    form = {"year": f"{day0.year}", "month": f"{day0.month:02d}",
            "day": f"{day0.day + (mjd_utc - math.floor(mjd_utc)):.5f}", "which": "pos",
            "ra": f"{hh:02d} {mm:02d} {ss:05.2f}", "decl": f"{'-' if dec_deg < 0 else '+'}{dd:02d} {dm:02d} {ds:04.1f}",
            "TextArea": "", "radius": f"{radius_arcmin:g}", "limit": f"{vmag_limit:g}", "oc": site,
            "sort": "d", "mot": "h", "tmot": "s", "pdes": "u", "needed": "f", "ps": "n", "type": "p"}
    try:
        html = _get(MPCHECKER_URL, timeout, data=urllib.parse.urlencode(form).encode())
    except RuntimeError as exc:
        out.detail = str(exc)
        return out
    text = re.sub(r"<[^>]*>", "", html)
    if "No known minor planets" in text:
        out.status = "empty"
        return out
    if "were found in the" not in text or "Number of objects checked" not in text:
        out.detail = "unrecognised reply: " + " ".join(text.split())[:160]
        return out
    body = text.split("were found in the", 1)[1].split("Number of objects checked", 1)[0]
    for ln in body.splitlines():
        m = _MPC_ROW.match(ln)
        if not m:
            continue
        ra, dec = _sexagesimal_to_deg(m["ra"], True), _sexagesimal_to_deg(m["dec"], False)
        out.hits.append(Hit(" ".join(m["name"].split()), _sep_arcsec(ra_deg, dec_deg, ra, dec), "",
                            float(m["v"]) if m["v"] else None))
    if not out.hits:
        out.detail = "objects reported but no rows parsed"
        return out
    out.hits.sort(key=lambda h: h.sep_arcsec)
    out.status = "hits"
    return out


SOURCES = {"skybot": skybot_cone, "mpchecker": mpchecker, "jpl_sb_ident": jpl_ident}


def _key(name: str) -> str:
    return "".join(name.upper().replace("(", "").replace(")", "").split())


def check_track(points: Sequence[tuple[float, float, float]], *, site: str = "500",
                radius_arcmin: float = 10.0, match_arcsec: float = 30.0, max_epochs: int = 3,
                sources: Sequence[str] = ("skybot", "mpchecker"), pause: float = 1.0) -> dict:
    """Ask each source about up to ``max_epochs`` observed (ra_deg, dec_deg, mjd_utc) points.

    Returns ``verdict``: ``match`` (some designation within ``match_arcsec`` at >= 2 epochs, or
    at the only epoch asked), ``clear`` (every query answered, no such designation) or
    ``incomplete`` (at least one query failed and nothing matched).
    """
    pts = sorted(points, key=lambda p: p[2])
    if len(pts) > max_epochs:
        idx = sorted({round(i * (len(pts) - 1) / (max_epochs - 1)) for i in range(max_epochs)})
        pts = [pts[i] for i in idx]
    need = min(2, len(pts))
    lookups: list[Lookup] = []
    matches: dict[str, dict] = {}
    for src in sources:
        seen: dict[str, list[float]] = {}
        label: dict[str, str] = {}
        for ra, dec, mjd in pts:
            lk = SOURCES[src](ra, dec, mjd, radius_arcmin=radius_arcmin, site=site)
            lookups.append(lk)
            for h in lk.hits:
                if h.sep_arcsec <= match_arcsec:
                    seen.setdefault(_key(h.name), []).append(h.sep_arcsec)
                    label[_key(h.name)] = h.name
            time.sleep(pause)
        for k, seps in seen.items():
            if len(seps) >= need:
                matches.setdefault(k, {"name": label[k], "sources": {}})["sources"][src] = seps
    n_err = sum(lk.status == "error" for lk in lookups)
    verdict = "match" if matches else ("incomplete" if n_err else "clear")
    return {"verdict": verdict, "matches": list(matches.values()), "n_queries": len(lookups),
            "n_errors": n_err, "site": site, "radius_arcmin": radius_arcmin,
            "match_arcsec": match_arcsec, "epochs_mjd": [p[2] for p in pts],
            "lookups": [dataclasses.asdict(lk) for lk in lookups]}


def positive_control(points: Sequence[tuple[float, float, float]], expect: str, **kw) -> dict:
    """Run :func:`check_track` on detections of a known object; it must match ``expect``."""
    res = check_track(points, **kw)
    per_source = {s for m in res["matches"] if _key(expect) in _key(m["name"]) for s in m["sources"]}
    res["expected"] = expect
    res["sources_that_found_it"] = sorted(per_source)
    res["passed"] = per_source == set(kw.get("sources", ("skybot", "mpchecker")))
    return res
