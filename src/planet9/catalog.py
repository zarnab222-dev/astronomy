"""Live NASA/JPL SBDB catalog ingestion, caching, and dynamical sample cuts for distant TNOs."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Iterable
import urllib.parse
import urllib.request

SBDB_ENDPOINT = "https://ssd-api.jpl.nasa.gov/sbdb_query.api"
SBDB_FIELDS = (
    "pdes",
    "full_name",
    "a",
    "e",
    "i",
    "q",
    "ad",
    "om",
    "w",
    "ma",
    "epoch",
    "H",
    "data_arc",
    "n_obs_used",
    "condition_code",
    "first_obs",
    "last_obs",
    "class",
)

DEFAULT_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "jpl_sbdb_distant_tnos.json"


def _to_float(val: object) -> float | None:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _to_int(val: object) -> int | None:
    if val is None or val == "":
        return None
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class TNOObject:
    """Heliocentric osculating orbital elements (J2000 ecliptic) from NASA/JPL SBDB."""

    pdes: str
    full_name: str
    a: float          # semi-major axis (AU), heliocentric osculating
    e: float          # eccentricity
    i: float          # inclination (deg)
    q: float          # perihelion distance (AU)
    ad: float         # aphelion distance (AU)
    om: float         # longitude of ascending node Omega (deg)
    w: float          # argument of perihelion omega (deg)
    ma: float         # mean anomaly (deg)
    epoch_jd: float   # osculating epoch (JD TDB)
    H: float | None
    data_arc_days: int | None
    n_obs_used: int | None
    condition_code: int | None
    first_obs: str | None
    last_obs: str | None
    orbit_class: str

    @property
    def varpi(self) -> float:
        """Longitude of perihelion varpi = (Omega + omega) mod 360 [deg]."""
        return (self.om + self.w) % 360.0

    @property
    def pole_vector(self) -> tuple[float, float, float]:
        """Unit orbital angular momentum vector h_hat in J2000 ecliptic Cartesian coordinates.

        Standard celestial mechanics convention:
        h_hat = (sin(i) * sin(Omega), -sin(i) * cos(Omega), cos(i))
        """
        ir = math.radians(self.i)
        omr = math.radians(self.om)
        return (
            math.sin(ir) * math.sin(omr),
            -math.sin(ir) * math.cos(omr),
            math.cos(ir),
        )

    @property
    def perihelion_unit_vector(self) -> tuple[float, float, float]:
        """Unit heliocentric vector pointing toward perihelion in J2000 ecliptic coordinates."""
        ir = math.radians(self.i)
        omr = math.radians(self.om)
        wr = math.radians(self.w)
        px = math.cos(omr) * math.cos(wr) - math.sin(omr) * math.sin(wr) * math.cos(ir)
        py = math.sin(omr) * math.cos(wr) + math.cos(omr) * math.sin(wr) * math.cos(ir)
        pz = math.sin(wr) * math.sin(ir)
        return (px, py, pz)

    @property
    def perihelion_ecliptic_lon_lat(self) -> tuple[float, float]:
        """Exact ecliptic longitude [0, 360) and latitude [-90, 90] of the perihelion direction [deg]."""
        px, py, pz = self.perihelion_unit_vector
        lon = math.degrees(math.atan2(py, px)) % 360.0
        lat = math.degrees(math.asin(max(-1.0, min(1.0, pz))))
        return lon, lat

    def to_dict(self) -> dict[str, object]:
        d = asdict(self)
        d["varpi"] = self.varpi
        return d


def fetch_jpl_sbdb(
    a_min: float = 50.0,
    q_min: float = 30.0,
    timeout: float = 30.0,
) -> dict[str, object]:
    """Query NASA/JPL SBDB API for TNOs with a > a_min and q > q_min."""
    cdata = json.dumps({"AND": [f"a|GT|{a_min}", f"q|GT|{q_min}"]})
    params = urllib.parse.urlencode(
        {
            "sb-class": "TNO",
            "sb-cdata": cdata,
            "fields": ",".join(SBDB_FIELDS),
        }
    )
    url = f"{SBDB_ENDPOINT}?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "planet9-research/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    payload["_provenance"] = {
        "source": "NASA/JPL Small-Body Database Query API",
        "url": url,
        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
        "a_min_au": a_min,
        "q_min_au": q_min,
        "frame": "Heliocentric J2000 ecliptic osculating elements",
    }
    return payload


def save_catalog_payload(payload: dict[str, object], path: Path = DEFAULT_DATA_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def parse_catalog_payload(payload: dict[str, object]) -> tuple[list[TNOObject], dict[str, object]]:
    fields = list(payload["fields"])  # type: ignore[index]
    idx = {name: i for i, name in enumerate(fields)}
    objects: list[TNOObject] = []
    for row in payload["data"]:  # type: ignore[index]
        a = _to_float(row[idx["a"]])
        e = _to_float(row[idx["e"]])
        inc = _to_float(row[idx["i"]])
        q = _to_float(row[idx["q"]])
        ad = _to_float(row[idx["ad"]])
        om = _to_float(row[idx["om"]])
        w = _to_float(row[idx["w"]])
        ma = _to_float(row[idx["ma"]])
        epoch_jd = _to_float(row[idx["epoch"]])
        if None in (a, e, inc, q, om, w, ma, epoch_jd):
            continue
        assert a is not None and e is not None and inc is not None and q is not None
        assert om is not None and w is not None and ma is not None and epoch_jd is not None
        if ad is None:
            ad = a * (1.0 + e)
        objects.append(
            TNOObject(
                pdes=str(row[idx["pdes"]]).strip(),
                full_name=str(row[idx["full_name"]]).strip(),
                a=a,
                e=e,
                i=inc,
                q=q,
                ad=ad,
                om=om % 360.0,
                w=w % 360.0,
                ma=ma % 360.0,
                epoch_jd=epoch_jd,
                H=_to_float(row[idx["H"]]),
                data_arc_days=_to_int(row[idx["data_arc"]]),
                n_obs_used=_to_int(row[idx["n_obs_used"]]),
                condition_code=_to_int(row[idx["condition_code"]]),
                first_obs=str(row[idx["first_obs"]]) if row[idx["first_obs"]] else None,
                last_obs=str(row[idx["last_obs"]]) if row[idx["last_obs"]] else None,
                orbit_class=str(row[idx["class"]]).strip(),
            )
        )
    provenance = dict(payload.get("_provenance", {}))  # type: ignore[arg-type]
    return objects, provenance


def load_catalog(
    path: Path = DEFAULT_DATA_PATH,
    refresh: bool = False,
) -> tuple[list[TNOObject], dict[str, object]]:
    """Load cached JPL SBDB distant TNO catalog, fetching live if missing or refresh=True."""
    if refresh or not path.exists():
        payload = fetch_jpl_sbdb(a_min=50.0, q_min=30.0)
        save_catalog_payload(payload, path)
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
    return parse_catalog_payload(payload)


def filter_sample(
    objects: Iterable[TNOObject],
    *,
    a_min: float = 150.0,
    a_max: float | None = None,
    q_min: float = 30.0,
    i_max: float | None = None,
    max_condition_code: int | None = None,
    min_arc_days: int | None = None,
) -> list[TNOObject]:
    """Apply explicit dynamical and orbit-quality cuts."""
    out: list[TNOObject] = []
    for obj in objects:
        if obj.a <= a_min:
            continue
        if a_max is not None and obj.a > a_max:
            continue
        if obj.q <= q_min:
            continue
        if i_max is not None and obj.i > i_max:
            continue
        if max_condition_code is not None:
            if obj.condition_code is None or obj.condition_code > max_condition_code:
                continue
        if min_arc_days is not None:
            if obj.data_arc_days is None or obj.data_arc_days < min_arc_days:
                continue
        out.append(obj)
    return out


if __name__ == "__main__":
    objs, prov = load_catalog(refresh=True)
    print(f"Saved {len(objs)} distant TNOs to {DEFAULT_DATA_PATH}")
    print(f"Retrieved UTC: {prov.get('retrieved_utc')}")
    for label, kwargs in [
        ("broad eTNO (a>150, q>30)", dict(a_min=150, q_min=30)),
        ("canonical eTNO (a>250, q>30)", dict(a_min=250, q_min=30)),
        ("detached eTNO (a>250, q>40)", dict(a_min=250, q_min=40)),
        ("well-determined detached (a>250, q>40, cc<=5)", dict(a_min=250, q_min=40, max_condition_code=5)),
        ("sednoids (a>150, q>50)", dict(a_min=150, q_min=50)),
    ]:
        sub = filter_sample(objs, **kwargs)
        print(f"  {label}: n={len(sub)}")
