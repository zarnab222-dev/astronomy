"""Columnar single-epoch detection and exposure tables.

Shared contract between archive harvesters (which produce them), linkers (which consume
them), and known-object controls (which label them). One row per detection / exposure.

Conventions every producer must honour:
  * ``ra_deg`` / ``dec_deg`` are ICRS degrees at the detection epoch.
  * ``mjd`` is the UTC MJD of the exposure *midpoint* (convert if the archive reports start).
  * ``mag`` is AB; ``nan`` when the archive gives no usable flux.
  * ``exposure_id`` joins ``DetectionTable`` to ``ExposureTable``; "" when unknown.
  * ``extra`` holds survey-specific per-row columns (quality flags, truth labels, ...).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

_DET_COLUMNS = ("det_id", "ra_deg", "dec_deg", "mjd", "mag", "mag_err", "band", "exposure_id")
_EXP_COLUMNS = ("exposure_id", "mjd", "ra_deg", "dec_deg", "fov_radius_deg", "band", "maglim")
_STR_COLUMNS = {"det_id", "band", "exposure_id"}
_EXTRA_PREFIX = "extra__"


def _as_column(name: str, values: object) -> np.ndarray:
    arr = np.asarray(values)
    if name in _STR_COLUMNS:
        return arr.astype(str)
    return arr.astype(np.float64)


class _Table:
    _columns: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        n = None
        for name in self._columns:
            col = _as_column(name, getattr(self, name))
            if col.ndim != 1:
                raise ValueError(f"{name} must be 1-D, got shape {col.shape}")
            if n is None:
                n = len(col)
            elif len(col) != n:
                raise ValueError(f"{name} has {len(col)} rows, expected {n}")
            setattr(self, name, col)
        extra = {k: np.asarray(v) for k, v in dict(self.extra).items()}
        for k, v in extra.items():
            if len(v) != n:
                raise ValueError(f"extra[{k!r}] has {len(v)} rows, expected {n}")
        self.extra = extra

    def __len__(self) -> int:
        return len(getattr(self, self._columns[0]))

    def select(self, index: np.ndarray | Sequence[int] | Sequence[bool]):
        """Row subset by boolean mask or integer index; returns a new table."""
        idx = np.asarray(index)
        cols = {name: getattr(self, name)[idx] for name in self._columns}
        extra = {k: v[idx] for k, v in self.extra.items()}
        return type(self)(**cols, survey=self.survey, extra=extra)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {name: getattr(self, name) for name in self._columns}
        payload.update({_EXTRA_PREFIX + k: v for k, v in self.extra.items()})
        payload["survey"] = np.asarray(self.survey)
        np.savez_compressed(path, **payload)
        return path

    @classmethod
    def load(cls, path: str | Path):
        with np.load(Path(path), allow_pickle=False) as z:
            cols = {name: z[name] for name in cls._columns}
            extra = {k[len(_EXTRA_PREFIX):]: z[k] for k in z.files if k.startswith(_EXTRA_PREFIX)}
            survey = str(z["survey"])
        return cls(**cols, survey=survey, extra=extra)

    @classmethod
    def concat(cls, tables: Sequence["_Table"]):
        """Row-wise concatenation. Extra columns must match across inputs; survey labels are joined."""
        if not tables:
            raise ValueError("concat needs at least one table")
        keys = set(tables[0].extra)
        for t in tables[1:]:
            if set(t.extra) != keys:
                raise ValueError(f"extra columns differ: {sorted(keys)} vs {sorted(t.extra)}")
        cols = {name: np.concatenate([getattr(t, name) for t in tables]) for name in cls._columns}
        extra = {k: np.concatenate([t.extra[k] for t in tables]) for k in keys}
        surveys = list(dict.fromkeys(t.survey for t in tables))
        return cls(**cols, survey="+".join(surveys), extra=extra)


@dataclass
class DetectionTable(_Table):
    det_id: np.ndarray
    ra_deg: np.ndarray
    dec_deg: np.ndarray
    mjd: np.ndarray
    mag: np.ndarray
    mag_err: np.ndarray
    band: np.ndarray
    exposure_id: np.ndarray
    survey: str = ""
    extra: Mapping[str, np.ndarray] = field(default_factory=dict)

    _columns = _DET_COLUMNS


@dataclass
class ExposureTable(_Table):
    """One row per exposure. ``maglim`` is the 5-sigma point-source AB limit (nan if unknown);
    ``fov_radius_deg`` is a circle that contains the footprint."""

    exposure_id: np.ndarray
    mjd: np.ndarray
    ra_deg: np.ndarray
    dec_deg: np.ndarray
    fov_radius_deg: np.ndarray
    band: np.ndarray
    maglim: np.ndarray
    survey: str = ""
    extra: Mapping[str, np.ndarray] = field(default_factory=dict)

    _columns = _EXP_COLUMNS
