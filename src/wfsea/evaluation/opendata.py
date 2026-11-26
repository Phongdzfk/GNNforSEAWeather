"""ECMWF Open Data (AIFS Single, 0.25°) as a REAL boundary source for the regional model.

Why: v4* is trained with the true ERA5 state in a 2° boundary band (Section 3.7 of the thesis). ERA5 of the
future does not exist when forecasting, so v4*+ERA5 is only an upper bound. An operational regional model
takes its lateral boundaries from a global forecast; here that forecast is ECMWF's AIFS Single, which is
published every 6 h with all 7 of our pressure levels and all 5 upper-air variables (z via gh, t, q, u, v).

Source: ECMWF Open Data replicated on AWS (bucket `ecmwf-forecasts`, AIFS Single since Feb 2025), read with
the official client `ecmwf-opendata` and decoded with `eccodes` (pip install ecmwf-opendata eccodes).
Kaggle: needs Internet ON. Each init is downloaded once (global GRIB, ~0.5 GB), cropped to our grid and
cached as float16 .npy (~32 MB), then the GRIB is deleted.

Conversions to our channels: gh (m) × g → z (m² s⁻²); tp is accumulated from step 0 (m) → 6-h total =
tp(step) − tp(step − 6 h); everything else is already in our units (K, kg/kg, m/s, Pa).
"""
from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path

import numpy as np

from wfsea.constants import channel_name

G0 = 9.80665
PL_PARAMS = {"z": "gh", "t": "t", "q": "q", "u": "u", "v": "v"}          # our var → their shortName
SFC_PARAMS = {"t2m": "2t", "d2m": "2d", "u10": "10u", "v10": "10v", "msl": "msl", "tp": "tp"}
# eccodes may report surface fields under these shortNames
SHORTNAME_ALIASES = {"2t": ("2t", "t2m"), "2d": ("2d", "d2m"), "10u": ("10u", "u10"), "10v": ("10v", "v10"),
                     "msl": ("msl",), "tp": ("tp",), "gh": ("gh",), "t": ("t",), "q": ("q",), "u": ("u",),
                     "v": ("v",)}


def _grid_coords(gid):
    """Latitudes/longitudes of a regular_ll GRIB message (any scanning direction, any lon convention)."""
    import eccodes
    ni, nj = eccodes.codes_get(gid, "Ni"), eccodes.codes_get(gid, "Nj")
    la0 = eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees")
    la1 = eccodes.codes_get(gid, "latitudeOfLastGridPointInDegrees")
    lo0 = eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees")
    lo1 = eccodes.codes_get(gid, "longitudeOfLastGridPointInDegrees")
    lats = np.linspace(la0, la1, nj)
    if lo1 < lo0:
        lo1 += 360.0
    lons = np.linspace(lo0, lo1, ni)
    return lats, lons, nj, ni


def _index(src: np.ndarray, want: np.ndarray, what: str, periodic=False) -> np.ndarray:
    if periodic:
        src = (src + 180.0) % 360.0 - 180.0
        want = (want + 180.0) % 360.0 - 180.0
    idx = np.abs(src[None, :] - want[:, None]).argmin(1)
    err = np.abs(src[idx] - want).max()
    if err > 1e-3:
        raise ValueError(f"{what}: our grid is not on the source grid (max offset {err:.4f}°)")
    return idx


def decode_grib(path, lats, lons, channels, steps_h) -> np.ndarray:
    """GRIB file(s) → (n_steps, G, C) physical array on our grid; NaN where a field is missing.
    tp in the file is accumulated from step 0; it is differenced to 6-h totals here."""
    import eccodes
    names = [channel_name(v, l) for v, l in channels]
    col = {n: i for i, n in enumerate(names)}
    want = {}                                    # (shortName, level|None) → channel index
    for (v, l), n in zip(channels, names):
        if l is not None and v in PL_PARAMS:
            want[(PL_PARAMS[v], int(l))] = col[n]
        elif l is None and v in SFC_PARAMS:
            want[(SFC_PARAMS[v], None)] = col[n]
    alias = {a: k for k, al in SHORTNAME_ALIASES.items() for a in al}
    H, W = len(lats), len(lons)
    step_pos = {int(s): k for k, s in enumerate(steps_h)}
    out = np.full((len(steps_h), H * W, len(names)), np.nan, np.float32)
    tp_acc = {}                                   # step → accumulated tp field
    ilat = ilon = None
    paths = path if isinstance(path, (list, tuple)) else [path]
    for p in paths:
        with open(p, "rb") as fh:
            while True:
                gid = eccodes.codes_grib_new_from_file(fh)
                if gid is None:
                    break
                try:
                    sn = alias.get(eccodes.codes_get(gid, "shortName"), eccodes.codes_get(gid, "shortName"))
                    lt = eccodes.codes_get(gid, "typeOfLevel")
                    lev = int(eccodes.codes_get(gid, "level")) if lt == "isobaricInhPa" else None
                    step = int(eccodes.codes_get(gid, "endStep"))
                    key = (sn, lev)
                    if key not in want or (step not in step_pos and not (sn == "tp" and step + 6 in step_pos)):
                        continue
                    if ilat is None:
                        glat, glon, nj, ni = _grid_coords(gid)
                        ilat = _index(glat, np.asarray(lats, float), "latitude")
                        ilon = _index(glon, np.asarray(lons, float), "longitude", periodic=True)
                    vals = eccodes.codes_get_values(gid).reshape(nj, ni)[np.ix_(ilat, ilon)].astype(np.float64)
                    miss = eccodes.codes_get(gid, "missingValue")
                    vals[vals == miss] = np.nan
                    if sn == "tp":
                        tp_acc[step] = vals.ravel()
                        continue
                    if sn == "gh":
                        vals = vals * G0
                    out[step_pos[step], :, want[key]] = vals.ravel()
                finally:
                    eccodes.codes_release(gid)
    if ("tp", None) in want:
        c = want[("tp", None)]
        for s, k in step_pos.items():
            if s in tp_acc and (s - 6 == 0 or s - 6 in tp_acc):
                prev = tp_acc.get(s - 6, 0.0)
                out[k, :, c] = np.clip(tp_acc[s] - prev, 0, None)
    return out


class AifsOpenData:
    """Callable like ExternalForecast: (init_time, n_steps) → (n_steps, G, C) physical, NaN where missing;
    None if the init could not be fetched. Cached per init as float16 .npy in `cache_dir`."""

    name = "aifs_open"

    # Mirrors of ECMWF Open Data, tried in this order. The client's own default is 500 retries 120 s apart
    # (hours of waiting on a 503); here each mirror gets a few quick retries before the next one is tried.
    SOURCES = ("aws", "azure", "google")

    def __init__(self, lats, lons, channels, cache_dir, step_hours: int = 6, model: str = "aifs-single",
                 sources=SOURCES, retries: int = 2, client=None):
        self.lats, self.lons = np.asarray(lats, float), np.asarray(lons, float)
        self.channels = [tuple(c) for c in channels]
        self.cache_dir = Path(cache_dir); self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.step, self.model, self.retries = int(step_hours), model, retries
        self.sources = tuple(sources)
        self._client = client
        self._clients = {}

    @property
    def client(self):
        """Injected client (tests) or None."""
        return self._client

    def clients(self):
        if self.client is not None:
            yield "injected", self.client
            return
        from ecmwf.opendata import Client
        for src in self.sources:
            if src not in self._clients:
                self._clients[src] = Client(source=src, model=self.model, resol="0p25",
                                            maximum_retries=3, retry_after=10)
            yield src, self._clients[src]

    def path(self, init_time, n_steps) -> Path:
        return self.cache_dir / f"{str(np.datetime64(init_time, 'h')).replace(':', '')}_{n_steps}.npy"

    def fetch(self, init_time, n_steps: int) -> Path | None:
        p = self.path(init_time, n_steps)
        if p.exists():
            return p
        t = np.datetime64(init_time, "h")
        date, hour = str(t)[:10].replace("-", ""), int(str(t)[11:13])
        steps = [(k + 1) * self.step for k in range(n_steps)]
        levels = sorted({int(l) for v, l in self.channels if l is not None})
        pl = sorted({PL_PARAMS[v] for v, l in self.channels if l is not None and v in PL_PARAMS})
        sfc = sorted({SFC_PARAMS[v] for v, l in self.channels if l is None and v in SFC_PARAMS})
        with tempfile.TemporaryDirectory(dir=os.environ.get("WFSEA_TMP")) as td:
            files = []
            for kind, extra in (("pl", dict(levtype="pl", levelist=levels, param=pl)),
                                ("sfc", dict(levtype="sfc", param=sfc))):
                f = Path(td) / f"{kind}.grib2"
                ok, errors = False, []
                for src, client in self.clients():
                    for attempt in range(self.retries):
                        try:
                            client.retrieve(date=date, time=hour, step=steps, stream="oper", type="fc",
                                            target=str(f), **extra)
                            ok = True
                            break
                        except Exception as e:                     # network error, 503, missing file
                            errors.append(f"{src}: {type(e).__name__}: {str(e)[:120]}")
                            time.sleep(3 * (attempt + 1))
                    if ok:
                        break
                if not ok:
                    print(f"[aifs_open] {date} {hour:02d}z {kind}: failed on all mirrors: {errors}", flush=True)
                    return None
                files.append(f)
            arr = decode_grib(files, self.lats, self.lons, self.channels, steps)
        np.save(p, arr.astype(np.float16))
        return p

    def __call__(self, init_time, n_steps: int) -> np.ndarray | None:
        p = self.fetch(init_time, n_steps)
        if p is None:
            return None
        return np.load(p).astype(np.float32)


def coverage(arr: np.ndarray, channels) -> dict:
    """Fraction of finite values per channel (sanity check printed by the notebook)."""
    names = [channel_name(v, l) for v, l in channels]
    return {n: float(np.isfinite(arr[..., i]).mean()) for i, n in enumerate(names)}
