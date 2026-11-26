"""ECMWF Open Data (AIFS Single, 0.25°) as a REAL boundary source for the regional model.

Why: v4* is trained with the true ERA5 state in a 2° boundary band (Section 3.7 of the thesis). ERA5 of the
future does not exist when forecasting, so v4*+ERA5 is only an upper bound. An operational regional model
takes its lateral boundaries from a global forecast; here that forecast is ECMWF's AIFS Single, which is
published every 6 h with all 7 of our pressure levels and all 5 upper-air variables (z via gh, t, q, u, v).

Source: ECMWF Open Data replicated on AWS (bucket `ecmwf-forecasts`, AIFS Single since Feb 2025; Google
Cloud mirror as fallback), read with merged HTTP range requests (`HttpOpenData`) and decoded with `eccodes`
(pip install eccodes). Kaggle: needs Internet ON. Each init is downloaded once (only the needed global
fields), cropped to our grid and cached as float32 .npy (~63 MB), then the GRIB is deleted.

Conversions to our channels: gh (m) × g → z (m² s⁻²); tp is accumulated from step 0 (AIFS: kg m⁻² = mm → m)
→ 6-h total = tp(step) − tp(step − 6 h); everything else is already in our units (K, kg/kg, m/s, Pa).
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
                        units = str(eccodes.codes_get(gid, "units")).replace(" ", "")
                        if units in ("kgm**-2", "kgm-2", "mm"):     # AIFS gives kg m⁻² (= mm); ERA5 uses m
                            vals = vals / 1000.0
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


MIRRORS = {"aws": "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com",
           "google": "https://storage.googleapis.com/ecmwf-open-data"}


def merge_ranges(entries, max_gap=8 * 2**20):
    """[(offset, length)] → fewer (start, end) byte spans; fields closer than `max_gap` are fetched together
    (the bytes between them are whole GRIB messages that the decoder simply skips)."""
    spans = []
    for off, ln in sorted(entries):
        if spans and off - spans[-1][1] <= max_gap:
            spans[-1][1] = max(spans[-1][1], off + ln)
        else:
            spans.append([off, off + ln])
    return [tuple(x) for x in spans]


class HttpOpenData:
    """Minimal ECMWF Open Data reader: one index request + a few merged range requests per forecast step.
    The official client sends one range request per field (~500 per init), which makes S3 answer
    503 SlowDown; merging keeps it to a handful. Retries back off exponentially on 5xx / connection errors."""

    def __init__(self, base_url: str, model="aifs-single", resol="0p25", stream="oper", session=None,
                 max_tries=6, backoff=2.0):
        import requests
        self.base, self.model, self.resol, self.stream = base_url.rstrip("/"), model, resol, stream
        self.http = session or requests.Session()
        self.max_tries, self.backoff = max_tries, backoff

    def url(self, date, hour, step, ext):
        d = f"{date}{hour:02d}0000"
        return f"{self.base}/{date}/{hour:02d}z/{self.model}/{self.resol}/{self.stream}/{d}-{step}h-{self.stream}-fc.{ext}"

    def _get(self, url, headers=None):
        last = None
        for k in range(self.max_tries):
            try:
                r = self.http.get(url, headers=headers or {}, timeout=120)
                if r.status_code in (200, 206):
                    return r.content
                if r.status_code in (403, 404):
                    raise FileNotFoundError(f"{r.status_code} {url}")
                last = f"HTTP {r.status_code}"
            except FileNotFoundError:
                raise
            except Exception as e:                                # connection reset, timeout
                last = f"{type(e).__name__}: {e}"
            time.sleep(min(self.backoff * 2 ** k, 60))
        raise ConnectionError(f"{url}: {last}")

    def retrieve(self, date, time, step, stream, type, target, levtype, param, levelist=None):
        import json
        want_lev = {str(int(l)) for l in (levelist or [])}
        with open(target, "wb") as out:
            for s in step:
                lines = self._get(self.url(date, int(time), s, "index")).decode().splitlines()
                entries = []
                for ln in lines:
                    if not ln.strip():
                        continue
                    e = json.loads(ln)
                    if e.get("levtype") != levtype or e.get("param") not in param:
                        continue
                    if levtype == "pl" and str(e.get("levelist")) not in want_lev:
                        continue
                    entries.append((int(e["_offset"]), int(e["_length"])))
                if not entries:
                    raise FileNotFoundError(f"no requested fields in index of step {s}")
                for a, b in merge_ranges(entries):
                    out.write(self._get(self.url(date, int(time), s, "grib2"), {"Range": f"bytes={a}-{b - 1}"}))


class AifsOpenData:
    """Callable like ExternalForecast: (init_time, n_steps) → (n_steps, G, C) physical, NaN where missing;
    None if the init could not be fetched. Cached per init as float32 .npy in `cache_dir`
    (float16 overflows for msl and high-level geopotential)."""

    name = "aifs_open"

    def __init__(self, lats, lons, channels, cache_dir, step_hours: int = 6, model: str = "aifs-single",
                 sources=("aws", "google"), retries: int = 2, client=None):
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
        for src in self.sources:
            if src not in self._clients:
                self._clients[src] = HttpOpenData(MIRRORS[src], model=self.model)
            yield src, self._clients[src]

    def path(self, init_time, n_steps) -> Path:
        return self.cache_dir / f"{str(np.datetime64(init_time, 'h')).replace(':', '')}_{n_steps}_v2.npy"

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
                        except FileNotFoundError as e:             # not on this mirror: try the next one
                            errors.append(f"{src}: {str(e)[:150]}")
                            break
                        except Exception as e:                     # network error after the backoff
                            errors.append(f"{src}: {type(e).__name__}: {str(e)[:150]}")
                            time.sleep(5 * (attempt + 1))
                    if ok:
                        break
                if not ok:
                    print(f"[aifs_open] {date} {hour:02d}z {kind}: failed on all mirrors: {errors}", flush=True)
                    return None
                files.append(f)
            arr = decode_grib(files, self.lats, self.lons, self.channels, steps)
        np.save(p, arr.astype(np.float32))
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
