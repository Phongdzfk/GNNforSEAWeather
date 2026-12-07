"""Published AI forecasts from NOAA's AI Weather Prediction archive (AIWP, s3://noaa-oar-mlwp-data) as extra
benchmarks: GraphCast (operational, Google DeepMind), Pangu-Weather (Huawei), FourCastNet v2-small (NVIDIA) and
Aurora (Microsoft, 2025).

NOAA runs the models twice a day (00 and 12 UTC) from the IFS analysis (directories `*_IFS`) and from the
GFS analysis, out to 240 h in 6-hour steps, on the 0.25° global grid, and stores one NetCDF file per run:
`<MODEL>_v<NNN>_IFS/<YYYY>/<mmdd>/<MODEL>_v<NNN>_IFS_<YYYYmmddhh>_f000_f240_06.nc`. We use the IFS-initialised
runs, the same starting point as the ECMWF benchmarks. Only the 00/12 UTC test starts have a run.

Two halves:

1. Kaggle notebook 08_aiwp_download opens each needed file lazily on S3 (anonymous), crops the domain and the
   first 12 steps, maps the variables to our channel names and writes one `<init>.npz` per start (`pack_aiwp`).
2. `CachedForecast` reads those files during `wfsea evaluate` (eval.external=[aiwp_graphcast, aiwp_pangu,
   aiwp_fourcastnet, aiwp_aurora]) and interpolates them bilinearly onto our grid, so they are scored by the same runner, on
   the same starts and against the same ERA5 truth as our models and AIFS. Missing starts are skipped.

Variable names in the files are matched from a list of candidates and unit conventions are checked by value
(geopotential vs geopotential height, Pa vs hPa levels, precipitation in m vs mm), so small differences between
model versions do not need code changes; `describe()` prints what was found.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

BUCKET = "noaa-oar-mlwp-data"
MODELS = {"aiwp_graphcast": "GRAP", "aiwp_pangu": "PANG", "aiwp_fourcastnet": "FOUR", "aiwp_aurora": "AURO"}
LABELS = {"aiwp_graphcast": "GraphCast", "aiwp_pangu": "Pangu-Weather", "aiwp_fourcastnet": "FourCastNet v2-small",
          "aiwp_aurora": "Aurora"}
G = 9.80665
# our variable → candidate names in AIWP files (first match wins)
CANDS = {"t2m": ("t2", "t2m", "2t", "tmp2m", "2m_temperature"),
         "u10": ("u10", "10u", "ugrd10m", "10m_u_component_of_wind"),
         "v10": ("v10", "10v", "vgrd10m", "10m_v_component_of_wind"),
         "msl": ("msl", "mslp", "prmsl", "mean_sea_level_pressure"),
         "tp": ("apcp", "tp", "tp06", "tp6", "total_precipitation_6hr", "total_precipitation"),
         "z": ("z", "geopotential", "gh"),
         "t": ("t", "temperature"),
         "q": ("q", "specific_humidity"),
         "u": ("u", "u_component_of_wind"),
         "v": ("v", "v_component_of_wind")}
_DIMS = {"lat": ("latitude", "lat"), "lon": ("longitude", "lon"),
         "level": ("level", "isobaricInhPa", "plev", "pressure_level", "lev"),
         "time": ("time", "step", "lead_time", "valid_time", "forecast_hour", "prediction_timedelta")}


def _split(name: str):
    """'z500' → ('z', 500); 't2m' → ('t2m', None)."""
    if name in ("t2m", "d2m", "u10", "v10", "msl", "tp"):
        return name, None
    i = next(k for k, ch in enumerate(name) if ch.isdigit())
    return name[:i], int(name[i:])


def _dim(da, kind):
    return next((d for d in _DIMS[kind] if d in da.dims), None)


def find_file(fs, model_code: str, init) -> str | None:
    """S3 key of the IFS-initialised run of `model_code` (GRAP/PANG/FOUR) at `init`, highest version; None if
    the run is not in the archive."""
    import pandas as pd
    t = pd.Timestamp(init)
    pat = f"{BUCKET}/{model_code}_v*_IFS/{t:%Y}/{t:%m%d}/{model_code}_v*_IFS_{t:%Y%m%d%H}_*.nc"
    hits = sorted(fs.glob(pat))
    return hits[-1] if hits else None


def describe(ds) -> str:
    """Variables found for each of our variables, dims and units (printed by the notebook for the first file)."""
    lines = [f"dims: {dict(ds.sizes)}"]
    for ours, cands in CANDS.items():
        v = next((c for c in cands if c in ds.data_vars), None)
        if v is None:
            lines.append(f"  {ours:4s} → (missing)")
            continue
        da = ds[v]
        lines.append(f"  {ours:4s} → {v} {tuple(da.dims)} units={da.attrs.get('units', '?')}")
    return "\n".join(lines)


def pack_aiwp(ds, channel_names, n_steps: int = 12, box=(-12.0, 30.0, 91.0, 143.0)) -> dict:
    """Domain crop of one AIWP run as arrays (n_steps, C, H, W) in our channel order and ERA5 units, leads
    +6 h … +6·n_steps h. NaN for channels the model does not provide (e.g. q for FourCastNet, d2m for all)."""
    la0, la1, lo0, lo1 = box
    any_var = next(iter(ds.data_vars.values()))
    lat_d, lon_d = _dim(any_var, "lat"), _dim(any_var, "lon")
    ds = ds.sortby(lat_d).sortby(lon_d).sel({lat_d: slice(la0, la1), lon_d: slice(lo0, lo1)})
    lat, lon = ds[lat_d].values, ds[lon_d].values
    out = np.full((n_steps, len(channel_names), len(lat), len(lon)), np.nan, np.float32)
    for c, name in enumerate(channel_names):
        var, lev = _split(name)
        src = next((v for v in CANDS.get(var, ()) if v in ds.data_vars), None)
        if src is None:
            continue
        da = ds[src]
        ld = _dim(da, "level")
        if lev is not None:
            if ld is None:
                continue
            levels = np.asarray(da[ld].values, float)
            if levels.max() > 2000:                                   # levels in Pa
                levels = levels / 100.0
            hit = np.where(np.isclose(levels, lev))[0]
            if not len(hit):
                continue
            da = da.isel({ld: int(hit[0])})
        elif ld is not None:
            continue                                                  # a 3-D field where a surface one is meant
        td = _dim(da, "time")
        if td is not None:
            n_t = da.sizes[td]
            first = 1 if n_t > n_steps else 0                         # files start at f000 (the analysis)
            da = da.isel({td: slice(first, first + n_steps)})
        for extra in [d for d in da.dims if d not in (td, lat_d, lon_d)]:
            da = da.isel({extra: 0})                                  # e.g. a length-1 init-time dimension
        a = np.asarray(da.transpose(*[d for d in (td, lat_d, lon_d) if d is not None]).values, np.float32)
        if a.ndim == 2:
            a = a[None]
        k = min(len(a), n_steps)
        if var == "z":                                                # height (m) or geopotential (m² s⁻²)?
            h_std = 44330.8 * (1 - (lev / 1013.25) ** 0.190263)       # standard-atmosphere height of the level
            if src == "gh" or abs(np.nanmedian(a)) < 3 * max(h_std, 100.0):
                a = a * G
        if var == "msl" and np.nanmedian(a) < 2000:
            a = a * 100.0                                             # hPa → Pa
        if var == "tp":                                               # 6-hour accumulation, m in ERA5
            units = str(da.attrs.get("units", "")).replace("**", "").replace("^", "").strip()
            a = np.where(np.abs(a) > 1e5, np.nan, a)                  # undecoded fill values
            if units in ("mm", "kg m-2", "kg/m2", "kg m-2 s-1") or (units != "m" and np.nanmax(a) > 1.0):
                a = a / 1000.0
            a = np.clip(a, 0.0, None)
        out[:k, c] = a[:k]
    return {"lat": lat.astype(np.float32), "lon": lon.astype(np.float32), "channels": np.array(channel_names),
            "member0": out, "n_members": np.int32(1)}


# ── reading the forecasts back for `wfsea evaluate` ────────────────────────────────────────────────────────
def _bilinear_weights(src: np.ndarray, want: np.ndarray):
    """Indices and weights for 1-D linear interpolation on an ascending regular axis."""
    order = np.argsort(src)
    s = src[order]
    j = np.clip(np.searchsorted(s, want) - 1, 0, len(s) - 2)
    w = (want - s[j]) / (s[j + 1] - s[j])
    return order[j], order[j + 1], np.clip(w, 0.0, 1.0)


class CachedForecast:
    """Callable (init_time, n_steps) → (n_steps, G, C) physical forecast on our grid, read from `<init>.npz`
    files (notebook 08); None if a start has no file."""

    def __init__(self, lats, lons, channel_names, cache_dir, kind: str = "member0"):
        self.lats, self.lons = np.asarray(lats, float), np.asarray(lons, float)
        self.channels, self.kind = list(channel_names), kind
        self.dir = Path(cache_dir)
        self._w = None

    @staticmethod
    def key(init_time) -> str:
        return str(np.datetime64(init_time, "h")).replace("-", "").replace("T", "")      # e.g. 2026072300

    def __call__(self, init_time, n_steps: int):
        f = self.dir / f"{self.key(init_time)}.npz"
        if not f.exists():
            return None
        z = np.load(f, allow_pickle=False)
        src = z[self.kind]                                            # (S, C', h, w)
        if src.shape[0] < n_steps:
            return None
        if self._w is None:
            self._w = (_bilinear_weights(z["lat"].astype(float), self.lats),
                       _bilinear_weights(z["lon"].astype(float), self.lons))
        (a0, a1, wa), (o0, o1, wo) = self._w
        their = [str(c) for c in z["channels"]]
        out = np.full((n_steps, len(self.lats) * len(self.lons), len(self.channels)), np.nan, np.float32)
        for c, name in enumerate(self.channels):
            if name not in their:
                continue
            f2 = src[:n_steps, their.index(name)]                     # (S, h, w)
            top = f2[:, a0][:, :, o0] * (1 - wo) + f2[:, a0][:, :, o1] * wo
            bot = f2[:, a1][:, :, o0] * (1 - wo) + f2[:, a1][:, :, o1] * wo
            g = top * (1 - wa)[None, :, None] + bot * wa[None, :, None]
            out[:, :, c] = g.reshape(n_steps, -1)
        return out
