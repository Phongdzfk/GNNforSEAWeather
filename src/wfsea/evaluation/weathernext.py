"""Google DeepMind WeatherNext 2 (open weights, Aug 2026) as an extra benchmark.

Two halves:

1. Kaggle notebook 08_weathernext_mini runs the open checkpoint `WeatherNextCyclones_Mini_<2024` (1°, trained on
   data up to 2023, so the 2026 test year is unseen) from **ERA5** initial states read from the public ARCO-ERA5
   Zarr store. Starting from ERA5, like our models, removes the initial-state advantage that the ECMWF
   comparison has (AIFS/IFS start from ECMWF's operational analysis). The helpers `arco_inputs_1deg` and
   `pack_forecast` used there live here so they can be tested without JAX.
   Output: one `<init>.npz` per start with the domain crop (1°, a 1° margin), 12 leads, our channel names,
   ensemble member 0 and the ensemble mean.

2. `WeatherNextCached` reads those files during `wfsea evaluate` (eval.external=[wn2_mini, wn2_mini_mean]) and
   interpolates them bilinearly onto our 0.25° grid, so they are scored by the same runner, on the same starts and
   against the same ERA5 truth as v3*, AIFS and IFS. On the region `grid1deg` (the grid points at whole degrees)
   the interpolation is exact, which gives a like-for-like comparison at the resolution of the Mini model.

Channels: WeatherNext provides all our 41 channels except d2m (left NaN). Units are ERA5 units in both
(K, m s⁻¹, Pa, m² s⁻², kg kg⁻¹, m of precipitation per 6 h), so no conversion is needed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

ARCO_URL = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
WN_LEVELS = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)
WN_ATMOS = ("temperature", "geopotential", "u_component_of_wind", "v_component_of_wind", "vertical_velocity",
            "specific_humidity")
WN_SURFACE = ("2m_temperature", "mean_sea_level_pressure", "10m_u_component_of_wind", "10m_v_component_of_wind",
              "sea_surface_temperature")
WN_STATIC = ("geopotential_at_surface", "land_sea_mask")
# our variable → WeatherNext variable
OUR2WN = {"t2m": "2m_temperature", "u10": "10m_u_component_of_wind", "v10": "10m_v_component_of_wind",
          "msl": "mean_sea_level_pressure", "tp": "total_precipitation_6hr",
          "z": "geopotential", "t": "temperature", "q": "specific_humidity",
          "u": "u_component_of_wind", "v": "v_component_of_wind"}
SOURCES = {"wn2_mini": "member0", "wn2_mini_mean": "mean"}


def _split(name: str):
    """'z500' → ('z', 500); 't2m' → ('t2m', None)."""
    if name in ("t2m", "d2m", "u10", "v10", "msl", "tp"):
        return name, None
    i = next(k for k, ch in enumerate(name) if ch.isdigit())
    return name[:i], int(name[i:])


# ── 1. inputs from ARCO-ERA5 and packing of the forecast (used in the Kaggle notebook) ──────────────────────
def arco_inputs_1deg(ds, times, levels=WN_LEVELS, workers: int = 8) -> dict[str, np.ndarray]:
    """ERA5 fields at the given times, subsampled to the 1° grid (lat −90…90 ascending, lon 0…359).
    Returns {var: array} with shape (T, L, 181, 360) for atmospheric and (T, 181, 360) for surface variables,
    and (181, 360) for the static fields. The 1° points are a subset of the 0.25° grid (every 4th point)."""
    from concurrent.futures import ThreadPoolExecutor

    lat = ds["latitude"].values
    lon = ds["longitude"].values
    ilat = np.array([int(np.argmin(np.abs(lat - x))) for x in np.arange(-90, 91)])
    ilon = np.array([int(np.argmin(np.abs(lon - x))) for x in np.arange(0, 360)])
    tsel = [np.datetime64(t, "ns") for t in times]
    lev = ds["level"].values if "level" in ds.coords else None

    def one(var, t):
        da = ds[var]
        if "time" in da.dims:
            da = da.sel(time=t)
        if "level" in da.dims:
            da = da.isel(level=[int(np.where(lev == L)[0][0]) for L in levels])
        a = np.asarray(da.values, np.float32)
        return a[..., ilat, :][..., ilon]

    jobs = [(v, t) for v in WN_ATMOS + WN_SURFACE for t in tsel] + [(v, tsel[-1]) for v in WN_STATIC]
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(lambda a: one(*a), jobs))
    out: dict[str, list] = {}
    for (v, _), a in zip(jobs, res):
        out.setdefault(v, []).append(a)
    return {v: (np.stack(a) if v not in WN_STATIC else a[0]) for v, a in out.items()}


def fill_template(template, fields: dict[str, np.ndarray], init_time, step_h: int = 6):
    """Copy of the WeatherNext example dataset (1°, 13 levels) with our ERA5 fields in the two input steps,
    NaN in every target step, and the `datetime` coordinate of our start. Dimension order follows the
    template, whatever it is. Template variables that we do not provide (targets only, such as precipitation
    and the cyclone fields) are all NaN, which the model's NaN cleaner expects for unknown targets."""
    ds = template.copy(deep=True)
    # time features of the example date must go: WeatherNext recomputes them from `datetime` only if missing
    ds = ds.drop_vars([v for v in ds.data_vars if v.startswith(("year_progress", "day_progress"))
                       or v.startswith("toa_incident_solar_radiation")])
    n_t = ds.sizes["time"]
    t0 = np.datetime64(init_time, "ns")
    dt = np.array([t0 + np.timedelta64((k - 1) * step_h, "h") for k in range(n_t)], dtype="datetime64[ns]")
    if "datetime" in ds.coords:
        dims = ds.coords["datetime"].dims
        ds = ds.assign_coords(datetime=(dims, dt.reshape([1] * (len(dims) - 1) + [n_t])))
    ia = np.round(ds["lat"].values).astype(int) + 90                   # our fields: lat −90…90, lon 0…359
    io = np.round(ds["lon"].values).astype(int) % 360
    il = [WN_LEVELS.index(int(x)) for x in ds["level"].values] if "level" in ds.coords else None
    for v in list(ds.data_vars):
        da = ds[v]
        if v not in fields:
            if "time" in da.dims:
                ds[v] = (da.dims, np.full(da.shape, np.nan, np.float32))
            continue
        src = fields[v]
        names = (() if v in WN_STATIC else ("time",)) + (("level",) if src.ndim - (0 if v in WN_STATIC else 1) == 3
                                                         else ()) + ("lat", "lon")
        if "level" in names:
            src = src[:, il]
        if "time" in names:
            src = src[:2]
        src = src[..., ia, :][..., io]
        keep = [d for d in da.dims if d != "batch"]
        order = [names.index(d) for d in keep if d in names]
        block = np.transpose(src, order)
        new = np.full(da.shape, np.nan, np.float32)
        idx = tuple(0 if d == "batch" else (slice(0, 2) if d == "time" and "time" in names else slice(None))
                    for d in da.dims)
        new[idx] = block
        ds[v] = (da.dims, new)
    return ds


def pack_forecast(pred, channel_names, n_steps: int = 12, box=(-12.0, 30.0, 91.0, 143.0)) -> dict:
    """Domain crop of a WeatherNext prediction (xarray, dims include sample/time/lat/lon[/level]) as arrays
    (n_steps, C, H, W) in our channel order: ensemble member 0 and ensemble mean. NaN for missing channels."""
    la0, la1, lo0, lo1 = box
    p = pred.isel(batch=0) if "batch" in pred.dims else pred
    p = p.sortby("lat").sortby("lon")
    p = p.sel(lat=slice(la0, la1), lon=slice(lo0, lo1))
    lat, lon = p["lat"].values, p["lon"].values
    m0 = np.full((n_steps, len(channel_names), len(lat), len(lon)), np.nan, np.float32)
    mean = m0.copy()
    for c, name in enumerate(channel_names):
        var, lev = _split(name)
        wn = OUR2WN.get(var)
        if wn is None or wn not in p:
            continue
        da = p[wn]
        if lev is not None:
            if "level" not in da.dims or lev not in da["level"].values:
                continue
            da = da.sel(level=lev)
        da = da.isel(time=slice(0, n_steps)).transpose("sample", "time", "lat", "lon")
        a = np.asarray(da.values, np.float32)
        m0[:, c], mean[:, c] = a[0], a.mean(0)
    return {"lat": lat.astype(np.float32), "lon": lon.astype(np.float32), "channels": np.array(channel_names),
            "member0": m0, "mean": mean, "n_members": np.int32(p.sizes.get("sample", 1))}


# ── 2. reading the forecasts back for `wfsea evaluate` ─────────────────────────────────────────────────────
def _bilinear_weights(src: np.ndarray, want: np.ndarray):
    """Indices and weights for 1-D linear interpolation on an ascending regular axis."""
    order = np.argsort(src)
    s = src[order]
    j = np.clip(np.searchsorted(s, want) - 1, 0, len(s) - 2)
    w = (want - s[j]) / (s[j + 1] - s[j])
    return order[j], order[j + 1], np.clip(w, 0.0, 1.0)


class WeatherNextCached:
    """Callable (init_time, n_steps) → (n_steps, G, C) physical forecast on our grid, read from the npz files of
    notebook 08; None if a start was not run. `kind`: 'member0' (one ensemble member, like a deterministic
    forecast) or 'mean' (ensemble mean, smoother and usually lower RMSE)."""

    def __init__(self, lats, lons, channel_names, cache_dir, kind: str = "member0"):
        self.lats, self.lons = np.asarray(lats, float), np.asarray(lons, float)
        self.channels, self.kind = list(channel_names), kind
        self.dir = Path(cache_dir)
        self._w = None

    @staticmethod
    def key(init_time) -> str:
        return str(np.datetime64(init_time, "h")).replace("-", "").replace("T", "")      # e.g. 2026072300

    def available(self, init_time) -> bool:
        return (self.dir / f"{self.key(init_time)}.npz").exists()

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


def grid1deg_mask(lats, lons) -> np.ndarray:
    """Grid points at whole degrees (the 1° grid of WeatherNext Mini), flattened like our state."""
    la = np.isclose(np.asarray(lats) % 1.0, 0.0)
    lo = np.isclose(np.asarray(lons) % 1.0, 0.0)
    return (la[:, None] & lo[None, :]).ravel()
