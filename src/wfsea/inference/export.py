"""Produce a physical-unit forecast file (for API / dashboard / later the assistant). Owner: Hieu → Tung.

forecast_<init>.nc  dims (lead, lat, lon), coords valid_time(lead), with
  raw channels in SI units and derived, human-friendly fields:
  t2m_c (°C), rh2m (%), wind10_speed (m/s), wind10_dir (deg, meteorological),
  tp_mm (mm accumulated over the 6 hours ending at valid time), msl_hpa (hPa).

NOTE (precipitation): the data pipeline sums ERA5 hourly `tp` over the preceding 6 hours
(download.gcs_single_download, raw_index), and the model forecasts that 6-hour total.
Report it as "mm in the 6 hours before <valid_time>", never as mm/h.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import xarray as xr

from wfsea.constants import TIME_STEP_HOURS, channel_name


def derived_fields(raw: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = {}
    if "t2m" in raw:
        out["t2m_c"] = raw["t2m"] - 273.15
    if "t2m" in raw and "d2m" in raw:
        # Magnus formula
        t, td = raw["t2m"] - 273.15, raw["d2m"] - 273.15
        es = 6.112 * np.exp(17.62 * t / (243.12 + t)); e = 6.112 * np.exp(17.62 * td / (243.12 + td))
        out["rh2m"] = np.clip(100 * e / es, 0, 100)
    if "u10" in raw and "v10" in raw:
        out["wind10_speed"] = np.hypot(raw["u10"], raw["v10"])
        out["wind10_dir"] = (np.degrees(np.arctan2(-raw["u10"], -raw["v10"])) + 360) % 360
    if "tp" in raw:
        out["tp_mm"] = np.clip(raw["tp"] * 1000.0, 0, None)
    if "msl" in raw:
        out["msl_hpa"] = raw["msl"] / 100.0
    return out


SURFACE_FIELDS = ("t2m_c", "rh2m", "wind10_speed", "wind10_dir", "u10", "v10", "tp_mm", "msl_hpa")


def forecast_to_dataset(fc_phys: np.ndarray, channels, lats, lons, init_time, model_name="graphcast_sea",
                        fields=None, truth_phys: np.ndarray | None = None, init_phys: np.ndarray | None = None,
                        static2d: dict[str, np.ndarray] | None = None) -> xr.Dataset:
    """fc_phys (L, G, C) physical units → xarray Dataset.

    fields     : names to keep (raw channel names or derived names); None = everything.
    truth_phys : optional (L, G, C) ERA5 at the same valid times → variables `era5_<name>` (archive starts only).
    init_phys  : optional (G, C) initial state → prepended as lead 0 (the analysis the forecast starts from).
    static2d   : optional {name: (G,)} time-independent fields (e.g. region class, elevation).
    """
    H, W = len(lats), len(lons)

    def to_fields(x):
        n = x.shape[0]
        raw = {channel_name(v, l): x[..., i].reshape(n, H, W) for i, (v, l) in enumerate(channels)}
        out = {**raw, **derived_fields(raw)}
        return {k: v for k, v in out.items() if fields is None or k in fields}

    if init_phys is not None:
        fc_phys = np.concatenate([init_phys[None], fc_phys])
        if truth_phys is not None:
            truth_phys = np.concatenate([init_phys[None], truth_phys])
    first = 0 if init_phys is not None else 1
    L = fc_phys.shape[0]
    lead_h = (np.arange(L) + first) * TIME_STEP_HOURS
    data = to_fields(fc_phys)
    if truth_phys is not None:
        data.update({f"era5_{k}": v for k, v in to_fields(truth_phys).items()})
    init = np.datetime64(init_time, "ns")
    vars_ = {k: (("lead", "lat", "lon"), v.astype(np.float32)) for k, v in data.items()}
    for k, v in (static2d or {}).items():
        vars_[k] = (("lat", "lon"), np.asarray(v).reshape(H, W))
    ds = xr.Dataset(vars_,
                    coords={"lead": lead_h, "lat": lats, "lon": lons,
                            "valid_time": ("lead", init + lead_h.astype("timedelta64[h]"))})
    ds.attrs.update({"init_time": str(init)[:16], "model": model_name, "lead_units": "hours",
                     "tp_note": "tp_mm = total precipitation accumulated over the 6 hours ending at valid_time",
                     "lead0_note": "lead 0 (if present) is the ERA5 initial state, not a forecast",
                     "truth_note": "era5_* = ERA5 reanalysis at the same valid time (verification only)"})
    return ds


def region_fields(cache, stats) -> dict[str, np.ndarray]:
    """Region class (0 sea, 1 plain, 2 mountain = top-quartile land elevation, as in the evaluation) and elevation."""
    from wfsea.evaluation.metrics import region_masks
    try:
        static_phys = {v: cache.static[:, i] * stats.std[v] + stats.mean[v]
                       for i, v in enumerate(cache.meta["static_vars"])}
    except (KeyError, AttributeError, TypeError):
        return {}
    m = region_masks(static_phys)
    out = {}
    if "land" in m:
        reg = np.zeros(cache.G, np.int8)
        reg[m.get("plain", m["land"])] = 1
        if "mountain" in m:
            reg[m["mountain"]] = 2
        out["region"] = reg
    if "geopotential_surf" in static_phys:
        out["elevation_m"] = (static_phys["geopotential_surf"] / 9.80665).astype(np.float32)
    return out


def export_forecast(model, cache, spec, stats, t0: int, n_steps: int, out_dir, tb_policy="persist", device="cpu",
                    bmask=None, fields=None, with_truth: bool = False, model_name="graphcast_sea",
                    boundary_source=None) -> Path | None:
    """boundary_source: for a boundary-forced model (bmask), a callable (init_time, n_steps) → physical forecast
    for the band (e.g. AIFS Open Data). Without it the band is forced with ERA5 of the future (upper bound only)."""
    from wfsea.evaluation.rollout import rollout      # torch only needed here, not for reading/writing files
    channels = cache.channels
    bsrc, forcing = None, "none"
    if bmask is not None and bmask.any():
        if boundary_source is not None:
            b = boundary_source(cache.times[t0], n_steps)
            if b is None:
                print(f"[export] {str(cache.times[t0])[:16]}: no boundary forecast, skipped", flush=True)
                return None
            bsrc, forcing = stats.norm(b, channels), f"{getattr(boundary_source, 'name', 'external')} forecast in the boundary band"
        else:
            forcing = "ERA5 of the valid time in the boundary band (upper bound, uses future data)"
    fc = stats.denorm(rollout(model, cache, spec, t0, n_steps, tb_policy, device, bmask, bsrc), channels)
    st = cache.mm["state"]
    init = stats.denorm(np.asarray(st[t0], np.float32), channels)
    truth = None
    if with_truth and t0 + n_steps < cache.T:
        truth = stats.denorm(np.stack([np.asarray(st[t0 + k], np.float32) for k in range(1, n_steps + 1)]), channels)
    ds = forecast_to_dataset(fc, channels, cache.lats, cache.lons, cache.times[t0], model_name, fields, truth, init,
                             static2d=region_fields(cache, stats))
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"forecast_{str(cache.times[t0])[:13].replace('-', '').replace('T', '_')}.nc"
    ds.attrs["region_note"] = "region: 0 sea, 1 plain, 2 mountain (top-quartile land elevation)"
    ds.attrs["boundary_forcing"] = forcing
    ds.attrs["satellite_policy"] = tb_policy
    enc = {k: {"zlib": True, "complevel": 4} for k in ds.data_vars}
    try:
        ds.to_netcdf(path, encoding=enc)
    except ValueError:          # backend without compression (scipy) → plain file
        ds.to_netcdf(path)
    return path
