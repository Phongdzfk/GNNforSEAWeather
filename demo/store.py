"""Forecast store for the demo: reads forecast_<init>.nc files written by `wfsea export-forecast`.

Everything the API, the dashboard and the chatbot show comes from these files; nothing is invented.
Times in the files are UTC; the demo reports local time as UTC+7 (Vietnam, ICT).
"""
from __future__ import annotations

import json
import re
import threading
import unicodedata
from difflib import get_close_matches
from pathlib import Path

import numpy as np
import xarray as xr
from scipy.ndimage import maximum_filter, minimum_filter

LOCAL_OFFSET_H = 7
HERE = Path(__file__).parent

# Display metadata for the map layers (units after conversion in the file).
LAYERS = {
    "t2m_c": {"label": "Nhiệt độ 2 m", "units": "°C"},
    "wind10_speed": {"label": "Gió 10 m", "units": "m/s"},
    "tp_mm": {"label": "Mưa 6 giờ", "units": "mm/6 h"},
    "msl_hpa": {"label": "Khí áp mực biển", "units": "hPa"},
    "rh2m": {"label": "Độ ẩm 2 m", "units": "%"},
}

# Typical error (RMSE on the 2026 test year, by lead 6..72 h) of the model that produced a file.
#  v3      : v3*, whole domain (thesis Appendix B, region table 6.9)
#  v4_aifs : v4* with the AIFS forecast in the boundary band, interior (thesis Section 6.6)
TYPICAL_RMSE = {
    "v3": {"t2m_c": [0.62, 0.68, 0.74, 0.77, 0.83, 0.89, 0.95, 0.99, 1.03, 1.07, 1.11, 1.14],
           "u10": [0.91, 1.10, 1.24, 1.35, 1.50, 1.63, 1.74, 1.84, 1.95, 2.06, 2.14, 2.21],
           "v10": [0.95, 1.14, 1.27, 1.39, 1.52, 1.65, 1.77, 1.90, 2.02, 2.13, 2.21, 2.29]},
    "v4_aifs": {"t2m_c": [0.60, 0.66, 0.69, 0.69, 0.74, 0.75, 0.78, 0.78, 0.80, 0.81, 0.83, 0.83],
                "u10": [0.90, 1.05, 1.12, 1.16, 1.24, 1.30, 1.36, 1.40, 1.45, 1.50, 1.52, 1.56],
                "v10": [0.93, 1.07, 1.15, 1.19, 1.27, 1.32, 1.37, 1.41, 1.48, 1.52, 1.56, 1.59]},
}
# t2m RMSE at (+24 h, +72 h) for the whole scored area and by region, used to scale the curve above
T2M_REGION_RMSE = {
    "v3": {"all": (0.77, 1.14), "sea": (0.56, 0.78), "plain": (1.08, 1.71), "mountain": (1.32, 1.96)},
    "v4_aifs": {"all": (0.69, 0.83), "sea": (0.53, 0.63), "plain": (0.98, 1.18), "mountain": (1.08, 1.31)},
}
MODEL_LABEL = {"v3": "v3* (no boundary forcing)", "v4_aifs": "v4* + AIFS boundary"}
BAND_DEG = 2.0     # width of the boundary band forced by v4* (thesis Section 3.7)


def model_key(attrs) -> str:
    """Error table that fits the file: 'v3', 'v4_aifs', or 'unknown' (any other model/boundary pair, e.g. v4* forced
    with future ERA5): unknown files are shown with their raw model name and without a typical error."""
    model = str(attrs.get("model", "")).lower()
    forcing = str(attrs.get("boundary_forcing", "none")).lower()
    if "v4" in model and "aifs" in forcing:
        return "v4_aifs"
    if "v3" in model and forcing in ("none", ""):
        return "v3"
    return "unknown"


def model_label(attrs) -> str:
    if str(attrs.get("model", "")).startswith("mock"):
        return "mock"
    key = model_key(attrs)
    return MODEL_LABEL.get(key) or f"{attrs.get('model', '?')} (no error table)"


REGION_NAMES = {0: "sea", 1: "plain", 2: "mountain"}
COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
COMPASS_VI = ["Bắc", "Bắc Đông Bắc", "Đông Bắc", "Đông Đông Bắc", "Đông", "Đông Đông Nam", "Đông Nam", "Nam Đông Nam",
              "Nam", "Nam Tây Nam", "Tây Nam", "Tây Tây Nam", "Tây", "Tây Tây Bắc", "Tây Bắc", "Bắc Tây Bắc"]


def _r(x, nd=1):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower().replace("đ", "d"))
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return " ".join("".join(c if c.isalnum() else " " for c in s).split())


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


class Gazetteer:
    def __init__(self, path=HERE / "gazetteer.json"):
        self.places = json.loads(Path(path).read_text(encoding="utf-8"))
        self.index = {}
        for p in self.places:
            for key in [p["name"], *p.get("aliases", [])]:
                self.index.setdefault(norm_text(key), p)

    COUNTRY_WORDS = ("viet nam", "vietnam", "thai lan", "thailand", "lao", "laos", "campuchia", "cambodia",
                     "philippines", "malaysia", "indonesia", "myanmar", "trung quoc", "china")
    PREFIXES = ("thanh pho ", "tp ", "tinh ", "city of ", "province ", "huyen ", "quan ")

    def _candidates(self, query: str):
        """'Hà Nội, Việt Nam' → 'ha noi viet nam', 'ha noi', ...: whole text, comma parts, country words removed."""
        parts = [query] + [p for p in query.split(",") if p.strip()]
        out = []
        for p in parts:
            q = norm_text(p)
            for w in self.COUNTRY_WORDS:
                if q.endswith(" " + w):
                    q = q[: -len(w) - 1]
            for prefix in self.PREFIXES:
                if q.startswith(prefix):
                    q = q[len(prefix):]
            if q and q not in out:
                out.append(q)
        return out

    def lookup(self, query: str) -> dict:
        cands = self._candidates(query)
        for q in cands:
            if q in self.index:
                p = self.index[q]
                return {"found": True, "name": p["name"], "lat": p["lat"], "lon": p["lon"]}
        for q in cands:
            close = get_close_matches(q, list(self.index), n=3, cutoff=0.8)
            if close:
                p = self.index[close[0]]
                return {"found": True, "name": p["name"], "lat": p["lat"], "lon": p["lon"], "matched": close[0]}
        return {"found": False, "query": query,
                "hint": "Place not in the gazetteer. If you know its coordinates, call get_point_forecast with them "
                        "and say they are approximate."}


class ForecastStore:
    def __init__(self, directory):
        self.dir = Path(directory)
        self._cache: dict[str, xr.Dataset] = {}
        self._lock = threading.Lock()
        self._meta: dict = {}       # netCDF/HDF5 is not thread-safe; FastAPI serves requests in threads

    # ---------- runs ----------
    def files(self) -> dict[str, Path]:
        """init time (UTC, 'YYYY-MM-DDTHH:MM') → file, from names forecast_YYYYMMDD_HH.nc (no file is opened)."""
        out = {}
        for p in sorted(self.dir.glob("forecast_*.nc")):
            m = re.fullmatch(r"forecast_(\d{4})(\d{2})(\d{2})_(\d{2})", p.stem)
            if m:
                out[f"{m[1]}-{m[2]}-{m[3]}T{m[4]}:00"] = p
        return out

    def runs(self) -> list[dict]:
        """List runs from file metadata only (does not load the fields, so it is fast even with many files)."""
        res = []
        for init, p in sorted(self.files().items(), reverse=True):
            key = (str(p), p.stat().st_mtime)
            if key not in self._meta:
                with self._lock, xr.open_dataset(p) as ds:
                    self._meta[key] = {"leads_h": [int(x) for x in ds.lead.values], "model": ds.attrs.get("model"),
                                       "model_label": model_label(ds.attrs),
                                       "boundary": ds.attrs.get("boundary_forcing", "none"),
                                       "has_era5": any(v.startswith("era5_") for v in ds.data_vars)}
            res.append({"init_time_utc": init, "init_time_local": self.local(np.datetime64(init)), **self._meta[key]})
        return res

    def open(self, init: str | None = None) -> xr.Dataset:
        files = self.files()
        if not files:
            raise FileNotFoundError(f"no forecast_*.nc in {self.dir}")
        if init in (None, "", "null", "undefined", "latest"):
            init = max(files)
        init = init[:16] if len(init) >= 13 and len(init[:16]) == 16 else init
        if len(init) == 13:                       # '2026-10-26T00' → '2026-10-26T00:00'
            init += ":00"
        if init not in files:
            raise KeyError(f"unknown run {init}; available: {sorted(files)}")
        with self._lock:
            if init not in self._cache:
                self._cache[init] = xr.load_dataset(files[init])     # whole file in memory (~30–60 MB)
        return self._cache[init]

    @staticmethod
    def local(t) -> str:
        t = np.datetime64(t, "m") + np.timedelta64(LOCAL_OFFSET_H, "h")
        return str(t).replace("T", " ")

    # ---------- grid ----------
    def grid(self, var: str, lead: int, init: str | None = None, source: str = "forecast") -> dict:
        ds = self.open(init)
        name = f"era5_{var}" if source == "era5" else var
        if source == "diff":
            if f"era5_{var}" not in ds:
                raise KeyError("this run has no ERA5 fields")
            da = ds[var].sel(lead=lead) - ds[f"era5_{var}"].sel(lead=lead)
        else:
            if name not in ds:
                raise KeyError(f"{name} not in this run")
            da = ds[name].sel(lead=lead)
        if float(ds.lat[0]) < float(ds.lat[-1]):            # always north → south for the canvas
            da = da.isel(lat=slice(None, None, -1))
        v = da.values.astype(np.float64)
        nd = 2 if var == "tp_mm" else 1
        vals = np.where(np.isfinite(v), np.round(v, nd), np.nan)
        return {"var": var, "source": source, "lead": int(lead), "units": LAYERS.get(var, {}).get("units", ""),
                "valid_time_utc": str(ds.valid_time.sel(lead=lead).values)[:16],
                "valid_time_local": self.local(ds.valid_time.sel(lead=lead).values),
                "lat_north": float(da.lat[0]), "lat_south": float(da.lat[-1]),
                "lon_west": float(da.lon[0]), "lon_east": float(da.lon[-1]),
                "nlat": int(da.sizes["lat"]), "nlon": int(da.sizes["lon"]),
                "vmin": _r(np.nanmin(v), 2), "vmax": _r(np.nanmax(v), 2),
                "values": [None if not np.isfinite(x) else x for x in vals.ravel().tolist()]}

    def wind_vectors(self, lead: int, init: str | None = None, step: int = 8) -> list[dict]:
        ds = self.open(init)
        u, v = ds.u10.sel(lead=lead).values, ds.v10.sel(lead=lead).values
        out = []
        for i in range(0, ds.sizes["lat"], step):
            for j in range(0, ds.sizes["lon"], step):
                out.append({"lat": float(ds.lat[i]), "lon": float(ds.lon[j]), "u": _r(u[i, j]), "v": _r(v[i, j])})
        return out

    # ---------- point ----------
    def inside(self, ds, lat, lon) -> bool:
        return (float(ds.lat.min()) <= lat <= float(ds.lat.max())) and (float(ds.lon.min()) <= lon <= float(ds.lon.max()))

    def point(self, lat: float, lon: float, init: str | None = None, from_h: int | None = None,
              to_h: int | None = None, include_truth: bool = False) -> dict:
        """Point series. include_truth adds the ERA5 values of each valid time (dashboard verification only; the
        chatbot never receives them, so it cannot quote the analysis as if it were the forecast)."""
        ds = self.open(init)
        if not self.inside(ds, lat, lon):
            return {"error": "outside_domain",
                    "domain": {"lat": [float(ds.lat.min()), float(ds.lat.max())],
                               "lon": [float(ds.lon.min()), float(ds.lon.max())]}}
        p = ds.sel(lat=lat, lon=lon, method="nearest")
        region = REGION_NAMES.get(int(p.region)) if "region" in p else None
        key = model_key(ds.attrs)
        in_band = key == "v4_aifs" and min(float(p.lat) - float(ds.lat.min()), float(ds.lat.max()) - float(p.lat),
                                           float(p.lon) - float(ds.lon.min()), float(ds.lon.max()) - float(p.lon)) < BAND_DEG
        rows = []
        for k, lead in enumerate(ds.lead.values):
            lead = int(lead)
            if (from_h is not None and lead < from_h) or (to_h is not None and lead > to_h):
                continue
            q = p.sel(lead=lead)
            wd = float(q.wind10_dir)
            sector = int(((wd + 11.25) % 360) // 22.5)
            row = {"lead_h": lead, "valid_time_local": self.local(q.valid_time.values),
                   "valid_time_utc": str(q.valid_time.values)[:16],
                   "kind": "initial_state_era5" if lead == 0 else "forecast",
                   "t2m_c": _r(q.t2m_c), "rh2m_pct": _r(q.rh2m, 0), "wind10_speed_ms": _r(q.wind10_speed),
                   "wind10_from_deg": _r(wd, 0), "wind10_from": COMPASS[sector], "wind10_from_vi": COMPASS_VI[sector],
                   "tp_6h_mm": _r(q.tp_mm, 1), "msl_hpa": _r(q.msl_hpa)}
            if lead > 0 and key in TYPICAL_RMSE and not in_band:
                row["typical_error"] = self.typical_error(lead, region, key)
            if include_truth and "era5_t2m_c" in q:
                row["era5"] = {"t2m_c": _r(q.era5_t2m_c), "wind10_speed_ms": _r(q.era5_wind10_speed),
                               "tp_6h_mm": _r(q.era5_tp_mm, 1), "msl_hpa": _r(q.era5_msl_hpa)}
            rows.append(row)
        notes = ["tp_6h_mm = rain amount accumulated in the 6 hours ending at valid_time (deterministic forecast, "
                 "not a probability of rain)",
                 "times: local = UTC+7", "typical_error = average RMSE of the model on the 2026 test year, "
                 "not a guaranteed range"]
        if in_band:
            notes.append("point in the 2-degree boundary band: values there are taken from the AIFS forecast; "
                         "no typical error is given")
        elif key not in TYPICAL_RMSE:
            notes.append("no typical error is available for this model")
        return {"init_time_utc": ds.attrs.get("init_time"), "model": model_label(ds.attrs),
                "boundary": ds.attrs.get("boundary_forcing", "none"),
                "grid_point": {"lat": float(p.lat), "lon": float(p.lon), "region": region,
                               "elevation_m": _r(p.elevation_m, 0) if "elevation_m" in p else None,
                               "in_boundary_band": in_band},
                "notes": notes,
                "series": rows}

    @staticmethod
    def typical_error(lead: int, region: str | None, key: str = "v3") -> dict:
        tab, reg = TYPICAL_RMSE[key], T2M_REGION_RMSE[key]
        i = min(max(lead // 6 - 1, 0), 11)
        t = tab["t2m_c"][i]
        if region in reg:          # scale the curve to the region (ratio at +24 h and +72 h, interpolated)
            (a, b), (a0, b0) = reg[region], reg["all"]
            frac = min(max((lead - 24) / 48, 0), 1)
            t = t * ((a / a0) * (1 - frac) + (b / b0) * frac)
        w = (tab["u10"][i] + tab["v10"][i]) / 2
        return {"t2m_c": round(t, 1), "wind_component_ms": round(w, 1)}

    # ---------- storms (independent tracker: no ERA5 information used for the forecast track) ----------
    def storms(self, init: str | None = None, source: str = "forecast", max_msl_hpa: float = 1002.0,
               min_wind_ms: float = 12.0, link_km: float = 450.0) -> list[dict]:
        ds = self.open(init)
        pre = "era5_" if source == "era5" else ""
        if f"{pre}msl_hpa" not in ds:
            return []
        lat, lon = ds.lat.values, ds.lon.values
        res = abs(float(lat[1] - lat[0]))
        win = max(3, int(round(2.0 / res)) | 1)                 # ~2° neighbourhood
        cands = []
        for lead in ds.lead.values:
            p = ds[f"{pre}msl_hpa"].sel(lead=lead).values
            w = ds[f"{pre}wind10_speed"].sel(lead=lead).values
            wmax = maximum_filter(w, size=int(round(3.0 / res)))   # strongest wind within ~1.5°
            mins = (p == minimum_filter(p, size=win, mode="nearest")) & (p <= max_msl_hpa) & (wmax >= min_wind_ms)
            edge = int(round(1.0 / res))
            mins[:edge] = mins[-edge:] = False; mins[:, :edge] = mins[:, -edge:] = False
            for i, j in zip(*np.nonzero(mins)):
                cands.append({"lead_h": int(lead), "lat": float(lat[i]), "lon": float(lon[j]),
                              "msl_hpa": round(float(p[i, j]), 1), "max_wind_ms": round(float(wmax[i, j]), 1),
                              "valid_time_local": self.local(ds.valid_time.sel(lead=lead).values)})
        tracks: list[list[dict]] = []
        for lead in sorted({c["lead_h"] for c in cands}):
            for c in sorted([c for c in cands if c["lead_h"] == lead], key=lambda c: c["msl_hpa"]):
                best, bd = None, link_km
                for t in tracks:
                    last = t[-1]
                    if last["lead_h"] < lead and lead - last["lead_h"] <= 12:
                        d = haversine_km(last["lat"], last["lon"], c["lat"], c["lon"])
                        if d < bd and not any(x["lead_h"] == lead for x in t):
                            best, bd = t, d
                (best.append(c) if best is not None else tracks.append([c]))
        out = []
        for t in tracks:
            if len(t) < 2:
                continue
            k = min(range(len(t)), key=lambda i: t[i]["msl_hpa"])
            out.append({"source": source, "n_points": len(t), "min_msl_hpa": t[k]["msl_hpa"],
                        "max_wind_ms": max(x["max_wind_ms"] for x in t), "points": t})
        return sorted(out, key=lambda s: s["min_msl_hpa"])
