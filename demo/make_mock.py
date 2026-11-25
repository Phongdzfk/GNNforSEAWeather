"""Write synthetic forecast files with the exact schema of `wfsea export-forecast --fields surface --with-truth`.

Only for developing the dashboard without Kaggle output. The numbers are NOT forecasts.
    python demo/make_mock.py --out demo/data/forecasts_mock
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from wfsea.inference.export import SURFACE_FIELDS, forecast_to_dataset  # noqa: E402

CH = [("t2m", None), ("d2m", None), ("u10", None), ("v10", None), ("msl", None), ("tp", None)]


def land_mask(LA, LO):
    try:
        from global_land_mask import globe
        return globe.is_land(LA, LO)
    except ImportError:          # crude fallback: mainland SE Asia box
        return (LA > 9) & (LO < 109) & ~((LA < 17) & (LO > 106))


def fields(LA, LO, land, init, lead_h, storm, strength=1.0, rng=None):
    hour = (init.astype("datetime64[h]").astype(int) + lead_h) % 24
    local = (hour + 7) % 24
    diurnal = np.cos((local - 14) / 24 * 2 * np.pi)
    t2m = 300.5 - 0.35 * np.clip(LA - 12, 0, None) + land * (3.0 * diurnal - 1.0)
    d2m = t2m - 3 - 2 * land
    clat, clon = storm[0] + 0.45 * lead_h / 6, storm[1] - 0.9 * lead_h / 6
    dy, dx = LA - clat, (LO - clon) * np.cos(np.radians(clat))
    r = np.hypot(dx, dy) + 1e-6
    rm = 0.8
    vt = strength * 32 * (r / rm) * np.exp(1 - r / rm)
    u = -vt * dy / r - 3 + 2 * np.sin(np.radians(LA * 4))
    v = vt * dx / r + 1.5
    msl = 100900 - strength * 4500 * np.exp(-(r / 2.0) ** 2) - 120 * (LA - 10) / 20
    tp = strength * 0.03 * np.exp(-(r / 1.5) ** 2) + 0.004 * land * np.clip(diurnal, 0, None)
    out = np.stack([t2m, d2m, u, v, msl, tp], -1).reshape(-1, len(CH))
    if rng is not None:
        out = out + rng.normal(0, 1, out.shape) * np.array([0.6, 0.6, 1.0, 1.0, 60, 0.0005])
        out[:, 5] = np.clip(out[:, 5], 0, None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).parent / "data" / "forecasts_mock"))
    a = ap.parse_args()
    lats = np.arange(28.5, -11.0 - 1e-9, -0.25)
    lons = np.arange(92.0, 142.0 + 1e-9, 0.25)
    LA, LO = np.meshgrid(lats, lons, indexing="ij")
    land = land_mask(LA, LO).astype(float)
    region = (land * (1 + (np.abs(LA - 22) < 2) * (LO < 106))).astype(np.int8).ravel()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    for k, init in enumerate(["2026-10-20T00", "2026-10-20T12", "2026-10-21T00"]):
        t0 = np.datetime64(init)
        storm = (13.0 + k * 0.9, 131.0 - k * 1.8)
        fc = np.stack([fields(LA, LO, land, t0, h, storm, 0.7) for h in range(6, 73, 6)])
        tr = np.stack([fields(LA, LO, land, t0, h, (storm[0] + 0.02 * h, storm[1] - 0.01 * h), 1.0, rng)
                       for h in range(6, 73, 6)])
        ini = fields(LA, LO, land, t0, 0, storm, 1.0)
        ds = forecast_to_dataset(fc, CH, lats, lons, t0, "mock (not a forecast)", SURFACE_FIELDS, tr, ini,
                                 static2d={"region": region, "elevation_m": (region == 2) * 1500.0})
        p = out / f"forecast_{init.replace('-', '').replace('T', '_')}.nc"
        ds.to_netcdf(p, encoding={k: {"zlib": True, "complevel": 4} for k in ds.data_vars})
        print("wrote", p)


if __name__ == "__main__":
    main()
