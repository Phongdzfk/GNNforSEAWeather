"""WeatherNext Mini benchmark: template filling, domain packing, reading back onto our grid, and scoring
through `wfsea evaluate` (no JAX, no network: forecasts are synthetic npz files)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from wfsea.cli import main
from wfsea.evaluation.weathernext import (WN_LEVELS, WN_STATIC, WeatherNextCached, fill_template, grid1deg_mask,
                                         pack_forecast)


def _template(n_t=4):
    lat = np.arange(-90, 91, 1.0)
    lon = np.arange(0, 360, 1.0)
    lev = np.array(WN_LEVELS[::-1])                               # template order differs from ours
    t = np.arange(n_t) * np.timedelta64(6, "h")
    ds = xr.Dataset(
        {"temperature": (("batch", "time", "level", "lat", "lon"), np.zeros((1, n_t, len(lev), 181, 360), np.float32)),
         "2m_temperature": (("batch", "time", "lat", "lon"), np.zeros((1, n_t, 181, 360), np.float32)),
         "total_precipitation_6hr": (("batch", "time", "lat", "lon"), np.zeros((1, n_t, 181, 360), np.float32)),
         "land_sea_mask": (("lat", "lon"), np.zeros((181, 360), np.float32)),
         "year_progress_sin": (("batch", "time"), np.zeros((1, n_t), np.float32))},
        coords={"lat": lat, "lon": lon, "level": lev, "time": t,
                "datetime": (("batch", "time"), np.zeros((1, n_t), "datetime64[ns]"))})
    return ds


def test_fill_template_places_inputs_and_blanks_targets():
    rng = np.random.default_rng(0)
    f = {"temperature": rng.normal(size=(2, len(WN_LEVELS), 181, 360)).astype(np.float32),
         "2m_temperature": rng.normal(size=(2, 181, 360)).astype(np.float32),
         "land_sea_mask": rng.random((181, 360)).astype(np.float32)}
    ds = fill_template(_template(), f, "2026-07-23T00")
    # level 1000 hPa is the first of the template, the last of ours
    np.testing.assert_array_equal(ds["temperature"].values[0, :2, 0], f["temperature"][:, -1])
    np.testing.assert_array_equal(ds["2m_temperature"].values[0, :2], f["2m_temperature"])
    assert np.isnan(ds["2m_temperature"].values[0, 2:]).all()
    assert np.isnan(ds["total_precipitation_6hr"].values).all()          # target only → unknown
    np.testing.assert_array_equal(ds["land_sea_mask"].values, f["land_sea_mask"])
    assert "year_progress_sin" not in ds                                 # recomputed by WeatherNext for our date
    dt = ds["datetime"].values[0]
    assert str(dt[1])[:13] == "2026-07-23T00" and str(dt[0])[:13] == "2026-07-22T18"


def _pred(fn, n_t=12, n_s=3):
    lat = np.arange(-90, 91, 1.0); lon = np.arange(0, 360, 1.0)
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    t2m = np.stack([np.stack([fn(LA, LO) + s + k for k in range(n_t)]) for s in range(n_s)])
    z = np.repeat(t2m[:, :, None], len(WN_LEVELS), axis=2) * 10
    return xr.Dataset({"2m_temperature": (("sample", "batch", "time", "lat", "lon"), t2m[:, None]),
                       "geopotential": (("sample", "batch", "time", "level", "lat", "lon"), z[:, None])},
                      coords={"lat": lat, "lon": lon, "level": list(WN_LEVELS)})


def test_pack_and_read_back_interpolates_exactly(tmp_path):
    fn = lambda la, lo: 280 + 0.5 * la + 0.1 * lo                       # linear → bilinear is exact
    packed = pack_forecast(_pred(fn), ["t2m", "d2m", "z500"], n_steps=12)
    assert packed["member0"].shape[:2] == (12, 3) and np.isnan(packed["member0"][:, 1]).all()
    np.savez(tmp_path / "2026072300.npz", **packed)
    lats = np.arange(28.5, -11.01, -0.25); lons = np.arange(92.0, 142.01, 0.25)
    wn = WeatherNextCached(lats, lons, ["t2m", "d2m", "z500"], tmp_path, kind="member0")
    out = wn("2026-07-23T00", 12)
    LA, LO = np.meshgrid(lats, lons, indexing="ij")
    np.testing.assert_allclose(out[0, :, 0], (fn(LA, LO) + 0).ravel(), atol=1e-3)
    np.testing.assert_allclose(out[3, :, 2], ((fn(LA, LO) + 3) * 10).ravel(), atol=1e-2)
    assert np.isnan(out[:, :, 1]).all()
    mean = WeatherNextCached(lats, lons, ["t2m"], tmp_path, kind="mean")("2026-07-23T00", 12)
    np.testing.assert_allclose(mean[0, :, 0], (fn(LA, LO) + 1).ravel(), atol=1e-3)   # members 0, 1, 2
    assert wn("2026-07-23T06", 12) is None
    m = grid1deg_mask(lats, lons)
    assert m.sum() == 40 * 51 and m.reshape(len(lats), len(lons))[2, 0]  # 28.0°N, 92°E


def test_evaluate_scores_weathernext_paired(cfg):
    """`eval.external=[wn2_mini, wn2_mini_mean]` reads the npz files, scores them on the same starts, and the
    grid1deg region exists."""
    from test_pipeline import _args
    from wfsea.constants import channel_name
    from wfsea.data.memmap import SplitCache
    from test_data import _cache
    c = SplitCache(_cache(cfg, "test"))
    a = _args(cfg) + ["run_name=t_wn", "train.epochs=1"]
    main(["train", "--config", "smoke.yaml", *a])
    run = Path(cfg["paths"]["out"]) / "t_wn"
    wdir = Path(cfg["paths"]["out"]) / "wn2_mini"; wdir.mkdir()
    names = [channel_name(v, l) for v, l in c.channels]
    lat = np.arange(np.floor(c.lats.min()) - 1, np.ceil(c.lats.max()) + 2, 1.0)
    lon = np.arange(np.floor(c.lons.min()) - 1, np.ceil(c.lons.max()) + 2, 1.0)
    n = cfg["eval"]["n_steps"]
    from wfsea.evaluation.rollout import evenly_spaced_starts
    for s in evenly_spaced_starts(c.valid_starts(n_future=n), cfg["eval"]["n_starts"]):
        arr = np.full((n, len(names), len(lat), len(lon)), np.nan, np.float32)
        arr[:, names.index("t2m")] = 290.0
        np.savez(wdir / f"{WeatherNextCached.key(c.times[s])}.npz", lat=lat, lon=lon, channels=np.array(names),
                 member0=arr, mean=arr + 1, n_members=np.int32(2))
    main(["evaluate", "--config", "smoke.yaml", "--ckpt", str(run / "best.pt"), *a,
          "eval.external=[wn2_mini,wn2_mini_mean]", f"eval.wn_cache={wdir}",
          "eval.regions=[all,land,sea,grid1deg]"])
    out = run / "eval_persist"
    meta = json.loads((out / "eval_config.json").read_text())
    assert set(meta["external"]) == {"wn2_mini", "wn2_mini_mean"}
    d = pd.read_csv(out / "metrics_raw.csv")
    t = d[(d.model == "wn2_mini") & (d.channel == "t2m") & (d.region == "all")]
    assert len(t) == cfg["eval"]["n_starts"] * n and t.rmse.notna().all()
    assert d[(d.model == "wn2_mini") & (d.channel != "t2m")].rmse.isna().all()
    assert "grid1deg" in set(d.region)
