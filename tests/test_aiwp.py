"""AIWP benchmark (GraphCast / Pangu / FourCastNet forecasts published by NOAA): packing a run in the archive
layout, unit checks, reading back onto our grid, and scoring through `wfsea evaluate` (no network)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from wfsea.cli import main
from wfsea.evaluation.aiwp import G, CachedForecast, describe, pack_aiwp

LEVELS = [1000, 925, 850, 700, 600, 500, 400, 300, 250, 200, 150, 100, 50]


def _run(fn, height=False, n_t=41):
    """One archive file: 0.25°-like layout at 1°, latitude descending, f000…f240 every 6 h."""
    lat = np.arange(90, -91, -1.0); lon = np.arange(0, 360, 1.0)
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    base = np.stack([fn(LA, LO) + k for k in range(n_t)]).astype(np.float32)          # (T, lat, lon)
    std_h = {L: 44330.8 * (1 - (L / 1013.25) ** 0.190263) for L in LEVELS}
    z = np.stack([np.full_like(base, std_h[L]) + base * 0.01 for L in LEVELS], 1)     # metres
    if not height:
        z = z * G
    return xr.Dataset(
        {"t2": (("time", "latitude", "longitude"), base),
         "msl": (("time", "latitude", "longitude"), base * 0 + 101000.0),
         "apcp": (("time", "latitude", "longitude"), base * 0 + 5.0, {"units": "kg m-2"}),  # mm per 6 h
         ("gh" if height else "z"): (("time", "level", "latitude", "longitude"), z),
         "q": (("time", "level", "latitude", "longitude"), np.repeat(base[:, None], 13, 1) * 1e-5)},
        coords={"latitude": lat, "longitude": lon, "level": LEVELS, "time": np.arange(n_t) * np.timedelta64(6, "h")})


def test_pack_units_and_read_back(tmp_path):
    fn = lambda la, lo: 280 + 0.5 * la + 0.1 * lo                        # linear → bilinear is exact
    names = ["t2m", "d2m", "msl", "tp", "z500", "z1000", "q850"]
    for height in (False, True):
        ds = _run(fn, height)
        assert "t2m  → t2" in describe(ds)
        p = pack_aiwp(ds, names, n_steps=12)
        m = p["member0"]
        assert m.shape[:2] == (12, len(names)) and np.isnan(m[:, 1]).all()          # no d2m
        assert np.allclose(m[:, 3], 0.005)                                           # mm → m
        z500 = m[:, 4]
        assert 5.0e4 < np.nanmedian(z500) < 6.0e4, "z500 must be geopotential (m² s⁻²)"
        assert 0 < np.nanmedian(m[:, 5]) < 2.0e3                                       # z1000 ≈ 110 m · g
    ds = _run(fn); ds["apcp"] = ds["apcp"] * 0.001; ds["apcp"].attrs["units"] = "m"
    ds["apcp"].values[3, 80, 100] = 9.96921e36                                               # fill value
    m2 = pack_aiwp(ds, names, n_steps=12)["member0"]
    assert np.isclose(np.nanmax(m2[:, 3]), 0.005) and np.isnan(m2[2, 3]).any()
    np.savez(tmp_path / "2026072300.npz", **p)
    lats = np.arange(28.5, -11.01, -0.25); lons = np.arange(92.0, 142.01, 0.25)
    cf = CachedForecast(lats, lons, names, tmp_path)
    out = cf("2026-07-23T00", 12)
    LA, LO = np.meshgrid(lats, lons, indexing="ij")
    np.testing.assert_allclose(out[0, :, 0], (fn(LA, LO) + 1).ravel(), atol=1e-3)   # first lead = f006
    np.testing.assert_allclose(out[11, :, 0], (fn(LA, LO) + 12).ravel(), atol=1e-3)
    assert cf("2026-07-23T06", 12) is None


def test_evaluate_scores_aiwp_on_available_starts(cfg):
    """`eval.external=[aiwp_graphcast]` reads the npz files; starts without a file are skipped."""
    from test_pipeline import _args
    from test_data import _cache
    from wfsea.constants import channel_name
    from wfsea.data.memmap import SplitCache
    from wfsea.evaluation.rollout import evenly_spaced_starts
    c = SplitCache(_cache(cfg, "test"))
    a = _args(cfg) + ["run_name=t_aiwp", "train.epochs=1"]
    main(["train", "--config", "smoke.yaml", *a])
    run = Path(cfg["paths"]["out"]) / "t_aiwp"
    root = Path(cfg["paths"]["out"]) / "aiwp"; (root / "aiwp_graphcast").mkdir(parents=True)
    names = [channel_name(v, l) for v, l in c.channels]
    lat = np.arange(np.floor(c.lats.min()) - 1, np.ceil(c.lats.max()) + 2, 1.0)
    lon = np.arange(np.floor(c.lons.min()) - 1, np.ceil(c.lons.max()) + 2, 1.0)
    n = cfg["eval"]["n_steps"]
    starts = evenly_spaced_starts(c.valid_starts(n_future=n), cfg["eval"]["n_starts"])
    for s in starts[::2]:                                                # only half the starts are archived
        arr = np.full((n, len(names), len(lat), len(lon)), np.nan, np.float32)
        arr[:, names.index("t2m")] = 290.0
        np.savez(root / "aiwp_graphcast" / f"{CachedForecast.key(c.times[s])}.npz", lat=lat, lon=lon,
                 channels=np.array(names), member0=arr, n_members=np.int32(1))
    main(["evaluate", "--config", "smoke.yaml", "--ckpt", str(run / "best.pt"), *a,
          "eval.external=[aiwp_graphcast]", f"eval.aiwp_cache={root}"])
    out = run / "eval_persist"
    assert json.loads((out / "eval_config.json").read_text())["external"] == ["aiwp_graphcast"]
    d = pd.read_csv(out / "metrics_raw.csv")
    t = d[(d.model == "aiwp_graphcast") & (d.channel == "t2m") & (d.region == "all")]
    assert t.start.nunique() == len(starts[::2]) and t.rmse.notna().all()
    assert d[(d.model == "aiwp_graphcast") & (d.channel != "t2m")].rmse.isna().all()
