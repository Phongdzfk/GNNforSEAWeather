"""AIFS Open Data as a boundary source: GRIB decoding, unit conversions, caching, band forcing (no network:
a fake ecmwf-opendata client writes synthetic GRIB2 files with eccodes)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

eccodes = pytest.importorskip("eccodes")

from wfsea.cli import main  # noqa: E402
from wfsea.evaluation.opendata import G0, AifsOpenData, HttpOpenData, decode_grib, merge_ranges  # noqa: E402

PARAM_ID = {"gh": 156, "t": 130, "q": 133, "u": 131, "v": 132, "2t": 167, "2d": 168, "10u": 165, "10v": 166,
            "msl": 151, "tp": 228}
SFC_LEVEL = {"2t": ("heightAboveGround", 2), "2d": ("heightAboveGround", 2), "10u": ("heightAboveGround", 10),
             "10v": ("heightAboveGround", 10), "msl": ("surface", 0), "tp": ("surface", 0)}


def write_msg(fh, short, lev, step, vals, la0, la1, lo0, lo1, d=0.25, tp_pid=228):
    g = eccodes.codes_grib_new_from_samples("GRIB2")
    nj, ni = vals.shape
    for k, v in dict(gridType="regular_ll", Ni=ni, Nj=nj, latitudeOfFirstGridPointInDegrees=la0,
                     latitudeOfLastGridPointInDegrees=la1, longitudeOfFirstGridPointInDegrees=lo0,
                     longitudeOfLastGridPointInDegrees=lo1, iDirectionIncrementInDegrees=d,
                     jDirectionIncrementInDegrees=d, jScansPositively=0).items():
        eccodes.codes_set(g, k, v)
    if lev is None:
        tl, lv = SFC_LEVEL[short]
        eccodes.codes_set(g, "typeOfLevel", tl); eccodes.codes_set(g, "level", lv)
    else:
        eccodes.codes_set(g, "typeOfLevel", "isobaricInhPa"); eccodes.codes_set(g, "level", lev)
    if short == "tp":
        eccodes.codes_set(g, "productDefinitionTemplateNumber", 8); eccodes.codes_set(g, "stepType", "accum")
        eccodes.codes_set(g, "startStep", 0); eccodes.codes_set(g, "endStep", step)
    else:
        eccodes.codes_set(g, "step", step)
    eccodes.codes_set(g, "paramId", tp_pid if short == "tp" else PARAM_ID[short])
    eccodes.codes_set_values(g, vals.ravel().astype(float))
    eccodes.codes_write(g, fh); eccodes.codes_release(g)


class FakeClient:
    """Mimics ecmwf.opendata.Client.retrieve: writes the requested fields for a regional 0.25° box.
    Field value = value(shortName, level, step) + 0.001 × latitude (so the grid orientation is testable)."""

    def __init__(self, box, value, skip=()):
        self.box, self.value, self.skip, self.calls = box, value, set(skip), []

    def retrieve(self, date, time, step, stream, type, target, levtype, param, levelist=None):
        self.calls.append((date, time, levtype))
        la0, la1, lo0, lo1 = self.box
        lats = np.linspace(la0, la1, int(round((la0 - la1) / 0.25)) + 1)
        nj, ni = len(lats), int(round((lo1 - lo0) / 0.25)) + 1
        with open(target, "wb") as fh:
            for s in step:
                for p in param:
                    if p in self.skip:
                        continue
                    for lev in (levelist if levtype == "pl" else [None]):
                        v = self.value(p, lev, s) + 0.001 * lats[:, None] * np.ones((1, ni))
                        write_msg(fh, p, lev, s, v, la0, la1, lo0, lo1)


def _value(p, lev, s):
    return {"gh": 1500.0, "t": 290.0, "q": 0.01, "u": 3.0, "v": -2.0, "2t": 300.0, "2d": 295.0, "10u": 1.0,
            "10v": 2.0, "msl": 101000.0, "tp": 0.002 * s / 6}[p]   # tp accumulates 2 mm per 6 h


CH = [("z", 850), ("t", 850), ("q", 850), ("u", 500), ("v", 500), ("t2m", None), ("tp", None), ("w", 500)]


def test_decode_units_tp_and_missing(tmp_path):
    lats = np.arange(3.0, -0.01, -0.25); lons = np.arange(100.0, 102.01, 0.25)
    fake = FakeClient((5.0, -1.0, 98.0, 106.0), _value)
    for kind, extra in (("pl", dict(levtype="pl", levelist=[500, 850], param=["gh", "t", "q", "u", "v"])),
                        ("sfc", dict(levtype="sfc", param=["2t", "tp"]))):
        fake.retrieve("20260723", 0, [6, 12], "oper", "fc", str(tmp_path / f"{kind}.grib2"), **extra)
    a = decode_grib([tmp_path / "pl.grib2", tmp_path / "sfc.grib2"], lats, lons, CH, [6, 12])
    assert a.shape == (2, len(lats) * len(lons), len(CH))
    lat_col = np.repeat(lats, len(lons))
    np.testing.assert_allclose(a[0, :, 0], (1500.0 + 0.001 * lat_col) * G0, rtol=1e-4)        # gh × g → z
    np.testing.assert_allclose(a[1, :, 1], 290.0 + 0.001 * lat_col, atol=1e-3)
    np.testing.assert_allclose(a[0, :, 6], 0.002 + 0.001 * lat_col, atol=1e-4)   # step 6: accumulation since 0
    np.testing.assert_allclose(a[1, :, 6], 0.002, atol=1e-4)                     # step 12: tp(12) − tp(6)
    assert np.isnan(a[..., 7]).all()                                     # w is not a source variable


def test_decode_periodic_longitudes(tmp_path):
    """A grid stored as −260…−252 (= 100…108 E) must map onto our 100…102 E longitudes."""
    lats = np.arange(2.0, -0.01, -0.25); lons = np.arange(100.0, 102.01, 0.25)
    fake = FakeClient((4.0, -2.0, -260.0, -252.0), _value)
    fake.retrieve("20260723", 0, [6], "oper", "fc", str(tmp_path / "s.grib2"), levtype="sfc", param=["2t"])
    a = decode_grib(tmp_path / "s.grib2", lats, lons, [("t2m", None)], [6])
    assert np.isfinite(a).all() and abs(float(a.mean()) - 300.001) < 0.01


def test_aifs_open_caches_and_reports_missing(tmp_path):
    lats = np.arange(3.0, -0.01, -0.25); lons = np.arange(100.0, 102.01, 0.25)
    fake = FakeClient((5.0, -1.0, 98.0, 106.0), _value, skip={"q"})
    src = AifsOpenData(lats, lons, CH, tmp_path / "cache", client=fake)
    a = src(np.datetime64("2026-07-23T00"), 2)
    assert len(fake.calls) == 2 and a.dtype == np.float32 and src.path("2026-07-23T00", 2).exists()
    assert np.isnan(a[..., 2]).all() and np.isfinite(a[..., 0]).all()     # q skipped by the source → NaN
    src(np.datetime64("2026-07-23T00"), 2)
    assert len(fake.calls) == 2                                          # second call reads the cache

    class Broken:
        def retrieve(self, **kw): raise OSError("404")
    assert AifsOpenData(lats, lons, CH, tmp_path / "c2", client=Broken(), retries=1)("2026-07-23T00", 2) is None


def _cfg_args(cfg):
    from test_pipeline import _args
    return _args(cfg)


def test_evaluate_v4_with_aifs_boundary(cfg, monkeypatch):
    """Boundary model evaluated with (a) ERA5 band (upper bound) and (b) AIFS band from the fake client:
    separate output folder, paired starts, different scores, AIFS values really sit in the band."""
    from wfsea.data.memmap import SplitCache
    from test_data import _cache
    c = SplitCache(_cache(cfg, "test"))
    la0, la1 = float(c.lats.max()) + 1, float(c.lats.min()) - 1
    lo0, lo1 = float(c.lons.min()) - 1, float(c.lons.max()) + 1
    box = (np.ceil(la0 * 4) / 4, np.floor(la1 * 4) / 4, np.floor(lo0 * 4) / 4, np.ceil(lo1 * 4) / 4)
    fake = FakeClient(box, _value)
    monkeypatch.setattr(AifsOpenData, "client", property(lambda self: fake))   # replaces every mirror

    a = _cfg_args(cfg) + ["run_name=t_bnd", "train.epochs=1", "boundary.width_deg=0.5"]
    main(["train", "--config", "smoke.yaml", *a])
    run = Path(cfg["paths"]["out"]) / "t_bnd"
    main(["evaluate", "--config", "smoke.yaml", "--ckpt", str(run / "best.pt"), *a])
    main(["fetch-boundary", "--config", "smoke.yaml", *a, "eval.split=test"])
    n_fetch = len(fake.calls)
    assert n_fetch > 0
    main(["evaluate", "--config", "smoke.yaml", "--ckpt", str(run / "best.pt"), *a, "eval.boundary_source=aifs_open"])
    assert len(fake.calls) == n_fetch                                    # evaluation only read the cache
    era5 = run / "eval_persist"; aifs = run / "eval_persist_bnd-aifs"
    meta = json.loads((aifs / "eval_config.json").read_text())
    assert meta["boundary_forcing"] == "aifs_open band" and meta["skipped_starts"] == []
    assert json.loads((era5 / "start_times.json").read_text()) == json.loads((aifs / "start_times.json").read_text())
    d1, d2 = pd.read_csv(era5 / "metrics_raw.csv"), pd.read_csv(aifs / "metrics_raw.csv")
    mod = lambda d: d[~d.model.isin(["persistence", "climatology"])].rmse.values
    g1, g2 = mod(d1), mod(d2)
    assert len(g1) == len(g2) > 0 and not np.allclose(g1, g2)
    pers = lambda d: d[d.model == "persistence"].rmse.values
    np.testing.assert_allclose(pers(d1), pers(d2))                       # baselines unchanged

    # demo export with the AIFS boundary: labelled, and the band holds the AIFS values
    import xarray as xr
    outd = Path(cfg["paths"]["out"]) / "fc_bnd"
    main(["export-forecast", "--config", "smoke.yaml", "--ckpt", str(run / "best.pt"), "--split", "test", "--start", "last",
          "--fields", "surface", "--forecast-dir", str(outd), *a, "eval.boundary_source=aifs_open"])
    ds = xr.open_dataset(next(outd.glob("forecast_*.nc")))
    assert "aifs_open" in ds.attrs["boundary_forcing"] and ds.attrs["model"].endswith("+ AIFS boundary")
    edge = ds.t2m_c.isel(lead=1).values[0, :]                           # first row = inside the band
    np.testing.assert_allclose(edge, 300.0 + 0.001 * float(ds.lat[0]) - 273.15, atol=0.05)


def test_rollout_forces_band_with_source(cfg):
    """Band cells take the source value where it is finite; NaN channels keep the model's own value."""
    import torch
    from wfsea.data.boundary import boundary_mask
    from wfsea.data.memmap import SplitCache
    from wfsea.evaluation.rollout import rollout
    from test_data import _cache
    c = SplitCache(_cache(cfg, "test"))

    class Const(torch.nn.Module):          # "model" that predicts 7 everywhere
        def forward(self, x):
            return torch.full((x.shape[0], c.G, c.C), 7.0)
    bm = boundary_mask(c.lats, c.lons, 0.5)
    src = np.full((2, c.G, c.C), 1.0, np.float32); src[..., 0] = np.nan
    t0 = int(c.valid_starts(n_future=2)[0])
    from wfsea.data.features import InputSpec
    out = rollout(Const(), c, InputSpec(n_dyn=c.C, n_static=2), t0, 2, "persist", "cpu", bm, src)
    assert np.allclose(out[:, bm, 1:], 1.0) and np.allclose(out[:, ~bm, :], 7.0) and np.allclose(out[:, bm, 0], 7.0)


def test_tp_in_kg_per_m2_is_converted(tmp_path):
    """AIFS writes tp in kg m⁻² (= mm); ERA5 and the model use m."""
    lats = np.arange(1.0, -0.01, -0.25); lons = np.arange(100.0, 101.01, 0.25)
    v = np.full((9, 13), 2.0)                            # 2 mm accumulated by +6 h
    with open(tmp_path / "tp.grib2", "wb") as fh:
        write_msg(fh, "tp", None, 6, v, 2.0, 0.0, 99.0, 102.0, tp_pid=228228)
    a = decode_grib(tmp_path / "tp.grib2", lats, lons, [("tp", None)], [6])
    np.testing.assert_allclose(a, 0.002, rtol=1e-4)


def test_merge_ranges():
    assert merge_ranges([(100, 10), (0, 10), (12, 5)], max_gap=4) == [(0, 17), (100, 110)]
    assert merge_ranges([(0, 10), (12, 5)], max_gap=1) == [(0, 10), (12, 17)]


def test_http_opendata_merges_requests_and_retries(tmp_path):
    """Index + merged range requests on a fake server; a 503 SlowDown is retried; output decodes correctly."""
    box = (5.0, -1.0, 98.0, 106.0)
    fake = FakeClient(box, _value)
    files = {}
    for s in (6, 12):
        msgs, index, off = b"", [], 0
        for p, lev in [("gh", 850), ("t", 850), ("gh", 500), ("w", 850), ("2t", None)]:
            tmp = tmp_path / "one.grib2"
            if p == "w":                                   # a field we do not ask for, in between
                with open(tmp, "wb") as fh:
                    write_msg(fh, "t", 700, s, np.zeros((25, 33)), *box)
            else:
                fake.retrieve("20260723", 0, [s], "oper", "fc", str(tmp),
                              levtype="pl" if lev else "sfc", param=[p], levelist=[lev] if lev else None)
            b = tmp.read_bytes()
            index.append(json.dumps({"levtype": "pl" if lev else "sfc", "param": p if p != "w" else "t",
                                     "levelist": str(lev if p != "w" else 700), "_offset": off, "_length": len(b)}))
            msgs += b; off += len(b)
        files[s] = (msgs, "\n".join(index))

    class Resp:
        def __init__(self, code, content=b""):
            self.status_code, self.content = code, content

    class Session:
        calls = []
        def get(self, url, headers=None, timeout=None):
            self.calls.append((url, dict(headers or {})))
            if len(self.calls) == 1:
                return Resp(503, b"<Error><Code>SlowDown</Code></Error>")
            step = int(url.rsplit("-", 3)[1][:-1])
            msgs, index = files[step]
            if url.endswith(".index"):
                return Resp(200, index.encode())
            a, b = map(int, headers["Range"][6:].split("-"))
            return Resp(206, msgs[a:b + 1])

    sess = Session()
    http = HttpOpenData("https://example.invalid", session=sess, backoff=0.0)
    assert http.url("20260723", 0, 6, "index").endswith("/20260723/00z/aifs-single/0p25/oper/20260723000000-6h-oper-fc.index")
    lats = np.arange(3.0, -0.01, -0.25); lons = np.arange(100.0, 102.01, 0.25)
    src = AifsOpenData(lats, lons, [("z", 850), ("t", 850), ("z", 500), ("t2m", None)], tmp_path / "c", client=http)
    a = src("2026-07-23T00", 2)
    rng = [c for c in sess.calls if "Range" in c[1]]
    assert len(rng) == 4                                   # pl + sfc for 2 steps: one merged range each
    np.testing.assert_allclose(a[1, :, 0], (1500 + 0.001 * np.repeat(lats, len(lons))) * G0, rtol=1e-4)
    assert np.isfinite(a).all() and a.dtype == np.float32
