"""End-to-end smoke: materialize → train (1 epoch) → evaluate → export. Mirrors the Kaggle notebooks."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from wfsea.cli import main
from wfsea.evaluation.baselines import month_hour_keys
from wfsea.evaluation.metrics import acc_from_terms, acc_terms, wrmse


def _args(cfg):
    p = cfg["paths"]
    return [f"paths.zarr_root={p['zarr_root']}", f"paths.stats_dir={p['stats_dir']}", f"paths.out={p['out']}",
            f"paths.scratch={p['scratch']}", "data.zarr_layout=legacy", "data.train_years=[2020,2021]", "data.val_years=[2022]",
            "data.test_years=[2023]", "graph.mesh_res=1.0", "graph.mesh_lat_start=0.0", "graph.mesh_lat_stop=3.5",
            "graph.mesh_lon_start=100.0", "graph.mesh_lon_stop=103.5", "model.hidden=32", "model.n_layers=2",
            "eval.n_starts=3", "eval.n_steps=8"]


def test_cli_end_to_end(cfg):
    a = _args(cfg)
    main(["train", "--config", "smoke.yaml", *a])
    run = Path(cfg["paths"]["out"]) / "smoke"
    hist = json.loads((run / "history.json").read_text())
    assert len(hist["train_loss"]) == 1 and np.isfinite(hist["best_val"])
    assert (run / "graph_stats.json").exists()

    main(["evaluate", "--config", "smoke.yaml", "--ckpt", str(run / "best.pt"), *a])
    ev = run / "eval_persist"
    df = pd.read_csv(ev / "metrics_raw.csv")
    assert set(df.model) == {"graphcast", "persistence", "climatology"}
    assert set(df.lead_h) == {6, 12, 18, 24, 30, 36, 42, 48}
    assert df.channel.nunique() == 14 and set(df.region) >= {"all", "land", "sea"}
    assert len(json.loads((ev / "start_times.json").read_text())) == 3
    rm = pd.read_csv(ev / "summary_rmse.csv")
    assert np.isfinite(rm.select_dtypes("number").values).all()

    out_fc = Path(cfg["paths"]["out"]) / "fc"
    main(["export-forecast", "--config", "smoke.yaml", "--ckpt", str(run / "best.pt"), "--split", "test",
          "--forecast-dir", str(out_fc), *a])
    ds = xr.open_dataset(next(out_fc.glob("forecast_*.nc")))
    assert {"t2m_c", "rh2m", "wind10_speed", "tp_mm", "msl_hpa"} <= set(ds.data_vars)
    assert ds.sizes["lead"] == 9 and int(ds.lead[0]) == 0 and float(ds.rh2m.max()) <= 100   # lead 0 = initial state
    ds.close()

    # demo export: surface fields only, ERA5 truth alongside, several starts
    out_demo = Path(cfg["paths"]["out"]) / "fc_demo"
    main(["export-forecast", "--config", "smoke.yaml", "--ckpt", str(run / "best.pt"), "--split", "test",
          "--forecast-dir", str(out_demo), "--start", "last2", "--fields", "surface", "--with-truth", *a])
    files = sorted(out_demo.glob("forecast_*.nc"))
    assert len(files) == 2
    ds = xr.open_dataset(files[-1])
    assert "t2m" not in ds and "z500" not in ds and {"t2m_c", "era5_t2m_c", "wind10_dir"} <= set(ds.data_vars)
    np.testing.assert_allclose(ds.t2m_c.isel(lead=0), ds.era5_t2m_c.isel(lead=0))
    assert "6 hours" in ds.attrs["tp_note"]
    assert ds.region.dims == ("lat", "lon") and set(np.unique(ds.region.values)) <= {0, 1, 2}


def test_metrics_basic():
    w = np.ones(4)
    t = np.array([[1.0], [2.0], [3.0], [4.0]])
    assert wrmse(t, t, w)[0] == 0
    np.testing.assert_allclose(wrmse(t + 1, t, w), [1.0])
    num, ff, oo = acc_terms(t, t, np.full_like(t, 2.5), w)
    np.testing.assert_allclose(acc_from_terms(num, ff, oo), [1.0])


def test_month_hour_keys():
    m, h = month_hour_keys(np.array(["2024-03-05T18:00", "2024-12-31T00:00"], dtype="datetime64[ns]"))
    assert list(m) == [2, 11] and list(h) == [3, 0]


def test_resume_continues_training(cfg):
    a = _args(cfg) + ["run_name=resume_test", "train.epochs=2"]
    main(["train", "--config", "smoke.yaml", *a, "train.epochs=1"])
    run = Path(cfg["paths"]["out"]) / "resume_test"
    assert (run / "last.pt").exists()
    main(["train", "--config", "smoke.yaml", *a, f"train.resume={run / 'last.pt'}"])
    hist = json.loads((run / "history.json").read_text())
    assert len(hist["val_loss"]) == 2          # epoch 1 from the first session + epoch 2 after resume


def test_channel_subset_reads_bigger_cache(cfg, tmp_path):
    """B0 (fewer channels) reads a cache built with more channels — no second cache."""
    import json
    import numpy as np
    from wfsea.data.memmap import CacheDirs, ChannelSubset, open_cache
    from wfsea.evaluation.baselines import compute_diff_std, load_climatology, save_climatology
    from wfsea.cli import _ensure_cache
    d = _ensure_cache(cfg, "train")[0]
    full = open_cache(d)
    want = [full.channels[3], full.channels[0]]
    sub = open_cache(CacheDirs([d], want))
    assert isinstance(sub, ChannelSubset) and sub.C == 2 and sub.channels == want
    np.testing.assert_array_equal(sub.mm["state"][5], np.asarray(full.mm["state"][5])[:, [3, 0]])
    np.testing.assert_array_equal(sub.mm["state"][2:4], np.asarray(full.mm["state"][2:4])[..., [3, 0]])
    np.testing.assert_allclose(compute_diff_std(sub), compute_diff_std(full)[[3, 0]], rtol=1e-5)
    clim = np.random.rand(12, 4, full.G, full.C).astype("f4")
    save_climatology(clim, tmp_path / "c.npz", [2020], full.channels)
    np.testing.assert_array_equal(load_climatology(tmp_path / "c.npz", want), clim[..., [3, 0]])
    import pickle; assert pickle.loads(pickle.dumps(sub)).mm["state"].shape == (full.T, full.G, 2)


def test_ensure_cache_falls_back_to_superset(cfg, monkeypatch):
    import copy
    import wfsea.cli as cli
    from wfsea.data.memmap import ChannelSubset, open_cache
    full = cli._ensure_cache(cfg, "train")
    orig = cli._channels
    monkeypatch.setattr(cli, "_channels", lambda c: list(orig(c))[:5] if c.get("_small") else orig(c))
    small = copy.deepcopy(cfg); small["_small"] = True
    small["data"]["cache_part_years"] = 1            # different part grouping than the stored cache
    dirs = cli._ensure_cache(small, "train")
    assert [str(d) for d in dirs] == [str(d) for d in full]           # reused, nothing built
    c = open_cache(dirs)
    assert isinstance(c, ChannelSubset) and c.channels == [tuple(x) for x in list(orig(cfg))[:5]]


def test_train_with_interleaved_sampler(cfg):
    a = _args(cfg) + ["run_name=interleaved_test", "train.epochs=1", "train.sampler=interleaved", "train.block_len=4"]
    main(["train", "--config", "smoke.yaml", *a])
    hist = json.loads((Path(cfg["paths"]["out"]) / "interleaved_test" / "history.json").read_text())
    assert len(hist["val_loss"]) == 1 and "data_wait_sec" in hist


def test_fusion_train_and_evaluate(cfg):
    """xattn fusion: trains, saves, reloads from the checkpoint and evaluates."""
    a = _args(cfg) + ["run_name=xattn_test", "train.epochs=1", "model.fusion=xattn", "model.fusion_window=3",
                      "model.eye_hidden=8", "model.fusion_dim=16", "features.time=true", "features.solar=true"]
    main(["train", "--config", "smoke.yaml", *a])
    run = Path(cfg["paths"]["out"]) / "xattn_test"
    main(["evaluate", "--config", "smoke.yaml", "--ckpt", str(run / "best.pt"), *a])
    df = pd.read_csv(run / "eval_persist" / "metrics_raw.csv")
    assert np.isfinite(df.rmse).all() and "graphcast" in set(df.model)   # (raw ACC is NaN for empty regions)


def test_evaluate_with_external(cfg, tmp_path):
    """An external forecast (missing one channel, missing some starts) is scored on the same starts."""
    import torch
    from wfsea.cli import _ensure_cache
    from wfsea.data.memmap import open_cache
    from wfsea.data.stats import load_stats
    from wfsea.data.features import InputSpec
    from wfsea.evaluation.runner import evaluate
    from wfsea.constants import channel_name
    c = open_cache(_ensure_cache(cfg, "val"))
    st = load_stats(cfg["paths"]["stats_dir"]) if cfg["paths"].get("stats_dir") else None
    from wfsea.config import find_dir
    names = [channel_name(v, l) for v, l in c.channels]

    class Ext:
        calls = 0
        def __call__(self, t, n):
            Ext.calls += 1
            if Ext.calls % 2 == 0:
                return None
            i = int(np.searchsorted(c.times, t))
            a = np.stack([st.denorm(c.mm["state"][i].astype(np.float32), c.channels)] * n)
            a[..., names.index("tp")] = np.nan
            return a
    clim = np.zeros((12, 4, c.G, c.C), np.float32)
    df = evaluate({}, InputSpec(n_dyn=c.C, n_static=2), c, st, clim, tmp_path / "ev", n_starts=4, n_steps=2,
                  regions=("all",), externals={"ext": Ext()})
    e = df[df.model == "ext"]
    assert e.start.nunique() == 2 and e[e.channel == "tp"].rmse.isna().all() and e[e.channel != "tp"].rmse.notna().all()


def test_score_interior_only_without_forcing(cfg):
    """eval.score_interior_deg excludes the band from SCORES but does not force it with ERA5."""
    a = _args(cfg) + ["run_name=int_test", "train.epochs=1"]
    main(["train", "--config", "smoke.yaml", *a])
    run = Path(cfg["paths"]["out"]) / "int_test"
    main(["evaluate", "--config", "smoke.yaml", "--ckpt", str(run / "best.pt"), *a])
    main(["evaluate", "--config", "smoke.yaml", "--ckpt", str(run / "best.pt"), *a, "eval.score_interior_deg=1"])
    full = json.loads((run / "eval_persist" / "eval_config.json").read_text())
    intr = json.loads((run / "eval_persist_int1" / "eval_config.json").read_text())
    assert full["scored_area"] == "full domain" and intr["scored_area"].startswith("interior")
    assert full["boundary_forcing"] == intr["boundary_forcing"] == "none"
    f = pd.read_csv(run / "eval_persist" / "summary_rmse.csv"); i = pd.read_csv(run / "eval_persist_int1" / "summary_rmse.csv")
    assert not np.allclose(f.select_dtypes("number").values, i.select_dtypes("number").values)


def test_bench_and_efficiency_table(cfg):
    """`wfsea bench` times a 72 h rollout, reads history.json, and the script tabulates it."""
    import subprocess, sys
    a = _args(cfg) + ["run_name=bench_test", "train.epochs=1"]
    main(["train", "--config", "smoke.yaml", *a])
    run = Path(cfg["paths"]["out"]) / "bench_test"
    main(["bench", "--config", "smoke.yaml", "--ckpt", str(run / "best.pt"), "--n-runs", "2", *a])
    b = json.loads((run / "bench.json").read_text())
    assert b["infer_sec_per_forecast"] > 0 and b["n_params"] > 0 and b["train_epochs"] == 1
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, str(root / "scripts" / "efficiency_table.py"), str(run.parent),
                        "--runs", "bench_test"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "bench_test" in r.stdout


def test_maps_rmse_and_case_study(cfg):
    """`wfsea maps` writes the RMSE-per-grid-point maps and an automatically chosen case study."""
    a = _args(cfg) + ["run_name=maps_test", "train.epochs=1", "eval.maps_starts=2", "eval.tb_policy=mask"]
    main(["train", "--config", "smoke.yaml", *a])
    run = Path(cfg["paths"]["out"]) / "maps_test"
    main(["maps", "--config", "smoke.yaml", "--ckpt", str(run / "best.pt"), "eval.split=val", *a])
    m = run / "maps"
    for f in ("fig_rmse_map.png", "rmse_map.npz", "case.json"):
        assert (m / f).exists(), f
    info = json.loads((m / "case.json").read_text())
    assert len(info) == 1 and info[0]["start"] and len(info[0]["track"]) == 8 and "max ERA5" in info[0]["how"]
    for f in info[0]["files"]:
        assert (m / f).exists(), f
    # explicit cases, comma-separated
    main(["maps", "--config", "smoke.yaml", "--ckpt", str(run / "best.pt"), "eval.split=val", *a,
          "eval.maps_case='2023-01-01T06,2023-01-01T12'"])
    info = json.loads((m / "case.json").read_text())
    assert [i["how"].startswith("given") for i in info] == [True, True]
    assert info[0]["start"] != info[1]["start"]
    z = np.load(m / "rmse_map.npz")
    assert np.isfinite(z["t2m_24h"]).all() and (z["t2m_24h"] >= 0).all()


def test_make_figures_script(cfg, tmp_path):
    """scripts/make_figures.py draws the chapter-6 figures from evaluate outputs found automatically."""
    import subprocess, sys
    a = _args(cfg) + ["run_name=fig_test", "train.epochs=1"]
    main(["train", "--config", "smoke.yaml", *a])
    run = Path(cfg["paths"]["out"]) / "fig_test"
    main(["evaluate", "--config", "smoke.yaml", "--ckpt", str(run / "best.pt"), "eval.split=test", *a])
    root = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, str(root / "scripts" / "make_figures.py"), "--search", str(run.parent),
                        "--out", str(tmp_path / "figs"), "--runs", "fig_test", "--test-year", "2023"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    for f in ("fig_rmse_lead.png", "fig_acc_lead.png", "fig_diurnal.png", "fig_spectrum.png"):
        assert (tmp_path / "figs" / f).exists(), f


def test_multimesh_train_evaluate(cfg):
    """A multi-level mesh run trains, and evaluate rebuilds the same graph from the checkpoint config."""
    a = _args(cfg) + ["run_name=mm_test", "train.epochs=1", "graph.mesh_levels=[1,2]", "graph.edge_features=geo"]
    main(["train", "--config", "smoke.yaml", *a])
    run = Path(cfg["paths"]["out"]) / "mm_test"
    # evaluate WITHOUT the override: the graph must come from the checkpoint's own config
    main(["evaluate", "--config", "smoke.yaml", "--ckpt", str(run / "best.pt"), *_args(cfg), "eval.split=val"])
    assert (run / "eval_persist" / "summary_rmse.csv").exists()
    from wfsea.graph.mesh import build_graph_from_config
    from wfsea.models import load_checkpoint
    model, ccfg, *_ = load_checkpoint(run / "best.pt")
    base = build_graph_from_config(ccfg | {"graph": {**ccfg["graph"], "mesh_levels": [1]}}, model_lats := _ck_lats(run), _ck_lons(run))
    assert list(ccfg["graph"]["mesh_levels"]) == [1, 2]
    assert model.m2m_src.numel() > len(base.m2m_src)


def _ck_lats(run):
    import torch
    return torch.load(run / "best.pt", map_location="cpu", weights_only=False)["grid_lats"]


def _ck_lons(run):
    import torch
    return torch.load(run / "best.pt", map_location="cpu", weights_only=False)["grid_lons"]
