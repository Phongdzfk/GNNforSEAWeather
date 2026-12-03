"""Moving-block bootstrap for the paired comparisons of Chapter 6.

The 120 evaluation starts are spaced about 2.5 days apart, so neighbouring starts share weather regimes and
their paired differences are correlated. Resampling single starts (iid bootstrap) then gives intervals that
are too narrow. This script resamples blocks of consecutive starts instead (moving-block bootstrap,
Künsch 1989) and prints both intervals side by side.

Usage:
  python scripts/block_bootstrap.py --block 5 --out block_bootstrap.md
Paths are set in JOBS below (one entry per thesis table row).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = ["t2m", "u10", "v10", "msl", "z500", "t850", "q850", "tp"]
T3 = ["t2m", "u10", "v10"]
SHORT, LONG = [6, 12, 18, 24], [48, 54, 60, 66, 72]
BASE = ("persistence", "climatology", "aifs", "aifs_open", "ifs_control")
COLS = ["model", "start", "lead_h", "channel", "region", "rmse"]
_cache: dict = {}


def load(path: str | Path, tag: str) -> pd.DataFrame:
    """Rows of region 'all' for the main variables; our model renamed to `tag`, baselines kept."""
    key = str(path)
    if key not in _cache:
        x = pd.read_csv(path, usecols=COLS)
        x = x[(x.region == "all") & x.channel.isin(TARGET)].drop(columns="region")
        x["lead_h"] = x.lead_h.astype(int)
        _cache[key] = x
    x = _cache[key].copy()
    x.loc[~x.model.isin(BASE), "model"] = tag
    return x


def per_start(a: pd.DataFrame, b: pd.DataFrame, chs, leads, kind="ratio") -> pd.Series:
    """Per-start mean over (lead, channel) of RMSE_a/RMSE_b − 1 ('ratio') or 1 − RMSE_b/RMSE_a ('reduction')."""
    a = a[a.channel.isin(chs) & a.lead_h.isin(leads)]
    b = b[b.channel.isin(chs) & b.lead_h.isin(leads)]
    m = a.merge(b, on=["start", "lead_h", "channel"], suffixes=("_a", "_b")).dropna(subset=["rmse_a", "rmse_b"])
    v = (m.rmse_a / m.rmse_b - 1) if kind == "ratio" else (1 - m.rmse_a / m.rmse_b)
    s = v.groupby(m.start).mean()
    s.index = pd.to_datetime(s.index)
    return s.sort_index()


def iid_ci(x: np.ndarray, rng, n_boot=2000):
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    return np.percentile(x[idx].mean(1), [2.5, 97.5])


def block_ci(x: np.ndarray, rng, block: int, n_boot=2000):
    """Moving-block bootstrap: concatenate random blocks of `block` consecutive starts, cut to len(x)."""
    n = len(x)
    block = max(1, min(block, n))
    nb = int(np.ceil(n / block))
    first = rng.integers(0, n - block + 1, size=(n_boot, nb))
    idx = (first[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n]
    return np.percentile(x[idx].mean(1), [2.5, 97.5])


def acf1(x: np.ndarray) -> float:
    x = x - x.mean()
    return float((x[1:] * x[:-1]).sum() / (x * x).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="/mnt/user-data/uploads/results test")
    ap.add_argument("--val", default="/mnt/user-data/uploads/results")
    ap.add_argument("--val2", default="/mnt/user-data/uploads/results val")
    ap.add_argument("--mm", default="/mnt/user-data/uploads/results multi mesh")
    ap.add_argument("--bnd", default="/mnt/user-data/uploads/resultss")
    ap.add_argument("--block", type=int, default=5)
    ap.add_argument("--out", default="block_bootstrap.md")
    a = ap.parse_args()
    T, V, V2, MM, BND = map(Path, (a.test, a.val, a.val2, a.mm, a.bnd))
    raw = "metrics_raw.csv"

    v3t = lambda: load(T / "v3_star_r12/eval_mask" / raw, "v3*")
    v3i = lambda: load(T / "v3_star_r12/eval_mask_int2" / raw, "v3*")
    v3v = lambda: load(V2 / "v3_star_r12/eval_mask" / raw, "v3*")
    a0 = lambda: load(V / "v2_short/eval_mask" / raw, "A0")
    sel = lambda m: (lambda d: d[d.model == m])

    # (table, row label, model-frame thunk, model, ref-frame thunk, ref, channels, kind)
    J = []
    for name, f in (("v3_s2", T / "v3_s2_rollout12/eval_persist"), ("v2", T / "v2/eval_persist"),
                    ("U-Net", T / "unet_v2/eval_persist"), ("B0", T / "graphcast_baseline/eval_persist")):
        for vn, chs in (("t2m,u10,v10", T3), ("all 8", TARGET)):
            J.append(("6.6", f"{name} | {vn}", lambda f=f, n=name: load(f / raw, n), name, v3t, "v3*", chs, "ratio"))
    for e in ("aifs", "ifs_control"):
        for vn, chs in (("t2m,u10,v10", T3), ("all 8", TARGET)):
            J.append(("6.6", f"{e} | {vn}", v3t, e, v3t, "v3*", chs, "ratio"))
    for name, f in (("B0", T / "graphcast_baseline/eval_persist"), ("v2", T / "v2/eval_persist")):
        J.append(("text 6.3", f"reduction vs {name} | t2m,u10,v10", v3t, "v3*", lambda f=f, n=name: load(f / raw, n), name, T3, "reduction"))
    for name, f in (("v4*+AIFS", BND / "v4_star/eval_mask_bnd-aifs"), ("v4*+ERA5", T / "v4_star/eval_mask")):
        for vn, chs in (("t2m,u10,v10", T3), ("all 8", TARGET)):
            J.append(("6.12", f"{name} | {vn}", lambda f=f, n=name: load(f / raw, n), name, v3i, "v3*", chs, "ratio"))
    for vn, chs in (("t2m,u10,v10", T3), ("all 8", TARGET)):
        J.append(("6.12", f"AIFS interior | {vn}", lambda: load(BND / "v4_star/eval_mask_bnd-aifs" / raw, "x"), "aifs_open", v3i, "v3*", chs, "ratio"))
    for name, f in (("v3_s2", V / "v3_s2_rollout12/eval_persist"), ("v3", V / "v3_rollout12/eval_persist")):
        for vn, chs in (("t2m,u10,v10", T3), ("all 8", TARGET)):
            J.append(("6.4 (val)", f"{name} | {vn}", lambda f=f, n=name: load(f / raw, n), name, v3v, "v3*", chs, "ratio"))
    rr = lambda: load(MM / "abl_multimesh/eval_mask" / raw, "R")
    for vn, chs in (("t2m,u10,v10", T3), ("all 8", TARGET), ("t2m", ["t2m"]), ("u10", ["u10"]), ("v10", ["v10"])):
        J.append(("6.2/6.3 (val)", f"R vs A0 | {vn}", rr, "R", a0, "A0", chs, "ratio"))
    J.append(("6.2 (val)", "F1+dropout vs no sat | t2m,u10,v10",
              lambda: load(V / "f1_concat_sd/eval_mask" / raw, "F1sd"), "F1sd",
              lambda: load(V / "abl_no_sat/eval_mask" / raw, "A2"), "A2", T3, "ratio"))

    rng = np.random.default_rng(0)
    lines = [f"Paired Δ% (mean over starts), 95% CI: iid bootstrap vs moving-block bootstrap (block = {a.block} "
             "consecutive starts), 2,000 resamples. ACF1 = lag-1 autocorrelation of the per-start differences.\n",
             "| table | row | leads | mean | iid CI | block CI | n | better | ACF1 | block×2 CI |", "|---|---|---|---|---|---|---|---|---|---|"]
    for tab, row, fa, ma, fb, mb, chs, kind in J:
        try:
            da, db = fa(), fb()
        except FileNotFoundError as err:
            print("[skip]", row, err); continue
        da, db = da[da.model == ma], db[db.model == mb]
        for ln, leads in (("6–24 h", SHORT), ("48–72 h", LONG)):
            s = per_start(da, db, chs, leads, kind)
            if s.empty:
                continue
            x = s.to_numpy()
            ci_i, ci_b, ci_10 = iid_ci(x, rng), block_ci(x, rng, a.block), block_ci(x, rng, 2 * a.block)
            better = int((x < 0).sum()) if kind == "ratio" else int((x > 0).sum())
            f = lambda c: f"[{100 * c[0]:+.1f}; {100 * c[1]:+.1f}]"
            lines.append(f"| {tab} | {row} | {ln} | {100 * x.mean():+.1f}% | {f(ci_i)} | {f(ci_b)} | {len(x)} | "
                         f"{better} | {acf1(x):.2f} | {f(ci_10)} |")
            print(lines[-1], flush=True)
    Path(a.out).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
