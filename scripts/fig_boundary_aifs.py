"""Thesis Figure 6.12 and the curve table behind it: lateral boundary forcing on the same interior.

Four curves per variable (t2m, u10, z500), mean RMSE over the test starts by lead time:
  v3*                      results/v3_star_r12/eval_mask_int2   (no forcing, scored on the interior)
  v4* + AIFS boundary      results/v4_star/eval_mask_bnd-aifs   (eval.boundary_source=aifs_open)
  v4* + ERA5 boundary      results/v4_star/eval_mask            (upper bound, future ERA5 in the band)
  ECMWF AIFS               results/v4_star/eval_mask_bnd-aifs   (model 'aifs_open')

Usage:
  python scripts/fig_boundary_aifs.py V3_INTERIOR_DIR V4_ERA5_DIR V4_AIFS_DIR OUT_PREFIX
writes OUT_PREFIX.png and OUT_PREFIX_curves.csv (with the number of finite starts behind each value).
AIFS Open Data has no pressure-level geopotential before 12 May 2026, so its z500 curve uses fewer starts;
the legend says so when that happens.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

COLS = ["model", "start", "lead_h", "channel", "region", "rmse"]
CH = ["t2m", "u10", "z500"]
UNITS = {"t2m": "K", "u10": "m/s", "z500": "m²/s²"}
STYLE = [("v3", "GNN-L-Sat-R12 (no boundary forcing)", "#1f5fbf", "-", 2.4),
         ("v4_aifs", "GNN-L-Sat-R12-BC, AIFS boundary", "#e08a1e", "-", 2.4),
         ("v4_era5", "GNN-L-Sat-R12-BC, ERA5 boundary (upper bound)", "#c23b22", "--", 1.8),
         ("aifs", "ECMWF AIFS", "#111111", ":", 1.8)]


def load(d: str) -> pd.DataFrame:
    x = pd.read_csv(Path(d) / "metrics_raw.csv", usecols=COLS)
    return x[(x.region == "all") & x.channel.isin(CH)]


def curves(v3_dir: str, era5_dir: str, aifs_dir: str) -> pd.DataFrame:
    a, e, v = load(aifs_dir), load(era5_dir), load(v3_dir)
    d = pd.concat([a.replace({"model": {"graphcast": "v4_aifs", "aifs_open": "aifs"}}),
                   e[e.model == "graphcast"].assign(model="v4_era5"),
                   v[v.model == "graphcast"].assign(model="v3")])
    d = d[d.model.isin([s[0] for s in STYLE])]
    return d.groupby(["model", "channel", "lead_h"]).rmse.agg(rmse="mean", n_starts="count").reset_index()


def plot(c: pd.DataFrame, out: Path) -> None:
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.3, "savefig.dpi": 200})
    n_all = int(c.n_starts.max())
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.0), constrained_layout=True)
    for ax, ch in zip(axes, CH):
        for m, name, col, ls, lw in STYLE:
            y = c[(c.model == m) & (c.channel == ch)].sort_values("lead_h")
            n = int(y.n_starts.min())
            label = name if n == n_all else f"{name} ({n} starts)"
            ax.plot(y.lead_h, y.rmse, ls, color=col, lw=lw, label=label if ch == "t2m" or n != n_all else None)
        ax.set_title(f"{ch} ({UNITS[ch]})"); ax.set_xticks([6, 24, 48, 72]); ax.set_ylim(bottom=0)
        ax.set_xlabel("lead time (h)")
        if ch != "t2m":
            extra = [(h, lab) for h, lab in zip(*ax.get_legend_handles_labels())]
            if extra:
                ax.legend(*zip(*extra), fontsize=8, frameon=False, loc="upper left")
    axes[0].set_ylabel("RMSE on the interior")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=4, fontsize=9, frameon=False)
    fig.suptitle(f"Lateral boundary forcing: same interior (2° band excluded), {n_all} test starts")
    fig.savefig(out); plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    v3_dir, era5_dir, aifs_dir, prefix = sys.argv[1:]
    c = curves(v3_dir, era5_dir, aifs_dir)
    c.to_csv(f"{prefix}_curves.csv", index=False)
    plot(c, Path(f"{prefix}.png"))
    print(c[c.lead_h.isin([24, 72])].round(3).to_string(index=False))
