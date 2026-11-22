"""Chapter-6 figures from the evaluation outputs (CPU only; the map figures come from `wfsea maps`).

  python scripts/make_figures.py --test <test results dir> --val <val results dir> [<val dir> ...] --out figures/

<test>/<run>/eval_<policy>/metrics_raw.csv (+ spectrum.csv) as written by `wfsea evaluate` — the same folders
analyze_eval.py reads. --val dirs are searched for the scaling runs (v2, v2_wide, v2_wider, graphcast_baseline).
Every figure is drawn from those files only; the numbers on it match the tables of analyze_eval.py.

  fig_rmse_lead.png    RMSE vs lead, 6 variables, all models + persistence/climatology + AIFS/IFS
  fig_acc_lead.png     ACC vs lead, 4 variables
  fig_paired.png       Δ% RMSE vs the main model per start, bootstrap 95% CI (t2m/u10/v10; 6–24 h, 48–72 h)
  fig_regions.png      RMSE by region (t2m, u10) at +24/+72 h
  fig_diurnal.png      t2m RMSE by valid local hour (UTC+7)
  fig_spectrum.png     t2m power spectrum at +48 h (blurring)
  fig_boundary.png     v4* (ERA5 boundary) vs v3* on the same interior
  fig_scaling.png      val RMSE vs number of parameters (no rollout fine-tune)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_eval import load, paired  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "savefig.dpi": 200})

# display name, colour, line style, width — one look per model across every figure
STYLE = {
    "v3_star_r12": ("v3* (model chính)", "#1f5fbf", "-", 2.6),
    "v3_s2_rollout12": ("v3_s2 (không cải tiến vệ tinh)", "#7fa8e0", "-", 1.6),
    "v2": ("v2 (1,35M)", "#e08a1e", "-", 1.6),
    "unet_v2": ("U-Net", "#3a9a5b", "-", 1.6),
    "graphcast_baseline": ("B0 (dự án cũ)", "#9a9a9a", "-", 1.6),
    "persistence": ("Persistence", "#bbbbbb", ":", 1.4),
    "climatology": ("Climatology", "#777777", "--", 1.4),
    "aifs": ("ECMWF AIFS", "#111111", "-", 2.0),
    "ifs_control": ("ECMWF IFS control (30 lần)", "#555555", "-.", 1.6),
    "v4_star": ("v4* (biên ERA5, cận trên)", "#c23b22", "-", 2.0),
}
UNITS = {"t2m": "K", "u10": "m/s", "v10": "m/s", "msl": "Pa", "z500": "m²/s²", "t850": "K", "q850": "kg/kg", "tp": "m"}
MAIN = "v3_star_r12"


def style(m):
    return STYLE.get(m, (m, None, "-", 1.4))


def lead_curves(d, models, chans, metric, path, title, ncols=3):
    allr = d[d.region == "all"]
    n = len(chans); nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.3 * ncols, 3.3 * nrows), constrained_layout=True, squeeze=False)
    for ax, ch in zip(axes.ravel(), chans):
        for m in models:
            if m == "persistence":      # oscillates with the diurnal cycle and hides the models; it is in the tables
                continue
            s = allr[(allr.model == m) & (allr.channel == ch)].dropna(subset=["rmse"])
            if s.empty:
                continue
            if metric == "rmse":
                y = s.groupby("lead_h").rmse.mean()
            else:
                g = s.groupby("lead_h")[["acc_num", "acc_ff", "acc_oo"]].sum()
                y = g.acc_num / np.sqrt(g.acc_ff * g.acc_oo + 1e-30)
                if m == "climatology":
                    continue
            name, c, ls, lw = style(m)
            ax.plot(y.index, y.values, ls, color=c, lw=lw, label=name)
        ax.set_title(f"{ch} ({UNITS.get(ch, '')})" if metric == "rmse" else ch)
        ax.set_xticks([6, 24, 48, 72]); ax.set_xlabel("hạn dự báo (h)")
        if metric == "rmse":
            ax.set_ylim(bottom=0)
    for ax in axes.ravel()[n:]:
        ax.axis("off")
    h, l = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=min(5, len(l)), fontsize=8, frameon=False)
    fig.suptitle(title)
    fig.savefig(path); plt.close(fig)


def fig_paired(d, models, path, ref=MAIN):
    rng = np.random.default_rng(0)
    rows = []
    for m in models:
        if m == ref or m in ("persistence", "climatology"):
            continue
        for b, leads in (("6–24 h", [6, 12, 18, 24]), ("48–72 h", [48, 54, 60, 66, 72])):
            mu, lo, hi, _ = paired(d, m, ref, ["t2m", "u10", "v10"], leads, rng)
            if np.isfinite(mu):
                rows.append((m, b, mu, lo, hi))
    if not rows:
        return
    r = pd.DataFrame(rows, columns=["model", "bin", "mu", "lo", "hi"])
    order = [m for m in models if m in set(r.model)]
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(order) + 1.6), constrained_layout=True)
    for k, (b, off, mk) in enumerate((("6–24 h", -0.15, "o"), ("48–72 h", 0.15, "s"))):
        s = r[r.bin == b].set_index("model").reindex(order)
        y = np.arange(len(order)) + off
        ax.errorbar(s.mu, y, xerr=[s.mu - s.lo, s.hi - s.mu], fmt=mk, color=["#1f5fbf", "#c23b22"][k],
                    capsize=3, label=b)
        for yy, v in zip(y, s.mu):
            if np.isfinite(v):
                ax.annotate(f"{v:+.1f}%", (v, yy), textcoords="offset points", xytext=(6, 3), fontsize=7)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([style(m)[0] for m in order]); ax.invert_yaxis()
    ax.set_xlabel(f"Δ% RMSE so với {style(ref)[0]} (t2m, u10, v10) — dương = kém hơn, âm = tốt hơn")
    ax.legend(title="hạn", fontsize=8)
    ax.set_title("So cặp từng lần khởi đầu, khoảng tin cậy bootstrap 95%")
    fig.savefig(path); plt.close(fig)


def fig_regions(d, path, models=(MAIN, "aifs", "climatology")):
    regs = ["sea", "plain", "mountain"]
    names = {"sea": "biển", "plain": "đồng bằng", "mountain": "núi"}
    sub = d[d.region.isin(regs) & d.lead_h.isin([24, 72]) & d.channel.isin(["t2m", "u10"])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    for ax, ch in zip(axes, ["t2m", "u10"]):
        x = np.arange(len(regs) * 2); w = 0.8 / len(models)
        for k, m in enumerate(models):
            s = sub[(sub.model == m) & (sub.channel == ch)].groupby(["region", "lead_h"]).rmse.mean()
            vals = [s.get((rg, L), np.nan) for rg in regs for L in (24, 72)]
            name, c, _, _ = style(m)
            ax.bar(x + (k - (len(models) - 1) / 2) * w, vals, w, color=c, label=name)
        ax.set_xticks(x); ax.set_xticklabels([f"{names[rg]}\n+{L} h" for rg in regs for L in (24, 72)])
        ax.set_title(f"RMSE {ch} ({UNITS[ch]})"); ax.grid(axis="x")
    axes[0].legend(fontsize=8)
    fig.suptitle("Sai số theo vùng (test 2026)")
    fig.savefig(path); plt.close(fig)


def fig_diurnal(d, models, path):
    tt = d[(d.region == "all") & (d.channel == "t2m")].copy()
    tt["h"] = ((pd.to_datetime(tt.start) + pd.to_timedelta(tt.lead_h, unit="h")).dt.hour + 7) % 24
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    for m in models:
        s = tt[tt.model == m].dropna(subset=["rmse"]).groupby("h").rmse.mean()
        if s.empty:
            continue
        name, c, ls, lw = style(m)
        ax.plot(s.index, s.values, ls, marker="o", color=c, lw=lw, label=name)
    ax.set_xticks([1, 7, 13, 19]); ax.set_xticklabels(["01 h", "07 h", "13 h", "19 h"])
    ax.set_xlabel("giờ địa phương của thời điểm dự báo (UTC+7)"); ax.set_ylabel("RMSE t2m (K)"); ax.set_ylim(bottom=0)
    ax.set_title("Sai số t2m theo giờ trong ngày (trung bình mọi hạn)"); ax.legend(fontsize=8)
    fig.savefig(path); plt.close(fig)


def fig_spectrum(test: Path, runs: dict, path):
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    seen = set()
    for run, pol in runs.items():
        f = test / run / f"eval_{pol}" / "spectrum.csv"
        if not f.exists():
            continue
        s = pd.read_csv(f)
        for series, g in s.groupby("series"):
            key = run if series not in ("truth", "persistence", "climatology", "aifs", "ifs_control") else series
            if key in seen or series in ("climatology", "persistence"):
                continue
            seen.add(key)
            g = g[(g.k > 0) & (g.k <= 79)].sort_values("k")   # k > 79 = corners of the 159×201 box, not isotropic
            name, c, ls, lw = ("ERA5 (đáp án)", "#000000", "--", 1.6) if series == "truth" else style(key)
            ax.loglog(g.k, g.power, ls, color=c, lw=lw, label=name)
    ax.set_xlabel("số sóng k (bước lưới 0,25° ≈ 27 km; bước sóng ≈ 5500 km / k)"); ax.set_ylabel("năng lượng")
    ax.set_title("Phổ năng lượng t2m ở +48 h: đường thấp hơn ERA5 ở k lớn = dự báo bị làm mờ")
    ax.legend(fontsize=8)
    fig.savefig(path); plt.close(fig)


def fig_boundary(test: Path, path):
    a = test / "v4_star" / "eval_mask" / "metrics_raw.csv"
    b = test / MAIN / "eval_mask_int2" / "metrics_raw.csv"
    if not (a.exists() and b.exists()):
        print("[skip] boundary figure"); return
    d4, d3 = pd.read_csv(a), pd.read_csv(b)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
    for ax, ch in zip(axes, ["t2m", "u10", "z500"]):
        for d, m in ((d3, MAIN), (d4, "v4_star")):
            s = d[(d.region == "all") & (d.channel == ch) & ~d.model.isin(["persistence", "climatology"])]
            y = s.groupby("lead_h").rmse.mean()
            name, c, ls, lw = style(m)
            ax.plot(y.index, y.values, ls, color=c, lw=lw, label=name)
        ax.set_title(f"{ch} ({UNITS[ch]})"); ax.set_xticks([6, 24, 48, 72]); ax.set_ylim(bottom=0)
        ax.set_xlabel("hạn dự báo (h)")
    axes[0].legend(fontsize=8)
    fig.suptitle("Ảnh hưởng của biên miền: chấm trên cùng vùng bên trong (bỏ dải 2°)")
    fig.savefig(path); plt.close(fig)


def fig_scaling(val_dirs, path, runs=("graphcast_baseline", "v2", "v2_wide", "v2_wider")):
    pts = []
    for r in runs:
        for root in val_dirs:
            f = Path(root) / r / "eval_persist" / "metrics_raw.csv"
            if f.exists():
                cfgf = f.with_name("eval_config.json")
                n = json.loads(cfgf.read_text()).get("n_params") if cfgf.exists() else None
                d = pd.read_csv(f)
                ours = [m for m in d.model.unique() if m not in ("persistence", "climatology")]
                d = d[d.model.isin(ours) & (d.region == "all")]
                for ch in ("t2m", "u10"):
                    for L in (24, 72):
                        pts.append((r, n, ch, L, d[(d.channel == ch) & (d.lead_h == L)].rmse.mean(), d.start.nunique()))
                break
    p = pd.DataFrame(pts, columns=["run", "n_params", "ch", "lead", "rmse", "n_starts"]).dropna(subset=["n_params"])
    if p.run.nunique() < 2:
        print("[skip] scaling figure (need ≥2 runs with eval_config n_params)"); return
    names = {"graphcast_baseline": "B0", "v2": "v2", "v2_wide": "S1", "v2_wider": "S2"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for ax, ch in zip(axes, ["t2m", "u10"]):
        for L, c in ((24, "#7fa8e0"), (72, "#1f5fbf")):
            s = p[(p.ch == ch) & (p.lead == L)].sort_values("n_params")
            ax.plot(s.n_params / 1e6, s.rmse, "-o", color=c, label=f"+{L} h")
            for _, row in s.iterrows():
                ax.annotate(names.get(row.run, row.run), (row.n_params / 1e6, row.rmse), textcoords="offset points",
                            xytext=(4, 4), fontsize=8)
        ax.set_xscale("log"); ax.set_xlabel("số tham số (triệu, thang log)"); ax.set_ylabel(f"RMSE {ch} ({UNITS[ch]})")
        ax.set_title(ch); ax.legend(fontsize=8)
    starts = sorted(set(p.n_starts))
    fig.suptitle(f"Sai số theo cỡ model trên val 2025 (chưa fine-tune rollout; {'/'.join(map(str, starts))} lần khởi đầu)")
    fig.savefig(path); plt.close(fig)
    p.to_csv(Path(path).with_suffix(".csv"), index=False)


def auto_view(search, year: str, view: Path) -> Path | None:
    """Gather every <run>/eval_<policy>/ whose first start is in `year` under `search` into one folder of links."""
    found = {}
    for root in search:
        hits = []
        for dp, dirs, fs in os.walk(root, followlinks=True):
            dirs[:] = [x for x in dirs if x not in ("_test_view", "_val_view")]   # our own link folders
            if Path(dp).name.startswith("eval_") and "start_times.json" in fs:
                hits.append(Path(dp) / "start_times.json")
        for f in sorted(hits):
            try:
                first = json.loads(f.read_text())[0]
            except Exception:
                continue
            if str(first).startswith(year) and (f.parent / "metrics_raw.csv").exists():
                key = (f.parent.parent.name, f.parent.name)
                if key in found:
                    print(f"[auto] {key} found twice, keeping {found[key]} (ignoring {f.parent})")
                    continue
                found[key] = f.parent
    if not found:
        return None
    for (run, ev), src in found.items():
        (view / run).mkdir(parents=True, exist_ok=True)
        dst = view / run / ev
        if not dst.exists():
            dst.symlink_to(src, target_is_directory=True)
    print(f"[auto] {year}: " + ", ".join(f"{r}/{e}" for r, e in sorted(found)))
    return view


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default=None, help="test results dir (default: found under --search, starts in 2026)")
    ap.add_argument("--val", nargs="*", default=None, help="val results dirs (default: found under --search, 2025)")
    ap.add_argument("--search", nargs="*", default=["/kaggle/input", "/kaggle/working"])
    ap.add_argument("--test-year", default="2026")
    ap.add_argument("--val-year", default="2025")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--runs", nargs="+", default=[f"{MAIN}:mask", "v3_s2_rollout12", "v2", "unet_v2", "graphcast_baseline"])
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.test is None:
        v = auto_view(a.search, a.test_year, out / "_test_view")
        if v is None:
            raise SystemExit(f"no {a.test_year} evaluation folders under {a.search} — attach the test evaluation output")
        a.test = str(v)
    if a.val is None:
        v = auto_view(a.search, a.val_year, out / "_val_view")
        a.val = [str(v)] if v else []
    test = Path(a.test)
    d = load(test, a.runs, "persist")
    d["lead_h"] = d.lead_h.astype(int)
    runs = [r.partition(":")[0] for r in a.runs]
    models = [m for m in runs if m in set(d.model)] + [m for m in ("persistence", "climatology", "aifs", "ifs_control")
                                                      if m in set(d.model)]
    lead_curves(d, models, ["t2m", "u10", "v10", "msl", "z500", "t850"], "rmse", out / "fig_rmse_lead.png",
                "RMSE theo hạn dự báo — test 2026 (120 lần khởi đầu)")
    lead_curves(d, models, ["t2m", "u10", "msl", "z500"], "acc", out / "fig_acc_lead.png",
                "ACC theo hạn dự báo — test 2026", ncols=2)
    fig_paired(d, models, out / "fig_paired.png")
    fig_regions(d, out / "fig_regions.png")
    fig_diurnal(d, [MAIN, "graphcast_baseline", "aifs", "climatology"], out / "fig_diurnal.png")
    fig_spectrum(test, {MAIN: "mask", "graphcast_baseline": "persist", "unet_v2": "persist"}, out / "fig_spectrum.png")
    fig_boundary(test, out / "fig_boundary.png")
    if a.val:
        fig_scaling(a.val, out / "fig_scaling.png")
    print("wrote", sorted(p.name for p in out.glob("fig_*")))


if __name__ == "__main__":
    main()
