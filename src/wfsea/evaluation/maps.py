"""Map figures for the thesis (chapter 6) — run on Kaggle with the checkpoint and the test cache.

`wfsea maps --config configs/v2.yaml --ckpt v3_star_r12/best.pt eval.split=test eval.tb_policy=mask` writes
<out>/<run>/maps/:
  rmse_map.npz / fig_rmse_map.png   RMSE per grid point (t2m, 10 m wind speed) at +24 h and +72 h over
                                    `maps_starts` evenly spaced starts
  fig_case_wind_<YYYYMMDDHH>.png    case studies: `maps_case` = comma-separated ISO starts, plus "auto" (the start
                                    whose ERA5 10 m wind at +48 h is the strongest of the split); empty = auto only.
                                    ERA5 vs forecast wind speed + MSL contours at +24/+48/+72 h, zoomed on the storm
  fig_case_track_<YYYYMMDDHH>.png   storm centre (MSL minimum followed from the ERA5 wind maximum) ERA5 vs forecast,
                                    position error (km) and central pressure by lead
  case.json                         one entry per case: start, how it was chosen, track errors
Coastlines are drawn from the land-sea mask (0.5 contour) → no cartopy needed.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from wfsea.constants import channel_name
from wfsea.evaluation.rollout import evenly_spaced_starts, rollout

EARTH_KM = 6371.0


def _idx(cache, name):
    names = [channel_name(v, l) for v, l in cache.channels]
    return names.index(name) if name in names else None


def _phys(stats, cache, a):
    return stats.denorm(np.asarray(a, dtype=np.float32), cache.channels)


def _static(cache, stats, name):
    names = list(cache.meta.get("static_vars") or [])
    if name not in names:
        return None
    return cache.static[:, names.index(name)] * stats.std[name] + stats.mean[name]


def interior_mask(lats, lons, width_deg=2.0):
    """Points at least width_deg from the domain edge (capped at a quarter of the domain, for tiny test domains)."""
    width_deg = min(width_deg, np.ptp(lats) / 4, np.ptp(lons) / 4)
    la, lo = np.meshgrid(lats, lons, indexing="ij")
    return ((la >= lats.min() + width_deg) & (la <= lats.max() - width_deg)
            & (lo >= lons.min() + width_deg) & (lo <= lons.max() - width_deg)).ravel()


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.deg2rad(lat1), np.deg2rad(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.deg2rad(lon2 - lon1) / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(a))


def pick_case(cache, stats, n_steps, lead_steps=8, stride=2, width_deg=2.0):
    """Start whose ERA5 10 m wind speed at +lead (interior) is the highest of the split."""
    iu, iv = _idx(cache, "u10"), _idx(cache, "v10")
    inside = interior_mask(cache.lats, cache.lons, width_deg)
    st = cache.mm["state"]
    best, best_t = -1.0, None
    for t0 in cache.valid_starts(n_future=n_steps)[::stride]:
        x = _phys(stats, cache, st[int(t0) + lead_steps])
        s = np.hypot(x[:, iu], x[:, iv])[inside].max()
        if s > best:
            best, best_t = float(s), int(t0)
    return best_t, best


def storm_centre(msl, lats, lons, near=None, radius_deg=6.0, inside=None):
    """(lat, lon, min msl) of the MSL minimum — within radius_deg of `near` when given."""
    H, W = len(lats), len(lons)
    la, lo = np.meshgrid(lats, lons, indexing="ij")
    ok = np.ones(H * W, bool) if inside is None else inside.copy()
    if near is not None:
        ok &= (np.abs(la.ravel() - near[0]) <= radius_deg) & (np.abs(lo.ravel() - near[1]) <= radius_deg)
    m = np.where(ok, msl, np.inf)
    i = int(np.argmin(m))
    return float(la.ravel()[i]), float(lo.ravel()[i]), float(msl[i])


def _coast(ax, lsm2d, lats, lons):
    if lsm2d is not None:
        ax.contour(lons, lats, lsm2d, levels=[0.5], colors="k", linewidths=0.5)


def make_maps(model, cache, spec, stats, out_dir, device="cpu", n_steps=12, tb_policy="mask", bmask=None,
              n_starts=60, case=None, label="v3*"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    lats, lons = cache.lats, cache.lons
    H, W = len(lats), len(lons)
    it, iu, iv, im = (_idx(cache, n) for n in ("t2m", "u10", "v10", "msl"))
    lsm = _static(cache, stats, "lsm")
    lsm2d = None if lsm is None else lsm.reshape(H, W)
    st = cache.mm["state"]
    hours = lambda k: 6 * (k + 1)
    leads = {hours(min(3, n_steps - 1)): min(3, n_steps - 1), hours(n_steps - 1): n_steps - 1}   # ≈ +24 h, last

    # ---- 1. RMSE maps over many starts ---------------------------------------------------------
    se = {(v, L): np.zeros(H * W) for v in ("t2m", "wind") for L in leads}
    starts = evenly_spaced_starts(cache.valid_starts(n_future=n_steps), n_starts)
    for k, t0 in enumerate(starts):
        fc = _phys(stats, cache, rollout(model, cache, spec, int(t0), n_steps, tb_policy, device, bmask))
        for L, s in leads.items():
            tr = _phys(stats, cache, st[int(t0) + s + 1])
            se[("t2m", L)] += (fc[s, :, it] - tr[:, it]) ** 2
            se[("wind", L)] += (np.hypot(fc[s, :, iu], fc[s, :, iv]) - np.hypot(tr[:, iu], tr[:, iv])) ** 2
        print(f"[maps] rmse start {k + 1}/{len(starts)}", flush=True)
    rmse = {f"{v}_{L}h": np.sqrt(a / len(starts)).reshape(H, W) for (v, L), a in se.items()}
    np.savez_compressed(out / "rmse_map.npz", lats=lats, lons=lons, n_starts=len(starts), **rmse)
    fig, axes = plt.subplots(2, 2, figsize=(11, 8.2), constrained_layout=True)
    for r, (v, unit, cmap) in enumerate((("t2m", "K", "magma_r"), ("wind", "m/s", "viridis_r"))):
        vmax = float(np.nanpercentile(rmse[f"{v}_{max(leads)}h"], 99))
        for c, L in enumerate(leads):
            ax = axes[r, c]
            pm = ax.pcolormesh(lons, lats, rmse[f"{v}_{L}h"], cmap=cmap, vmin=0, vmax=vmax, shading="auto")
            _coast(ax, lsm2d, lats, lons)
            ax.set_title(f"RMSE {'t2m' if v == 't2m' else 'tốc độ gió 10 m'} · +{L} h")
            ax.set_aspect("equal")
            fig.colorbar(pm, ax=ax, shrink=0.8, label=unit)
    fig.suptitle(f"{label}: RMSE theo điểm lưới, {len(starts)} lần khởi đầu "
                 f"({str(cache.times[starts[0]])[:10]} → {str(cache.times[starts[-1]])[:10]})")
    fig.savefig(out / "fig_rmse_map.png", dpi=200); plt.close(fig)

    # ---- 2. case studies ----------------------------------------------------------------------
    cases = [c.strip() for c in str(case).split(",") if c.strip()] if case else []
    todo = []
    valid = cache.valid_starts(n_future=n_steps)
    for c in cases:
        if c == "auto":
            continue
        want = np.datetime64(c)
        t = int(valid[np.argmin(np.abs(cache.times[valid] - want))])       # nearest start with a full 72 h of truth
        if abs(cache.times[t] - want) > np.timedelta64(1, "D"):
            print(f"[maps] WARNING case {c} is outside this split; using {str(cache.times[t])[:13]}", flush=True)
        todo.append((t, f"given ({c})", None))
    if not todo or "auto" in cases:
        t, pk = pick_case(cache, stats, n_steps, lead_steps=min(8, n_steps))
        todo.append((t, f"max ERA5 10 m wind at +{6 * min(8, n_steps)} h over the interior (2° band excluded)", pk))
    infos = []
    for t0, how, peak in todo:
        tag = str(cache.times[t0])[:13].replace("-", "").replace("T", "")
        infos.append(_case_study(model, cache, spec, stats, out, device, n_steps, tb_policy, bmask, label, t0, how, peak,
                                 tag, lsm2d, plt, it, iu, iv, im, n_rmse=len(starts)))
    (out / "case.json").write_text(json.dumps(infos, indent=2))
    return out



def _case_study(model, cache, spec, stats, out, device, n_steps, tb_policy, bmask, label, t0, how, peak, tag,
                lsm2d, plt, it, iu, iv, im, n_rmse, zoom_deg=12.0):
    """One start: storm-centre track (ERA5 vs forecast) and wind/MSL maps zoomed on the storm; returns its case.json entry."""
    lats, lons = cache.lats, cache.lons
    H, W = len(lats), len(lons)
    st = cache.mm["state"]
    hours = lambda k: 6 * (k + 1)
    fc = _phys(stats, cache, rollout(model, cache, spec, t0, n_steps, tb_policy, device, bmask))
    tr = np.stack([_phys(stats, cache, st[t0 + k + 1]) for k in range(n_steps)])
    keep = [i for i in (it, iu, iv, im) if i is not None]
    np.savez_compressed(out / f"case_{tag}.npz", lats=lats, lons=lons, t0=str(cache.times[t0]),
                        channels=np.array(["t2m", "u10", "v10", "msl"])[[i is not None for i in (it, iu, iv, im)]],
                        fc=fc[:, :, keep], truth=tr[:, :, keep])
    spd_f, spd_t = np.hypot(fc[..., iu], fc[..., iv]), np.hypot(tr[..., iu], tr[..., iv])

    # storm centre = MSL minimum, followed both ways from the strongest-wind point at ≈ +48 h
    inside = interior_mask(lats, lons)
    la_g, lo_g = np.repeat(lats, W), np.tile(lons, H)
    kref = min(7, n_steps - 1)
    j = int(np.argmax(np.where(inside, spd_t[kref], -1)))
    centres, near = {}, (float(la_g[j]), float(lo_g[j]))
    for k in list(range(kref, n_steps)) + list(range(kref - 1, -1, -1)):
        if k == kref - 1:
            near = centres[kref][:2]
        centres[k] = storm_centre(tr[k, :, im], lats, lons, near=near, inside=inside)
        near = centres[k][:2]
    track = []
    for k in range(n_steps):
        ct = centres[k]
        cf = storm_centre(fc[k, :, im], lats, lons, near=ct[:2], inside=inside)
        track.append({"lead_h": hours(k), "era5": ct, "forecast": cf,
                      "err_km": float(haversine_km(ct[0], ct[1], cf[0], cf[1])),
                      "max_wind_era5": float(spd_t[k][inside].max()), "max_wind_fc": float(spd_f[k][inside].max())})
    tla, tlo = np.array([centres[k][0] for k in range(n_steps)]), np.array([centres[k][1] for k in range(n_steps)])
    box = (max(lons.min(), tlo.min() - zoom_deg), min(lons.max(), tlo.max() + zoom_deg),
           max(lats.min(), tla.min() - zoom_deg), min(lats.max(), tla.max() + zoom_deg))

    # wind speed (colour) + MSL (contours) at ≈ +24/+48/+72 h, zoomed on the track
    show = {hours(k): k for k in sorted({min(3, n_steps - 1), min(7, n_steps - 1), n_steps - 1})}
    vmax = float(np.nanpercentile(spd_t, 99.9))
    fig, axes = plt.subplots(3, len(show), figsize=(4.6 * len(show), 12), constrained_layout=True, squeeze=False)
    for c, (L, s) in enumerate(show.items()):
        rows = (("ERA5", spd_t[s], tr[s, :, im], "viridis", 0, vmax),
                (label, spd_f[s], fc[s, :, im], "viridis", 0, vmax),
                (f"{label} − ERA5", spd_f[s] - spd_t[s], None, "RdBu_r", -vmax / 2, vmax / 2))
        for r, (name, f, p, cmap, lo, hi) in enumerate(rows):
            ax = axes[r, c]
            pm = ax.pcolormesh(lons, lats, f.reshape(H, W), cmap=cmap, vmin=lo, vmax=hi, shading="auto")
            if p is not None:
                cs = ax.contour(lons, lats, p.reshape(H, W) / 100, levels=np.arange(950, 1030, 4),
                                colors="w", linewidths=0.6)
                ax.clabel(cs, fontsize=6, fmt="%d")
            _coast(ax, lsm2d, lats, lons)
            ax.plot(centres[s][1], centres[s][0], "x", color="k" if r == 2 else "w", ms=8, mew=2)
            ax.set_xlim(box[0], box[1]); ax.set_ylim(box[2], box[3]); ax.set_aspect("equal")
            ax.set_title(f"{name} · +{L} h ({str(cache.times[t0] + np.timedelta64(L, 'h'))[:13]}Z)", fontsize=9)
            if c == len(show) - 1:
                fig.colorbar(pm, ax=ax, shrink=0.8, label="m/s")
    fig.suptitle(f"Khởi đầu {str(cache.times[t0])[:13]}Z — tốc độ gió 10 m (màu), MSL hPa (đường trắng), × = tâm ERA5")
    fig.savefig(out / f"fig_case_wind_{tag}.png", dpi=200); plt.close(fig)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)
    _coast(a1, lsm2d, lats, lons)
    a1.plot(tlo, tla, "k-o", ms=3, label="ERA5")
    a1.plot([t["forecast"][1] for t in track], [t["forecast"][0] for t in track], "-o", color="tab:blue", ms=3, label=label)
    a1.annotate("+6 h", (tlo[0], tla[0]), textcoords="offset points", xytext=(4, 4), fontsize=8)
    a1.annotate(f"+{hours(n_steps - 1)} h", (tlo[-1], tla[-1]), textcoords="offset points", xytext=(4, 4), fontsize=8)
    a1.set_xlim(box[0], box[1]); a1.set_ylim(box[2], box[3]); a1.set_aspect("equal")
    a1.legend(); a1.set_title("Đường đi tâm áp thấp (MSL nhỏ nhất), 6 h một điểm")
    lh = [t["lead_h"] for t in track]
    a2.plot(lh, [t["err_km"] for t in track], "-o", color="tab:blue", label="sai số vị trí tâm (km)")
    a2.set_xlabel("hạn dự báo (h)"); a2.set_ylabel("km"); a2.set_xticks(lh)
    a3 = a2.twinx()
    a3.plot(lh, [t["era5"][2] / 100 for t in track], "k--", label="MSL tâm ERA5 (hPa)")
    a3.plot(lh, [t["forecast"][2] / 100 for t in track], "--", color="tab:blue", label=f"MSL tâm {label} (hPa)")
    a3.set_ylabel("hPa")
    h1, l1 = a2.get_legend_handles_labels(); h2, l2 = a3.get_legend_handles_labels()
    a2.legend(h1 + h2, l1 + l2, fontsize=8); a2.set_title("Sai số vị trí và áp suất tâm")
    fig.savefig(out / f"fig_case_track_{tag}.png", dpi=200); plt.close(fig)
    info = {"start": str(cache.times[t0])[:16], "how": how, "peak_era5_wind_48h": peak, "track": track,
            "n_rmse_starts": int(n_rmse), "tb_policy": tb_policy,
            "files": [f"fig_case_wind_{tag}.png", f"fig_case_track_{tag}.png", f"case_{tag}.npz"]}
    print(f"[maps] case {info['start']}: centre error km by lead", [round(t["err_km"]) for t in track], flush=True)
    return info
