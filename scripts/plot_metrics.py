# plotting/plot_metrics.py
from __future__ import annotations
import json
from pathlib import Path
import matplotlib.pyplot as plt

def _sort_keys(period: str, keys):
    if period == "weekly":
        def wk(k):
            try:
                y, w = k.split("-W"); return (int(y), int(w))
            except: return (0, 0)
        return sorted(keys, key=wk)
    if period == "monthly":
        def mo(k):
            try:
                y, m = k.split("-"); return (int(y), int(m))
            except: return (0, 0)
        return sorted(keys, key=mo)
    if period == "yearly":
        return sorted(keys, key=lambda k: int(k))
    return sorted(keys)

def _load(path: Path) -> dict:
    if not path.exists(): return {}
    return json.loads(path.read_text(encoding="utf-8"))

def _plot_series(xlabels, series_map, title, out_path):
    plt.figure()
    for label, ys in series_map.items():
        plt.plot(range(len(xlabels)), ys, label=label)
    plt.xticks(range(len(xlabels)), xlabels, rotation=45, ha="right")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path)
    plt.close()

def plot_metrics_timeseries(metrics_dir: str | Path, out_dir: str | Path, periods=("weekly","monthly","yearly"), last: int = 0):
    """
    writes 'latest' PNGs per period (overwrite).
    """
    mdir = Path(metrics_dir)
    odir = Path(out_dir)

    for period in periods:
        blob = _load(mdir / f"{period}_metrics.json")
        if not blob:
            continue
        keys = _sort_keys(period, list(blob.keys()))
        if last and last > 0:
            keys = keys[-last:]
        if not keys:
            continue

        # series
        assigns = [float((blob[k].get("counts", {}) or {}).get("assigns", 0)) for k in keys]
        noops   = [float((blob[k].get("counts", {}) or {}).get("noops", 0)) for k in keys]
        arrivals= [float((blob[k].get("counts", {}) or {}).get("arrivals", 0)) for k in keys]

        lag_mean = [float((blob[k].get("lag_to_start", {}) or {}).get("mean", 0.0)) for k in keys]
        lag_med  = [float((blob[k].get("lag_to_start", {}) or {}).get("median", 0.0)) for k in keys]
        lag_p90  = [float((blob[k].get("lag_to_start", {}) or {}).get("p90", 0.0)) for k in keys]

        wc_rate  = [100.0*float((blob[k].get("window_consistency", {}) or {}).get("rate", 0.0)) for k in keys]
        b_mean   = [float(((blob[k].get("batches", {}) or {}).get("size", {}) or {}).get("mean", 0.0)) for k in keys]

        mean_beta_applied = [float((blob[k].get("policy_bias", {}) or {}).get("mean_mean_beta_applied", 0.0)) for k in keys]
        gm_assigns = [float(((blob[k].get("utilization", {}) or {}).get("gini", {}) or {}).get("machines_assigns", 0.0)) for k in keys]
        gm_busy    = [float(((blob[k].get("utilization", {}) or {}).get("gini", {}) or {}).get("machines_busy", 0.0)) for k in keys]

        pdir = odir / period
        pdir.mkdir(parents=True, exist_ok=True)

        _plot_series(keys, {"assigns": assigns, "noops": noops, "arrivals": arrivals}, f"{period}: volume", pdir / "volume.png")
        _plot_series(keys, {"lag_mean": lag_mean, "lag_median": lag_med, "lag_p90": lag_p90}, f"{period}: lag_to_start (min)", pdir / "lag.png")
        _plot_series(keys, {"window_consistency_%": wc_rate, "batch_size_mean": b_mean}, f"{period}: window & batch", pdir / "window_batch.png")
        _plot_series(keys, {"mean_mean_beta_applied": mean_beta_applied}, f"{period}: policy bias", pdir / "bias.png")
        _plot_series(keys, {"Gini(assigns)": gm_assigns, "Gini(busy)": gm_busy}, f"{period}: Gini (machines)", pdir / "gini.png")

def plot_archival_per_key(metrics_dir: str | Path, out_dir: str | Path, periods=("weekly","monthly","yearly")):
    """
   Also writes archived PNGs per period key (does not overwrite).
    Good for history: e.g. lag_2025-W03.png, gini_2025-W03.png etc.
    """
    mdir = Path(metrics_dir)
    odir = Path(out_dir)

    for period in periods:
        blob = _load(mdir / f"{period}_metrics.json")
        if not blob:
            continue
        keys = _sort_keys(period, list(blob.keys()))
        if not keys:
            continue

        pdir = odir / period
        pdir.mkdir(parents=True, exist_ok=True)

        # for each key create 2–3 basic plots (lag, gini, volume)
        for k in keys:
            m = blob.get(k, {})
            lag = m.get("lag_to_start", {}) or {}
            util = m.get("utilization", {}) or {}
            gini = util.get("gini", {}) or {}
            counts = m.get("counts", {}) or {}

            
            def _single_plot(name, series):
                # series: dict(label -> value)
                _plot_series([k], {lbl: [float(val)] for lbl, val in series.items()},
                             f"{period} {k}: {name}", pdir / f"{name}_{k}.png")

            _single_plot("lag", {"mean": lag.get("mean", 0.0), "median": lag.get("median", 0.0), "p90": lag.get("p90", 0.0)})
            _single_plot("gini", {"machines_assigns": gini.get("machines_assigns", 0.0), "machines_busy": gini.get("machines_busy", 0.0)})
            _single_plot("volume", {"assigns": counts.get("assigns", 0), "noops": counts.get("noops", 0), "arrivals": counts.get("arrivals", 0)})
