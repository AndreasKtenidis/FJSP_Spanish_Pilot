# scripts/print_period_summary.py
from __future__ import annotations
import os, json, argparse
from statistics import mean

def parse_args():
    ap = argparse.ArgumentParser(description="Print compact KPI summaries from *_metrics.json")
    ap.add_argument("--metrics-dir", default="out/aggregates",
                    help="Directory containing weekly_metrics.json / monthly_metrics.json / yearly_metrics.json")
    ap.add_argument("--periods", nargs="+", choices=["weekly","monthly","yearly"],
                    default=["weekly","monthly","yearly"], help="Which periods to print")
    ap.add_argument("--last", type=int, default=8,
                    help="Print only the last N period keys (per period). Use 0 for all.")
    ap.add_argument("--provider-gini", action="store_true",
                    help="Also print per-provider Gini (compact).")
    return ap.parse_args()

def _load_metrics(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def _sort_keys(period: str, keys: list[str]) -> list[str]:
    # Keys are like "2025-W03", "2025-01", "2025"
    # Lexicographic sort works for monthly/yearly; for weekly we split week number.
    if period == "weekly":
        def wk_key(k):
            try:
                y, w = k.split("-W")
                return (int(y), int(w))
            except Exception:
                return (0, 0)
        return sorted(keys, key=wk_key)
    if period == "monthly":
        def mo_key(k):
            try:
                y, m = k.split("-")
                return (int(y), int(m))
            except Exception:
                return (0, 0)
        return sorted(keys, key=mo_key)
    if period == "yearly":
        return sorted(keys, key=lambda k: int(k)) if keys else keys
    return sorted(keys)

def _pct(x, tot):
    return (100.0 * x / tot) if tot else 0.0

def print_period_summary(period: str, blob: dict, last: int, provider_gini: bool):
    print(f"\n=== {period.upper()} ===")
    if not blob:
        print("  (no metrics file found or empty)")
        return

    keys = _sort_keys(period, list(blob.keys()))
    if last and last > 0:
        keys = keys[-last:]

    for k in keys:
        m = blob.get(k, {})
        counts = m.get("counts", {})
        lag = (m.get("lag_to_start") or {})
        wc = (m.get("window_consistency") or {})
        batches = (m.get("batches") or {})
        bias = (m.get("policy_bias") or {})
        util = (m.get("utilization") or {})
        gini = (util.get("gini") or {})

        # Compact line 1: volume + lag + window
        c_asg = int(counts.get("assigns", 0))
        c_nop = int(counts.get("noops", 0))
        c_arr = int(counts.get("arrivals", 0))
        lag_mean = float(lag.get("mean", 0.0))
        lag_med  = float(lag.get("median", 0.0))
        lag_p90  = float(lag.get("p90", 0.0))
        wc_rate  = float(wc.get("rate", 0.0)) * 100.0
        wc_ok    = int(wc.get("ok", 0))
        wc_tot   = int(wc.get("total", 0))

        # Compact line 2: batches
        b_num = int(batches.get("num_batches", 0))
        bsz   = (batches.get("size") or {})
        b_mean = float(bsz.get("mean", 0.0))
        b_med  = float(bsz.get("median", 0.0))
        b_p90  = float(bsz.get("p90", 0.0))
        b_mpb  = float(batches.get("machines_per_batch_mean", 0.0))
        b_span = float(batches.get("time_span_mean", 0.0))

        # Compact line 3: bias + Gini
        bias_events = int(bias.get("events", 0))
        mean_beta   = float(bias.get("mean_beta", 0.0))
        mean_beta_applied = float(bias.get("mean_mean_beta_applied", 0.0))
        sel_rate    = float(bias.get("selected_biased_rate", 0.0))
        g_m_assigns = float(gini.get("machines_assigns", 0.0))
        g_m_busy    = float(gini.get("machines_busy", 0.0))

        print(f"\n[{k}]  assigns={c_asg}  noops={c_nop}  arrivals={c_arr}  |  "
              f"lag_mean/med/p90={lag_mean:.1f}/{lag_med:.1f}/{lag_p90:.1f}  |  "
              f"window_consistency={wc_ok}/{wc_tot} ({wc_rate:.1f}%)")

        print(f"        batches: num={b_num}  size(mean/med/p90)={b_mean:.1f}/{b_med:.1f}/{b_p90:.1f}  "
              f"machines_per_batch≈{b_mpb:.2f}  time_span_mean={b_span:.1f}m")

        print(f"        bias: events={bias_events}  mean(beta)={mean_beta:.3f}  "
              f"mean(mean_beta_applied)={mean_beta_applied:.3f}  selected_biased_rate={sel_rate:.1f}%  |  "
              f"Gini machines: assigns={g_m_assigns:.3f}, busy={g_m_busy:.3f}")

        if provider_gini:
            by_prov = (gini.get("by_provider") or {})
            if by_prov:
                # print compact line with averages and top-3 skewed providers
                valsA = [v.get("gini_assigns", 0.0) for v in by_prov.values()]
                valsB = [v.get("gini_busy", 0.0) for v in by_prov.values()]
                avgA = mean(valsA) if valsA else 0.0
                avgB = mean(valsB) if valsB else 0.0
                # top-3 by assigns gini
                top = sorted(by_prov.items(), key=lambda kv: kv[1].get("gini_assigns", 0.0), reverse=True)[:3]
                tops = ", ".join(f"{p}:{d.get('gini_assigns',0.0):.3f}" for p,d in top)
                print(f"        provider Gini: avg_assigns={avgA:.3f} avg_busy={avgB:.3f}  | top(assigns): {tops}")

def main():
    args = parse_args()
    files = {p: os.path.join(args.metrics_dir, f"{p}_metrics.json") for p in args.periods}
    for p, path in files.items():
        blob = _load_metrics(path)
        print_period_summary(p, blob, args.last, args.provider_gini)

if __name__ == "__main__":
    main()
