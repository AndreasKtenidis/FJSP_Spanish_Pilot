# telemetry/aggregators.py
from __future__ import annotations
import json
import math
import os
from collections import defaultdict, Counter
from statistics import mean, median
from typing import Dict, Iterable, Literal, Tuple, List

from telemetry.periods import period_key_from_minutes

Period = Literal["weekly", "monthly", "yearly"]

# ---------------- utils 
def _safe_round4(x: float) -> float:
    try:
        return round(float(x), 4)
    except Exception:
        return float("nan")

def _p90(xs: Iterable[float]) -> float:
    xs = sorted(xs)
    if not xs:
        return 0.0
    idx = int(math.ceil(0.90 * len(xs))) - 1
    idx = max(0, min(idx, len(xs) - 1))
    return float(xs[idx])

def _pct(x: int, total: int) -> float:
    return (100.0 * x / total) if total else 0.0

def _interval_union_length(intervals: List[Tuple[float,float]]) -> float:
    if not intervals:
        return 0.0
    segs = sorted((float(l), float(r)) for (l, r) in intervals if r > l)
    merged = []
    cl, cr = segs[0]
    for l, r in segs[1:]:
        if l <= cr:
            cr = max(cr, r)
        else:
            merged.append((cl, cr))
            cl, cr = l, r
    merged.append((cl, cr))
    return sum(cr - cl for (cl, cr) in merged)

def _gini(values: Iterable[float]) -> float:
    vals = [float(v) for v in values if v is not None and v >= 0.0]
    n = len(vals)
    if n <= 1:
        return 0.0
    s = sum(vals)
    if s <= 1e-12:
        return 0.0
    vals.sort()
    cum = 0.0
    for i, x in enumerate(vals, start=1):
        cum += (2 * i - n - 1) * x
    return abs(cum) / (n * s)

# ------------- internal helpers 
def _add_batch_sample(batches: Dict[Tuple[int, float], dict], ev: dict):
    ep = int(ev.get("episode_id", -1))
    dec = _safe_round4(ev.get("decision_min", ev.get("now", 0.0)))
    key = (ep, dec)
    b = batches.get(key)
    if b is None:
        b = {"count": 0, "machines": set(), "first_start": math.inf, "last_end": -math.inf}
        batches[key] = b
    b["count"] += 1
    m_id = ev.get("machine", None)
    if m_id is not None:
        b["machines"].add(m_id)
    try:
        st = float(ev.get("start_min", float("inf")))
        en = float(ev.get("end_min", float("-inf")))
        if st < b["first_start"]:
            b["first_start"] = st
        if en > b["last_end"]:
            b["last_end"] = en
    except Exception:
        pass

# ---------------- main aggregator 
def aggregate_events_by_period(
    events_path: str,
    period: Period,
    t0_iso: str
) -> Dict[str, dict]:
    """
    
    Reads a streaming NDJSON file events.jsonl and outputs core metrics per period.
    Returns dictionary: { period_key -> metrics_dict }.
    Core metrics:
    - counts: assigns/noops/arrivals
    - lag-to-start: mean/median (from assign.lag_to_start_min)
    - window consistency: % assigns with start∈[wl,wu)
    - batch stats: mean/median/p90 batch_size, mean machines_per_batch, mean time_span
    - bucket mix: current/next/later with percentages

    """
    
    per = defaultdict(lambda: {
        "counts": {"assigns": 0, "noops": 0, "arrivals": 0},
        "lag_to_start": [],
        "window_consistency_ok": 0,
        "window_consistency_total": 0,
        "bucket_counts": {"current": 0, "next": 0, "later": 0, "unknown": 0},
        "batches": defaultdict(dict),        
        
        "bias_seen": 0,
        "beta_vals": [],
        "beta_applied_vals": [],
        "selected_biased_true": 0,
        # για utilization/Gini
        "assigns_by_machine": defaultdict(list),  
        "assigns_by_provider": defaultdict(list),  
        "windows_timeline": defaultdict(list),     
        "machine_windows": defaultdict(lambda: defaultdict(list)),  
        "machine_mkspan_sum_by_provider": Counter(),
    })

    def _add_window_record(bucket_obj, ep_id, anchor, wl, wu, kind):
        if ep_id is None or wl is None or wu is None:
            return
        try:
            ep = int(ep_id)
            a = float(anchor) if anchor is not None else float('nan')
            wl = float(wl); wu = float(wu)
        except Exception:
            return
        bucket_obj["windows_timeline"][ep].append({"anchor": a, "wl": wl, "wu": wu, "kind": str(kind)})

    with open(events_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except Exception:
                continue

            et = ev.get("type", "")
          
            ref_min = ev.get("decision_min", ev.get("now", ev.get("start_min", None)))
            if ref_min is None:
                continue
            pk = period_key_from_minutes(t0_iso, float(ref_min), period)
            B = per[pk]

            if et == "noop":
                B["counts"]["noops"] += 1
                B["counts"]["arrivals"] += int(ev.get("arrivals", 0))
                
                win = ev.get("window")
                to_min = ev.get("to_min", ev.get("to"))
                ep = ev.get("episode_id")
                if isinstance(win, list) and len(win) == 2:
                    _add_window_record(B, ep, to_min, win[0], win[1], "noop")

            elif et == "availability_snapshot":
                ep = ev.get("episode_id")
                now = ev.get("now_min", ev.get("now"))
                cw = ev.get("current_window") or ev.get("current")
                nw = ev.get("next_window") or ev.get("next")
                if isinstance(cw, list) and len(cw) == 2:
                    _add_window_record(B, ep, now, cw[0], cw[1], "current")
                if isinstance(nw, list) and len(nw) == 2:
                    _add_window_record(B, ep, now, nw[0], nw[1], "next")

            elif et == "assign":
                B["counts"]["assigns"] += 1

                # lag
                lag = ev.get("lag_to_start_min", None)
                if lag is not None:
                    try:
                        B["lag_to_start"].append(float(lag))
                    except Exception:
                        pass

                # window consistency 
                win = ev.get("window", None)
                st = ev.get("start_min", None)
                if isinstance(win, list) and len(win) == 2 and st is not None:
                    wl, wu = float(win[0]), float(win[1]); st = float(st)
                    B["window_consistency_total"] += 1
                    if wl <= st < wu:
                        B["window_consistency_ok"] += 1

                # bucket mix
                bname = str(ev.get("window_bucket", "unknown"))
                if bname not in ("current", "next", "later"):
                    bname = "unknown"
                B["bucket_counts"][bname] = B["bucket_counts"].get(bname, 0) + 1

                # batch+utilization structures
                _add_batch_sample(B["batches"], ev)

                provider = ev.get("provider", "UNKprov")
                machine  = ev.get("machine",  "UNKmach")
                part     = ev.get("part",     ev.get("part_id"))
                op_id    = ev.get("op_id")
                s_min    = ev.get("start_min", ev.get("start"))
                e_min    = ev.get("end_min",   ev.get("end"))
                d_min    = ev.get("decision_min", s_min)
                ep_id    = ev.get("episode_id")
                if s_min is None or e_min is None:
                    continue
                row = {
                    "start": float(s_min), "end": float(e_min),
                    "part": part, "op_id": op_id,
                    "decision": _safe_round4(d_min),
                    "provider": provider, "machine": machine,
                    "episode_id": int(ep_id) if ep_id is not None else -1,
                    "idle_before": float(ev.get("idle_before_min", 0.0)),
                    "lag": float(ev.get("lag_to_start_min", 0.0))
                }
                mkey = f"{provider}/{machine}"
                B["assigns_by_machine"][mkey].append(row)
                B["assigns_by_provider"][provider].append(row)

                #  windows timeline for working-window util
               

            elif et == "policy_bias":
                B["bias_seen"] += 1
                B["beta_vals"].append(float(ev.get("beta", 0.0)))
                B["beta_applied_vals"].append(float(ev.get("mean_beta_applied", 0.0)))
                if bool(ev.get("selected_biased", False)):
                    B["selected_biased_true"] += 1

            elif et == "request":
                
                pass

            elif et == "episode_start":
                ep = ev.get("episode_id")
                win = ev.get("window")
                now = ev.get("now_min", ev.get("now"))
                if isinstance(win, list) and len(win) == 2:
                    _add_window_record(B, ep, now, win[0], win[1], "episode")

            elif et == "window_roll":
                
                pass

            else:
                
                pass

    #  Final summary 
    out = {}
    for pk, B in per.items():
        # --- core ---
        counts = B["counts"]
        lags = B["lag_to_start"]
        w_ok = B["window_consistency_ok"]; w_tot = B["window_consistency_total"]
        bucket_counts = B["bucket_counts"]

        # batches
        batch_list = []
        for (_k, b) in B["batches"].items():
            if b.get("count", 0) <= 0:
                continue
            fs = b.get("first_start", math.inf)
            le = b.get("last_end", -math.inf)
            span = float(le - fs) if (math.isfinite(fs) and math.isfinite(le) and le >= fs) else 0.0
            batch_list.append({
                "count": int(b.get("count", 0)),
                "machines": int(len(b.get("machines", set()))),
                "time_span": span
            })
        batch_sizes = [b["count"] for b in batch_list]
        batch_machs = [b["machines"] for b in batch_list]
        batch_spans = [b["time_span"] for b in batch_list]

        # --- utilization per machine/provider 
        provider_table = []
        machine_mkspan_sum_by_provider = Counter()
        machine_table: list[dict] = []

       
        windows_timeline = B["windows_timeline"]

        # per-machine
        for mkey, rows in B["assigns_by_machine"].items():
            rows_sorted = sorted(rows, key=lambda r: (r["start"], r["end"]))
            if not rows_sorted:
                continue
            first_start = rows_sorted[0]["start"]
            last_end    = rows_sorted[-1]["end"]
            prev_end = None
            busy = 0.0
            idle_gaps = []
            overlaps = 0
            for r in rows_sorted:
                s, e = r["start"], r["end"]
                busy += (e - s)
                if prev_end is not None:
                    if s < prev_end - 1e-6:
                        overlaps += 1
                        prev_end = max(prev_end, e)
                    else:
                        idle_gaps.append(max(0.0, s - prev_end))
                        prev_end = max(prev_end, e)
                else:
                    prev_end = e
            mkspan = (last_end - first_start) if last_end > first_start else 0.0
            util = (busy / mkspan) if mkspan > 1e-9 else 0.0

            # working-window utilization: union(windows) clipped at [first_start,last_end]
            ww_intervals = []
            ep_ids_here = sorted({r["episode_id"] for r in rows_sorted})
            for ep in ep_ids_here:
                for rec in windows_timeline.get(ep, []):
                    L = max(rec["wl"], first_start)
                    R = min(rec["wu"], last_end)
                    if R > L:
                        ww_intervals.append((L, R))
            ww_total = _interval_union_length(ww_intervals)
            util_work = (busy / ww_total) if ww_total > 1e-9 else 0.0

            idle_mean = float(mean(idle_gaps)) if idle_gaps else 0.0
            idle_med  = float(median(idle_gaps)) if idle_gaps else 0.0
            idle_p90  = float(_p90(idle_gaps)) if idle_gaps else 0.0
            assigns_cnt = len(rows_sorted)
            avg_op_dur = (busy / assigns_cnt) if assigns_cnt > 0 else 0.0

            machine_table.append({
                "machine": mkey,
                "assigns": assigns_cnt,
                "busy_min": busy,
                "first_start_min": first_start,
                "last_end_min": last_end,
                "makespan_min": mkspan,
                "utilization": util,
                "utilization_working": util_work,
                "overlaps": overlaps,
                "idle_mean_min": idle_mean,
                "idle_median_min": idle_med,
                "idle_p90_min": idle_p90,
                "avg_op_dur_min": avg_op_dur
            })

            prov = mkey.split("/", 1)[0] if "/" in mkey else mkey
            machine_mkspan_sum_by_provider[prov] += mkspan

        # per-provider
        for prov, rows in B["assigns_by_provider"].items():
            if not rows:
                continue
            first = min(r["start"] for r in rows)
            last  = max(r["end"]   for r in rows)
            busy  = sum(r["end"] - r["start"] for r in rows)
            mk    = (last - first) if last > first else 0.0
            util  = (busy / mk) if mk > 1e-9 else 0.0

            # working-window provider: union  episode windows in [first,last]
            eps = sorted({r["episode_id"] for r in rows})
            ww_intervals = []
            for ep in eps:
                for rec in windows_timeline.get(ep, []):
                    L = max(rec["wl"], first)
                    R = min(rec["wu"], last)
                    if R > L:
                        ww_intervals.append((L, R))
            ww_total = _interval_union_length(ww_intervals)
            util_work = (busy / ww_total) if ww_total > 1e-9 else 0.0

            cap_sum_mkspans = float(machine_mkspan_sum_by_provider.get(prov, 0.0))
            util_sum_mkspans = (busy / cap_sum_mkspans) if cap_sum_mkspans > 1e-9 else 0.0

            provider_table.append({
                "provider": prov,
                "assigns": len(rows),
                "busy_min": busy,
                "first_start_min": first,
                "last_end_min": last,
                "makespan_min": mk,
                "utilization": util,
                "utilization_working": util_work,
                "util_sum_machine_mkspans": util_sum_mkspans,
                "capacity_sum_machine_mkspans": cap_sum_mkspans,
                "capacity_union_windows": ww_total
            })

        # Gini
        g_assigns = _gini([r["assigns"] for r in machine_table])
        g_busy    = _gini([r["busy_min"] for r in machine_table])

        by_provider_machines = defaultdict(list)
        for r in machine_table:
            prov = r["machine"].split("/", 1)[0] if "/" in r["machine"] else r["machine"]
            by_provider_machines[prov].append(r)
        provider_ginis = {
            prov: {
                "gini_assigns": _gini([mr["assigns"] for mr in mrows]),
                "gini_busy":    _gini([mr["busy_min"] for mr in mrows]),
            }
            for prov, mrows in by_provider_machines.items()
        }

        # policy bias summary
        bias_seen = int(B["bias_seen"])
        selected_biased_true = int(B["selected_biased_true"])
        bias_summary = {
            "events": bias_seen,
            "mean_beta": float(mean(B["beta_vals"])) if B["beta_vals"] else 0.0,
            "mean_mean_beta_applied": float(mean(B["beta_applied_vals"])) if B["beta_applied_vals"] else 0.0,
            "selected_biased_rate": _pct(selected_biased_true, bias_seen),
            "selected_biased_true": selected_biased_true
        }

        # export period
        out[pk] = {
            "counts": counts,
            "lag_to_start": {
                "mean": float(mean(lags)) if lags else 0.0,
                "median": float(median(lags)) if lags else 0.0,
                "p90": float(_p90(lags)) if lags else 0.0,
                "n": len(lags),
            },
            "window_consistency": {
                "ok": int(w_ok),
                "total": int(w_tot),
                "rate": float(w_ok / w_tot) if w_tot > 0 else 0.0
            },
            "bucket_mix": {
                "current": int(bucket_counts.get("current", 0)),
                "next": int(bucket_counts.get("next", 0)),
                "later": int(bucket_counts.get("later", 0)),
                "unknown": int(bucket_counts.get("unknown", 0))
            },
            "batches": {
                "num_batches": int(len(batch_list)),
                "size": {
                    "mean": float(mean(batch_sizes)) if batch_sizes else 0.0,
                    "median": float(median(batch_sizes)) if batch_sizes else 0.0,
                    "p90": float(_p90(batch_sizes)) if batch_sizes else 0.0,
                },
                "machines_per_batch_mean": float(mean(batch_machs)) if batch_machs else 0.0,
                "time_span_mean": float(mean(batch_spans)) if batch_spans else 0.0
            },
            "policy_bias": bias_summary,
            "utilization": {
                "machines": machine_table,
                "providers": provider_table,
                "gini": {
                    "machines_assigns": g_assigns,
                    "machines_busy": g_busy,
                    "by_provider": provider_ginis
                }
            }
        }

    return out


def dump_period_archives(
    events_path: str,
    out_dir: str,
    period: Period,
    t0_iso: str,
    *,
    include_types: Tuple[str, ...] = ("request", "assign"),
    file_suffix: str = ".jsonl"
) -> Dict[str, Dict[str, str]]:
    """
    Writes per-period NDJSON files with raw events (default: only "request" & "assign"),
    so you can run CP later per week/month/year.
    Returns mapping: { period_key: {event_type: filepath, ...}, ... }.
    """
    os.makedirs(out_dir, exist_ok=True)
    open_files: Dict[Tuple[str, str], object] = {}
    index: Dict[str, Dict[str, str]] = defaultdict(dict)

    try:
        with open(events_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except Exception:
                    continue
                et = ev.get("type", "")
                if et not in include_types:
                    continue

                ref_min = ev.get("decision_min", ev.get("now", ev.get("start_min", None)))
                if ref_min is None:
                    continue
                pk = period_key_from_minutes(t0_iso, float(ref_min), period)

                key = (pk, et)
                if key not in open_files:
                    subdir = os.path.join(out_dir, period)
                    os.makedirs(subdir, exist_ok=True)
                    fname = f"{pk}_{et}{file_suffix}"
                    fpath = os.path.join(subdir, fname)
                    open_files[key] = open(fpath, "w", encoding="utf-8")
                    index[pk][et] = fpath

                fp = open_files[key]
                fp.write(json.dumps(ev, ensure_ascii=False) + "\n")
    finally:
        for fp in open_files.values():
            try:
                fp.close()
            except Exception:
                pass

    return index
