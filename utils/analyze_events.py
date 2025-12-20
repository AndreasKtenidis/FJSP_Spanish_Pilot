# analyze_events.py
import json
import argparse
from collections import defaultdict, Counter
from statistics import mean, median
from math import inf

# ---------------- utils ----------------
def pct(x, total):
    return (100.0 * x / total) if total else 0.0

def pctl(vals, q):
    if not vals:
        return 0.0
    vs = sorted(vals)
    if len(vs) == 1:
        return float(vs[0])
    idx = min(len(vs) - 1, max(0, int(round((q/100.0) * (len(vs)-1)))))
    return float(vs[idx])

def round_decision(t):
    
    return None if t is None else round(float(t), 4)

def interval_union_length(intervals):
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

def gini(values):
    """
Gini coefficient (0=perfectly equal distribution, 1=maximum inequality).
Handles non-negative values. If all 0 or 1 elements -> 0.0
"""
    vals = [float(v) for v in values if v is not None]
    vals = [v for v in vals if v >= 0.0]
    n = len(vals)
    if n <= 1:
        return 0.0
    s = sum(vals)
    if s <= 1e-12:
        return 0.0
    vals.sort()
    # G = (1/(n*μ)) * (sum_{i=1..n} (2i-n-1) * x_i)
    cum = 0.0
    for i, x in enumerate(vals, start=1):
        cum += (2*i - n - 1) * x
    return abs(cum) / (n * s)

# --------------- args ------------------
def parse_args():
    ap = argparse.ArgumentParser(description="Analyze FJSP JSONL event logs (extended).")
    ap.add_argument(
        "path", nargs="?",
        default="/home/aktenidis/JSSPprojects/FJSP_Spanish_Pilot/logs/events.jsonl",
        help="Path to events.jsonl (default shown)"
    )
    ap.add_argument("--top", type=int, default=15, help="Show top-N rows in printed tables")
    ap.add_argument("--idle-threshold", type=float, default=180.0,
                    help="Minutes without assignments to flag a stall (default: 180)")
    ap.add_argument("--csv", default=None, help="Optional CSV export for machine table")
    ap.add_argument("--providers-csv", default=None, help="Optional CSV export for provider table")
    ap.add_argument("--kpis", action="store_true",
                    help="Print extra KPIs (Gini, avg op duration stats, window width stats, provider capacity utilizations)")
    return ap.parse_args()

def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                continue

#
def add_window_record(wtl, ep_id, anchor, wl, wu, kind):
    if ep_id is None:
        return
    try:
        ep_id = int(ep_id)
    except Exception:
        ep_id = -1
    if wl is None or wu is None:
        return
    wtl[ep_id].append({
        "anchor": float(anchor) if anchor is not None else -inf,
        "wl": float(wl), "wu": float(wu),
        "kind": str(kind)
    })

def pick_window_for_decision(wtl, ep_id, decision_min, start_min):
    """
Find the 'closest backward' snapshot for decision_min and check
whether start_min belongs to the current (or alternatively next) window.
Returns (inside_bool, used_kind, wl, wu) or (False, None, None, None).
"""
    try:
        ep_id = int(ep_id)
    except Exception:
        return (False, None, None, None)

    records = wtl.get(ep_id, [])
    if not records:
        return (False, None, None, None)

    d = float(decision_min)
    
    prior = [r for r in records if r["anchor"] <= d]
    if not prior:
        
        candidate = sorted(records, key=lambda r: abs(r["anchor"] - d))[0]
        cand_list = [candidate]
    else:
        max_anchor = max(r["anchor"] for r in prior)
        cand_list = [r for r in prior if r["anchor"] == max_anchor]

    
    start_val = float(start_min)
    current_first = [r for r in cand_list if r["kind"] == "current"]
    next_first = [r for r in cand_list if r["kind"] == "next"]

    for r in current_first + next_first + cand_list:
        if r["wl"] <= start_val < r["wu"]:
            return (True, r["kind"], r["wl"], r["wu"])

    return (False, None, None, None)

# --------------- core ------------------
def analyze(path, topN=15, idle_threshold=180.0, want_kpis=True):
    # Existing aggregates
    assigns_by_machine = defaultdict(list)     # "prov/mach" -> rows
    assigns_by_provider = defaultdict(list)    # prov -> rows
    assigns_by_episode = defaultdict(list)
    all_assigns_times = []                     # (start_min, end_min)
    overlaps = []
    window_rolls = []
    episodes = set()
    windows_timeline = defaultdict(list)       # see helpers above
    timeline_marks = []                        # (decision_min_rounded, "assign")

    # New aggregates
    snap_count = 0
    valid_actions_sum = Counter()
    elig_hist_list = []
    slots_cur_totals = Counter()
    slots_next_totals = Counter()
    lags = []
    bucket_counts = Counter()
    bias_seen = 0
    beta_vals = []
    beta_applied_vals = []
    selected_biased_true = 0

    
    batches = defaultdict(list)  # key=(ep_id, decision_min_rounded) -> list of assign rows

    
    
    softfix_stats = Counter({
        "soft_total": 0, "soft_hit": 0, "soft_miss": 0,
        "hard_total": 0, "hard_hit": 0, "hard_miss": 0
    })

    #  windows per episode for each key
    machine_windows = defaultdict(lambda: defaultdict(list))   
    provider_windows = defaultdict(lambda: defaultdict(list)) 

    op2mach_fixes = defaultdict(list)  # op_id -> [{mode,mach,wl,wu}]
    op2slot_fixes = defaultdict(list) 
    # --- pass 1: parse 
    raw_fix_counts = Counter()
    for ev in load_jsonl(path):
        et = ev.get("type", "")
        
        if et == "episode_start":
            ep = ev.get("episode_id")
            if ep is not None:
                episodes.add(int(ep))
            win = ev.get("window")
            now = ev.get("now_min", ev.get("now"))
            if isinstance(win, list) and len(win) == 2:
                add_window_record(windows_timeline, ep, now, win[0], win[1], "episode")

        elif et == "window_roll":
            window_rolls.append((float(ev.get("from", -inf)), float(ev.get("to", -inf))))
            timeline_marks.append((round_decision(ev.get("to")), "roll"))

        elif et == "noop":
            win = ev.get("window")
            to_min = ev.get("to_min", ev.get("to"))
            ep = ev.get("episode_id")
            if isinstance(win, list) and len(win) == 2:
                add_window_record(windows_timeline, ep, to_min, win[0], win[1], "noop")
            timeline_marks.append((round_decision(to_min), "noop"))

        elif et == "availability_snapshot":
            snap_count += 1
            vaw = ev.get("valid_actions_per_window", {}) or {}
            valid_actions_sum["current"] += max(0, int(vaw.get("current", 0)))
            valid_actions_sum["next"]    += max(0, int(vaw.get("next", 0)))
            valid_actions_sum["later"]   += max(0, int(vaw.get("later", 0)))

            eh = ev.get("eligible_machines_per_op") or {}
            elig_hist_list.append({
                "min": float(eh.get("min", 0.0)),
                "mean": float(eh.get("mean", 0.0)),
                "max": float(eh.get("max", 0.0)),
            })

            for m, c in (ev.get("slots_per_machine_current") or {}).items():
                slots_cur_totals[m] += int(c)
            for m, c in (ev.get("slots_per_machine_next") or {}).items():
                slots_next_totals[m] += int(c)

            
            ep = ev.get("episode_id")
            now = ev.get("now_min", ev.get("now"))
            cw = ev.get("current_window") or ev.get("current") or ev.get("current_window".upper(), None)
            nw = ev.get("next_window") or ev.get("next") or ev.get("next_window".upper(), None)
            if isinstance(cw, list) and len(cw) == 2:
                add_window_record(windows_timeline, ep, now, cw[0], cw[1], "current")
            if isinstance(nw, list) and len(nw) == 2:
                add_window_record(windows_timeline, ep, now, nw[0], nw[1], "next")

        elif et == "policy_bias":
            bias_seen += 1
            beta_vals.append(float(ev.get("beta", 0.0)))
            beta_applied_vals.append(float(ev.get("mean_beta_applied", 0.0)))
            if bool(ev.get("selected_biased", False)):
                selected_biased_true += 1

        
        elif et == "fix":
            scope = ev.get("scope")
            mode  = str(ev.get("mode","")).lower()
            raw_fix_counts[(scope or "?"), mode] += 1  

            tw    = ev.get("target_window") or []
            if isinstance(tw, list) and len(tw) == 2:
                wl, wu = float(tw[0]), float(tw[1])
            else:
                wl = wu = None  

            if scope == "op2mach":
                op_id = ev.get("op"); mach = ev.get("machine")
                if op_id and mach:
                    op2mach_fixes[op_id].append({"mode": mode, "mach": mach, "wl": wl, "wu": wu})
                    if mode == "soft":
                        softfix_stats["soft_total"] += 1
                    elif mode == "hard":
                        softfix_stats["hard_total"] += 1

            elif scope == "op2slot":
                op_id = ev.get("op"); slot = ev.get("slot")
                if op_id and slot:
                    op2slot_fixes[op_id].append({"mode": mode, "slot": slot, "wl": wl, "wu": wu})
                    if mode == "hard":
                        softfix_stats["hard_total"] += 1
                    elif mode == "soft":
                        softfix_stats["soft_total"] += 1

            
        elif et == "assign":
            provider = ev.get("provider", "UNKprov")
            machine  = ev.get("machine",  "UNKmach")
            part     = ev.get("part",     ev.get("part_id"))
            op_id    = ev.get("op_id")
            s_min    = ev.get("start_min", ev.get("start"))
            e_min    = ev.get("end_min",   ev.get("end"))
            d_min    = ev.get("decision_min", None)
            ep_id    = ev.get("episode_id")

            slot     = ev.get("slot")

            if s_min is None or e_min is None:
                continue
            s_min = float(s_min); e_min = float(e_min)
            d_min = float(d_min) if d_min is not None else s_min
            d_min_r = round_decision(d_min)
            ep_id_i = int(ep_id) if ep_id is not None else -1

            key = f"{provider}/{machine}"
            row = {
                "start": s_min,
                "end": e_min,
                "part": part,
                "op_id": op_id,
                "decision": d_min_r,
                "provider": provider,
                "machine": machine,
                "episode_id": ep_id_i,
                "idle_before": float(ev.get("idle_before_min", 0.0)),
                "slot": slot
            }
            assigns_by_machine[key].append(row)
            assigns_by_provider[provider].append(row)
            all_assigns_times.append((s_min, e_min))
            timeline_marks.append((d_min_r, "assign"))
            assigns_by_episode[ep_id_i].append(row)

            # batch grouping
            batches[(ep_id_i, d_min_r)].append({
                "machine": machine,
                "start": s_min,
                "end": e_min,
                "lag": float(ev.get("lag_to_start_min", 0.0))
            })

            lag = ev.get("lag_to_start_min")
            if lag is not None:
                try:
                    lags.append(float(lag))
                except Exception:
                    pass
            wb = ev.get("window_bucket")
            if wb:
                bucket_counts[str(wb)] += 1

            win = ev.get("window")
            if isinstance(win, list) and len(win) == 2:
                add_window_record(windows_timeline, ep_id_i, d_min_r, win[0], win[1], "assign_win")

    # -------- Global summary --------
    if all_assigns_times:
        global_first_start = min(s for s, _ in all_assigns_times)
        global_last_end    = max(e for _, e in all_assigns_times)
        global_makespan    = global_last_end - global_first_start
    else:
        global_first_start = None
        global_last_end    = None
        global_makespan    = 0.0

    # -------- Window consistency (strict) --------
    window_samples_strict = 0
    window_inside_strict = 0
    for prov, rows in assigns_by_provider.items():
        for r in rows:
            ep_id = r.get("episode_id")
            d = r.get("decision")
            s = r.get("start")
            if d is None or ep_id is None:
                continue
            inside, used_kind, wl, wu = pick_window_for_decision(windows_timeline, ep_id, d, s)
            if used_kind is not None:
                window_samples_strict += 1
                if inside:
                    window_inside_strict += 1

    # -------- Per-machine (busy/util/idle/overlaps)
    machine_table = []
    
    machine_mkspan_sum_by_provider = defaultdict(float)

    for mkey, rows in assigns_by_machine.items():
        rows_sorted = sorted(rows, key=lambda r: (r["start"], r["end"]))
        prev_end = None
        n_overlaps = 0
        idle_gaps = []
        first_start = rows_sorted[0]["start"] if rows_sorted else None
        last_end = rows_sorted[-1]["end"] if rows_sorted else None
        busy = 0.0

        # windows για working-window utilization
        ep_ids_here = sorted({r["episode_id"] for r in rows_sorted})
        for ep in ep_ids_here:
            for rec in windows_timeline.get(ep, []):
                machine_windows[mkey][ep].append((rec["wl"], rec["wu"]))

        for r in rows_sorted:
            s, e = r["start"], r["end"]
            busy += (e - s)
            if prev_end is not None:
                if s < prev_end - 1e-6:
                    n_overlaps += 1
                    overlaps.append({
                        "machine": mkey,
                        "prev_end": prev_end,
                        "next_start": s,
                        "part": r["part"],
                        "op_id": r["op_id"]
                    })
                    prev_end = max(prev_end, e)
                else:
                    idle_gaps.append(max(0.0, s - prev_end))
                    prev_end = max(prev_end, e)
            else:
                prev_end = e

        if first_start is not None and last_end is not None and last_end > first_start:
            mkspan = last_end - first_start
            util = (busy / mkspan) if mkspan > 1e-9 else 0.0
        else:
            mkspan = 0.0
            util = 0.0

        # working-window utilization
        ww_intervals = []
        for ep, segs in machine_windows[mkey].items():
            # Constraints at [first_start,last_end]
            clipped = []
            for (wl, wu) in segs:
                L = max(wl, first_start) if first_start is not None else wl
                R = min(wu, last_end)    if last_end is not None else wu
                if R > L:
                    clipped.append((L, R))
            ww_intervals.extend(clipped)
        ww_total = interval_union_length(ww_intervals)
        util_working = (busy / ww_total) if ww_total > 1e-9 else 0.0

        idle_mean = mean(idle_gaps) if idle_gaps else 0.0
        idle_med  = median(idle_gaps) if idle_gaps else 0.0
        p90 = pctl(idle_gaps, 90) if idle_gaps else 0.0

        # avg op duration (busy/assigns)
        assigns_cnt = len(rows)
        avg_op_dur = (busy / assigns_cnt) if assigns_cnt > 0 else 0.0

        machine_table.append({
            "machine": mkey,
            "assigns": assigns_cnt,
            "busy_min": busy,
            "first_start_min": first_start,
            "last_end_min": last_end,
            "makespan_min": mkspan,
            "utilization": util,
            "utilization_working": util_working,
            "overlaps": n_overlaps,
            "idle_mean_min": idle_mean,
            "idle_median_min": idle_med,
            "idle_p90_min": p90,
            "avg_op_dur_min": avg_op_dur
        })

        # Sum makespan per provider
        prov = mkey.split("/", 1)[0] if "/" in mkey else mkey
        machine_mkspan_sum_by_provider[prov] += mkspan
    
    def _any_assignment_matches_machine(op_id, mach, wl, wu):
        for rows in assigns_by_machine.values():
            for r in rows:
                if r.get("op_id") == op_id and r.get("machine") == mach:
                    s = r.get("start", None)
                    if s is not None and wl <= float(s) < wu:
                        return True
        return False

    def _any_assignment_matches_slot(op_id, slot, wl, wu):
        for rows in assigns_by_machine.values():
            for r in rows:
                if r.get("op_id") == op_id and r.get("slot") == slot:
                    s = r.get("start", None)
                    if s is not None and wl <= float(s) < wu:
                        return True
        return False

    soft_hits = 0
    hard_hits = 0

    # op2mach fixes (soft/hard) 
    for op_id, recs in op2mach_fixes.items():
        for rec in recs:
            mode = rec["mode"]
            mach = rec["mach"]
            wl, wu = rec["wl"], rec["wu"]
            hit=False
            if wl is not None and wu is not None:
                hit = _any_assignment_matches_machine(op_id, mach, wl, wu)
            if mode == "soft":
                if hit: soft_hits += 1
            elif mode == "hard":
                if hit: hard_hits += 1

    # op2slot fixes (hard/soft) 
    for op_id, recs in op2slot_fixes.items():
        for rec in recs:
            mode = rec["mode"]
            slot = rec["slot"]
            wl, wu = rec["wl"], rec["wu"]
            hit = False
            if wl is not None and wu is not None:
                hit = _any_assignment_matches_slot(op_id, slot, wl, wu)
            if mode == "hard":
                if hit: hard_hits += 1
            elif mode == "soft":
                if hit: soft_hits += 1

    softfix_stats["soft_hit"] = soft_hits
    softfix_stats["hard_hit"] = hard_hits
    softfix_stats["soft_miss"] = max(0, softfix_stats["soft_total"] - soft_hits)
    softfix_stats["hard_miss"] = max(0, softfix_stats["hard_total"] - hard_hits)

    # -------- Per-provider
    provider_table = []
    for prov, rows in assigns_by_provider.items():
        if not rows:
            continue
        first = min(r["start"] for r in rows)
        last  = max(r["end"]   for r in rows)
        busy  = sum(r["end"] - r["start"] for r in rows)
        mk    = last - first if last > first else 0.0
        util  = (busy / mk) if mk > 1e-9 else 0.0

        # working-window για provider 
        eps = sorted({r["episode_id"] for r in rows})
        ww_intervals = []
        for ep in eps:
            for rec in windows_timeline.get(ep, []):
                L = max(rec["wl"], first)
                R = min(rec["wu"], last)
                if R > L:
                    ww_intervals.append((L, R))
        ww_total = interval_union_length(ww_intervals)
        util_working = (busy / ww_total) if ww_total > 1e-9 else 0.0

        cap_sum_mkspans = float(machine_mkspan_sum_by_provider.get(prov, 0.0))
        util_cap_sum_mkspans = (busy / cap_sum_mkspans) if cap_sum_mkspans > 1e-9 else 0.0

        provider_table.append({
            "provider": prov,
            "assigns": len(rows),
            "busy_min": busy,
            "first_start_min": first,
            "last_end_min": last,
            "makespan_min": mk,
            "utilization": util,                     # busy / (last-first)
            "utilization_working": util_working,     # busy / union(windows)
            "util_sum_machine_mkspans": util_cap_sum_mkspans,
            "capacity_sum_machine_mkspans": cap_sum_mkspans,
            "capacity_union_windows": ww_total
        })

    # -------- Stalls --------
    stalls = []
    assign_times = sorted({t for (t, lbl) in timeline_marks if lbl == "assign" and t is not None})
    for a, b in zip(assign_times, assign_times[1:]):
        if (b - a) > idle_threshold:
            stalls.append((a, b, b - a))

    # ================= Printing =================
    print("=== GLOBAL ===")
    print(f"Episodes: {len(episodes)}")
    print(f"Window rolls: {len(window_rolls)}")
    total_assigns = sum(len(v) for v in assigns_by_machine.values())
    print(f"Total assignments: {total_assigns}")
    if all_assigns_times:
        print(f"Global first start: {global_first_start:.1f} min")
        print(f"Global last end   : {global_last_end:.1f} min")
        print(f"Global makespan   : {global_makespan:.1f} min")
    else:
        print("No assignments in log.")

    # ---- Window consistency (strict)
    print("\nWindow consistency (STRICT, by decision-local snapshot):")
    if window_samples_strict > 0:
        ok = window_inside_strict
        ws = window_samples_strict
        print(f"  {ok}/{ws} ({pct(ok, ws):.1f}%) assign starts fall inside the nearest snapshot window.")
    else:
        print("  no decision-local snapshots to compare.")

    print("\n=== EPISODES (per-episode makespan) ===")
    if assigns_by_episode:
        ep_header = f"{'episode':>7} {'assigns':>7} {'first':>10} {'last':>10} {'mkspan':>9}"
        print(ep_header); print("-"*len(ep_header))
        for ep_id in sorted(assigns_by_episode.keys()):
            rows = assigns_by_episode[ep_id]
            first = min(r["start"] for r in rows)
            last  = max(r["end"]   for r in rows)
            mk    = last - first if last > first else 0.0
            print(f"{ep_id:7d} {len(rows):7d} {first:10.1f} {last:10.1f} {mk:9.1f}")
    else:
        print("no episode assignments")

    # ---- Machines ----
    print("\n=== MACHINES (top by assigns) ===")
    machine_table.sort(key=lambda r: (-r["assigns"], r["machine"]))
    header = (
        f"{'machine':35} {'assigns':>7} {'busy_min':>10} {'mkspan':>9} "
        f"{'util%':>7} {'util_work%':>11} {'overlaps':>9} {'idle_mean':>10} {'idle_p90':>9} {'avg_dur':>8}"
    )
    print(header); print("-"*len(header))
    for row in machine_table[:topN]:
        util_pct = 100.0 * row["utilization"]
        util_work_pct = 100.0 * row["utilization_working"]
        print(
            f"{row['machine'][:35]:35} {row['assigns']:7d} {row['busy_min']:10.1f} {row['makespan_min']:9.1f} "
            f"{util_pct:7.1f} {util_work_pct:11.1f} {row['overlaps']:9d} {row['idle_mean_min']:10.1f} "
            f"{row['idle_p90_min']:9.1f} {row['avg_op_dur_min']:8.1f}"
        )

    if overlaps:
        print(f"\nConflicts/overlaps: {len(overlaps)}")
        ex = overlaps[0]
        print(f"  sample: {ex['machine']} prev_end={ex['prev_end']:.1f} > next_start={ex['next_start']:.1f} "
              f"(part={ex['part']}, op={ex['op_id']})")
    else:
        print("\nConflicts/overlaps: 0")

    # ---- Providers ----
    print("\n=== PROVIDERS (by assigns) ===")
    provider_table.sort(key=lambda r: (-r["assigns"], r["provider"]))
    if want_kpis:
        ph = (f"{'provider':20} {'assigns':>7} {'busy_min':>10} {'mkspan':>9} "
              f"{'util%':>7} {'util_work%':>11} {'util_sum_mk%':>12}")
    else:
        ph = (f"{'provider':20} {'assigns':>7} {'busy_min':>10} {'mkspan':>9} "
              f"{'util%':>7} {'util_work%':>11}")
    print(ph); print("-"*len(ph))
    for row in provider_table[:topN]:
        util_pct = 100.0 * row["utilization"]
        util_work_pct = 100.0 * row["utilization_working"]
        if want_kpis:
            util_sum_mk_pct = 100.0 * row["util_sum_machine_mkspans"]
            print(f"{row['provider'][:20]:20} {row['assigns']:7d} {row['busy_min']:10.1f} "
                  f"{row['makespan_min']:9.1f} {util_pct:7.1f} {util_work_pct:11.1f} {util_sum_mk_pct:12.1f}")
        else:
            print(f"{row['provider'][:20]:20} {row['assigns']:7d} {row['busy_min']:10.1f} "
                  f"{row['makespan_min']:9.1f} {util_pct:7.1f} {util_work_pct:11.1f}")

    # ---- STALLS 
    print(f"\n=== STALLS (>{idle_threshold} min between decision instants with assigns) ===")
    if stalls:
        for (a, b, gap) in stalls[:10]:
            print(f"  gap={gap:.1f} min between decision {a:.1f} → {b:.1f}")
        if len(stalls) > 10:
            print(f"  ... (+{len(stalls)-10} more)")
    else:
        print("  none")

    # ---- SCHEDULING HORIZON 
    print("\n=== SCHEDULING HORIZON ===")
    if lags:
        print(f"lag_to_start_min: mean={mean(lags):.1f}  median={median(lags):.1f}  p90={pctl(lags,90):.1f}")
    else:
        print("lag_to_start_min: (no data)")
    totb = sum(bucket_counts.values())
    if totb:
        print("window_bucket distribution:", ", ".join(
            f"{k}:{bucket_counts[k]} ({pct(bucket_counts[k], totb):.1f}%)"
            for k in ["current","next","later"] if k in bucket_counts
        ))
    else:
        print("window_bucket distribution: (no data)")

    # ---- AVAILABILITY SNAPSHOTS 
    print("\n=== AVAILABILITY SNAPSHOTS ===")
    print(f"snapshots: {snap_count}")
    if snap_count:
        ca = valid_actions_sum["current"] / snap_count
        na = valid_actions_sum["next"] / snap_count
        la = valid_actions_sum["later"] / snap_count
        print(f"avg valid actions per window  current={ca:.1f}  next={na:.1f}  later={la:.1f}")

        if elig_hist_list:
            avg_min  = mean(r["min"]  for r in elig_hist_list)
            avg_mean = mean(r["mean"] for r in elig_hist_list)
            avg_max  = mean(r["max"]  for r in elig_hist_list)
            print(f"eligible machines per op (avg over snapshots): min={avg_min:.2f}  mean={avg_mean:.2f}  max={avg_max:.2f}")

        if slots_cur_totals:
            top_cur = slots_cur_totals.most_common(10)
            print("top machines by slots in CURRENT window:")
            for m, c in top_cur:
                print(f"  {m:30} {c}")
        if slots_next_totals:
            top_next = slots_next_totals.most_common(10)
            print("top machines by slots in NEXT window:")
            for m, c in top_next:
                print(f"  {m:30} {c}")
    else:
        print("(no snapshots)")

    # ---- POLICY BIAS 
    print("\n=== POLICY BIAS ===")
    if bias_seen:
        print(f"events: {bias_seen},  mean(beta)={mean(beta_vals):.3f},  mean(mean_beta_applied)={mean(beta_applied_vals):.3f}, "
              f"selected_biased={selected_biased_true}/{bias_seen} ({pct(selected_biased_true,bias_seen):.1f}%)")
    else:
        print("no bias events")

    # ---- SOFT-FIX SUMMARY
    print("\n=== SOFT/HARD SUMMARY ===")
    sft_tot = softfix_stats["soft_total"]
    sft_hit = softfix_stats["soft_hit"]
    sft_mis = softfix_stats["soft_miss"]
    hrd_tot = softfix_stats["hard_total"]
    hrd_hit = softfix_stats["hard_hit"]
    hrd_mis = softfix_stats["hard_miss"]

    def fmt_rate(h, t):
        return f"{(100.0*h/t):.1f}%" if t > 0 else "n/a"

    print(f"soft: total={sft_tot}  hit={sft_hit}  miss={sft_mis}  hit_rate={fmt_rate(sft_hit, sft_tot)}")
    print(f"hard: total={hrd_tot}  hit={hrd_hit}  miss={hrd_mis}  hit_rate={fmt_rate(hrd_hit, hrd_tot)}")

    # ---- BATCHES 
    print("\n=== BATCHES (assigns per decision time) ===")
    if batches:
        batch_sizes = [len(v) for v in batches.values()]
        print(f"decisions with assigns: {len(batches)}")
        print(f"batch size: mean={mean(batch_sizes):.1f}  median={median(batch_sizes):.1f}  p90={pctl(batch_sizes,90):.1f}  max={max(batch_sizes)}")

        mach_counts = []
        span_vals = []
        lag_means = []
        for key, rows in batches.items():
            mach_counts.append(len(set(r["machine"] for r in rows)))
            start0 = min(r["start"] for r in rows)
            end1   = max(r["end"]   for r in rows)
            span_vals.append(end1 - start0)
            lag_means.append(mean(r["lag"] for r in rows) if rows else 0.0)

        print(f"machines per batch: mean={mean(mach_counts):.2f}  median={median(mach_counts):.1f}  max={max(mach_counts)}")
        print(f"batch time span (last_end - first_start): mean={mean(span_vals):.1f}  median={median(span_vals):.1f}  p90={pctl(span_vals,90):.1f}")
        print(f"lag_to_start_min per batch (mean of rows): mean={mean(lag_means):.1f}  median={median(lag_means):.1f}")
    else:
        print("no batches observed")

    # ---- KPIs 
    if want_kpis:
        print("\n=== KPIs ===")

        # 1) Gini  (assigns & busy)
        assigns_per_machine = [r["assigns"] for r in machine_table]
        busy_per_machine    = [r["busy_min"] for r in machine_table]
        g_assigns = gini(assigns_per_machine)
        g_busy    = gini(busy_per_machine)
        print(f"Gini(assigns across machines): {g_assigns:.3f}")
        print(f"Gini(busy_min across machines): {g_busy:.3f}")

        # per provider
        by_provider_machines = defaultdict(list)
        for r in machine_table:
            prov = r["machine"].split("/", 1)[0] if "/" in r["machine"] else r["machine"]
            by_provider_machines[prov].append(r)
        for prov, mrows in by_provider_machines.items():
            g_a = gini([mr["assigns"] for mr in mrows])
            g_b = gini([mr["busy_min"] for mr in mrows])
            print(f"  Provider {prov}: Gini(assigns)={g_a:.3f}, Gini(busy)={g_b:.3f}")

        # 2) Avg op duration per machine
        avg_durs = [r["avg_op_dur_min"] for r in machine_table if r["assigns"] > 0]
        if avg_durs:
            print(f"Avg operation duration per machine (min): mean={mean(avg_durs):.1f}  median={median(avg_durs):.1f}  p90={pctl(avg_durs,90):.1f}")
        else:
            print("Avg operation duration per machine: (no data)")

        # 3) Window width stats (current/next)
        current_widths = []
        next_widths = []
        for ep, recs in windows_timeline.items():
            for r in recs:
                if r["wu"] > r["wl"]:
                    w = r["wu"] - r["wl"]
                    if r["kind"] == "current":
                        current_widths.append(w)
                    elif r["kind"] == "next":
                        next_widths.append(w)
        def wstats(ws):
            if not ws: return "count=0"
            return f"count={len(ws)}  mean={mean(ws):.1f}  median={median(ws):.1f}  p90={pctl(ws,90):.1f}"
        print("Window widths (min):")
        print(f"  current: {wstats(current_widths)}")
        print(f"  next   : {wstats(next_widths)}")

        # 4) Provider capacity utilizations: sum(machine makespans) vs union(windows)
        print("\nProvider capacity utilizations:")
        for row in sorted(provider_table, key=lambda r: (-r["assigns"], r["provider"])):
            util_sum_mk = 100.0 * row["util_sum_machine_mkspans"]
            util_work   = 100.0 * row["utilization_working"]
            print(f"  {row['provider']}: util_sum(machine_mkspans)={util_sum_mk:.1f}%  util_union(windows)={util_work:.1f}%  "
                  f"(cap_sum_mkspans={row['capacity_sum_machine_mkspans']:.1f}m, cap_union_windows={row['capacity_union_windows']:.1f}m)")
            
    if raw_fix_counts:
            print("\nFix events by scope/mode (raw):")
            for (scp, md), cnt in sorted(raw_fix_counts.items()):
                print(f"  {scp}/{md}: {cnt}")

    return machine_table, provider_table


# --------------- csv -------------------
def maybe_write_csv(rows, path, columns):
    if not path:
        return
    import csv
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in columns})
    print(f"[write] {path}")

def main():
    args = parse_args()
    mtab, ptab = analyze(args.path, topN=args.top, idle_threshold=args.idle_threshold, want_kpis=True)
    if args.csv:
        cols = ["machine", "assigns", "busy_min", "first_start_min", "last_end_min",
                "makespan_min", "utilization", "utilization_working",
                "overlaps", "idle_mean_min", "idle_median_min", "idle_p90_min", "avg_op_dur_min"]
        maybe_write_csv(mtab, args.csv, cols)
    if args.providers_csv:
        pcols = ["provider", "assigns", "busy_min", "first_start_min", "last_end_min",
                 "makespan_min", "utilization", "utilization_working",
                 "util_sum_machine_mkspans", "capacity_sum_machine_mkspans", "capacity_union_windows"]
        maybe_write_csv(ptab, args.providers_csv, pcols)

if __name__ == "__main__":
    main()
