# analyze_events_v2.py
import json
import sys
import argparse
from collections import defaultdict, Counter
from statistics import mean, median
from math import inf

def parse_args():
    ap = argparse.ArgumentParser(description="Analyze FJSP JSONL event logs (new format).")
    ap.add_argument(
        "path",
        nargs="?",                                   # το κάνει optional
        default="/home/aktenidis/JSSPprojects/FJSP_Spanish_Pilot/logs/events.jsonl",
        help="Path to events.jsonl (default: logs/events.jsonl)"
    )
    ap.add_argument("--top", type=int, default=15, help="Show top-N rows in printed tables")
    ap.add_argument("--idle-threshold", type=float, default=180.0,
                    help="Minutes without assignments to flag a stall (default: 180)")
    ap.add_argument("--csv", default=None, help="Optional CSV export for machine table")
    ap.add_argument("--providers-csv", default=None, help="Optional CSV export for provider table")
    return ap.parse_args()

def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line=line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except Exception:
                continue

def analyze(path, topN=15, idle_threshold=180.0):
    # Containers
    assigns_by_machine = defaultdict(list)   # key="prov/mach" -> list of dicts with assignment info
    assigns_by_provider = defaultdict(list)
    all_assigns_times = []                  # (start_min, end_min)
    overlaps = []                           # list of conflict tuples
    window_rolls = []                       # (from, to)
    episodes = set()

    # We’ll also track window intervals over time to do a sanity check.
    # This is optional because not every step logs window.
    # We will map episode_id -> list of known windows [wl,wu) in chronological order.
    windows_timeline = defaultdict(list)

    # For stall detection: track decision times and whether an assign happened around them.
    # We’ll build an ordered list of event times & labels.
    timeline_marks = []   # (time_min, label) label in {"assign","noop","roll"}

    for ev in load_jsonl(path):
        et = ev.get("type", "")
        if et == "episode_start":
            ep = ev.get("episode_id")
            if ep is not None:
                episodes.add(int(ep))
            # window presence
            win = ev.get("window")
            if win and isinstance(win, list) and len(win) == 2:
                windows_timeline[int(ev.get("episode_id", -1))].append(tuple(map(float, win)))

        elif et == "window_roll":
            window_rolls.append((float(ev.get("from", -inf)), float(ev.get("to", -inf))))
            timeline_marks.append((float(ev.get("to", -inf)), "roll"))

        elif et == "noop":
            # store window for sanity
            win = ev.get("window")
            if win and isinstance(win, list) and len(win) == 2:
                windows_timeline[int(ev.get("episode_id", -1))].append(tuple(map(float, win)))
            # timeline
            timeline_marks.append((float(ev.get("to_min", ev.get("to", 0.0))), "noop"))

        elif et == "assign":
            provider = ev.get("provider", "UNKprov")
            machine  = ev.get("machine",  "UNKmach")
            part     = ev.get("part",     ev.get("part_id"))
            op_id    = ev.get("op_id")
            s_min    = ev.get("start_min", ev.get("start"))
            e_min    = ev.get("end_min",   ev.get("end"))
            d_min    = ev.get("decision_min", None)

            if s_min is None or e_min is None:
                continue
            s_min = float(s_min); e_min = float(e_min)
            d_min = float(d_min) if d_min is not None else s_min

            key = f"{provider}/{machine}"
            row = {
                "start": s_min,
                "end": e_min,
                "part": part,
                "op_id": op_id,
                "decision": d_min,
                "provider": provider,
                "machine": machine,
                "episode_id": ev.get("episode_id"),
                "idle_before": float(ev.get("idle_before_min", 0.0)),
            }
            assigns_by_machine[key].append(row)
            assigns_by_provider[provider].append(row)
            all_assigns_times.append((s_min, e_min))
            timeline_marks.append((d_min, "assign"))

            # store window snapshot if present
            win = ev.get("window")
            if win and isinstance(win, list) and len(win) == 2:
                windows_timeline[int(ev.get("episode_id", -1))].append(tuple(map(float, win)))

    # --- Global summary ---
    if all_assigns_times:
        global_first_start = min(s for s, _ in all_assigns_times)
        global_last_end    = max(e for _, e in all_assigns_times)
        global_makespan    = global_last_end - global_first_start
    else:
        global_first_start = None
        global_last_end    = None
        global_makespan    = 0.0

    # --- Per-machine analysis: overlaps, idle gaps, busy time, utilization ---
    machine_table = []  # list of dict rows

    for mkey, rows in assigns_by_machine.items():
        rows_sorted = sorted(rows, key=lambda r: (r["start"], r["end"]))
        prev_end = None
        n_overlaps = 0
        idle_gaps = []
        first_start = rows_sorted[0]["start"] if rows_sorted else None
        last_end = rows_sorted[-1]["end"] if rows_sorted else None
        busy = 0.0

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
                    # extend prev_end to max(prev_end, e) so we keep consistent scan
                    prev_end = max(prev_end, e)
                else:
                    idle_gaps.append(max(0.0, s - prev_end))
                    prev_end = max(prev_end, e)
            else:
                prev_end = e

        # makespan & utilization for this machine
        if first_start is not None and last_end is not None and last_end > first_start:
            mkspan = last_end - first_start
            util = (busy / mkspan) if mkspan > 1e-9 else 0.0
        else:
            mkspan = 0.0
            util = 0.0

        idle_mean = mean(idle_gaps) if idle_gaps else 0.0
        idle_med  = median(idle_gaps) if idle_gaps else 0.0
        if idle_gaps:
            igs = sorted(idle_gaps)
            p90 = igs[int(0.9 * (len(igs)-1))]
        else:
            p90 = 0.0

        machine_table.append({
            "machine": mkey,
            "assigns": len(rows),
            "busy_min": busy,
            "first_start_min": first_start,
            "last_end_min": last_end,
            "makespan_min": mkspan,
            "utilization": util,
            "overlaps": n_overlaps,
            "idle_mean_min": idle_mean,
            "idle_median_min": idle_med,
            "idle_p90_min": p90
        })

    # --- Per-provider summary ---
    provider_table = []
    for prov, rows in assigns_by_provider.items():
        if not rows:
            continue
        first = min(r["start"] for r in rows)
        last  = max(r["end"]   for r in rows)
        busy  = sum(r["end"] - r["start"] for r in rows)
        mk    = last - first if last > first else 0.0
        util  = (busy / mk) if mk > 1e-9 else 0.0
        provider_table.append({
            "provider": prov,
            "assigns": len(rows),
            "busy_min": busy,
            "first_start_min": first,
            "last_end_min": last,
            "makespan_min": mk,
            "utilization": util
        })

    # --- Window sanity (optional, best-effort) ---
    # If you want a strict check “start is within any known window at that time”, you need
    # a precise window timeline. We only print a coarse metric here.
    window_samples = 0
    window_outside = 0
    for ep_id, wins in windows_timeline.items():
        # deduplicate / sort unique windows
        uniq = []
        for wl, wu in wins:
            if not uniq or uniq[-1] != (wl, wu):
                uniq.append((wl, wu))
        uniq.sort()
        if ep_id is None:
            continue
        # check assigns of this episode (approximate: filter by matching ep_id)
        for mkey, rows in assigns_by_machine.items():
            for r in rows:
                if r.get("episode_id") != ep_id:
                    continue
                s = r["start"]
                window_samples += 1
                inside = any((wl <= s < wu) for (wl, wu) in uniq)
                if not inside:
                    window_outside += 1

    # --- Stall detection ---
    # We take the decision timeline and look for large gaps between consecutive 'assign' marks.
    # If next assign is > idle_threshold minutes later, we flag a potential stall.
    stalls = []
    assign_times = sorted(t for (t, lbl) in timeline_marks if lbl == "assign")
    for a, b in zip(assign_times, assign_times[1:]):
        if (b - a) > idle_threshold:
            stalls.append((a, b, b - a))

    # === Printing ===
    print("=== GLOBAL ===")
    print(f"Episodes: {len(episodes)}")
    print(f"Window rolls: {len(window_rolls)}")
    print(f"Total assignments: {sum(len(v) for v in assigns_by_machine.values())}")
    if global_first_start is not None:
        print(f"Global first start: {global_first_start:.1f} min")
        print(f"Global last end   : {global_last_end:.1f} min")
        print(f"Global makespan   : {global_makespan:.1f} min")
    else:
        print("No assignments in log.")

    if window_samples > 0:
        print(f"\nWindow consistency: {window_samples - window_outside}/{window_samples} "
              f"({100.0 * (window_samples - window_outside) / max(1, window_samples):.1f}%) "
              f"assign starts fall within a known window snapshot.")
    else:
        print("\nWindow consistency: no window snapshots to compare.")

    print("\n=== MACHINES (top by assigns) ===")
    machine_table.sort(key=lambda r: (-r["assigns"], r["machine"]))
    header = f"{'machine':35} {'assigns':>7} {'busy_min':>10} {'mkspan':>9} {'util%':>7} {'overlaps':>9} {'idle_mean':>10} {'idle_p90':>9}"
    print(header)
    print("-"*len(header))
    for row in machine_table[:topN]:
        util_pct = 100.0 * row["utilization"]
        print(f"{row['machine'][:35]:35} {row['assigns']:7d} {row['busy_min']:10.1f} {row['makespan_min']:9.1f} "
              f"{util_pct:7.1f} {row['overlaps']:9d} {row['idle_mean_min']:10.1f} {row['idle_p90_min']:9.1f}")

    if overlaps:
        print(f"\nConflicts/overlaps: {len(overlaps)}")
        ex = overlaps[0]
        print(f"  sample: {ex['machine']} prev_end={ex['prev_end']:.1f} > next_start={ex['next_start']:.1f} "
              f"(part={ex['part']}, op={ex['op_id']})")
    else:
        print("\nConflicts/overlaps: 0")

    print("\n=== PROVIDERS (by assigns) ===")
    provider_table.sort(key=lambda r: (-r["assigns"], r["provider"]))
    ph = f"{'provider':20} {'assigns':>7} {'busy_min':>10} {'mkspan':>9} {'util%':>7}"
    print(ph)
    print("-"*len(ph))
    for row in provider_table[:topN]:
        util_pct = 100.0 * row["utilization"]
        print(f"{row['provider'][:20]:20} {row['assigns']:7d} {row['busy_min']:10.1f} {row['makespan_min']:9.1f} {util_pct:7.1f}")

    # Stalls
    print(f"\n=== STALLS (>{idle_threshold} min between assigns) ===")
    if stalls:
        for (a, b, gap) in stalls[:10]:
            print(f"  gap={gap:.1f} min between decision {a:.1f} → {b:.1f}")
        if len(stalls) > 10:
            print(f"  ... (+{len(stalls)-10} more)")
    else:
        print("  none")

    return machine_table, provider_table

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
    mtab, ptab = analyze(args.path, topN=args.top, idle_threshold=args.idle_threshold)
    if args.csv:
        cols = ["machine", "assigns", "busy_min", "first_start_min", "last_end_min",
                "makespan_min", "utilization", "overlaps", "idle_mean_min", "idle_median_min", "idle_p90_min"]
        maybe_write_csv(mtab, args.csv, cols)
    if args.providers_csv:
        pcols = ["provider", "assigns", "busy_min", "first_start_min", "last_end_min", "makespan_min", "utilization"]
        maybe_write_csv(ptab, args.providers_csv, pcols)

if __name__ == "__main__":
    main()
