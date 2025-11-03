# FJSP_Spanish_Pilot/scripts/demo_build_graph.py
from pathlib import Path

from FJSP_Spanish_Pilot.data.io_json import load_from_json
from FJSP_Spanish_Pilot.environment.calendar_slots import SlotRefresher
from FJSP_Spanish_Pilot.environment.masks import MaskBuilder
from FJSP_Spanish_Pilot.environment.nodes import Time


def quick_diagnose(g):
    """
Prints basic diagnostics:
- first waiting op & type
- number of unique capability labels
- how many machines are eligible for the type
- example capabilities from a machine
"""
    waiting = [oid for oid, o in g.operations.items() if o.status == "waiting"]
    if not waiting:
        print("[Diag] no waiting ops.")
        return
    oid = waiting[0]
    o = g.operations[oid]
    print(f"\n[Diag] first waiting op: {oid} | op_type='{o.op_type}'")

    # labels from capabilities
    all_caps = set()
    for M in g.machines.values():
        all_caps |= set(M.capabilities.keys())
    print(f"[Diag] total unique capability labels: {len(all_caps)}")
    print("       sample:", list(sorted(all_caps))[:10])

   
    elig_mids = [M.mid for M in g.machines.values() if o.op_type in M.capabilities]
    print(f"[Diag] machines eligible for exact '{o.op_type}': {len(elig_mids)}")

    
    anyM = next(iter(g.machines.values()))
    print(f"[Diag] example machine '{anyM.mid}' capabilities keys (sample):", list(anyM.capabilities.keys())[:5])


def check_elig_slots_and_timefit(g, now: Time):
    """
For the first waiting op:
- list of eligible machines
- how many slots each has
- time-fit per slot (quick sample)
"""
    waiting = [oid for oid, o in g.operations.items() if o.status == "waiting"]
    if not waiting:
        print("[Check] No waiting ops.")
        return
    oid = waiting[0]
    o = g.operations[oid]
    op_type = o.op_type
    print(f"\n[Check] op={oid} type='{op_type}' earliest_start={o.earliest_start:.1f}")

    elig_mids = [M.mid for M in g.machines.values() if op_type in M.capabilities]
    print(f"[Check] eligible machines for '{op_type}': {len(elig_mids)} → {elig_mids}")

    total_pairs = 0
    valid_pairs = 0
    for mid in elig_mids:
        sids = g.machine_slots.get(mid, [])
        dur = g.machines[mid].capabilities[op_type]
        print(f"  - {mid}: slots={len(sids)} (dur={dur})")
        for sid in sids[:5]:  # δείγμα
            s = g.slots[sid]
            start = max(s.start, o.earliest_start)
            tf = (start + dur) <= s.end
            print(f"      slot {sid}: [{s.start:.1f}, {s.end:.1f}] len={s.length:.1f} → timefit={tf}")
            total_pairs += 1
            valid_pairs += int(tf)
    print(f"[Check] total candidate (op,slot) over eligible machines: {total_pairs}, timefit True in sample: {valid_pairs}")


def count_valid_pairs(g, now: Time, mask_builder: MaskBuilder):
    """
Total valid pair count (op,slot) for all WAITING ops.
Useful to clarify if there are any actions at all.
"""
    ops, slots, prec, elig, timefit = mask_builder.build(g, now)
    total = 0
    valid = 0
    for oid in ops:
        for sid in slots:
            total += 1
            if prec[oid] and elig[(oid, sid)] and timefit[(oid, sid)]:
                valid += 1
    print(f"\n[ValidPairs] total={total}, valid={valid} at now={now:.1f} (min)")


def main():
    # 1) Load graph from JSON
    json_path = Path("/home/aktenidis/JSSPprojects/FJSP_Spanish_Pilot/synthetic_data/generated_input_5.json")
    g = load_from_json(str(json_path), t0="2024-12-01 00:00")

 
    quick_diagnose(g)

    # 2) create slots
    now: Time = 10.5 * 60  # 10:30
    refresher = SlotRefresher(g)
    refresher.refresh_all(now)

    print("\n=== Snapshot after slot refresh ===")
    print(f"Providers: {list(g.providers.keys())}")
    print(f"Machines:  {list(g.machines.keys())}")
    print(f"Slots:     {len(g.slots)} (first 5: {list(g.slots.keys())[:5]})")

    # 3)mask for action=(op, slot)
    mb = MaskBuilder()
    ops, slots, prec, elig, timefit = mb.build(g, now)
    print(f"Waiting ops: {len(ops)} | Candidate slots: {len(slots)}")


    if ops and slots:
        oid = ops[0]
        print(f"\nExample feasibility for {oid} (first slots):")
        for sid in slots[:8]:
            print(f"  {sid} elig: {elig[(oid, sid)]} timefit: {timefit[(oid, sid)]}")


    check_elig_slots_and_timefit(g, now)


    count_valid_pairs(g, now, mb)


if __name__ == "__main__":
    main()
