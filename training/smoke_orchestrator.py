# training/smoke_orchestrator.py
from __future__ import annotations

if __name__ == "__main__" and __package__ is None:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


import argparse
from pathlib import Path
from datetime import datetime


from training.orchestrator import PeriodOrchestrator, DEFAULT_OUT_ROOT

def parse_args():
    ap = argparse.ArgumentParser(description="One-shot orchestrator smoke test (no training).")
    ap.add_argument("--events-path",
                    default="/home/aktenidis/JSSPprojects/FJSP_Spanish_Pilot/logs/events.jsonl",
                    help="Path to events.jsonl (will be created if missing)")
    ap.add_argument("--t0-iso",
                    default=datetime.now().replace(microsecond=0).isoformat(),
                    help="Simulation anchor ISO (e.g. 2025-01-01T00:00:00)")
    ap.add_argument("--out-root",
                    default=DEFAULT_OUT_ROOT,  # /home/aktenidis/JSSPprojects/FJSP_Spanish_Pilot/out
                    help="Root output dir (aggregates/checkpoints/plots)")
    ap.add_argument("--periods",
                    nargs="+",
                    choices=["weekly","monthly","yearly"],
                    default=["weekly","monthly","yearly"],
                    help="Which periods to aggregate")
    ap.add_argument("--no-autoplot", action="store_true",
                    help="Disable auto plotting (by default plotting is ON)")
    ap.add_argument("--touch-events", action="store_true",
                    help="If set, creates an empty events.jsonl if it doesn't exist")
    ap.add_argument("--print-index", action="store_true",
                    help="Print out/aggregates/index.json after run if exists")
    return ap.parse_args()

class _Dummy:
    """ lightweight stub for model/optimizer with .state_dict() """
    def state_dict(self):
        return {}

def main():
    args = parse_args()

    events_path = Path(args.events_path)
    if not events_path.exists():
        if args.touch_events:
            events_path.parent.mkdir(parents=True, exist_ok=True)
            events_path.touch()
            print(f"[smoke] created empty {events_path}")
        else:
            print(f"[smoke][warn] events file does not exist: {events_path}")
            print("        (Pass --touch-events to create an empty file for path checks.)")

    orch = PeriodOrchestrator(
        events_path=str(events_path),
        t0_iso=args.t0_iso,
        out_root=args.out_root,
        periods=tuple(args.periods),
        checkpoint_tag="smoke",
        auto_plot=not args.no_autoplot,
    )

    # one-shot invocation with dummy model/optimizer
    dummy_model = _Dummy()
    dummy_opt = _Dummy()

    print("[smoke] running orchestrator.on_update once …")
    orch.on_update(
        upd=0,
        steps=0,
        rstats={"episodes": 0, "avg_ep_reward": 0.0},
        env=None,
        model=dummy_model,
        optimizer=dummy_opt
    )
    print("[smoke] done.")
    print(f"[smoke] check:\n  aggregates: {Path(args.out_root) / 'aggregates'}\n"
          f"  plots:      {Path(args.out_root) / 'plots'}\n"
          f"  ckpts:      {Path(args.out_root) / 'checkpoints'}")

    if args.print_index:
        idx = Path(args.out_root) / "aggregates" / "index.json"
        if idx.exists():
            print("\n[index.json]")
            print(idx.read_text(encoding="utf-8"))
        else:
            print("\n[index.json not found yet]")

if __name__ == "__main__":
    main()