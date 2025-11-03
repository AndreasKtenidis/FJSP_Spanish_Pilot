# FJSP_Spanish_Pilot/environment/request_gen.py  
from dataclasses import dataclass
from typing import List, Dict, Any
from FJSP_Spanish_Pilot.environment.dynamicGraph import DynamicGraph
from FJSP_Spanish_Pilot.environment.nodes import Part
from FJSP_Spanish_Pilot.utils.logging_utils import fmt_ts

@dataclass
class RequestGenerator:
    events: List[Dict[str,Any]]
    t0: Any
    _cursor: int = 0

    def reset(self, now: float = 0.0):
        self._cursor = 0

    def maybe_inject(self, g: DynamicGraph, now: float, verbose: bool = False) -> int:
        added = 0
        while self._cursor < len(self.events) and self.events[self._cursor]["release"] <= now:
            ev = self.events[self._cursor]; self._cursor += 1
            req_name = f"R{self._cursor}"
            for i in range(ev["N"]):
                pid = f"{req_name}#P{i}"
                p = Part(
                    pid=pid,
                    request_id=f"R{self._cursor}",
                    sequence=ev["sequence"],
                    N=1,
                    due_min=ev.get("due_min"),
                    due_max=ev.get("due_max"),
                    priority=1.0
                )
                #  per-request customer travel times
                setattr(p, "customer_tt", ev.get("customer_tt", {}))
                # store per-op multipliers on ops
                g.add_part_and_ops(p)
                for oid in g.part_ops[p.pid]:
                    g.operations[oid].earliest_start = ev["release"]
                    mults = ev.get("multipliers")
                    if mults is not None and len(mults) > g.operations[oid].step_idx:
                        g.operations[oid].proc_multiplier = float(mults[g.operations[oid].step_idx])
                
                added += ev["N"]
                if verbose:
                    print(f"[{fmt_ts(g.t0, now)}] NEW REQUEST {req_name}: N={ev['N']} sequence={ev['sequence']} "
                        f"due=[{fmt_ts(g.t0, ev['due_min']) if ev.get('due_min') else '–'}..{fmt_ts(g.t0, ev['due_max']) if ev.get('due_max') else '–'}]")
            return added
        

    def has_future(self) -> bool:
        return self._cursor < len(self.events)
