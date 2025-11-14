# FJSP_Spanish_Pilot/environment/action_applier.py  
from __future__ import annotations
from typing import Optional, Tuple, Dict
from FJSP_Spanish_Pilot.environment.dynamicGraph import DynamicGraph
from FJSP_Spanish_Pilot.environment.masks import Feasibility
from FJSP_Spanish_Pilot.environment.nodes import OpStatus, Time

EPS = 1e-6  

class ActionApplier:
    def apply(
        self,
        graph: DynamicGraph,
        refresher,               
        oid: str,
        sid: str,
        *,
        earliest_start: Optional[Time] = None,
        transition_matrix: Optional[Dict[str, Dict[str, float]]] = None
    ) -> Tuple[float, Tuple[Time, Time], Dict[str, float]]:
       
        o = graph.operations[oid]
        s = graph.slots[sid]
        m = graph.machines[s.machine_id]
        part = graph.parts[o.part_id]
        curr_provider = m.provider_id

        #  op must be WAITING
        if o.status != OpStatus.WAITING:
            return 0.0, (o.earliest_start, o.earliest_start), {
                "extra_customer": 0.0, "extra_transition": 0.0, "extra_total": 0.0,
                "reason": "op_not_waiting"
        }

        if s.machine_id != m.mid:
            return 0.0, (o.earliest_start, o.earliest_start), {
                "extra_customer": 0.0, "extra_transition": 0.0, "extra_total": 0.0,
                "reason": "slot_machine_mismatch"
            }
        
        est = o.earliest_start if earliest_start is None else max(o.earliest_start, earliest_start)

        #  transition times  
        extra_customer = 0.0
        extra_transition = 0.0

        # (a) customer -> provider 
        if getattr(part, "customer_tt", None) and o.step_idx == 0:
            extra_customer = float(part.customer_tt.get(curr_provider, 0.0))

        # (b) inter-provider transition 
        if o.step_idx > 0 and transition_matrix is not None:
            prev_oid = graph.part_ops[o.part_id][o.step_idx - 1]
            prev_mach = graph.operations[prev_oid].assigned_machine
            if prev_mach is not None:
                prev_provider = graph.machines[prev_mach].provider_id
                if prev_provider != curr_provider:
                    extra_transition = float(
                        transition_matrix.get(prev_provider, {}).get(curr_provider, 0.0)
                    )

        extra_total = extra_customer + extra_transition

        # ---------- compute candidate interval ----------
        dur = float(Feasibility.proc_time(graph, o, s))
        if dur < 0:
            
            return 0.0, (est, est), {
                "extra_customer": extra_customer,
                "extra_transition": extra_transition,
                "extra_total": extra_total,
                "reason": "negative_duration",
            }

        start = max(s.start, est + extra_total)
        end = start + dur

        # time-fit guard
        if end > s.end + EPS:
            return 0.0, (est, est), {
                "extra_customer": extra_customer,
                "extra_transition": extra_transition,
                "extra_total": extra_total,
                "reason": "time_fit_fail", 
            }

        #  overlap guard with manager 
        sm = refresher.managers[m.mid]
        if hasattr(sm, "is_free") and callable(getattr(sm, "is_free")):
            if not sm.is_free(start, end):
               
                return 0.0, (est, est), {
                    "extra_customer": extra_customer,
                    "extra_transition": extra_transition,
                    "extra_total": extra_total,
                    "reason": "overlap_or_not_free",
                }

        # First book, after commit 
        try:
            # book_and_refresh update immidiately slotsat graph
            if not sm.is_free(start, end):
                return 0.0, (est, est), {..., "reason:"+ "lost_freedom_before_book"}

            refresher.book_and_refresh_machine(m.mid, start, end)

            # post-condition
            if sm.is_free(start, end):
                return 0.0, (est, est), {..., "reason:"+ "post_book_still_free_bug"}
        except Exception as e:
            #  manager/Calendar  overlap check ->if fail do nothing with op
            return 0.0, (est, est), {
                "extra_customer": extra_customer,
                "extra_transition": extra_transition,
                "extra_total": extra_total,
                "reason": f"book_error:{e}",
            }

        # Correct booking -> commit to op
        o.status = OpStatus.SCHEDULED
        o.assigned_machine = m.mid
        o.assigned_interval = (start, end)

        #  push earliest_start 
        seq = graph.part_ops[o.part_id]
        if o.step_idx + 1 < len(seq):
            succ_id = seq[o.step_idx + 1]
            succ = graph.operations[succ_id]
            if succ.earliest_start < end - EPS:
                succ.earliest_start = end

        extras = {
            "extra_customer": extra_customer,
            "extra_transition": extra_transition,
            "extra_total": extra_total,
            "reason": "ok",
        }
        return dur, (start, end), extras
