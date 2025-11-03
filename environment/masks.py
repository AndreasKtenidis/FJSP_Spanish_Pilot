# FJSP_Spanish_Pilot/environment/masks.py

from typing import Dict, Tuple, Optional,List
from FJSP_Spanish_Pilot.environment.nodes import Operation, OpStatus, Slot, Time
from FJSP_Spanish_Pilot.environment.dynamicGraph import DynamicGraph


class Feasibility:
    @staticmethod
    def _norm(label: str) -> str:
        return str(label).strip().lower()

    @staticmethod
    def predecessors_done(g: DynamicGraph, oid: str) -> bool:
        o = g.operations[oid]
        if o.step_idx == 0:
            return True
        prev_oid = g.part_ops[o.part_id][o.step_idx - 1]
        return g.operations[prev_oid].status == OpStatus.DONE

    @staticmethod
    def eligible(g: DynamicGraph, o: Operation, s: Slot) -> bool:
        m = g.machines[s.machine_id]
        caps = {Feasibility._norm(k): v for k, v in m.capabilities.items()}
        return Feasibility._norm(o.op_type) in caps

    @staticmethod
    def proc_time(graph, o, s) -> float:
        m = graph.machines[s.machine_id]
        key = Feasibility._norm(o.op_type)
        base = float(m.capabilities[key])   
        mult = float(getattr(o, "proc_multiplier", 1.0))
        return base * mult


    @staticmethod
    def time_fit(o: Operation, s: Slot, dur: float, est: float) -> bool:
        start = max(s.start, est)
        return (start + dur) <= s.end



class MaskBuilder:
    def build(
        self,
        g: DynamicGraph,
        now: Time,
        *,
        transition_matrix: Optional[Dict[str, Dict[str, float]]] = None,
        ops_order: Optional[List[str]] = None,
        slots_order: Optional[List[str]] = None,
    ):
        
        if ops_order is None:
            ops = [oid for oid, o in g.operations.items() if o.status == OpStatus.WAITING]
        else:
            
            ops = [oid for oid in ops_order if g.operations[oid].status == OpStatus.WAITING]

        if slots_order is None:
            slots = list(g.slots.keys())
        else:
            slots = [sid for sid in slots_order if sid in g.slots]

        prec_mask: Dict[str, bool] = {oid: Feasibility.predecessors_done(g, oid) for oid in ops}
        elig_mask: Dict[Tuple[str, str], bool] = {}
        timefit_mask: Dict[Tuple[str, str], bool] = {}

        for oid in ops:
            o = g.operations[oid]
            if not prec_mask[oid]:
                for sid in slots:
                    elig_mask[(oid, sid)] = False
                    timefit_mask[(oid, sid)] = False
                continue

            est = max(o.earliest_start, now)
            # prev provider if exists 
            prev_provider = None
            if o.step_idx > 0:
                prev_oid = g.part_ops[o.part_id][o.step_idx - 1]
                prev_m = g.operations[prev_oid].assigned_machine
                if prev_m is not None:
                    prev_provider = g.machines[prev_m].provider_id

            part = g.parts[o.part_id]

            for sid in slots:
                s = g.slots[sid]
                # eligibility at capability
                el = Feasibility.eligible(g, o, s)
                elig_mask[(oid, sid)] = el
                if not el:
                    timefit_mask[(oid, sid)] = False
                    continue

                #  transition-aware extras 
                curr_provider = g.machines[s.machine_id].provider_id

                extra_customer = 0.0
                if getattr(part, "customer_tt", None) and o.step_idx == 0:
                    extra_customer = float(part.customer_tt.get(curr_provider, 0.0))

                extra_transition = 0.0
                if o.step_idx > 0 and transition_matrix is not None and prev_provider is not None:
                    if prev_provider != curr_provider:
                        extra_transition = float(
                            transition_matrix.get(prev_provider, {}).get(curr_provider, 0.0)
                        )

                extra_total = extra_customer + extra_transition

                dur = Feasibility.proc_time(g, o, s)
                start = max(s.start, est + extra_total)
                timefit_mask[(oid, sid)] = (start + dur) <= s.end

        return ops, slots, prec_mask, elig_mask, timefit_mask

