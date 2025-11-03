# FJSP_Spanish_Pilot/utils/export_schedule.py
import json
from typing import Dict, Any

def graph_assignments_to_json(graph) -> Dict[str, Any]:
    out = {"parts": []}
    for pid, part in graph.parts.items():
        P = {
            "part_id": pid,
            "request_id": getattr(part, "request_id", None),
            "customer_tt": getattr(part, "customer_tt", None),
            "due_min": getattr(part, "due_min", None),
            "due_max": getattr(part, "due_max", None),
            "operations": []
        }
        for oid in graph.part_ops[pid]:
            o = graph.operations[oid]
            mach = o.assigned_machine
            prov = None
            if mach is not None:
                prov = graph.machines[mach].provider_id
            P["operations"].append({
                "op_id": oid,
                "op_type": o.op_type,
                "assigned_machine": mach,
                "provider": prov,
                "interval": list(o.assigned_interval) if getattr(o, "assigned_interval", None) else None,
                "status": o.status
            })
        out["parts"].append(P)
    return out
