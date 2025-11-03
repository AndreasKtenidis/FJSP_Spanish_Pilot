# FJSP_Spanish_Pilot/graph/obs_builder.py
from dataclasses import dataclass
from typing import Dict, List
import torch

from FJSP_Spanish_Pilot.environment.nodes import OpStatus, Time
from FJSP_Spanish_Pilot.environment.dynamicGraph import DynamicGraph


@dataclass
class ObsPack:
    now: Time
    # action space for WAITING ops
    op_ids: List[str]
    slot_ids: List[str]
    op_feats: torch.Tensor      # [O, d_op]
    slot_feats: torch.Tensor    # [S, d_slot]
    action_ids: torch.Tensor    # [A,2] (op_idx, slot_idx)
    valid_mask: torch.Tensor    # [A] bool
    O: int
    S: int
    # meta for HeteroData building
    all_op_ids: List[str]       # all ops (waiting/scheduled/running/done)
    machine_ids: List[str]
    provider_ids: List[str]
    part_ids: List[str]
    # maps for quick indexing
    idx_maps: Dict[str, Dict[str, int]]
    window: tuple[float, float] | None = None


class ObservationBuilder:
    """
    1) build() -> ObsPack with flat action map (WAITING ops x S slots).
    2) build_heterodata() -> HeteroData with 5 node-types & and edges.
    """
    def __init__(self, mask_builder):
        self.mb = mask_builder

    # -----------------------
    # Feature helpers 
    # -----------------------
    def _op_feature(self, g: DynamicGraph, oid: str, now: Time) -> torch.Tensor:
        o = g.operations[oid]
        part = g.parts[o.part_id]
        total_steps = len(g.part_ops[o.part_id])
        remaining = total_steps - o.step_idx
        priority = float(getattr(part, "priority", 1.0))
        due_min = getattr(part, "due_min", None)
        slack = (due_min - now) if (due_min is not None) else 0.0
        return torch.tensor(
            [o.earliest_start, float(o.step_idx), float(remaining), priority, float(slack)],
            dtype=torch.float32,
        )

    def _slot_feature(self, g: DynamicGraph, sid: str, now: Time) -> torch.Tensor:
        s = g.slots[sid]
        dist = max(0.0, s.start - now)
        return torch.tensor([s.start, s.end, s.length, dist], dtype=torch.float32)

    def _machine_feature(self, g: DynamicGraph, mid: str) -> torch.Tensor:
        m = g.machines[mid]
        cap_count = float(len(m.capabilities))
        util = 0.0  # TODO: real utilization from calendar
        return torch.tensor([cap_count, util], dtype=torch.float32)

    def _provider_feature(self, g: DynamicGraph, pid: str) -> torch.Tensor:
        count = sum(1 for m in g.machines.values() if m.provider_id == pid)
        return torch.tensor([float(count)], dtype=torch.float32)

    def _part_feature(self, g: DynamicGraph, pid: str, now: Time) -> torch.Tensor:
        p = g.parts[pid]
        nops = len(g.part_ops[pid])
        slack = (p.due_min - now) if (getattr(p, "due_min", None) is not None) else 0.0
        return torch.tensor([float(nops), float(p.priority), float(slack)], dtype=torch.float32)

    # -----------------------
    # Main: build ObsPack (flat action space)
    # -----------------------
    def build(
        self,
        g: DynamicGraph,
        now: Time,
        *,
        window: tuple[float, float] | None = None,
        fixed_constraints: dict | None = None,
        transition_matrix: Dict[str, Dict[str, float]] | None = None
    ) -> ObsPack:
        """
        Creates observation WITH pre-filtering:
        - keeps only ops/slots in [wl, wu) if window is given,
        - applies fixed constraints (op->slot, op->machine) before building the action space.
        """

        #  unpack window
        wl, wu = (None, None)
        if window is not None:
            wl, wu = float(window[0]), float(window[1])

        #  default fixed constraints container
        if fixed_constraints is None:
            fixed_constraints = {"op2slot": set(), "op2mach": {}}
        op2slot_fixed: set[tuple[str, str]] = set(fixed_constraints.get("op2slot", set()))
        op2mach_fixed: dict[str, str] = dict(fixed_constraints.get("op2mach", {}))

        #  IDs for HeteroData
        all_op_ids   = list(g.operations.keys())
        machine_ids  = list(g.machines.keys())
        provider_ids = list(g.providers.keys())
        part_ids     = list(g.parts.keys())

        # WAITING ops  + window filter
        waiting_op_ids = [oid for oid, o in g.operations.items() if o.status == OpStatus.WAITING]
        # time-order for stability
        waiting_op_ids.sort(key=lambda oid: (g.operations[oid].earliest_start, g.operations[oid].step_idx, oid))
        if wu is not None:
            #save op that can start before window ends
            waiting_op_ids = [oid for oid in waiting_op_ids if g.operations[oid].earliest_start < wu]

        #  Slots + window filter
        slot_ids = list(g.slots.keys())
        slot_ids.sort(key=lambda sid: (g.slots[sid].start, g.slots[sid].end, sid))
        if wl is not None and wu is not None:
            slot_ids = [sid for sid in slot_ids if (g.slots[sid].start >= wl and g.slots[sid].start < wu)]

        # build masks from MaskBuilder 
        ops_m, slots_m, prec, elig, timefit = self.mb.build(
            g, now,
            transition_matrix=transition_matrix,
            ops_order=waiting_op_ids,
            slots_order=slot_ids
        )
        assert ops_m == waiting_op_ids and slots_m == slot_ids, "ID ordering mismatch in ObservationBuilder.build"

        #  helper: allowed slots per op based on fixes
        # 1) if (op,slot) fixed -> only this pair
        # 2) else if op->machine fixed -> only slots of machine
        # 3) else -> all slots
        slot_ids_set = set(slot_ids)
        machine_of_slot = {sid: g.slots[sid].machine_id for sid in slot_ids}  
        op_allowed_slots: dict[str, list[str]] = {}

        #  fixed op2slot per op
        op2slot_fixed_map: dict[str, set[str]] = {}
        for (fo, fs) in op2slot_fixed:
            op2slot_fixed_map.setdefault(fo, set()).add(fs)

        for oid in waiting_op_ids:
            if oid in op2slot_fixed_map:
                # save only  fixed slots at current window/slot set
                cand = [sid in slot_ids_set and sid or None for sid in op2slot_fixed_map[oid]]
                allowed = [sid for sid in cand if sid is not None]
            elif oid in op2mach_fixed:
                mid = op2mach_fixed[oid]
                allowed = [sid for sid in slot_ids if machine_of_slot.get(sid) == mid]
            else:
                allowed = slot_ids  # without fixing

            op_allowed_slots[oid] = allowed

        # --- flat action map + valid mask 
        action_ids, valid = [], []
        for i, oid in enumerate(waiting_op_ids):
            allowed = op_allowed_slots.get(oid, [])
            if not allowed:
                continue  
            for sid in allowed:
                j = slot_ids.index(sid)  
                action_ids.append((i, j))
                v = 1 if (prec[oid] and elig.get((oid, sid), False) and timefit.get((oid, sid), False)) else 0
                valid.append(v)

        # tensors
        action_ids_t = torch.tensor(action_ids, dtype=torch.long) if action_ids else torch.zeros(0, 2, dtype=torch.long)
        valid_mask_t = torch.tensor(valid, dtype=torch.bool) if valid else torch.zeros(0, dtype=torch.bool)

        # features 
        op_feats = torch.stack([self._op_feature(g, oid, now) for oid in waiting_op_ids]) if waiting_op_ids else torch.zeros(0, 5)
        slot_feats = torch.stack([self._slot_feature(g, sid, now) for sid in slot_ids]) if slot_ids else torch.zeros(0, 4)

        # index maps,  'op_waiting' & 'slot' are at filtered IDs)
        idx_maps = {
            "op": {oid: i for i, oid in enumerate(all_op_ids)},
            "op_waiting": {oid: i for i, oid in enumerate(waiting_op_ids)},
            "slot": {sid: i for i, sid in enumerate(slot_ids)},
            "machine": {mid: i for i, mid in enumerate(machine_ids)},
            "provider": {pid: i for i, pid in enumerate(provider_ids)},
            "part": {pid: i for i, pid in enumerate(part_ids)},
        }

        return ObsPack(
            now=now,
            op_ids=waiting_op_ids,
            slot_ids=slot_ids,
            op_feats=op_feats,
            slot_feats=slot_feats,
            action_ids=action_ids_t.view(-1, 2),
            valid_mask=valid_mask_t.view(-1),
            O=len(waiting_op_ids), S=len(slot_ids),
            all_op_ids=all_op_ids,
            machine_ids=machine_ids,
            provider_ids=provider_ids,
            part_ids=part_ids,
            idx_maps=idx_maps,
            window=(wl, wu) if (window is not None) else None
        )


    # -----------------------
    # Build full HeteroData 
    # -----------------------
    def build_heterodata(self, g: DynamicGraph, obs: ObsPack):
        from torch_geometric.data import HeteroData
        data = HeteroData()

        # ----- node features -----
        op_all_feats = torch.stack([self._op_feature(g, oid, obs.now) for oid in obs.all_op_ids]) if obs.all_op_ids else torch.zeros(0,5)
        data['op'].x = op_all_feats
        data['slot'].x = obs.slot_feats

        mach_feats = torch.stack([self._machine_feature(g, mid) for mid in obs.machine_ids]) if obs.machine_ids else torch.zeros(0,2)
        prov_feats = torch.stack([self._provider_feature(g, pid) for pid in obs.provider_ids]) if obs.provider_ids else torch.zeros(0,1)
        part_feats = torch.stack([self._part_feature(g, pid, obs.now) for pid in obs.part_ids]) if obs.part_ids else torch.zeros(0,3)

        data['machine'].x  = mach_feats
        data['provider'].x = prov_feats
        data['part'].x     = part_feats

        idx = obs.idx_maps

        # 1) precedence: op -> op
        prec_src, prec_dst = [], []
        for oid in obs.all_op_ids:
            o = g.operations[oid]
            if o.step_idx > 0:
                prev_oid = g.part_ops[o.part_id][o.step_idx - 1]
                i = idx['op'][prev_oid]; j = idx['op'][oid]
                prec_src.append(i); prec_dst.append(j)
        data['op','prec','op'].edge_index = torch.tensor([prec_src, prec_dst], dtype=torch.long) if prec_src else torch.empty(2,0, dtype=torch.long)

        # 2) candidate: op <-> slot (only valid )
        cand_src, cand_dst = [], []
        for a, (i_wait, j) in enumerate(obs.action_ids.tolist()):
            if obs.valid_mask[a].item():
                oid = obs.op_ids[i_wait]
                i_global = idx['op'][oid]
                cand_src.append(i_global); cand_dst.append(j)
        data['op','cand','slot'].edge_index = torch.tensor([cand_src, cand_dst], dtype=torch.long) if cand_src else torch.empty(2,0, dtype=torch.long)

        # 3) slot next (per machine)
        ss_src, ss_dst = [], []
        for mid, sids in g.machine_slots.items():
            ordered = sorted(sids, key=lambda s: g.slots[s].start)
            for a, b in zip(ordered, ordered[1:]):
                if a in idx['slot'] and b in idx['slot']:
                    ss_src.append(idx['slot'][a]); ss_dst.append(idx['slot'][b])
        data['slot','next','slot'].edge_index = torch.tensor([ss_src, ss_dst], dtype=torch.long) if ss_src else torch.empty(2,0, dtype=torch.long)

        # 4) slot -> machine (of)
        so_src, so_dst = [], []
        for sid in obs.slot_ids:
            mid = g.slots[sid].machine_id
            so_src.append(idx['slot'][sid]); so_dst.append(idx['machine'][mid])
        data['slot','of','machine'].edge_index = torch.tensor([so_src, so_dst], dtype=torch.long) if so_src else torch.empty(2,0, dtype=torch.long)

        # 5) machine -> provider (owned_by)
        mp_src, mp_dst = [], []
        for mid in obs.machine_ids:
            pid = g.machines[mid].provider_id
            mp_src.append(idx['machine'][mid]); mp_dst.append(idx['provider'][pid])
        data['machine','owned_by','provider'].edge_index = torch.tensor([mp_src, mp_dst], dtype=torch.long) if mp_src else torch.empty(2,0, dtype=torch.long)

        # 6) part -> op (has)
        po_src, po_dst = [], []
        for pid, oids in g.part_ops.items():
            for oid in oids:
                po_src.append(idx['part'][pid]); po_dst.append(idx['op'][oid])
        data['part','has','op'].edge_index = torch.tensor([po_src, po_dst], dtype=torch.long) if po_src else torch.empty(2,0, dtype=torch.long)
        
        # 7)reverse: op -> part
        op2part_src, op2part_dst = po_dst, po_src
        data['op','of_part','part'].edge_index = torch.tensor([op2part_src, op2part_dst], dtype=torch.long) \
            if len(op2part_src) else torch.empty(2,0, dtype=torch.long)

        # 8)reverse: machine -> slot (has_slot) from slot->machine (of)
        data['machine','has_slot','slot'].edge_index = torch.tensor([so_dst, so_src], dtype=torch.long) \
            if len(so_src) else torch.empty(2,0, dtype=torch.long)

        # 9)reverse: provider -> machine (owns) from machine->provider (owned_by)
        data['provider','owns','machine'].edge_index = torch.tensor([mp_dst, mp_src], dtype=torch.long) \
            if len(mp_src) else torch.empty(2,0, dtype=torch.long)
        
        for nt in data.node_types:
            N = int(data[nt].x.size(0))
            data[nt].batch = torch.zeros(N, dtype=torch.long)
            
        data.meta = {
            "now": obs.now,
            "idx_maps": idx,
            "ids": {
                "op_all": obs.all_op_ids, "op_waiting": obs.op_ids,
                "slot": obs.slot_ids, "machine": obs.machine_ids,
                "provider": obs.provider_ids, "part": obs.part_ids
            },
            "window": ([float(obs.window[0]), float(obs.window[1])] if obs.window is not None else None),
            "filtered_counts": {"ops": int(obs.O), "slots": int(obs.S), "actions": int(obs.action_ids.size(0))},
        }

        return data
        
