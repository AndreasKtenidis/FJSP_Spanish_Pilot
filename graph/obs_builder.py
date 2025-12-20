# FJSP_Spanish_Pilot/graph/obs_builder.py
from dataclasses import dataclass
from typing import Dict, List
import math
import torch
CPU = torch.device("cpu")
from torch_geometric.data import HeteroData
from dataclasses import replace

from FJSP_Spanish_Pilot.environment.nodes import OpStatus, Time
from FJSP_Spanish_Pilot.environment.dynamicGraph import DynamicGraph

CPU = torch.device("cpu")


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
        return [
            self._safe_float(o.earliest_start, 0.0),
            self._safe_float(o.step_idx, 0.0),
            self._safe_float(remaining, 0.0),
            priority,
            self._safe_float(slack, 0.0),
        ]

    def _slot_feature(self, g: DynamicGraph, sid: str, now: Time) -> torch.Tensor:
        s = g.slots[sid]
        dist = max(0.0, s.start - now)
        return [
            self._safe_float(s.start, 0.0),
            self._safe_float(s.end, 0.0),
            self._safe_float(s.length, 0.0),
            self._safe_float(dist, 0.0),
        ]

    def _machine_feature(self, g: DynamicGraph, mid: str) -> torch.Tensor:
        m = g.machines[mid]
        cap_count = float(len(m.capabilities))
        util = 0.0  # TODO: real utilization from calendar
        return [self._safe_float(cap_count, 0.0), self._safe_float(util, 0.0)]

    def _provider_feature(self, g: DynamicGraph, pid: str) -> torch.Tensor:
        count = sum(1 for m in g.machines.values() if m.provider_id == pid)
        return [self._safe_float(count, 0.0)]

    def _part_feature(self, g: DynamicGraph, pid: str, now: Time) -> torch.Tensor:
        p = g.parts[pid]
        nops = len(g.part_ops[pid])
        slack = (p.due_min - now) if (getattr(p, "due_min", None) is not None) else 0.0
        return [self._safe_float(nops, 0.0), self._safe_float(p.priority, 1.0), self._safe_float(slack, 0.0)]
    
    #---------------------------------
    # Sanity helpers
    #-----------------------

    def _safe_float(self, x, default=0.0):
        try:
            v = float(x)
            if not math.isfinite(v):
                return default
            return v
        except Exception:
            return default

    def _check_nonneg_int(self, t: torch.Tensor, name: str):
        t = torch.as_tensor(t, dtype=torch.long)  
        assert t.dtype == torch.long, f"{name} must be long"
        if t.numel():
            assert (t >= 0).all().item(), f"{name} has negative values"
            assert torch.isfinite(t.float()).all().item(), f"{name} has inf/nan"

    def _check_feats(self, t: torch.Tensor, name: str):
        assert t.dtype in (torch.float32, torch.float16, torch.float64), f"{name} must be float tensor"
        if t.numel():
            assert torch.isfinite(t).all().item(), f"{name} has inf/nan"
        if not t.is_contiguous():
            t = t.contiguous()
        return t

    def _sanitize_slot_bounds(self, sl_starts: torch.Tensor, sl_ends: torch.Tensor):
        # start <= end
        ends = torch.maximum(sl_ends, sl_starts)
        return sl_starts, ends
    
    def _assert_edge_index(self, edge_index: torch.Tensor, num_src: int, num_dst: int, name: str):
        assert edge_index.dtype == torch.long, f"{name} must be torch.long"
        assert edge_index.ndim == 2 and edge_index.size(0) == 2, f"{name} shape must be [2,E]"
        if edge_index.numel() == 0:
            return
        mn = int(edge_index.min().item())
        assert mn >= 0, f"{name} has negative index: {mn}"
        src_max = int(edge_index[0].max().item())
        dst_max = int(edge_index[1].max().item())
        assert src_max < num_src, f"{name} src_max {src_max} >= num_src {num_src}"
        assert dst_max < num_dst, f"{name} dst_max {dst_max} >= num_dst {num_dst}"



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
        - applies HARD fixed constraints (op->slot) before building the action space,
        - does NOT apply any op->machine soft preferences as constraints (soft = bias-only).
        """

        # --- unpack window
        wl, wu = (None, None)
        if window is not None:
            wl, wu = float(window[0]), float(window[1])

        # --- default fixed constraints container (HARD only)
        if fixed_constraints is None:
            fixed_constraints = {"op2slot": set()}  # no op2mach here (soft is bias-only)
        op2slot_fixed: set[tuple[str, str]] = set(fixed_constraints.get("op2slot", set()))

        # --- IDs for HeteroData
        all_op_ids   = list(g.operations.keys())
        machine_ids  = list(g.machines.keys())
        provider_ids = list(g.providers.keys())
        part_ids     = list(g.parts.keys())

        # --- WAITING ops + window filter (ops that can start before window ends)
        waiting_op_ids = [oid for oid, o in g.operations.items() if o.status == OpStatus.WAITING]
        waiting_op_ids.sort(key=lambda oid: (g.operations[oid].earliest_start, g.operations[oid].step_idx, oid))
        if wu is not None:
            waiting_op_ids = [oid for oid in waiting_op_ids if g.operations[oid].earliest_start < wu]

        # --- Slots + window filter
        slot_ids = list(g.slots.keys())
        slot_ids.sort(key=lambda sid: (g.slots[sid].start, g.slots[sid].end, sid))
        if wl is not None and wu is not None:
            slot_ids = [sid for sid in slot_ids if (g.slots[sid].start >= wl and g.slots[sid].start < wu)]

        # --- build masks from MaskBuilder
        ops_m, slots_m, prec, elig, timefit = self.mb.build(
            g, now,
            transition_matrix=transition_matrix,
            ops_order=waiting_op_ids,
            slots_order=slot_ids
        )
        assert ops_m == waiting_op_ids and slots_m == slot_ids, "ID ordering mismatch in ObservationBuilder.build"

        slot_index = {sid: idx for idx, sid in enumerate(slot_ids)}
        slot_ids_set = set(slot_ids)

        # --- HARD helper: allowed slots per op based on HARD fixes only
        # 1) if (op,slot) fixed -> only this pair (if it survives the window filter)
        # 2) else -> all slots; soft (op->machine) never restricts eligibility here
        op2slot_fixed_map: dict[str, set[str]] = {}
        for (fo, fs) in op2slot_fixed:
            op2slot_fixed_map.setdefault(fo, set()).add(fs)

        op_allowed_slots: dict[str, list[str]] = {}
        for oid in waiting_op_ids:
            if oid in op2slot_fixed_map:
                # keep only fixed slots that still exist in this snapshot/window
                fixed_sids = op2slot_fixed_map[oid]
                allowed = [sid for sid in fixed_sids if sid in slot_ids_set]
            else:
                allowed = slot_ids  # no soft restriction here
            op_allowed_slots[oid] = allowed

        # --- flat action map + valid mask
        action_ids, valid = [], []
        for i, oid in enumerate(waiting_op_ids):
            allowed = op_allowed_slots.get(oid, [])
            if not allowed:
                continue
            for sid in allowed:
                j = slot_index.get(sid)
                if j is None:
                    continue
                v = 1 if (prec[oid] and elig.get((oid, sid), False) and timefit.get((oid, sid), False)) else 0
                action_ids.append((i, j))
                valid.append(v)

        # --- tensors
        if len(action_ids) == 0:
            action_ids_t = torch.empty((0, 2), dtype=torch.long, device=CPU)
            valid_mask_t = torch.empty((0,), dtype=torch.bool, device=CPU)
        else:
            
            action_ids_t = torch.as_tensor(action_ids, dtype=torch.long, device=CPU)
            if action_ids_t.ndim != 2 or action_ids_t.size(-1) != 2:
                action_ids_t = action_ids_t.view(-1, 2)

            valid_mask_t = torch.as_tensor(valid, dtype=torch.bool, device=CPU).view(-1)
        
        if action_ids_t.numel() > 0:
            assert action_ids_t[:,0].min().item() >= 0
            assert action_ids_t[:,1].min().item() >= 0
            assert action_ids_t[:,0].max().item() < len(waiting_op_ids), "i_wait out of range"
            assert action_ids_t[:,1].max().item() < len(slot_ids), "j_slot out of range"

            
            A = int(action_ids_t.size(0))
            if valid_mask_t.numel() != A:
                if valid_mask_t.numel() > A:
                    valid_mask_t = valid_mask_t[:A]
                else:
                    pad = torch.ones(A - valid_mask_t.numel(), dtype=torch.bool, device=CPU)
                    valid_mask_t = torch.cat([valid_mask_t, pad], dim=0)

        action_ids_t = action_ids_t.contiguous()
        valid_mask_t = valid_mask_t.contiguous()

        
        self._check_nonneg_int(action_ids_t, "action_ids")

        # --- features

        if waiting_op_ids:
            op_rows = [self._op_feature(g, oid, now) for oid in waiting_op_ids]
            op_feats = torch.as_tensor(op_rows, dtype=torch.float32, device=CPU).contiguous()
        else:
            op_feats = torch.empty((0, 5), dtype=torch.float32, device=CPU).contiguous()

        if slot_ids:
            slot_rows = [self._slot_feature(g, sid, now) for sid in slot_ids]
            slot_feats = torch.as_tensor(slot_rows, dtype=torch.float32, device=CPU).contiguous()
        else:
            slot_feats = torch.empty((0, 4), dtype=torch.float32, device=CPU).contiguous()

        op_feats   = self._check_feats(op_feats, "op_feats")
        slot_feats = self._check_feats(slot_feats, "slot_feats")

        assert torch.isfinite(op_feats).all().item(), "op_feats has NaN/Inf"
        assert torch.isfinite(slot_feats).all().item(), "slot_feats has NaN/Inf"


        # sanitize bounds 
        if slot_feats.numel() > 0:
            l, u = self._sanitize_slot_bounds(slot_feats[:, 0], slot_feats[:, 1])
            slot_feats[:, 0], slot_feats[:, 1] = l, u

       
        idx_maps = {
            "op": {oid: i for i, oid in enumerate(all_op_ids)},
            "op_waiting": {oid: i for i, oid in enumerate(waiting_op_ids)},
            "slot": {sid: i for i, sid in enumerate(slot_ids)},
            "machine": {mid: i for i, mid in enumerate(machine_ids)},
            "provider": {pid: i for i, pid in enumerate(provider_ids)},
            "part": {pid: i for i, pid in enumerate(part_ids)},
        }

        
        self._check_nonneg_int(action_ids_t, "action_ids")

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
        data = HeteroData()

        # ----- node features -----
        # op:features 
        if obs.all_op_ids:
            op_all_rows = [self._op_feature(g, oid, obs.now) for oid in obs.all_op_ids] 
            op_all_feats = torch.as_tensor(op_all_rows, dtype=torch.float32, device=CPU).contiguous()
        else:
            op_all_feats = torch.empty((0, 5), dtype=torch.float32, device=CPU).contiguous()
        data['op'].x = op_all_feats

        # slots: reuse  obs 
        data['slot'].x = obs.slot_feats.to(dtype=torch.float32, device=CPU).contiguous()

        # machines
        if obs.machine_ids:
            mach_rows = [self._machine_feature(g, mid) for mid in obs.machine_ids]  
            mach_feats = torch.as_tensor(mach_rows, dtype=torch.float32, device=CPU).contiguous()
        else:
            mach_feats = torch.empty((0, 2), dtype=torch.float32, device=CPU).contiguous()
        data['machine'].x = mach_feats

        # providers
        if obs.provider_ids:
            prov_rows = [self._provider_feature(g, pid) for pid in obs.provider_ids]
            prov_feats = torch.as_tensor(prov_rows, dtype=torch.float32, device=CPU).contiguous()
        else:
            prov_feats = torch.empty((0, 1), dtype=torch.float32, device=CPU).contiguous()
        data['provider'].x = prov_feats

        # parts
        if obs.part_ids:
            part_rows = [self._part_feature(g, pid, obs.now) for pid in obs.part_ids]
            part_feats = torch.as_tensor(part_rows, dtype=torch.float32, device=CPU).contiguous()
        else:
            part_feats = torch.empty((0, 3), dtype=torch.float32, device=CPU).contiguous()
        data['part'].x = part_feats

        idx = obs.idx_maps

        # 1) precedence: op -> op
        prec_src, prec_dst = [], []
        for oid in obs.all_op_ids:
            o = g.operations[oid]
            if o.step_idx > 0:
                prev_oid = g.part_ops[o.part_id][o.step_idx - 1]
                if prev_oid in idx['op'] and oid in idx['op']:
                    prec_src.append(idx['op'][prev_oid]); prec_dst.append(idx['op'][oid])
        if prec_src:
            ei= data['op', 'prec', 'op'].edge_index = torch.tensor([prec_src, prec_dst], dtype=torch.long, device=CPU).contiguous()
            self._assert_edge_index(ei, num_src=data['op'].x.size(0), num_dst=data['op'].x.size(0), name="op-prec-op")

        else:
            ei=data['op', 'prec', 'op'].edge_index = torch.empty((2, 0), dtype=torch.long, device=CPU)
            self._assert_edge_index(ei, num_src=data['op'].x.size(0), num_dst=data['op'].x.size(0), name="op-prec-op")


        # 2) candidate: op <-> slot (only valid)
        cand_src, cand_dst = [], []
        if obs.action_ids.numel() > 0:
            aij = obs.action_ids.tolist()  # list of [i_wait, j]
            vm  = obs.valid_mask.tolist()
            for a, pair in enumerate(aij):
                if vm[a]:
                    i_wait, j = pair[0], pair[1]
                    oid = obs.op_ids[i_wait]
                    if oid in idx['op']:
                        cand_src.append(idx['op'][oid]); cand_dst.append(j)
        if cand_src:
            ei=data['op', 'cand', 'slot'].edge_index = torch.tensor([cand_src, cand_dst], dtype=torch.long, device=CPU).contiguous()
            self._assert_edge_index(ei, num_src=data['op'].x.size(0), num_dst=data['slot'].x.size(0), name="op-cand-slot")

        else:
            ei=data['op', 'cand', 'slot'].edge_index = torch.empty((2, 0), dtype=torch.long, device=CPU)
            self._assert_edge_index(ei, num_src=data['op'].x.size(0), num_dst=data['slot'].x.size(0), name="op-cand-slot")

        


        # 3) slot next (per machine)
        ss_src, ss_dst = [], []
        for mid, sids in g.machine_slots.items():
            ordered = sorted([s for s in sids if s in g.slots], key=lambda s: g.slots[s].start)
            for a, b in zip(ordered, ordered[1:]):
                ia = idx['slot'].get(a, None); ib = idx['slot'].get(b, None)
                if ia is not None and ib is not None:
                    ss_src.append(ia); ss_dst.append(ib)
        if ss_src:
            ei=data['slot', 'next', 'slot'].edge_index = torch.tensor([ss_src, ss_dst], dtype=torch.long, device=CPU).contiguous()
            self._assert_edge_index(ei, num_src=data['slot'].x.size(0), num_dst=data['slot'].x.size(0), name="slot-next-slot")

        else:
            ei=data['slot', 'next', 'slot'].edge_index = torch.empty((2, 0), dtype=torch.long, device=CPU)
            self._assert_edge_index(ei, num_src=data['slot'].x.size(0), num_dst=data['slot'].x.size(0), name="slot-next-slot")


        # 4) slot -> machine (of)
        so_src, so_dst = [], []
        for sid in obs.slot_ids:
            mid = g.slots[sid].machine_id
            islot = idx['slot'].get(sid, None)
            imach = idx['machine'].get(mid, None)
            if islot is not None and imach is not None:
                so_src.append(islot); so_dst.append(imach)
        if so_src:
            ei=data['slot', 'of', 'machine'].edge_index = torch.tensor([so_src, so_dst], dtype=torch.long, device=CPU).contiguous()
            self._assert_edge_index(ei, num_src=data['slot'].x.size(0), num_dst=data['machine'].x.size(0), name="slot-of-machine")

        else:
            ei=data['slot', 'of', 'machine'].edge_index = torch.empty((2, 0), dtype=torch.long, device=CPU)
            self._assert_edge_index(ei, num_src=data['slot'].x.size(0), num_dst=data['machine'].x.size(0), name="slot-of-machine")

        # 5) machine -> provider (owned_by)
        mp_src, mp_dst = [], []
        for mid in obs.machine_ids:
            pid = g.machines[mid].provider_id
            im = idx['machine'].get(mid, None); ip = idx['provider'].get(pid, None)
            if im is not None and ip is not None:
                mp_src.append(im); mp_dst.append(ip)
        if mp_src:
            data['machine', 'owned_by', 'provider'].edge_index = torch.tensor([mp_src, mp_dst], dtype=torch.long, device=CPU).contiguous()
        else:
            data['machine', 'owned_by', 'provider'].edge_index = torch.empty((2, 0), dtype=torch.long, device=CPU)

        # 6) part -> op (has)
        po_src, po_dst = [], []
        for pid, oids in g.part_ops.items():
            ip = idx['part'].get(pid, None)
            if ip is None:
                continue
            for oid in oids:
                io = idx['op'].get(oid, None)
                if io is not None:
                    po_src.append(ip); po_dst.append(io)
        if po_src:
            data['part', 'has', 'op'].edge_index = torch.tensor([po_src, po_dst], dtype=torch.long, device=CPU).contiguous()
        else:
            data['part', 'has', 'op'].edge_index = torch.empty((2, 0), dtype=torch.long, device=CPU)

        # 7) reverse: op -> part
        if po_src:
            op2part_src = list(po_dst)
            op2part_dst = list(po_src)
            data['op', 'of_part', 'part'].edge_index = torch.tensor([op2part_src, op2part_dst], dtype=torch.long, device=CPU).contiguous()
        else:
            data['op', 'of_part', 'part'].edge_index = torch.empty((2, 0), dtype=torch.long, device=CPU)

        # 8) reverse: machine -> slot (has_slot) from slot->machine (of)
        if so_src:
            data['machine', 'has_slot', 'slot'].edge_index = torch.tensor([so_dst, so_src], dtype=torch.long, device=CPU).contiguous()
        else:
            data['machine', 'has_slot', 'slot'].edge_index = torch.empty((2, 0), dtype=torch.long, device=CPU)

        # 9) reverse: provider -> machine (owns) from machine->provider (owned_by)
        if mp_src:
            data['provider', 'owns', 'machine'].edge_index = torch.tensor([mp_dst, mp_src], dtype=torch.long, device=CPU).contiguous()
        else:
            data['provider', 'owns', 'machine'].edge_index = torch.empty((2, 0), dtype=torch.long, device=CPU)

        # batches = zeros (cpu)
        for nt in data.node_types:
            N = int(data[nt].x.size(0))
            data[nt].batch = torch.zeros((N,), dtype=torch.long, device=CPU)

        data.meta = {
            "now": float(obs.now),
            "idx_maps": idx,
            "ids": {
                "op_all": list(obs.all_op_ids), "op_waiting": list(obs.op_ids),
                "slot": list(obs.slot_ids), "machine": list(obs.machine_ids),
                "provider": list(obs.provider_ids), "part": list(obs.part_ids)
            },
            "window": ([float(obs.window[0]), float(obs.window[1])] if obs.window is not None else None),
            "filtered_counts": {"ops": int(obs.O), "slots": int(obs.S), "actions": int(obs.action_ids.size(0))},
        }

        return data
        
