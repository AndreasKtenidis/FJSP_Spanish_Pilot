from torch_geometric.data import HeteroData
import torch
from FJSP_Spanish_Pilot.environment.dynamicGraph import DynamicGraph
from FJSP_Spanish_Pilot.environment.nodes import Time

class GraphBuilder:
    def __init__(self, feature_encoders):
        self.fe = feature_encoders  #  callable per node/edge type

    def build_heterodata(self, graph: DynamicGraph, now: Time) -> HeteroData:
        data = HeteroData()

        # --- Nodes ---
        # op
        op_ids = [oid for oid, o in graph.operations.items() if o.status in ("waiting","scheduled","running")]
        data['op'].x = torch.stack([self.fe.op_features(graph, oid, now) for oid in op_ids], dim=0)

        # slot
        slot_ids = list(graph.slots.keys())
        data['slot'].x = torch.stack([self.fe.slot_features(graph, sid, now) for sid in slot_ids], dim=0)

        # machine
        mach_ids = list(graph.machines.keys())
        data['machine'].x = torch.stack([self.fe.machine_features(graph, mid) for mid in mach_ids], dim=0)

        # provider
        prov_ids = list(graph.providers.keys())
        data['provider'].x = torch.stack([self.fe.provider_features(graph, pid) for pid in prov_ids], dim=0)

        # part
        part_ids = list(graph.parts.keys())
        data['part'].x = torch.stack([self.fe.part_features(graph, pid) for pid in part_ids], dim=0)

        # map indices
        idx = {
            'op': {oid:i for i,oid in enumerate(op_ids)},
            'slot': {sid:i for i,sid in enumerate(slot_ids)},
            'machine': {mid:i for i,mid in enumerate(mach_ids)},
            'provider': {pid:i for i,pid in enumerate(prov_ids)},
            'part': {pid:i for i,pid in enumerate(part_ids)},
        }

        # --- Edges ---
        # precedence op->op
        op_src, op_dst = [], []
        for oid in op_ids:
            o = graph.operations[oid]
            if o.step_idx > 0:
                prev_oid = graph.part_ops[o.part_id][o.step_idx - 1]
                if prev_oid in idx['op']:
                    op_src.append(idx['op'][prev_oid]); op_dst.append(idx['op'][oid])
        data['op', 'prec', 'op'].edge_index = torch.tensor([op_src, op_dst], dtype=torch.long)

        # op <-> slot (candidate edges; masks per policy)
        os_src, os_dst = [], []
        for oid in op_ids:
            for sid in slot_ids:
                # be filterd policy with masks 
                os_src.append(idx['op'][oid]); os_dst.append(idx['slot'][sid])
        data['op', 'cand', 'slot'].edge_index = torch.tensor([os_src, os_dst], dtype=torch.long)

        # slot->slot (same machine)
        ss_src, ss_dst = [], []
        for mid, sids in graph.machine_slots.items():
            ordered = sorted(sids, key=lambda s: graph.slots[s].start)
            for a, b in zip(ordered, ordered[1:]):
                ss_src.append(idx['slot'][a]); ss_dst.append(idx['slot'][b])
        data['slot', 'next', 'slot'].edge_index = torch.tensor([ss_src, ss_dst], dtype=torch.long)

        # machine->provider
        mp_src, mp_dst = [], []
        for mid, m in graph.machines.items():
            pid = m.provider_id
            mp_src.append(idx['machine'][mid]); mp_dst.append(idx['provider'][pid])
        data['machine', 'owned_by', 'provider'].edge_index = torch.tensor([mp_src, mp_dst], dtype=torch.long)

        # part->op
        po_src, po_dst = [], []
        for pid, oids in graph.part_ops.items():
            for oid in oids:
                if oid in idx['op']:
                    po_src.append(idx['part'][pid]); po_dst.append(idx['op'][oid])
        data['part', 'has', 'op'].edge_index = torch.tensor([po_src, po_dst], dtype=torch.long)

        data.meta = {'maps': idx, 'now': now, 'ids': {'op': op_ids, 'slot': slot_ids}}
        return data
