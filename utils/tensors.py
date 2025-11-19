from typing import Any
import torch



def obs_to_device(obs: Any, device: str):
   
    from FJSP_Spanish_Pilot.graph.obs_builder import ObsPack

    if not isinstance(obs, ObsPack):
        return obs

    return ObsPack(
        now=obs.now,
        op_ids=obs.op_ids,
        slot_ids=obs.slot_ids,
        op_feats=obs.op_feats.to(device) if isinstance(obs.op_feats, torch.Tensor) else obs.op_feats,
        slot_feats=obs.slot_feats.to(device) if isinstance(obs.slot_feats, torch.Tensor) else obs.slot_feats,
        action_ids=obs.action_ids.to(device) if isinstance(obs.action_ids, torch.Tensor) else obs.action_ids,
        valid_mask=obs.valid_mask.to(device) if isinstance(obs.valid_mask, torch.Tensor) else obs.valid_mask,
        O=obs.O,
        S=obs.S,
        all_op_ids=obs.all_op_ids,
        machine_ids=obs.machine_ids,
        provider_ids=obs.provider_ids,
        part_ids=obs.part_ids,
        idx_maps=obs.idx_maps,
        window=obs.window,
    )

def hetero_to_device(data, device: str):
    """
    Μεταφέρει όλες τις node features & edge_index ενός HeteroData στο device.
    """
    for nt in data.node_types:
        if hasattr(data[nt], "x") and data[nt].x is not None:
            data[nt].x = data[nt].x.to(device)
        if hasattr(data[nt], "batch") and data[nt].batch is not None:
            data[nt].batch = data[nt].batch.to(device)

    for rel in data.edge_types:
        ei = data[rel].get("edge_index", None)
        if ei is not None:
            data[rel].edge_index = ei.to(device)

    return data