import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, HeteroConv, GraphNorm

class HeteroGATv2FJSP(nn.Module):
    """
    Hetero GAT for 5 type nodes: op, slot, machine, provider, part
    and edges : prec, cand, next, of, owned_by, has.
    """
    def __init__(self, in_dims: dict, hidden_dim=128, out_dim=64, heads=1, dropout=0.15):
        """
        in_dims: dict with in_dim per type,e.g.
          {"op": d_o, "slot": d_s, "machine": d_m, "provider": d_p, "part": d_pt}
        """
        super().__init__()
        self.types = ["op","slot","machine","provider","part"]

        # 1) per-type input projection → hidden_dim
        self.in_proj = nn.ModuleDict({
            t: nn.Linear(in_dims[t], hidden_dim) for t in self.types
        })

        # 2) HeteroConv layers
        def conv_layer():
            return HeteroConv({
                ('op','prec','op'):           GATv2Conv(hidden_dim, hidden_dim, heads=heads, concat=False,add_self_loops=False),
                ('op','cand','slot'):         GATv2Conv((hidden_dim, hidden_dim), hidden_dim, heads=heads, concat=False,add_self_loops=False),
                ('slot','next','slot'):       GATv2Conv(hidden_dim, hidden_dim, heads=heads, concat=False,add_self_loops=False),
                ('slot','of','machine'):      GATv2Conv((hidden_dim, hidden_dim), hidden_dim, heads=heads, concat=False,add_self_loops=False),
                ('machine','owned_by','provider'): GATv2Conv((hidden_dim, hidden_dim), hidden_dim, heads=heads, concat=False,add_self_loops=False),
                ('part','has','op'):          GATv2Conv((hidden_dim, hidden_dim), hidden_dim, heads=heads, concat=False,add_self_loops=False),

                ('op','of_part','part'): GATv2Conv((hidden_dim, hidden_dim), hidden_dim, heads=heads, concat=False, add_self_loops=False),
                ('machine','has_slot','slot'): GATv2Conv((hidden_dim, hidden_dim), hidden_dim, heads=heads, concat=False, add_self_loops=False),
                ('provider','owns','machine'): GATv2Conv((hidden_dim, hidden_dim), hidden_dim, heads=heads, concat=False, add_self_loops=False),
            }, aggr='sum')

        self.conv1 = conv_layer()
        self.conv2 = conv_layer()

        self.norm = nn.ModuleDict({t: GraphNorm(hidden_dim) for t in self.types})
        self.dropout = nn.Dropout(dropout)

        # 3) per-type output projection 
        self.out_proj = nn.ModuleDict({t: nn.Linear(hidden_dim, out_dim) for t in self.types})

    def forward(self, x_dict, edge_index_dict, batch_dict=None):
    

        device = next(self.parameters()).device

        # 1) input projection
        h = {t: F.gelu(self.in_proj[t](x_dict[t]).to(device)) for t in x_dict}

        # helper: safe-norm-act-drop-residual
        def _post_layer(h_in: dict, h_out: dict, layer_idx: int):
            h_next = {}
            for t in self.types:
                if t in h_out:
                    x = h_out[t]
                    if x.size(0) == 0:
                        # no nodes for this type -> skip norm/act/drop, just carry residual base (if exists)
                        h_next[t] = h_in.get(t, x)
                    else:
                        b = None
                        if batch_dict is not None and isinstance(batch_dict, dict):
                            b = batch_dict.get(t, None)
                        if b is None or b.numel() == 0:
                            b = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
                        x = self.norm[t](x, batch=b)
                        x = F.gelu(x)
                        x = self.dropout(x)
                        # residual if entry exists
                        base = h_in.get(t, None)
                        if base is not None and base.size(0) == x.size(0):
                            x = base + x
                        h_next[t] = x
                else:
                    # if not informed from conv then save the previous
                    if t in h_in:
                        h_next[t] = h_in[t]
                    else:
                        # no nodes 
                        h_next[t] = torch.empty(0, self.in_proj[t].out_features, device=device)
            return h_next

        # 2) L1
        h1 = self.conv1(h, edge_index_dict)
        h1 = _post_layer(h, h1, layer_idx=1)

        # 3) L2
        h2 = self.conv2(h1, edge_index_dict)
        h2 = _post_layer(h1, h2, layer_idx=2)

        # 4) output projection 
        out = {}
        for t in self.types:
            if t in h2 and h2[t].size(0) > 0:
                out[t] = self.out_proj[t](h2[t])
            else:
                out[t] = torch.empty(0, self.out_proj[t].out_features, device=device)

        return out

