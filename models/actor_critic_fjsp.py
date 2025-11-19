import torch
import torch.nn as nn
from FJSP_Spanish_Pilot.models.hetero_fjsp_gat import HeteroGATv2FJSP


class FixingHeadSlot(nn.Module):
    """
        Auxiliary head: (op_emb ⊕ slot_emb) -> 1 logit
        Used for:
        - auxiliary BCE loss (training),
        - ranking/top-k fixing (inference).
        Returns logits (NOT sigmoid). Use BCEWithLogitsLoss in training.
        """
    def __init__(self, pair_d: int, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2 * pair_d, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1)
        )
    def forward(self, op_pair: torch.Tensor, slot_pair: torch.Tensor) -> torch.Tensor:
        x = torch.cat([op_pair, slot_pair], dim=-1)
        return self.mlp(x).squeeze(-1)  # [A]


class FixingHeadMach(nn.Module):
    """
   Auxiliary head: (op_emb ⊕ machine_emb) -> 1 logit.
    Useful when you want soft fixing at the machine level.
    """
    def __init__(self, pair_d: int, hidden: int = 128, dropout: float = 0.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2 * pair_d, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1)
        )
    def forward(self, op_pair: torch.Tensor, mach_pair: torch.Tensor) -> torch.Tensor:
        x = torch.cat([op_pair, mach_pair], dim=-1)
        return self.mlp(x).squeeze(-1)  # [A]


class ActorCriticFJSP(nn.Module):
    def __init__(self, in_dims, hidden_dim=128, gnn_out=64, heads=4, dropout=0.1, pair_d=128):
        super().__init__()
        # GNN encoder
        self.gnn = HeteroGATv2FJSP(in_dims, hidden_dim, gnn_out, heads=heads, dropout=dropout)

        # Actor projections 
        self.op_proj     = nn.Linear(gnn_out, pair_d)
        self.slot_proj   = nn.Linear(gnn_out, pair_d)
        self.machine_proj= nn.Linear(gnn_out, pair_d)     
        self.W = nn.Parameter(torch.randn(pair_d, pair_d) * 0.02)  # policy bilinear

        # Critic
        self.v_head = nn.Sequential(
            nn.Linear(2 * gnn_out, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1)
        )

        # Aux fixing heads
        self.fix_head   = FixingHeadSlot(pair_d=pair_d, hidden=hidden_dim, dropout=dropout)  # (op,slot)
        self.fix_m_head = FixingHeadMach(pair_d=pair_d, hidden=hidden_dim, dropout=dropout)  # (op,machine)

    @staticmethod
    def _ensure_batch_dict(x_dict, batch_dict):
        if batch_dict is not None:
            return batch_dict
        device = next(iter(x_dict.values())).device
        return {nt: torch.zeros(x.size(0), dtype=torch.long, device=device) for nt, x in x_dict.items()}

    def encode(self, data):
        batch_dict = self._ensure_batch_dict(data.x_dict, getattr(data, 'batch_dict', None))
        h = self.gnn(data.x_dict, data.edge_index_dict, batch_dict)

        op_emb     = self.op_proj(h['op'])         # [O, pair_d]
        slot_emb   = self.slot_proj(h['slot'])     # [S, pair_d]
        machine_emb= self.machine_proj(h['machine'])  # [M, pair_d]   
        return h, op_emb, slot_emb, machine_emb

    # Policy head  
    def pairwise_logits(self, op_emb, slot_emb, action_ids, valid_mask, chunk: int = 65536):
        """
        Returns masked logits [A].
        - Computes pairwise scores (bilinear if self.W exists).
        - Sets -inf to invalid (based on valid_mask).
        """
        
        device = op_emb.device
        dtype = op_emb.dtype
        if isinstance(action_ids, torch.Tensor):
            action_ids = action_ids.to(device)
        if isinstance(valid_mask, torch.Tensor):
            valid_mask = valid_mask.to(device)
        if op_emb.numel() == 0 or slot_emb.numel() == 0 or action_ids.numel() == 0:
            return torch.empty(0, device=device, dtype=dtype)

        A = action_ids.size(0)
        neg_inf = torch.finfo(dtype).min
        out = []
        for start in range(0, A, chunk):
            sl = slice(start, min(start + chunk, A))
            oi = action_ids[sl, 0]
            sj = action_ids[sl, 1]
            if hasattr(self, "W") and self.W is not None:
                left = op_emb[oi] @ self.W
                s = (left * slot_emb[sj]).sum(dim=-1)
            else:
                s = (op_emb[oi] * slot_emb[sj]).sum(dim=-1)
            if valid_mask is not None:
                s = s.masked_fill(~valid_mask[sl], neg_inf)
            out.append(s)
        return torch.cat(out, dim=0)

    # ---------- Critic ----------
    def value(self, h):
        device = next(self.parameters()).device
        if 'op' in h and h['op'].numel() > 0:
            op_pool = h['op'].mean(dim=0); d = h['op'].shape[-1]
        else:
            d = h['slot'].shape[-1] if ('slot' in h and h['slot'].numel() > 0) else 0
            op_pool = torch.zeros(d, device=device)
        if 'slot' in h and h['slot'].numel() > 0:
            slot_pool = h['slot'].mean(dim=0)
        else:
            slot_pool = torch.zeros(d, device=device)
        g = torch.cat([op_pool, slot_pool], dim=-1)
        return self.v_head(g).squeeze(-1)

    #  Fixing (op, slot)
    @torch.no_grad()
    def fixing_probs_for_actions(self, op_emb, slot_emb, action_ids, chunk: int = 65536):
        logits = self.fixing_logits_for_actions(op_emb, slot_emb, action_ids, chunk=chunk)
        return torch.sigmoid(logits)

    def fixing_logits_for_actions(self, op_emb, slot_emb, action_ids, chunk: int = 65536):

        device = op_emb.device; dtype = op_emb.dtype

        if isinstance(action_ids, torch.Tensor):
            action_ids = action_ids.to(device)

        if op_emb.numel() == 0 or slot_emb.numel() == 0 or action_ids.numel() == 0:
            return torch.empty(0, device=device, dtype=dtype)
        A = action_ids.size(0); out = []
        for start in range(0, A, chunk):
            sl = slice(start, min(start + chunk, A))
            oi = action_ids[sl, 0]; sj = action_ids[sl, 1]
            logits = self.fix_head(op_emb[oi], slot_emb[sj])
            out.append(logits)
        return torch.cat(out, dim=0)

    def fixing_logits_masked(self, op_emb, slot_emb, action_ids, valid_mask, chunk: int = 65536):
 
        device = op_emb.device

        if isinstance(action_ids, torch.Tensor):
            action_ids = action_ids.to(device)
        if isinstance(valid_mask, torch.Tensor):
            valid_mask = valid_mask.to(device)

        logits = self.fixing_logits_for_actions(op_emb, slot_emb, action_ids, chunk=chunk)
        mask = valid_mask.clone() if valid_mask is not None else torch.ones_like(logits, dtype=torch.bool)
        return logits, mask

    # Fixing (op, machine) 
    def fixing_mach_probs_for_actions(self, op_emb, mach_emb, action_ids, slot2mach_idx, chunk: int = 65536):

        device = op_emb.device; dtype = op_emb.dtype
        if isinstance(action_ids, torch.Tensor):
            action_ids = action_ids.to(device)
        if isinstance(slot2mach_idx, torch.Tensor):
            slot2mach_idx = slot2mach_idx.to(device)

        logits = self.fixing_mach_logits_for_actions(op_emb, mach_emb, action_ids, slot2mach_idx, chunk=chunk)
        return torch.sigmoid(logits)

    def fixing_mach_logits_for_actions(self, op_emb, mach_emb, action_ids, slot2mach_idx, chunk: int = 65536):
        """
        Produces logits [A] for (op, machine) head, aligned with actions (op,slot):
        - get machine index of each slot: m = slot2mach_idx[sj]
        - pair op_emb[oi] with mach_emb[m]
        """
        device = op_emb.device; dtype = op_emb.dtype

        if isinstance(action_ids, torch.Tensor):
            action_ids = action_ids.to(device)
        if isinstance(slot2mach_idx, torch.Tensor):
            slot2mach_idx = slot2mach_idx.to(device)
        if isinstance(valid_mask, torch.Tensor):
            valid_mask = valid_mask.to(device)
        if op_emb.numel() == 0 or mach_emb.numel() == 0 or action_ids.numel() == 0:
            return torch.empty(0, device=device, dtype=dtype)
        A = action_ids.size(0); out = []
        for start in range(0, A, chunk):
            sl = slice(start, min(start + chunk, A))
            oi = action_ids[sl, 0]
            sj = action_ids[sl, 1]
            mj = slot2mach_idx[sj]               # [a]
            logits = self.fix_m_head(op_emb[oi], mach_emb[mj])  # [a]
            out.append(logits)
        return torch.cat(out, dim=0)

    def fixing_mach_logits_masked(self, op_emb, mach_emb, action_ids, slot2mach_idx, valid_mask, chunk: int = 65536):
        logits = self.fixing_mach_logits_for_actions(op_emb, mach_emb, action_ids, slot2mach_idx, chunk=chunk)
        mask = valid_mask.clone() if valid_mask is not None else torch.ones_like(logits, dtype=torch.bool)
        return logits, mask

    #  standard forward 
    def forward(self, data, action_ids, valid_mask):
        h, op_emb, slot_emb, _ = self.encode(data)
        logits = self.pairwise_logits(op_emb, slot_emb, action_ids, valid_mask)
        V = self.value(h)
        return logits, V
