# action_space.py
import torch

NOOP_ID_DEFAULT = -1

def masked_logits_pairwise(op_emb, slot_emb, action_ids, valid_mask):
    """
    op_emb:      [O, d]
    slot_emb:    [S, d]
    action_ids:  [A, 2]  (op_idx, slot_idx)
    valid_mask:  [A] bool
    return:      logits [A]   -inf at invalid
    """
    device = op_emb.device
    dtype = op_emb.dtype

   
    if op_emb.numel() == 0 or slot_emb.numel() == 0 or action_ids.numel() == 0:
        return torch.empty(0, device=device, dtype=dtype)

    oi = action_ids[:, 0]
    sj = action_ids[:, 1]

   
    scores = (op_emb[oi] * slot_emb[sj]).sum(dim=-1)  

    
    neg_inf = torch.finfo(scores.dtype).min 
    scores = scores.clone()
    scores[~valid_mask] = neg_inf
    return scores


def masked_sample(logits, valid_mask=None, noop_id=NOOP_ID_DEFAULT, greedy: bool=False):
    """
    Takes masked logits [A] (or raw + valid_mask) and returns action_id, logp, probs.
    - If all invalid -> returns NOOP.
    - If greedy=True -> chooses argmax (again with mask).
    """
    if valid_mask is not None:
        
        neg_inf = torch.finfo(logits.dtype).min
        masked = logits.clone()
        masked[~valid_mask] = neg_inf
    else:
        masked = logits

    A = masked.numel()
    if A == 0:
        
        return torch.tensor(noop_id, device=masked.device), torch.tensor(0.0, device=masked.device), torch.zeros(0, device=masked.device)

    
    if torch.isinf(masked).all():
        a_id = torch.tensor(noop_id, device=masked.device)
        logp = torch.tensor(0.0, device=masked.device)
        probs = torch.zeros_like(masked)
        return a_id, logp, probs

    if greedy:
        a_id = torch.argmax(masked)
        
        log_probs = torch.log_softmax(masked, dim=-1)
        logp = log_probs[a_id]
        probs = torch.softmax(masked, dim=-1)
        return a_id, logp, probs

    
    dist = torch.distributions.Categorical(logits=masked)
    a_id = dist.sample()
    logp = dist.log_prob(a_id)
    probs = torch.softmax(masked, dim=-1)
    return a_id, logp, probs


def unflatten_action(a_id, action_ids, op_ids, slot_ids):
   
    i, j = action_ids[int(a_id.item())].tolist()
    return op_ids[i], slot_ids[j]
