# FJSP_Spanish_Pilot/rl/buffer.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, List, Dict, Iterator
import torch
import numpy as np

@dataclass
class Transition:
    # Save everything we need for  PPO variables calculation
    obs: Any                   # ObsPack transformed to HeteroData at update
    action: torch.Tensor       # [] long
    logp_old: torch.Tensor     # [] float
    value_old: torch.Tensor    # [] float
    reward: float
    done: bool
    is_noop: bool = False


class RolloutBufferFJSP:
    def __init__(self):
        self.tr: List[Transition] = []
        self._has_gae = False

    def extend(self, transitions: List[Dict]):
        
        for t in transitions:
            self.tr.append(Transition(
                obs=t["obs"],
                action=t["action"].detach().view(()),
                logp_old=t["logp_old"].detach().view(()),
                value_old=t["value_old"].detach().view(()),
                reward=float(t["reward"]),
                done=bool(t["done"]),
                is_noop=bool(t.get("is_noop", False)),
            ))
        self._has_gae = False

    def __len__(self):
        return len(self.tr)

    def _episodes_boundaries(self) -> List[slice]:
        
        bounds: List[slice] = []
        start = 0
        for i, t in enumerate(self.tr):
            if t.done:
                bounds.append(slice(start, i + 1))
                start = i + 1
        if start < len(self.tr): 
            bounds.append(slice(start, len(self.tr)))
        return bounds

    def finalize_gae(self, gamma=0.99, lam=0.95, device="cpu"):
        """per-episode GAE & Returns """

        assert len(self.tr) > 0 
        for sl in self._episodes_boundaries():
            rewards = [self.tr[i].reward for i in range(sl.start, sl.stop)]
            values  = [self.tr[i].value_old.item() for i in range(sl.start, sl.stop)]
            dones   = [self.tr[i].done for i in range(sl.start, sl.stop)]

            # bootstrap
            last_v = 0.0 if dones[-1] else values[-1]
            gae = 0.0
            adv = [0.0] * len(rewards)
            for t in reversed(range(len(rewards))):
                v  = values[t]
                nv = last_v if t == len(rewards)-1 else values[t+1]
                mask = 0.0 if (t == len(rewards)-1 and dones[-1]) else 1.0
                delta = rewards[t] + gamma * nv * mask - v
                gae = delta + gamma * lam * mask * gae
                adv[t] = gae
            rets = [adv[t] + values[t] for t in range(len(adv))]

            for k, i in enumerate(range(sl.start, sl.stop)):
                self.tr[i].advantage = torch.tensor(adv[k], dtype=torch.float32, device=device).view(1)
                self.tr[i].ret       = torch.tensor(rets[k], dtype=torch.float32, device=device).view(1)

        self._has_gae = True

    def iter_minibatches(self, batch_size: int, shuffle: bool = True) -> Iterator[List[int]]:
        
        
        N = len(self.tr)
        idx = np.arange(N)
        if shuffle:
            np.random.shuffle(idx)
        for start in range(0, N, batch_size):
            yield idx[start:start + batch_size].tolist()

    def tensors_for_indices(self, idxs: List[int], device="cpu"):
        """Return tensors for actions/logp_old/value_old/returns/adv, and list of obs for recompute."""
        actions    = torch.stack([self.tr[i].action for i in idxs]).to(device)
        logp_old   = torch.stack([self.tr[i].logp_old for i in idxs]).to(device)
        values_old = torch.stack([self.tr[i].value_old for i in idxs]).to(device)
        returns    = torch.stack([self.tr[i].ret for i in idxs]).to(device)
        adv        = torch.stack([self.tr[i].advantage for i in idxs]).to(device)
        obs_list   = [self.tr[i].obs for i in idxs]
        is_noop    = torch.tensor([1 if self.tr[i].is_noop else 0 for i in idxs],
                                  dtype=torch.bool, device=device)
        
        return actions, logp_old, values_old, returns, adv, obs_list, is_noop
    

    def clear(self):
        self.tr.clear()
        self._has_gae = False
