# FJSP_Spanish_Pilot/rl/env_fjsp.py

from __future__ import annotations
from typing import Tuple, Any, Optional, Dict, List
import math
import random
import bisect
import torch

from environment.nodes import Time, OpStatus, Part
from environment.calendar_slots import SlotRefresher
from environment.masks import MaskBuilder
from graph.obs_builder import ObservationBuilder, ObsPack
from environment.action_applier import ActionApplier
from environment.dynamicGraph import DynamicGraph
from data.io_json import load_from_json, InstanceSource
from utils.logging_utils import fmt_ts, Verbose


# -----------------------------
# Online Poison generator
# -----------------------------

class SimpleRequestGenerator:
    def __init__(
        self,
        services_catalog: List[str] | None = None,
        lam_per_hour: float = 6.0,
        parts_range: Tuple[int,int] = (1, 500),     
        seq_len_choices: Tuple[int, ...] = (2, 3),
        multiplier_range: Tuple[float,float] = (0.0, 1.0),  
        due_days_range: Tuple[int,int] | None = (2, 7),
        due_margin_days: int = 2,
        customer_tt_range: Tuple[int,int] = (0, 240),       
        rng_seed: int | None = None
    ):
        self.services_catalog = services_catalog or []
        self.lam_per_min = float(lam_per_hour) / 60.0
        self.parts_range = parts_range
        self.seq_len_choices = seq_len_choices
        self.multiplier_range = multiplier_range
        self.due_days_range = due_days_range
        self.due_margin_days = due_margin_days
        self.customer_tt_range = customer_tt_range
        self._next_arrival: Optional[Time] = None
        self._rng = random.Random(rng_seed) if rng_seed is not None else random
        self._providers: List[str] = []

    

    def _exp_sample(self) -> Time:
        u = 1.0 - self._rng.random()
        rate = max(self.lam_per_min, 1e-9)
        return -math.log(u) / rate

    def reset(self, now: Time, g: DynamicGraph):

        if not self.services_catalog:
            caps = set()
            for M in g.machines.values():
                caps |= set(M.capabilities.keys())
            self.services_catalog = sorted(list(caps))
        self._providers = sorted(list(g.providers.keys()))
        self._next_arrival = now + self._exp_sample()

    def maybe_inject(self, g: DynamicGraph, now: Time, verbose: bool = False, event_logger = None) -> int:
        if self._next_arrival is None or now < self._next_arrival:
            return 0

        N = self._rng.randint(self.parts_range[0], self.parts_range[1])
        seq_len = self._rng.choice(self.seq_len_choices)
        k = min(seq_len, len(self.services_catalog)) if self.services_catalog else 0
        seq = self._rng.sample(self.services_catalog, k=k) if k>0 else []

        lo, hi = self.multiplier_range
        multipliers = [self._rng.uniform(lo, hi) for _ in seq] if seq else None

        due_min = due_max = None
        if self.due_days_range is not None:
            a,b = self.due_days_range
            add_min = self._rng.randint(a, b) * 24 * 60
            due_min = now + add_min
            due_max = due_min + max(1, self.due_margin_days) * 24 * 60

        # customer_tt per provider
        c_lo, c_hi = self.customer_tt_range
        customer_tt = {prov: float(self._rng.randint(c_lo, c_hi)) for prov in self._providers}

        req_id = f"Rdyn_{int(now)}_{self._rng.randint(100,999)}"
        injected = 0
        for i in range(N):
            pid = f"{req_id}#P{i}"
            p = Part(pid=pid, request_id=req_id, sequence=seq, N=1, due_min=due_min, due_max=due_max, priority=1.0)
            setattr(p, "customer_tt", customer_tt) 
            g.add_part_and_ops(p)
            for oid in g.part_ops[p.pid]:
                g.operations[oid].earliest_start = now
                if multipliers is not None:
                    g.operations[oid].proc_multiplier = multipliers[g.operations[oid].step_idx]
            injected += 1

        self._next_arrival = now + self._exp_sample()

        if injected and verbose and hasattr(g, "t0"):
            print(f"[{fmt_ts(g.t0, now)}] NEW REQUEST {req_id}: N={N} seq={seq} "
                f"due=[{fmt_ts(g.t0, due_min) if due_min else '–'}..{fmt_ts(g.t0, due_max) if due_max else '–'}]")
            
        if event_logger is not None:
            try:
                event_logger({
                    "type": "request",
                    "now": float(now),
                    "request_id": req_id,
                    "N_parts": int(N),
                    "sequence": seq,                       # service types
                    "proc_multipliers": multipliers,       # ή None
                    "due_min": float(due_min) if due_min is not None else None,
                    "due_max": float(due_max) if due_max is not None else None,
                    "customer_tt": customer_tt,            
                    "parts": [f"{req_id}#P{i}" for i in range(N)]
                })
            except Exception:
                
                pass

        return injected

    def has_future(self) -> bool:
        return True

    def next_release(self) -> Optional[Time]:
        return self._next_arrival



# -------------
# FJSP Env (with NOOP, rolling horizon & arrivals)
# -------------
class FJSPEnv:
    """
    Env for FJSP with:
      - automatic handling of now + refresh_all,
      - multiple instances via InstanceSource,
      - online arrivals via request_gen (e.g. RequestGenerator),
      - transition_matrix for locality (provider-to-provider),
      - NOOP action when there are no valid actions,
      - rolling-horizon termination criterion.

    Action space: flat (op_idx, slot_idx) from ObsBuilder.
    """

    # action id for NOOP (used also from rollout_many) when there is no operation to do
    NOOP_ID = -1

    def __init__(
    self,
        g: DynamicGraph | None,
        obs_builder: ObservationBuilder,
        *,
        start_now: Time = 10.5 * 60,
        advance_policy: str = "event",
        fixed_dt: Time = 1.0,
        instance_source: InstanceSource | None = None,
        request_gen: Any | None = None,
        transition_matrix: Dict[str, Dict[str, float]] | None = None,
        t0_iso: str = "2024-12-01 00:00",
        horizon_minutes: int = 30*24*60,
        max_episode_minutes: Optional[int] = 10*24*60,
        horizon_step_minutes: float = 360,
        invalid_action_penalty: float = -1.0,
        noop_penalty: float = -0.5,
        back_to_back_bonus: float = 0.2,
        idle_penalty_per_min: float = -0.001,
        verbose: bool = True,
        log_jsonl_path: Optional[str] = None,
        near_fix_minutes: int = 60,
    ):
        self.v = Verbose(verbose)
        self.log_jsonl_path = log_jsonl_path
        self.stats_epoch = {"arrivals": 0, "assignments": 0, "noops": 0}

        self.g = g
        self.instance_source = instance_source
        self.t0_iso = t0_iso

        self.now0 = start_now
        self.now = start_now
        self.episode_start_now = start_now

        self.refresher = SlotRefresher(self.g) if self.g is not None else None
        self.mb = MaskBuilder()
        self.obs_builder = obs_builder
        self.applier = ActionApplier()
        self.advance_policy = advance_policy
        self.fixed_dt = fixed_dt
        self._done = False

        self.request_gen = request_gen
        self.transition_matrix = transition_matrix or {}

        self.horizon_minutes = float(horizon_minutes)
        self.max_episode_minutes = float(max_episode_minutes) if max_episode_minutes is not None else float(horizon_minutes)
        self.horizon_step = float(horizon_step_minutes)

        self.horizon_T = float(start_now)
        self.horizon_stride = float(horizon_step_minutes)

        
        self.fixed_constraints = {
            "op2slot": set(),         # HARD 
            "op2slot_meta": {},       # HARD metadata (wl, wu, slot_id)

            "op2mach_soft": {},       # SOFT (bias-only): op_id -> {mach_id, wl, wu, set_at}
        }

        # SOFT params (bias-only)
        self.softfix_beta = getattr(self, "softfix_beta", 1.5)                 # strength of bias in rollout
        self.softfix_ttl_min = getattr(self, "softfix_ttl_min", 1.5 * self.horizon_step)         # general TTL for soft
        self.softfix_ttl_current_min = getattr(self, "softfix_ttl_current_min", 30.0)  
        self.softfix_margin = getattr(self, "softfix_margin", 0.05)
        self.softfix_max_per_machine = getattr(self, "softfix_max_per_machine", 2)

       
        self.near_fix_minutes = int(near_fix_minutes)

        self.invalid_action_penalty = float(invalid_action_penalty)
        self.noop_penalty = float(noop_penalty)
        self.back_to_back_bonus = float(back_to_back_bonus)
        self.idle_penalty_per_min = float(idle_penalty_per_min)

       
        self._zero_valid_streak = 0
        self._zero_valid_reset_threshold = getattr(self, "zero_valid_reset_threshold", 2)

        self._log_first_write_done = False

        if self.g is None and self.instance_source is None:
            raise ValueError("FJSPEnv: Provide either an initial graph 'g' or an InstanceSource.")
        
        self._pending_hard = {}

        self.stats_epoch.setdefault("soft_active", 0)
        self.stats_epoch.setdefault("hard_active", 0)


    # -------------------------
    # Instance management
    # -------------------------
    def _load_new_instance_if_needed(self):
        if self.instance_source is not None:
            path = self.instance_source.next_path()
            self.g = load_from_json(path, t0=self.t0_iso)
            self.refresher = SlotRefresher(self.g)

    
    def _log_jsonl(self, record: dict):
        if not self.log_jsonl_path:
            return
        try:
            import json, os
            from pathlib import Path

            p = Path(self.log_jsonl_path)
            p.parent.mkdir(parents=True, exist_ok=True)

            
            mode = "a"
            if not getattr(self, "_log_first_write_done", False):
                mode = "w"
                self._log_first_write_done = True

            with open(p, mode, encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as e:
            self.v.print(f"[LOG JSONL ERROR] {e}")

    def _log_availability_snapshot(self, obs, curr_wl: float, curr_wu: float, throttle: bool = True):
        """
       
        """
       
        if throttle:
            wkey = (float(curr_wl), float(curr_wu))
            step = getattr(self, "_avail_log_step", 0) + 1
            self._avail_log_step = step
            every = getattr(self, "avail_log_every", 5)  
            last_key = getattr(self, "_avail_log_last_key", None)
           
            if last_key == wkey and (step % max(1, int(every)) != 0):
                return
            self._avail_log_last_key = wkey

        # ---- next window 
        try:
            next_wl, next_wu = self._next_window_bounds()
        except Exception:
            next_wl = next_wu = None

        slot_starts = []
        slot_mids = []
        for sid in obs.slot_ids:
            s = self.g.slots[sid]
            slot_starts.append(float(s.start))
            slot_mids.append(s.machine_id)

        # ---- valid actions vectorized 
       
        valid_mask = getattr(obs, "valid_mask", None)
        action_ids = getattr(obs, "action_ids", None)

        cur_valid = nxt_valid = later_valid = 0
        total_valid = 0
        ops_to_mids = {}  # oi -> set(machine_id)

        if valid_mask is not None and action_ids is not None and valid_mask.numel() > 0:
            v = valid_mask.bool()
            total_valid = int(v.sum().item())
            if total_valid > 0:
                aid = action_ids[v]                  # (N, 2)
                sj = aid[:, 1]                       # indices προς slots (στο obs.slot_ids)

                # vectorized window classification
                import torch
                st = torch.tensor(slot_starts, dtype=torch.float32)
                sj_starts = st[sj]                   # start times of slots of valid actions

                # current / next raw counts
                cur_valid = int(((sj_starts >= curr_wl) & (sj_starts < curr_wu)).sum().item())
                if next_wl is not None:
                    nxt_valid = int(((sj_starts >= next_wl) & (sj_starts < next_wu)).sum().item())
                    later_valid = total_valid - cur_valid - nxt_valid
                else:
                    nxt_valid = 0
                    later_valid = total_valid - cur_valid

                # --- CLAMP & CONSISTENCY 
                
                cur_valid  = max(0, int(cur_valid))
                nxt_valid  = max(0, int(nxt_valid))
                later_valid = max(0, int(later_valid))

                spill = (cur_valid + nxt_valid + later_valid) - total_valid
                if spill != 0:
                    later_valid = max(0, total_valid - cur_valid - nxt_valid)

                # helper  op->machines for diagnostics 
                aid_list = aid.tolist()
                for oi, sj_idx in aid_list:
                    mid = slot_mids[sj_idx]
                    sset = ops_to_mids.get(oi)
                    if sset is None:
                        ops_to_mids[oi] = {mid}
                    else:
                        sset.add(mid)


        lens = [len(s) for s in ops_to_mids.values()]
        if lens:
            elig_hist = {
                "min": int(min(lens)),
                "mean": float(sum(lens)) / len(lens),
                "max": int(max(lens)),
            }
        else:
            elig_hist = {"min": 0, "mean": 0.0, "max": 0}

        
        slots_cur, slots_next = {}, {}
        for mid, st_val in zip(slot_mids, slot_starts):
            if curr_wl <= st_val < curr_wu:
                slots_cur[mid] = slots_cur.get(mid, 0) + 1
            elif (next_wl is not None) and (next_wl <= st_val < next_wu):
                slots_next[mid] = slots_next.get(mid, 0) + 1

        self._log_jsonl({
            "type": "availability_snapshot",
            "episode_id": int(self.episode_id),
            "now_min": float(self.now),
            "current_window": [float(curr_wl), float(curr_wu)],
            "next_window": [float(next_wl), float(next_wu)] if next_wl is not None else None,
            "valid_actions_per_window": {
                "current": int(cur_valid),
                "next": int(nxt_valid),
                "later": int(later_valid)
            },
            "eligible_machines_per_op": elig_hist,
            "slots_per_machine_current": slots_cur,
            "slots_per_machine_next": slots_next
        })

    def _log_fix_housekeeping(self):
        try:
            soft_map = self.fixed_constraints.get("op2mach_soft", {})
            hard_set = self.fixed_constraints.get("op2slot", set())
            self.stats_epoch["soft_active"] = int(len(soft_map))
            self.stats_epoch["hard_active"] = int(len(hard_set))
            self._log_jsonl({
                "type": "fix_housekeeping",
                "now": float(self.now),
                "soft_active": int(self.stats_epoch["soft_active"]),
                "hard_active": int(self.stats_epoch["hard_active"])
            })
        except Exception:
            pass




    def set_graph(self, g_new: DynamicGraph, start_now: Time):
        self.g = g_new
        self.now0 = start_now
        self.now = start_now
        self.episode_start_now = start_now
        self.refresher = SlotRefresher(self.g)
        self._done = False

    # -------------------------
    # Helpers
    # -------------------------
    def _next_slot_start(self) -> Optional[Time]:
        fut = [s.start for s in self.g.slots.values() if s.start > self.now]
        return min(fut) if fut else None

    def _next_waiting_earliest(self) -> Optional[Time]:
        fut = []
        for o in self.g.operations.values():
            if o.status == OpStatus.WAITING and o.earliest_start > self.now:
                fut.append(o.earliest_start)
        return min(fut) if fut else None

    def _next_request_release(self) -> Optional[Time]:
        
        rg = self.request_gen
        if rg is None:
            return None
     
        if hasattr(rg, "next_release"):
            try:
                return getattr(rg, "next_release")()
            except Exception:
                pass
    
        if hasattr(rg, "events") and hasattr(rg, "_cursor"):
            try:
                evs = getattr(rg, "events")
                cur = getattr(rg, "_cursor")
                if cur < len(evs):
                    return float(evs[cur]["release"])
            except Exception:
                pass
        # fallback: if has_future() ”
        if hasattr(rg, "has_future") and rg.has_future():
            return math.inf
        return None

    def _smart_advance_target(self) -> Time:
        """min(next slot.start, next waiting earliest, now + horizon_step)."""

        candidates = []
        t_slot = self._next_slot_start()
        t_op   = self._next_waiting_earliest()
        if t_slot is not None and not math.isinf(t_slot) and t_slot > self.now:
            candidates.append(t_slot)
        if t_op is not None and not math.isinf(t_op) and t_op > self.now:
            candidates.append(t_op)
        candidates.append(self.now + self.horizon_step)
        return min(candidates)
    
        #  Rolling-horizon helpers 
    def _current_window(self) -> tuple[float, float]:
        """Active window [T, T+H)."""
        wl = self.horizon_T
        wu = self.horizon_T + self.horizon_minutes
        return float(wl), float(wu)
    
    def _next_window_bounds(self) -> tuple[float, float]:
        """Next active window [next_wl, next_wu)."""
        next_wl = self.horizon_T + self.horizon_stride
        next_wu = next_wl + self.horizon_minutes
        return float(next_wl), float(next_wu)
    
    # FJSP_Spanish_Pilot/rl/env_fjsp.py

    def _next_waiting_op_of_part(self, part_id: str):
        
        ops_seq = self.g.part_ops.get(part_id, [])
        for oid in ops_seq:
            o = self.g.operations.get(oid, None)
            if o is not None and o.status == OpStatus.WAITING:
                return o
        return None

    
    def get_active_soft_fixes(self, with_modes: bool = False):

        """
        Return active SOFT (bias-only) op->machine hints.

        Contract with the new two-level model:
        - SOFT entries live under fixed_constraints["op2mach_soft"] as:
            { op_id: {"mach_id": str, "wl": float, "wu": float, "set_at": float, "kind": "soft"} }
        - This function NEVER constrains eligibility or mutates state.
        - It filters out:
            * ops that are not WAITING,
            * entries without a machine id,
            * entries that exceeded TTL (softfix_ttl_min minutes).
        - Window metadata (wl/wu) is carried through as-is for upstream logic
            (bucket checks happen where scores/logits are computed).

        Returns
        -------
        dict
            If with_modes == False:
                { op_id: mach_id }
            If with_modes == True (kept for backward-compat):
                { op_id: (mach_id, "soft") }
            (No "advisory"/"sticky" modes in the new model.)
        """
        now = float(self.now)
        ttl_min = float(getattr(self, "softfix_ttl_min", 1.5 * self.horizon_step))
        wl, wu = self._current_window()
        width = float(wu - wl)
        margin_abs = float(getattr(self, "softfix_margin", 0.05)) * width

        out = {}
        soft_map = self.fixed_constraints.get("op2mach_soft", {})
        for oid, rec in soft_map.items():
            o = self.g.operations.get(oid)
            if (o is None) or (o.status != OpStatus.WAITING):
                continue
            if not isinstance(rec, dict):
                continue
            mach_id = rec.get("mach_id")
            if not mach_id:
                continue
            set_at = float(rec.get("set_at", now))
            age = now - set_at
            # TTL
            if (ttl_min > 0.0) and (age > ttl_min):
                continue
            # window proximity (allow a small margin)
            r_wl = float(rec.get("wl", wl))
            r_wu = float(rec.get("wu", wu))
            if (r_wu < wl - margin_abs) or (r_wl > wu + margin_abs):
                continue

            out[oid] = (mach_id, "soft") if with_modes else mach_id

        return out

    
    def get_active_hard_fixes_set(self) -> set[tuple[str, str]]:
        """
        Return active HARD (op, slot) fixes for the CURRENT window only.

        Rationale:
        - In the two-level model, HARD = true constraint (mask other choices).
        - We store HARD as op->slot in fixed_constraints["op2slot"].
        - This function validates and filters entries:
            * operation exists and is WAITING,
            * slot exists and belongs to the CURRENT window [wl, wu),
            * slot's machine exists.
        - It returns a set of (op_id, slot_id) tuples ready for masking.

        Notes:
        - If the current window cannot be computed, we fall back to returning all
            validated pairs without window filtering.
        - Soft-to-hard escalation should have already materialized as op2slot elsewhere
            (e.g., when lock-horizon triggers). We do not escalate here.
        """
        fc = getattr(self, "fixed_constraints", {}) or {}
        raw = fc.get("op2slot", set())

        # Coerce to iterable of (op_id, slot_id)
        if isinstance(raw, set):
            pairs = list(raw)
        elif isinstance(raw, list) or isinstance(raw, tuple):
            pairs = list(raw)
        elif isinstance(raw, dict):
            # Accept a dict-like { (op,slot): True } or {"op|slot": True}
            pairs = []
            for k in raw.keys():
                if isinstance(k, tuple) and len(k) == 2:
                    pairs.append(k)
                elif isinstance(k, str) and "|" in k:
                    op_id, slot_id = k.split("|", 1)
                    pairs.append((op_id, slot_id))
        else:
            pairs = []

        # Try to get current window; if it fails, skip window filtering
        try:
            wl, wu = self._current_window()
            use_window_filter = True
        except Exception:
            wl = wu = None
            use_window_filter = False

        active: set[tuple[str, str]] = set()

        for item in pairs:
            # Normalize tuple
            try:
                op_id, slot_id = item if isinstance(item, tuple) else (item[0], item[1])
            except Exception:
                continue

            # Op must be a WAITING operation
            o = self.g.operations.get(op_id) if hasattr(self, "g") else None
            if (o is None) or (getattr(o, "status", None) != OpStatus.WAITING):
                continue

            # Slot must exist
            slot = self.g.slots.get(slot_id) if hasattr(self.g, "slots") else None
            if slot is None:
                continue

            # Machine must exist
            mid = getattr(slot, "machine_id", None)
            if (mid is None) or (mid not in getattr(self.g, "machines", {})):
                continue

            # Window filter: slot start must be inside current [wl, wu)
            if use_window_filter:
                start = getattr(slot, "start", None)
                if (start is None) or not (wl <= float(start) < wu):
                    continue

            # Valid HARD fix for the current window
            active.add((op_id, slot_id))

        return active


    def _maybe_roll_horizon(self) -> bool:
        """Roll the window forward in strides until it catches up with `now`."""
        rolled = False
        # horizon_T = wl , Window=  [wl, wl + horizon_minutes]
        while self.now >= self.horizon_T + self.horizon_stride - 1e-9:
            old_wl = self.horizon_T
            old_wu = old_wl + self.horizon_minutes

            # move per stride
            self.horizon_T += self.horizon_stride

            new_wl = self.horizon_T
            new_wu = new_wl + self.horizon_minutes

            
            self._on_window_roll(new_wl, new_wu)

            # log
            self._log_jsonl({
                "type": "window_roll",
                "from": float(old_wl),
                "to": float(new_wl)
            })
            rolled = True
        return rolled




    #  Fix register 

    def register_fix_op2mach(self, op_id: str, mach_id: str, for_next_window: bool = True):
        """
        Registers a SOFT preference op->machine (bias only, no constraint).

        Contract:
        - One SOFT per op (if present, overwritten).
        - Does not affect eligibility/masking.
        - We use wl/wu only as metadata for window rollover.
        - Machine crowding protection: up to M SOFT per machine (default=2).
        """
        # 1) Window metadata for housekeeping (TTL / rollover)
        if for_next_window:
            wl, wu = self._next_window_bounds()
        else:
            wl, wu = self._current_window()

        # 2) Ensure containers 
        fc = self.fixed_constraints
        if "op2mach_soft" not in fc:
            fc["op2mach_soft"] = {}               # op_id -> {mach_id, wl, wu, set_at}
        soft_map = fc["op2mach_soft"]

        # 3) Write/Copy
        rec = {
            "mach_id": str(mach_id),
            "wl": float(wl),
            "wu": float(wu),
            "set_at": float(self.now),            
            "kind": "soft"
           
        }
        soft_map[op_id] = rec  

        # 4) Machine crowding guardrail
        max_per_machine = int(getattr(self, "softfix_max_per_machine", 2))
        if max_per_machine > 0:
            
            same_mach_ops = [(oid, r["set_at"])
                            for oid, r in soft_map.items()
                            if isinstance(r, dict) and r.get("mach_id") == mach_id]

            # if we exceed the limit, discard the oldest (smaller set_at), keeping the latest
            if len(same_mach_ops) > max_per_machine:
                # older first
                same_mach_ops.sort(key=lambda x: x[1])
                
                to_remove = len(same_mach_ops) - max_per_machine
                removed = 0
                for oid, _sa in same_mach_ops:
                    
                    if oid == op_id:
                        continue
                    if oid in soft_map:
                        del soft_map[oid]
                        removed += 1
                    if removed >= to_remove:
                        break

        # 5) Log 
        try:
            self._log_jsonl({
                "type": "fix",
                "mode": "soft",
                "scope": "op2mach",
                "op": op_id,
                "machine": mach_id,
                "target_window": [float(wl), float(wu)],
                "ttl_min": float(self.softfix_ttl_min),
                "episode_id": int(getattr(self, "episode_id", -1)),
                "decision_min": float(self.now),
            })
        except Exception:
            pass
        self._log_fix_housekeeping()




    def register_fix_op2slot(self, op_id: str, slot_id: str, for_next_window: bool = False):
        wl, wu = self._next_window_bounds() if for_next_window else self._current_window()

        # meta
        self.fixed_constraints["op2slot_meta"][op_id] = {
            "slot_id": slot_id, "wl": float(wl), "wu": float(wu)
        }

          # Activating now if wants current window 
        if not for_next_window:
            self.fixed_constraints["op2slot"].add((op_id, slot_id))

        self._log_jsonl({
            "type": "fix",
            "mode": "hard",
            "scope": "op2slot",
            "op": op_id,
            "slot": slot_id,
            "target_window": [float(wl), float(wu)],
            "ttl_min": float(self.softfix_ttl_min),
            "episode_id": int(getattr(self, "episode_id", -1)),
            "decision_min": float(self.now),
        })
        self._log_fix_housekeeping()

    
    def _clear_obsolete_fixes(self):
        """
        Housekeeping for HARD and SOFT fixes.

        HARD (op2slot):
        - Keep only pairs whose op is not DONE, slot exists, machine exists.
        - Optionally keep only pairs whose slot starts within the CURRENT window.
            (We do *not* escalate here; we only prune invalid/old entries.)
        - Keep meta in op2slot_meta aligned (drop meta for missing/done ops or missing slots).

        SOFT (op2mach_soft):
        - Keep only entries whose op is WAITING and machine exists.
        - Enforce TTL: drop if now - set_at > softfix_ttl_min.
        - Window rollover: if rec['wu'] <= current wl → drop (the window we planned for has passed).
        - Optional soft-reset: if zero_valid_streak >= 2 → drop all SOFT to unblock the policy.
        """
        fc = getattr(self, "fixed_constraints", {}) or {}

        # Ensure containers exist
        fc.setdefault("op2slot", set())
        fc.setdefault("op2slot_meta", {})
        fc.setdefault("op2mach_soft", {})

        self.fixed_constraints = fc  

        # ---------- Common snapshots ----------
        now = float(getattr(self, "now", 0.0))
        ops = getattr(self.g, "operations", {})
        slots = getattr(self.g, "slots", {})
        machines = getattr(self.g, "machines", {})

        # Try current window bounds
        try:
            curr_wl, curr_wu = self._current_window()
            have_window = True
        except Exception:
            curr_wl = curr_wu = None
            have_window = False

        #  1) HARD: clear invalid op2slot 
        active_pairs = set()
        for item in list(fc["op2slot"]):
            # Normalize (op_id, slot_id)
            try:
                op_id, slot_id = item if isinstance(item, tuple) else (item[0], item[1])
            except Exception:
                
                continue

            o = ops.get(op_id)
            if (o is None) or (getattr(o, "status", None) == OpStatus.DONE):
                
                continue

            sl = slots.get(slot_id)
            if sl is None:
                
                continue

            mid = getattr(sl, "machine_id", None)
            if (mid is None) or (mid not in machines):
                
                continue

            # If we have a current window, keep only if slot starts within it
            if have_window:
                st = float(getattr(sl, "start", curr_wl))
                if not (curr_wl <= st < curr_wu):
                    # Hard fixes outside current window shouldn't constrain the policy now
                    # Keep them out of the active set.
                    continue

            active_pairs.add((op_id, slot_id))

        # Replace with filtered set
        fc["op2slot"] = active_pairs

        
        # Drop meta for DONE ops or for slots that no longer exist (or machine missing)
        meta_hard = fc.get("op2slot_meta", {})
        for op_id in list(meta_hard.keys()):
            rec = meta_hard.get(op_id) or {}
            slot_id = rec.get("slot_id")
            o = ops.get(op_id)
            sl = slots.get(slot_id) if slot_id is not None else None
            mid = getattr(sl, "machine_id", None) if sl is not None else None
            if (o is None) or (getattr(o, "status", None) == OpStatus.DONE) or (sl is None) or (mid not in machines):
                del meta_hard[op_id]

        #  SOFT: clear obsolete op2mach_soft 
        soft_map = fc.get("op2mach_soft", {})
        ttl = float(getattr(self, "softfix_ttl_min", 360.0))

        #  guard: if the system has been stuck (no valid actions) for 2+ cycles, drop all soft
        zero_streak = int(getattr(self, "zero_valid_streak", 0))
        if zero_streak >= 10:
            soft_map.clear()
        else:
            for op_id in list(soft_map.keys()):
                rec = soft_map.get(op_id)
                if not isinstance(rec, dict):
                    del soft_map[op_id]
                    continue

                mach_id = rec.get("mach_id", None)
                set_at = float(rec.get("set_at", now))
                wl = rec.get("wl", None)
                wu = rec.get("wu", None)

                # Op must be WAITING 
                o = ops.get(op_id)
                if (o is None) or (getattr(o, "status", None) != OpStatus.WAITING):
                    del soft_map[op_id]
                    continue

                # Machine must exist
                if (mach_id is None) or (mach_id not in machines):
                    del soft_map[op_id]
                    continue

                # TTL expiry
                age = now - set_at
                if age > (ttl + 1e-6):
                    del soft_map[op_id]
                    continue

                
                # Also drop if the machine has zero available slots indexed 
                try:
                    mslots = getattr(self.g, "machine_slots", {})
                    if isinstance(mslots, dict):
                        if (mach_id not in mslots) or (len(mslots[mach_id]) == 0):
                            del soft_map[op_id]
                            continue
                except Exception:
                    # If machine_slots not available
                    pass

        #  Persist changes 
        self.fixed_constraints = fc
        try:
            self._gc_pending_hard()
        except Exception:
            pass

        

    def _clear_soft_on_window_roll(self, prev_wl, prev_wu, new_wl, new_wu):
        fc = getattr(self, "fixed_constraints", {}) or {}
        soft_map = fc.get("op2mach_soft", {})
        ops = getattr(self.g, "operations", {})
        machines = getattr(self.g, "machines", {})

        for op_id in list(soft_map.keys()):
            rec = soft_map.get(op_id) or {}
            mach_id = rec.get("mach_id", None)
            wu = rec.get("wu", None)

            
            o = ops.get(op_id)
            if (o is None) or (getattr(o, "status", None) != OpStatus.WAITING):
                del soft_map[op_id]; continue
            if (mach_id is None) or (mach_id not in machines):
                del soft_map[op_id]; continue

            
            try:
                if wu is not None and float(wu) <= float(new_wl):
                    del soft_map[op_id]
            except Exception:
                pass

        self.fixed_constraints = fc
        try:
            self._log_jsonl({
                "type": "soft_roll_cleanup",
                "prev_window": [float(prev_wl), float(prev_wu)],
                "new_window":  [float(new_wl),  float(new_wu)],
                "soft_active": len(soft_map),
            })
        except Exception:
            pass

    def _gc_pending_hard(self):
        if not hasattr(self, "_pending_hard") or not self._pending_hard:
            return
        doomed = []
        for (op_id, slot_id), rec in list(self._pending_hard.items()):
            if slot_id not in self.g.slots:
                doomed.append((op_id, slot_id)); continue
            o = self.g.operations.get(op_id)
            if (o is None) or (o.status != OpStatus.WAITING):
                doomed.append((op_id, slot_id)); continue
            start = rec.get("start", None)
            if (start is None) or (start < self.now - 1e-6):
                doomed.append((op_id, slot_id)); continue
        for k in doomed:
            self._pending_hard.pop(k, None)



    def _reevaluate_soft_fixes_at_boundary(self, now: float):
        """
        Re-evaluate SOFT op->machine biases at a window boundary.

        Goals:
        - Drop SOFTs that belong to the previous window (rollover cleanup).
        - Drop SOFTs that exceeded TTL or whose op is no longer WAITING.
        - Optionally re-align a SOFT to a clearly better machine (score margin).
        - Enforce per-machine crowding guardrail (keep the most recent K).

        Notes:
        - SOFTs live in fixed_constraints["op2mach_soft"] as:
            op_id -> {"mach_id", "wl", "wu", "set_at", "kind":"soft"}
        - HARD constraints are op2slot (masking); we never touch them here.
        - Scoring helpers:
            _best_machine_for_op(op_id) -> (mid, score) or None
            _score_op_machine(op_id, mid) -> float (lower is better)
        """
        fc = getattr(self, "fixed_constraints", {}) or {}
        soft_map = fc.get("op2mach_soft", None)
        if not isinstance(soft_map, dict) or not soft_map:
            return  

        
        ttl_min = float(getattr(self, "softfix_ttl_min", 360.0))        
        margin  = float(getattr(self, "softfix_margin", 0.05))          
        max_per_machine = int(getattr(self, "softfix_max_per_machine", 2))

        # Current window bounds (post-roll)
        try:
            curr_wl, curr_wu = self._current_window()
        except Exception:
            curr_wl = curr_wu = None

        now_f = float(now)
        to_delete = []

        #Primary pass: TTL / status / rollover cleanup + re-align if beneficial
        for oid, rec in list(soft_map.items()):
            
            if not isinstance(rec, dict):
                to_delete.append(oid); continue

            o = self.g.operations.get(oid)
            if (o is None) or (o.status != OpStatus.WAITING):
                
                to_delete.append(oid); continue

            mid = rec.get("mach_id", None)
            wl  = rec.get("wl", None)
            wu  = rec.get("wu", None)
            set_at = float(rec.get("set_at", self.now))

            if mid is None:
                to_delete.append(oid); continue

            
            age = float(self.now) - set_at
            if (ttl_min > 0.0) and (age > ttl_min + 1e-6):
                to_delete.append(oid); continue

            # re-alignment: move the SOFT to a clearly better machine
            try:
                best = self._best_machine_for_op(oid)
            except Exception:
                best = None

            if best is not None:
                best_mid, best_score = best
                try:
                    fixed_score = self._score_op_machine(oid, mid)
                except Exception:
                    fixed_score = best_score  # fail-safe

                # lower is better, require relative improvement by `margin`
                strictly_better = (best_score + 1e-9) < (fixed_score * (1.0 - margin))
                if strictly_better and (best_mid != mid):
                    # Re-point SOFT to the better machine, refresh set_at
                    rec["mach_id"] = best_mid
                    rec["set_at"]  = now_f
                    soft_map[oid]  = rec  # write-back

        # Apply deletions from first pass
        for oid in to_delete:
            soft_map.pop(oid, None)

        #  Per-machine for each machine keep the most recent K SOFTs
        if max_per_machine > 0:
            by_mach = {}
            for oid, rec in soft_map.items():
                mid = rec.get("mach_id", None)
                if mid is None:
                    continue
                by_mach.setdefault(mid, []).append((oid, float(rec.get("set_at", 0.0))))

            for mid, items in by_mach.items():
                if len(items) > max_per_machine:
                    # Sort ascending by set_at (older first), drop the oldest extras
                    items.sort(key=lambda t: t[1])
                    to_drop = len(items) - max_per_machine
                    for k in range(to_drop):
                        old_oid, _ = items[k]
                        soft_map.pop(old_oid, None)

       
        fc["op2mach_soft"] = soft_map
        self.fixed_constraints = fc
        try:
            self._log_jsonl({
                "type": "soft_reeval",
                "now": float(self.now),
                "window": [float(curr_wl) if curr_wl is not None else None,
                        float(curr_wu) if curr_wu is not None else None],
                "soft_count": int(len(soft_map))
            })
        except Exception:
            pass


    
    @torch.no_grad()
    def _apply_fixes_from_tail(self, window_tails, fix_topk_slots: int = 2) -> int:
        """
        Promote a few HARD (op, slot) fixes for the NEXT window using only tail observations.
        Model-free: score = smallest slot distance (sooner start is better).
        Returns how many fixes were registered.
        """
        try:
            k_global = int(fix_topk_slots or 0)
        except Exception:
            k_global = 0
        if k_global <= 0:
            return 0

        total_fixes = 0
        global_seen = set()  # avoid duplicate (op,slot) across multiple tails

        for tail in (window_tails or []):
            try:
                # guard: must have actions and at least one valid
                if not hasattr(tail, "action_ids") or tail.action_ids.numel() == 0:
                    continue
                if not hasattr(tail, "valid_mask") or (not tail.valid_mask.any().item()):
                    continue
                if not hasattr(tail, "slot_feats") or tail.slot_feats.numel() == 0:
                    continue

                action_ids = tail.action_ids        # [A, 2] -> (i_wait, j_slot)
                valid_mask = tail.valid_mask.bool() # [A]
                # score by "distance to slot start" (col 3 per your _slot_feature)
                slot_dist = tail.slot_feats[action_ids[:, 1], 3]  # [A]

                # keep only valid & finite
                finite = torch.isfinite(slot_dist)
                keep = valid_mask & finite
                if not keep.any().item():
                    continue

                cand_idx = torch.nonzero(keep, as_tuple=False).view(-1)      # indices into A
                cand_scores = slot_dist[cand_idx]                            # smaller is better
                # pick k smallest -> topk over negative
                k = int(min(k_global, cand_idx.numel()))
                if k <= 0:
                    continue
                top = torch.topk(-cand_scores, k)                            # maximize -score
                sel_idx = cand_idx[top.indices]                              # indices in A

                # register HARD fixes for NEXT window
                local_seen = set()
                for a_idx_t in sel_idx.tolist():
                    oi, sj = action_ids[a_idx_t].tolist()
                    # bounds
                    if not (0 <= oi < len(tail.op_ids)) or not (0 <= sj < len(tail.slot_ids)):
                        continue
                    op_id = tail.op_ids[oi]
                    slot_id = tail.slot_ids[sj]
                    key = (op_id, slot_id)
                    if (key in local_seen) or (key in global_seen):
                        continue
                    local_seen.add(key)
                    global_seen.add(key)

                    # this should emit: {"type":"fix","mode":"hard","scope":"op2slot", ...}
                    try:
                        self.register_fix_op2slot(op_id, slot_id, for_next_window=True)
                        total_fixes += 1
                    except Exception as e:
                        
                        try:
                            self._log_jsonl({"type": "tail_fix_error", "op": op_id, "slot": slot_id, "err": str(e)})
                        except Exception:
                            pass

            except Exception as e:
                try:
                    self._log_jsonl({"type": "tail_promote_error_obs", "err": str(e)})
                except Exception:
                    pass

        return total_fixes


    def _score_op_machine(self, op_id: str, mid: str) -> float:
        """
        Compute a cost (lower is better) for assigning `op_id` to machine `mid`.

        Consistency with 2-level policy:
        - HARD (op2slot): if an active HARD fix points this op to a specific slot
            whose machine != `mid`, return +inf to effectively mask this machine.
        - SOFT (op2mach_soft): if an active SOFT bias exists for (op_id -> mid),
            apply a subtractive bonus to the score (bias-only; never changes eligibility).

        Base model:
        score = end_time + 0.10*idle_before + 0.05*changeover + 0.001*lateness
        Then:
        if SOFT matches -> score -= soft_bonus (and maybe extra if setup continuation).
        """
        #  HARD guardrail (mask via +inf) 
        try:
            hard_set = self.get_active_hard_fixes_set()  
            # If there is a hard fix for this op, only its slot's machine is allowed
            hard_slots = [sid for (oid, sid) in hard_set if oid == op_id]
            if hard_slots:
                # If any hard slot machine != mid -> forbid by +inf
                for sid in hard_slots:
                    try:
                        hard_mid = self.g.slots[sid].machine_id
                    except Exception:
                        continue
                    if hard_mid != mid:
                        return float("inf")
                # If we got here, `mid` equals the hard machine (OK to continue)
        except Exception:
            # if hard lookup fails, continue with normal scoring
            pass

        #  Base cost components 
        est = self._earliest_start_on_machine(op_id, mid, at=self.now)
        dur = self._estimate_duration(op_id, mid)
        end_time = est + dur
        idle_before = max(0.0, est - self.now)

        changeover = 0.0
        if getattr(self, "transition_matrix", None):
            try:
                changeover = self.transition_matrix.get_changeover_penalty(op_id, mid, at=self.now)
            except Exception:
                changeover = 0.0

        o = self.g.operations[op_id]
        due = getattr(o, "due_min", float("inf"))
        lateness = max(0.0, end_time - due)

        
        score = (
            end_time
            + 0.10 * idle_before
            + 0.1 * changeover
            + 0.001 * lateness
        )

        #  SOFT bias 
        try:
            active_soft = self.get_active_soft_fixes(with_modes=False)  # {op_id: mach_id}
            if isinstance(active_soft, dict) and active_soft.get(op_id, None) == mid:
                # Subtractive bonus in "minutes" (consistent with time-based score)
                soft_bonus = float(getattr(self, "soft_bias_minutes", 2.0))

                # Extra nudge if we likely continue same setup/batch (low changeover)
                setup_thresh = float(getattr(self, "soft_bias_setup_thresh", 1e-6))
                setup_extra = float(getattr(self, "soft_bias_setup_bonus", 1.0))
                if changeover <= setup_thresh:
                    soft_bonus += setup_extra

                # Apply bias (keep score non-negative just in case)
                score = max(0.0, score - soft_bonus)
        except Exception:
            # If anything goes wrong in soft lookup, fall back to base score
            pass

        return float(score)



    def _best_machine_for_op(self, op_id: str):
        """
        Return (best_mid, best_score) among eligible machines for `op_id`.
        Consistent with 2-level policy:
        - If a HARD fix (op2slot) exists for this op, we restrict the search
            to the HARD machine only (short-circuit). SOFT is handled as bias
            inside _score_op_machine (never changes eligibility here).
        """
        #  HARD pre-filter 
        try:
            hard_set = self.get_active_hard_fixes_set()  # {(op_id, slot_id), ...}
            hard_slots = [sid for (oid, sid) in hard_set if oid == op_id]
            if hard_slots:
                # pick the first valid hard machine (if multiple, they should agree)
                mids_hard = []
                for sid in hard_slots:
                    try:
                        mids_hard.append(self.g.slots[sid].machine_id)
                    except Exception:
                        pass
                mids_hard = [m for m in mids_hard if m in getattr(self.g, "machines", {})]
                candidate_mids = list(dict.fromkeys(mids_hard)) if mids_hard else self.g.eligible_machines(op_id)
            else:
                candidate_mids = self.g.eligible_machines(op_id)
        except Exception:
            candidate_mids = self.g.eligible_machines(op_id)

        # Filter out machines with no manager/slots 
        mids = []
        for mid in candidate_mids:
            
            if not hasattr(self.refresher, "managers") or mid not in self.refresher.managers:
                continue
            # optional: skip if there are truly no slots for this machine (if structure exists)
            if hasattr(self.g, "machine_slots"):
                slots = self.g.machine_slots.get(mid, [])
                if slots is not None and len(slots) == 0:
                    continue
            mids.append(mid)

        best_mid, best_score = None, float("inf")
        for mid in mids:
            s = self._score_op_machine(op_id, mid)
            # ignore +inf (e.g., HARD mask for other machines)
            if s < best_score - 1e-9:
                best_mid, best_score = mid, s

        return (best_mid, best_score) if best_mid is not None else None
    
    def _estimate_duration(self, op_id: str, mid: str) -> float:
        
        o = self.g.operations[op_id]
        if hasattr(o, "proc_time_by_machine") and o.proc_time_by_machine:
            dt = o.proc_time_by_machine.get(mid, None)
            if dt is not None:
                return float(dt)

        # 2) από global proc_time[op_type][mid]
        if hasattr(self.g, "proc_time") and isinstance(self.g.proc_time, dict):
            try:
                return float(self.g.proc_time[o.op_type][mid])
            except Exception:
                pass

        # 3) fallback σε σταθερό/μέσο χρόνο του op
        if hasattr(o, "duration") and (o.duration is not None):
            return float(o.duration)

        return 1.0  
    
    def _earliest_start_on_machine(self, op_id: str, mid: str, at: float) -> float:
        
        return self.refresher.managers[mid].earliest_start(op_id, at=at)


    
    def _on_window_roll(self, new_wl: float, new_wu: float):
        """
        Called every time the horizon/window rolls.
        New 2-level policy (HARD lock = op2slot, SOFT bias = op2mach_soft):
        - Expire soft records that no longer apply (wu <= new_wl) or are invalid.
        - Expire hard meta of past windows (wu <= new_wl) and drop any active entries for those ops.
        - Activate ONLY hard (op2slot) that exactly targets (new_wl, new_wu).
        - Never “activate” soft: soft is bias-only and lives in op2mach_soft with TTL/roll cleanup.
        """
        eps = 1e-6
        fc = self.fixed_constraints

        # Ensure containers exist
        fc.setdefault("op2slot", set())                 # ACTIVE hard locks: set[(op_id, slot_id)]
        fc.setdefault("op2slot_meta", {})               # META for future hard: op_id -> {slot_id, wl, wu}
        fc.setdefault("op2mach_soft", {})               # SOFT biases: op_id -> {mach_id, wl, wu, set_at, kind='soft'}

        # They used to drive advisory/sticky behavior.
        if "op2mach" in fc:
            fc["op2mach"].clear()
        if "op2mach_meta" in fc:
            fc["op2mach_meta"].clear()

        #  Expire SOFT that fell out of scope (wu <= new_wl) or became invalid
        soft_map = fc["op2mach_soft"]
        if soft_map:
            to_del = []
            for oid, rec in list(soft_map.items()):
                # invalid records or finished ops
                o = self.g.operations.get(oid)
                if (o is None) or (getattr(o, "status", None) != OpStatus.WAITING):
                    to_del.append(oid); continue

                mid = rec.get("mach_id")
                if mid is None or mid not in getattr(self.g, "machines", {}):
                    to_del.append(oid); continue

                # window rollover expiry: drop soft of previous windows
                wu = float(rec.get("wu", float("inf")))
                if wu <= new_wl + eps:
                    to_del.append(oid); continue

            for oid in to_del:
                soft_map.pop(oid, None)

        # Expire HARD meta of past windows (and clear any active hard for those ops)
        slot_meta = fc["op2slot_meta"]
        if slot_meta:
            expired_ops = []
            for oid, rec in list(slot_meta.items()):
                if float(rec.get("wu", -float("inf"))) <= new_wl + eps:
                    expired_ops.append(oid)
            if expired_ops:
                # drop active hard entries for those ops
                if isinstance(fc.get("op2slot"), set) and fc["op2slot"]:
                    fc["op2slot"] = {t for t in fc["op2slot"] if t[0] not in set(expired_ops)}
                for oid in expired_ops:
                    slot_meta.pop(oid, None)

        # Rebuild ACTIVE HARD for the new window only from meta
        fc["op2slot"].clear()
        for oid, rec in slot_meta.items():
            wl = float(rec.get("wl", float("nan")))
            wu = float(rec.get("wu", float("nan")))
            if (abs(wl - new_wl) <= eps) and (abs(wu - new_wu) <= eps):
                sid = rec.get("slot_id")
                if sid is None:
                    continue
                # verify slot & machine exist
                if sid in getattr(self.g, "slots", {}):
                    fc["op2slot"].add((oid, sid))
                # else: silently skip stale slot references






    # -------------------------
    # RL API
    # -------------------------
    def reset(self) -> ObsPack:
        """
        Episode reset with containers HARD/SOFT:
        - HARD: op2slot (active), op2slot_meta (metadata)
        - SOFT: op2mach_soft (bias-only), χωρίς op2mach_meta
         Refresh/housekeeping befor building observation.
        """
        self._load_new_instance_if_needed()

        # 1) continuous-time bootstrap
        if not getattr(self, "_first_reset_done", False):
            self.now = self.now0
            self._first_reset_done = True

        self.episode_start_now = self.now
        self._done = False
        self.horizon_T = float(self.now)

        # episode id / counters
        self.episode_id = getattr(self, "episode_id", 0) + 1
        self.stats_epoch = {"arrivals": 0, "assignments": 0, "noops": 0}

        # 2) ensure fixed_constraints containers exist & are clean/consistent
        fc = self.fixed_constraints if hasattr(self, "fixed_constraints") else {}
        if "op2slot" not in fc or not isinstance(fc["op2slot"], set):
            fc["op2slot"] = set()
        if "op2slot_meta" not in fc or not isinstance(fc["op2slot_meta"], dict):
            fc["op2slot_meta"] = {}
        
        if "op2mach_soft" not in fc or not isinstance(fc["op2mach_soft"], dict):
            fc["op2mach_soft"] = {}
        if "op2mach_meta" in fc:
            fc.pop("op2mach_meta", None)
       
        if "op2mach" in fc:
            fc.pop("op2mach", None)
        self.fixed_constraints = fc

        # 3) reset request generator at current time
        if self.request_gen is not None and hasattr(self.request_gen, "reset"):
            self.request_gen.reset(self.now, self.g)

        # initial arrivals (optional)
        added = 0
        if self.request_gen is not None and hasattr(self.request_gen, "maybe_inject"):
            added = self.request_gen.maybe_inject(self.g, self.now, verbose=self.v.enabled) or 0
            if added:
                self.stats_epoch["arrivals"] += added

        # 4) refresh & housekeeping for fixes (expire DONE, missing slots, TTL κ.λπ.)
        self.refresher.refresh_all(self.now)
        self._clear_obsolete_fixes()

        wl, wu = self._current_window()

        # nice logging (fixed f-string)
        if added:
            self.v.print(
                f"[EP{self.episode_id:04d} | {fmt_ts(self.g.t0, self.now)}] RESET "
                f"→ +{added} requests | now={self.now:.1f}m | window=[{wl:.1f},{wu:.1f})"
            )
        else:
            self.v.print(
                f"[EP{self.episode_id:04d} | {fmt_ts(self.g.t0, self.now)}] RESET "
                f"| now={self.now:.1f}m | window=[{wl:.1f},{wu:.1f})"
            )

        # episode start log
        self._log_jsonl({
            "type": "episode_start",
            "episode_id": int(self.episode_id),
            "now_min": float(self.now),
            "now_iso": fmt_ts(self.g.t0, self.now),
            "window": [float(wl), float(wu)],
            "counters": self.stats_epoch.copy()
        })

        
        self._zero_valid_streak = 0 

        return self.obs_builder.build(
            self.g, self.now,
            window=(wl, wu),
            fixed_constraints=self.fixed_constraints,
            transition_matrix=self.transition_matrix
        )
    def reset(
        self,
        *,
        clear_hard: bool = True,      
        preserve_soft: bool = False,  
        keep_window: bool = False     
    ) -> ObsPack:
        self._load_new_instance_if_needed()

        
        if not getattr(self, "_first_reset_done", False):
            self.now = self.now0
            self._first_reset_done = True

        self.episode_start_now = self.now
        self._done = False

        
        if not keep_window:
            self.horizon_T = float(self.now)

        # episode id / counters
        self.episode_id = getattr(self, "episode_id", 0) + 1
        self.stats_epoch = {"arrivals": 0, "assignments": 0, "noops": 0}

        # 2) fixed_constraints containers
        fc = self.fixed_constraints if hasattr(self, "fixed_constraints") else {}
        fc.setdefault("op2slot", set())
        fc.setdefault("op2slot_meta", {})
        fc.setdefault("op2mach_soft", {})
        fc.pop("op2mach_meta", None)
        fc.pop("op2mach", None)

        if clear_hard:
            fc["op2slot"].clear()
            fc["op2slot_meta"].clear()

        
        self.fixed_constraints = fc

        # 3) reset request generator @ current time
        if self.request_gen is not None and hasattr(self.request_gen, "reset"):
            self.request_gen.reset(self.now, self.g)

        added = 0
        if self.request_gen is not None and hasattr(self.request_gen, "maybe_inject"):
            added = self.request_gen.maybe_inject(self.g, self.now, verbose=self.v.enabled) or 0
            if added:
                self.stats_epoch["arrivals"] += added

        # 4) refresh & housekeeping
        self.refresher.refresh_all(self.now)

      
        if not preserve_soft:
            self._clear_obsolete_fixes()

        wl, wu = self._current_window()

         # nice logging (fixed f-string)
        if added:
            self.v.print(
                f"[EP{self.episode_id:04d} | {fmt_ts(self.g.t0, self.now)}] RESET "
                f"→ +{added} requests | now={self.now:.1f}m | window=[{wl:.1f},{wu:.1f})"
            )
        else:
            self.v.print(
                f"[EP{self.episode_id:04d} | {fmt_ts(self.g.t0, self.now)}] RESET "
                f"| now={self.now:.1f}m | window=[{wl:.1f},{wu:.1f})"
            )

        self._log_jsonl({
                    "type": "episode_start",
                    "episode_id": int(self.episode_id),
                    "now_min": float(self.now),
                    "now_iso": fmt_ts(self.g.t0, self.now),
                    "window": [float(wl), float(wu)],
                    "counters": self.stats_epoch.copy()
                })
        self.zero_valid_streak = 0
        

        return self.obs_builder.build(
            self.g, self.now,
            window=(wl, wu),
            fixed_constraints=self.fixed_constraints,
            transition_matrix=self.transition_matrix
        )




    def _advance_time(self, target_time: Optional[Time]) -> None:
        if self.advance_policy == "event":
            if target_time is not None and not math.isinf(target_time):
                self.now = max(self.now, target_time)
            else:
                self.now += self.fixed_dt
        else:
            self.now += self.fixed_dt

    def _episode_time_exceeded(self) -> bool:
        return (self.now - self.episode_start_now) >= self.max_episode_minutes

    def _no_more_work_soon(self) -> bool:
        """
        Decide if an episode should end soon because there's nothing meaningful
        to do in the near future. Compatible with HARD/SOFT:
        - HARD (op2slot): unaffected here.
        - SOFT (op2mach_soft): if there's a soft bias that could materialize
            in the near lookahead on its target machine, keep the episode alive.
        """
        # 1) If anything is WAITING or RUNNING, there is still work
        if any(o.status == OpStatus.WAITING for o in self.g.operations.values()):
            return False
        if any(o.status == OpStatus.RUNNING for o in self.g.operations.values()):
            return False

        # 2) If a slot begins soon, we likely can act then
        next_slot = self._next_slot_start()
        if next_slot is not None and (next_slot - self.now) <= 240:
            return False

        # 3) SOFT guard: if a soft (op -> machine) exists and that machine has
        #    a slot within a short lookahead, don't end early.
        lookahead = min(240.0, float(getattr(self, "horizon_stride", 240.0)))
        soft_map = self.fixed_constraints.get("op2mach_soft", {})
        if soft_map:
            # preindex machine -> list of (slot_id, start)
            # limit to upcoming slots within lookahead to keep this cheap
            try:
                upcoming_by_machine = {}
                upper = self.now + lookahead + 1e-6
                for sid, s in self.g.slots.items():
                    if s.start >= self.now and s.start <= upper:
                        upcoming_by_machine.setdefault(s.machine_id, 0)
                        upcoming_by_machine[s.machine_id] += 1
                # if any soft points to a machine that has an upcoming slot soon, keep going
                for rec in soft_map.values():
                    mid = rec.get("mach_id")
                    if mid is not None and upcoming_by_machine.get(mid, 0) > 0:
                        return False
            except Exception:
                # be conservative: if anything goes wrong in this heuristic, don't end early
                return False

        # 4) Compare next arrivals vs horizon
        t_next_req = self._next_request_release()
        if t_next_req is None:
            return True
        return (t_next_req - self.now) > self.horizon_minutes



    def step(self, action_id: int, prev_obs: ObsPack):
        
        assert prev_obs.action_ids.device.type == "cpu", "prev_obs must be on CPU inside env.step"
        assert prev_obs.valid_mask.device.type == "cpu"
        
        # --- NOOP
        if action_id == self.NOOP_ID:
            return self.noop_step(prev_obs)

        try:
            if hasattr(self, "_promote_pending_hard_if_ready"):
                self._promote_pending_hard_if_ready(self.now)
        except Exception:
            pass

        # --- action (op,slot)
        i, j = prev_obs.action_ids[action_id].tolist()
        op_id   = prev_obs.op_ids[i]
        slot_id = prev_obs.slot_ids[j]

        decision_time = self.now

        # op must WAITING
        o = self.g.operations.get(op_id, None)
        if (o is None) or (o.status != OpStatus.WAITING):
            self.v.print(f"[{fmt_ts(self.g.t0, self.now)}] REJECT op={op_id}: not WAITING (status={getattr(o,'status',None)})")
            self._log_jsonl({
                "type": "reject",
                "now": float(self.now),
                "op_id": op_id,
                "slot": slot_id,
                "reason": "op_not_waiting"
            })
            self.refresher.refresh_all(self.now)
            self._done = self._episode_time_exceeded() or self._no_more_work_soon()
            try:
                wl, wu = self._current_window()
            except Exception:
                wl, wu = (self.now, self.now)

            try:
                assert isinstance(self.g.slots, dict)
                assert isinstance(self.g.operations, dict)
                assert not (self.now != self.now)
                next_obs = self.obs_builder.build(
                    self.g, self.now,
                    window=(wl, wu),
                    fixed_constraints=self.fixed_constraints,
                    transition_matrix=self.transition_matrix
                )
            except Exception as e:
                self._log_jsonl({"type": "build_error", "err": str(e), "now": float(self.now)})
                # Full refresh και "σφιχτό" mask
                self.refresher.refresh_all(self.now)
                wl, wu = self._current_window()
                next_obs = self.obs_builder.build(
                    self.g, self.now,
                    window=(wl, wu),
                    fixed_constraints=self.fixed_constraints,
                    transition_matrix=self.transition_matrix
                )

            try:
                self._apply_stricter_mask_minimal(next_obs)  
            except Exception:
                pass
            info = {"rejected": True, "reject_reason": "op_not_waiting", "now": self.now, "window": (wl, wu)}
            return next_obs, float(self.invalid_action_penalty), self._done, info

        # slot must exist
        if slot_id not in self.g.slots:
            self.v.print(f"[{fmt_ts(self.g.t0, self.now)}] REJECT op={op_id} on slot={slot_id}: slot_missing")
            self._log_jsonl({"type": "reject", "now": float(self.now), "op_id": op_id, "slot": slot_id, "reason": "slot_missing"})
            self.refresher.refresh_all(self.now)
            self._done = self._episode_time_exceeded() or self._no_more_work_soon()
            try:
                wl, wu = self._current_window()
            except Exception:
                wl, wu = (self.now, self.now)

            try:
                next_obs = self.obs_builder.build(
                    self.g, self.now,
                    window=(wl, wu),
                    fixed_constraints=self.fixed_constraints,
                    transition_matrix=self.transition_matrix
                )
            except Exception as e:
                self._log_jsonl({"type": "build_error", "err": str(e), "now": float(self.now)})
                # Full refresh και "σφιχτό" mask
                self.refresher.refresh_all(self.now)
                wl, wu = self._current_window()
                next_obs = self.obs_builder.build(
                    self.g, self.now,
                    window=(wl, wu),
                    fixed_constraints=self.fixed_constraints,
                    transition_matrix=self.transition_matrix
                )

            try:
                self._apply_stricter_mask_minimal(next_obs)  
            except Exception:
                pass
            info = {"rejected": True, "reject_reason": "slot_missing", "now": self.now, "window": (wl, wu)}
            return next_obs, float(self.invalid_action_penalty), self._done, info
            
        
        # sanity slot->machine
        m_id_pre = self.g.slots[slot_id].machine_id  # safe copy
        if m_id_pre not in self.g.machines:
            self.v.print(f"[{fmt_ts(self.g.t0, self.now)}] REJECT op={op_id} on slot={slot_id}: machine_missing")
            self._log_jsonl({"type": "reject", "now": float(self.now), "op_id": op_id, "slot": slot_id, "reason": "machine_missing"})
            self.refresher.refresh_all(self.now)
            self._done = self._episode_time_exceeded() or self._no_more_work_soon()
            try:
                wl, wu = self._current_window()
            except Exception:
                wl, wu = (self.now, self.now)

            try:
                next_obs = self.obs_builder.build(
                    self.g, self.now,
                    window=(wl, wu),
                    fixed_constraints=self.fixed_constraints,
                    transition_matrix=self.transition_matrix
                )
            except Exception as e:
                self._log_jsonl({"type": "build_error", "err": str(e), "now": float(self.now)})
                # Full refresh και "σφιχτό" mask
                self.refresher.refresh_all(self.now)
                wl, wu = self._current_window()
                next_obs = self.obs_builder.build(
                    self.g, self.now,
                    window=(wl, wu),
                    fixed_constraints=self.fixed_constraints,
                    transition_matrix=self.transition_matrix
                )
            try:
                self._apply_stricter_mask_minimal(next_obs)  
            except Exception:
                pass
            info = {"rejected": True, "reject_reason": "machine_missing", "now": self.now, "window": (wl, wu)}
            return next_obs, float(self.invalid_action_penalty), self._done, info

        prov_pre = self.g.machines[m_id_pre].provider_id

        

        # apply
        dur, (start, end), extras = self.applier.apply(
            self.g, self.refresher, op_id, slot_id,
            earliest_start=self.now,
            transition_matrix=self.transition_matrix
        )
        reason = extras.get("reason", "ok")
        extra_customer   = float(extras.get("extra_customer", 0.0))
        extra_transition = float(extras.get("extra_transition", 0.0))

        # Failure assignment , give penalty, op is WAITING
        if dur <= 0.0 or reason != "ok":
            self.v.print(
                f"[{fmt_ts(self.g.t0, self.now)}] REJECT part={o.part_id} op#{o.step_idx}({o.op_type}) "
                f"on {prov_pre}/{m_id_pre} via slot={slot_id}: {reason}"
            )

            self._log_jsonl({
                "type": "reject",
                "decision_time": float(decision_time),
                "part": o.part_id,
                "op_id": op_id,
                "op_type": o.op_type,
                "machine": m_id_pre,
                "provider": prov_pre,
                "slot": slot_id,
                "reason": reason,
                "extra_customer": extra_customer,
                "extra_transition": extra_transition
            })

            self.refresher.refresh_all(self.now)
            self._done = self._episode_time_exceeded() or self._no_more_work_soon()
            
            rolled = False
            try:
                rolled = self._maybe_roll_horizon()
            except Exception:
                pass
            if rolled:
                try:
                    wl_roll, _wu_roll = self._current_window()
                    self._reevaluate_soft_fixes_at_boundary(now=float(wl_roll))
                except Exception:
                    pass
            try:
                wl, wu = self._current_window()
            except Exception:
                wl, wu = (self.now, self.now + self.horizon_minutes)

            try:
                next_obs = self.obs_builder.build(
                    self.g, self.now,
                    window=(wl, wu),
                    fixed_constraints=self.fixed_constraints,
                    transition_matrix=self.transition_matrix
                )
            except Exception as e:
                self._log_jsonl({"type": "build_error", "err": str(e), "now": float(self.now)})
                # Full refresh και "σφιχτό" mask
                self.refresher.refresh_all(self.now)
                wl, wu = self._current_window()
                next_obs = self.obs_builder.build(
                    self.g, self.now,
                    window=(wl, wu),
                    fixed_constraints=self.fixed_constraints,
                    transition_matrix=self.transition_matrix
                )
            info = {"rejected": True, "reject_reason": reason, "now": self.now, "window": (wl, wu)}
            return next_obs, float(self.invalid_action_penalty), self._done, info

        self.stats_epoch["assignments"] += 1

        cal = self.refresher.managers[m_id_pre].calendar
        idx = bisect.bisect_left(cal.starts, start)

        env_wl, env_wu = self._current_window()

        self.v.print(
            f"[{fmt_ts(self.g.t0, start)}] ASSIGN part={o.part_id} op#{o.step_idx}({o.op_type}) | env_window=[{env_wl:.0f},{env_wu:.0f}] "
            f"→ {prov_pre}/{m_id_pre} [{fmt_ts(self.g.t0, start)}–{fmt_ts(self.g.t0, end)}] dur={dur:.1f}m "
            f"{'(cust+' + str(int(extra_customer)) + 'm, transit+' + str(int(extra_transition)) + 'm)' if (extra_customer or extra_transition) else ''}"
        )

        if idx - 1 >= 0:
            last_machine_end = cal.ends[idx - 1]
        else:
            last_machine_end = env_wl

        baseline = max(env_wl, last_machine_end)
        idle_gap = max(0.0, start - baseline)

        try:
            next_wl, next_wu = self._next_window_bounds()
        except Exception:
            next_wl = next_wu = None

        if env_wl <= start < env_wu:
            bucket = "current"
        elif (next_wl is not None) and (next_wl <= start < next_wu):
            bucket = "next"
        else:
            bucket = "later"

        lag_to_start = max(0.0, float(start - decision_time))

        self._log_jsonl({
            "type": "assign",
            "episode_id": int(self.episode_id),
            "decision_min": float(decision_time),
            "decision_iso": fmt_ts(self.g.t0, decision_time),
            "part": o.part_id,
            "op_id": op_id,
            "op_type": o.op_type,
            "machine": m_id_pre,
            "provider": prov_pre,
            "slot": slot_id,
            "start_min": float(start), "start_iso": fmt_ts(self.g.t0, start),
            "end_min": float(end), "end_iso": fmt_ts(self.g.t0, end),
            "dur_min": float(dur),
            "extra_customer_min": extra_customer,
            "extra_transition_min": extra_transition,
            "idle_before_min": float(idle_gap),
            "window": [float(env_wl), float(env_wu)],
            "lag_to_start_min": float(lag_to_start),
            "window_bucket": bucket,
            "bucket_debug": {
                "start": float(start),
                "decision": float(decision_time),
                "env_wl": float(env_wl), "env_wu": float(env_wu),
                "next_wl": float(next_wl) if next_wl is not None else None,
                "next_wu": float(next_wu) if next_wu is not None else None
            }
        })

        lambda_cust = float(getattr(self, "lambda_extra_customer", 0.02))
        lambda_trans = float(getattr(self, "lambda_extra_transition", 0.01))
        lambda_ms    = float(getattr(self, "lambda_makespan_shaping", 0.01)) 

        ms_before = self._current_global_end()
        ms_after_est = max(ms_before, float(end))  
        delta_ms = max(0.0, ms_after_est - ms_before)

        # HARD escalation
        
        near1, near2 = self._suggest_near_fix_thresholds(m_id_pre, float(env_wl), float(env_wu))
        if (lag_to_start <= near1 + 1e-6) and (lag_to_start > near2 + 1e-6):
            try:
                nxt = self._next_waiting_op_of_part(o.part_id)
                if nxt is not None:
                    self.register_fix_op2mach(nxt.oid, m_id_pre, for_next_window=True)
            except Exception:
                pass
            try:
                self._stage1_mark_soft_pending_hard(op_id, slot_id, start, decision_time)
            except Exception:
                pass

        reward = -float(dur)
        if idle_gap <= 1e-6:
            reward += self.back_to_back_bonus
        else:
            reward -= self.idle_penalty_per_min * idle_gap

        reward -= lambda_cust * extra_customer
        reward -= lambda_trans * extra_transition

       
        reward -= lambda_ms * delta_ms

        self._clear_obsolete_fixes()
        self.refresher.refresh_all(self.now)

        rolled = False
        try:
            rolled = self._maybe_roll_horizon()
        except Exception:
            pass
        
        if rolled:
            try:
                wl_roll, _wu_roll = self._current_window()
                self._reevaluate_soft_fixes_at_boundary(now=float(wl_roll))
            except Exception:
                pass

        try:
                wl, wu = self._current_window()
        except Exception:
                wl, wu = (self.now, self.now + self.horizon_minutes)

        # terminate?
        self._done = self._episode_time_exceeded() or self._no_more_work_soon()

        try:
            next_obs = self.obs_builder.build(
                    self.g, self.now,
                    window=(wl, wu),
                    fixed_constraints=self.fixed_constraints,
                    transition_matrix=self.transition_matrix
                )
        except Exception as e:
                self._log_jsonl({"type": "build_error", "err": str(e), "now": float(self.now)})
                # Full refresh και "σφιχτό" mask
                self.refresher.refresh_all(self.now)
                wl, wu = self._current_window()
                next_obs = self.obs_builder.build(
                    self.g, self.now,
                    window=(wl, wu),
                    fixed_constraints=self.fixed_constraints,
                    transition_matrix=self.transition_matrix
                )
        try:
                self._apply_stricter_mask_minimal(next_obs)
        except Exception:
                pass
        try:
            self._promote_pending_hard_if_ready(self.now)
        except Exception:
            pass

        self._log_availability_snapshot(next_obs, wl, wu)

        info = {
            "assigned": (op_id, slot_id),
            "interval": (start, end),
            "now": self.now,
            "window": (float(wl), float(wu))
        }

        self._log_jsonl({
            "type": "assign_batch_continue",
            "episode_id": int(self.episode_id),
            "decision_min": float(decision_time),
            "now": float(self.now),
            "window": [float(wl), float(wu)]
        })


        return next_obs, reward, self._done, info



    def _do_noop_common(self, prev_obs: "ObsPack", penalty_override: float = None):
        before = self.now

        # 0) Zero-valid streak from previous  obs 
        try:
            has_valid = (prev_obs is not None and
                        hasattr(prev_obs, "valid_mask") and
                        prev_obs.valid_mask.numel() > 0 and
                        bool(prev_obs.valid_mask.any().item()))
        except Exception:
            has_valid = True  

        if not hasattr(self, "zero_valid_streak"):
            self.zero_valid_streak = 0
        self.zero_valid_streak = 0 if has_valid else (self.zero_valid_streak + 1)

        # 1) Advance time 
        t_target = self._smart_advance_target()
        self._advance_time(t_target)

        try:
            self._gc_pending_hard()
            self._promote_pending_hard_if_ready(self.now)
        except Exception:
            pass

        # 2) Arrivals
        added = 0
        if getattr(self, "request_gen", None) is not None and hasattr(self.request_gen, "maybe_inject"):
            try:
                added = self.request_gen.maybe_inject(self.g, self.now, event_logger=self._log_jsonl)
                if added:
                    self.stats_epoch["arrivals"] += added
                    self.v.print(f"[{fmt_ts(self.g.t0, self.now)}] +{added} requests arrived")
            except Exception:
                pass

        # 3) Housekeeping: clear obsolete fixes
        try:
            self._clear_obsolete_fixes()
        except Exception:
            pass

        # 5) Refresh & done
        self.refresher.refresh_all(self.now)
        self._done = self._episode_time_exceeded() or self._no_more_work_soon()

       
        try:
            old_wl, old_wu = self._current_window()
            old_window = (float(old_wl), float(old_wu))
        except Exception:
            old_window = None

        # 6) Roll horizon
        rolled = False
        try:
            rolled = self._maybe_roll_horizon()
        except Exception:
            pass

        wl, wu = self._current_window()

        if rolled:
            try:
                self._reevaluate_soft_fixes_at_boundary(now=wl)
            except Exception:
                pass

       
        try:
            next_obs = self.obs_builder.build(
                    self.g, self.now,
                    window=(wl, wu),
                    fixed_constraints=self.fixed_constraints,
                    transition_matrix=self.transition_matrix
                )
        except Exception as e:
                self._log_jsonl({"type": "build_error", "err": str(e), "now": float(self.now)})
                # Full refresh και "σφιχτό" mask
                self.refresher.refresh_all(self.now)
                wl, wu = self._current_window()
                next_obs = self.obs_builder.build(
                    self.g, self.now,
                    window=(wl, wu),
                    fixed_constraints=self.fixed_constraints,
                    transition_matrix=self.transition_matrix
                )

        
        try:
            self._apply_stricter_mask_minimal(next_obs)
        except Exception:
            pass


        try:
            self._log_availability_snapshot(next_obs, wl, wu)
        except Exception:
            pass

        # 8) Time-proportional NOOP penalty (β)
        base = float(getattr(self, "noop_penalty_base", 0.0))
        per_min = float(getattr(self, "noop_penalty_per_min", getattr(self, "noop_penalty", 0.0)))
        dt = max(0.0, float(self.now - before))
        noop_reward = - (base + per_min * dt)
        if penalty_override is not None:
           
            noop_reward = float(penalty_override)

        # 9) Log
        self._log_jsonl({
            "type": "noop",
            "episode_id": int(self.episode_id),
            "from_min": float(before),
            "from_iso": fmt_ts(self.g.t0, before),
            "to_min": float(self.now),
            "to_iso": fmt_ts(self.g.t0, self.now),
            "arrivals": int(added),
            "window": [float(wl), float(wu)],
            "zero_valid_streak": int(self.zero_valid_streak),
            "dt_min": float(dt)
        })
        self.stats_epoch["noops"] += 1

    
        

        info = {"noop": True, "now": self.now, "arrivals": added, "window": (float(wl), float(wu))}
        if old_window is not None and info["window"] != old_window:
            info["window_changed"] = True

        return next_obs, float(noop_reward), self._done, info


    
    def noop_step(self, prev_obs: ObsPack, penalty: float = None):
        return self._do_noop_common(prev_obs, penalty_override=penalty)
    def _current_global_end(self) -> float:
        """
                Best-effort proxy of the current 'when do we end if nothing changes'.
                We take max end from all calendars.
                """
        try:
            ends = []
            for mid, mgr in getattr(self.refresher, "managers", {}).items():
                cal = getattr(mgr, "calendar", None)
                if cal and getattr(cal, "ends", None):
                    if len(cal.ends) > 0:
                        ends.append(float(cal.ends[-1]))
            if ends:
                return max(ends)
        except Exception:
            pass

        # fallback
        try:
            if self.g.slots:
                return max(float(s.end) for s in self.g.slots.values())
        except Exception:
            pass

        return float(self.now)

    
    
    def _stage1_mark_soft_pending_hard(self, op_id: int, slot_id: int, start: float, now: float):
        """
        Note SOFT bias and remember that it is candidate to get HARD.
        """
        try:
            mid = self.g.slots[slot_id].machine_id
            self.register_fix_op2mach(str(op_id), str(mid),for_next_window=False)
        except Exception:
            pass
        
        self._pending_hard[(str(op_id), str(slot_id))] = {"start": float(start), "marked_at": float(now)}

    def _promote_pending_hard_if_ready(self, now: float):
        """
        Runs on every NOOP/step.
        For each pending (op, slot), compute near thresholds dynamically
       from that slot's machine and the *current* window, and promote to HARD
        if start - now <= near2.
        """
               
        if not hasattr(self, "_pending_hard") or not self._pending_hard:
            return

        try:
            env_wl, env_wu = self._current_window()
        except Exception:
            env_wl, env_wu = (self.now, self.now + self.horizon_minutes)

        to_promote = []
        to_drop = []

        for (op_id, slot_id), rec in list(self._pending_hard.items()):
            
            if slot_id not in self.g.slots:
                to_drop.append((op_id, slot_id)); continue
            o = self.g.operations.get(op_id)
            if (o is None) or (o.status != OpStatus.WAITING):
                to_drop.append((op_id, slot_id)); continue

            start = rec.get("start", None)
            if start is None:
                to_drop.append((op_id, slot_id)); continue

            # thresholds per machine / window
            mid = self.g.slots[slot_id].machine_id
            near1, near2 = self._suggest_near_fix_thresholds(str(mid), float(env_wl), float(env_wu))

            lag = float(start) - float(now)
            if lag <= near2 + 1e-6:
                
                try:
                    self.register_fix_op2slot(str(op_id), str(slot_id), for_next_window=False)
                    to_promote.append((op_id, slot_id))
                except Exception:
                   
                    pass

      
        for k in to_promote + to_drop:
            self._pending_hard.pop(k, None)

    def _apply_stricter_mask_minimal(self, obs: "ObsPack"):
        """
        Minimal cleanup of obs.valid_mask to throw actions
        that point to non-existent/incompatible entities *NOW*.
        Doesn't replicate MaskBuilder — respects what's already built.
        """
        if obs is None:
            return
        for attr in ("op_ids", "slot_ids", "action_ids", "valid_mask"):
            if not hasattr(obs, attr):
                return

        import torch
        op_ids = obs.op_ids
        slot_ids = obs.slot_ids
        action_ids = obs.action_ids
        valid_mask = obs.valid_mask
        if action_ids.numel() == 0 or valid_mask.numel() == 0:
            return

        new_mask = valid_mask.clone()
        for a in range(action_ids.shape[0]):
            if not bool(valid_mask[a].item()):
                continue  
            i, j = action_ids[a].tolist()
            # index bounds
            if not (0 <= i < len(op_ids)) or not (0 <= j < len(slot_ids)):
                new_mask[a] = False
                continue

            oid = op_ids[i]
            sid = slot_ids[j]

            # op must still be WAITING
            o = self.g.operations.get(oid, None)
            if (o is None) or (o.status != OpStatus.WAITING):
                new_mask[a] = False
                continue

            # slot & machine must exist
            s = self.g.slots.get(sid, None)
            if s is None:
                new_mask[a] = False
                continue
            if s.machine_id not in self.g.machines:
                new_mask[a] = False
                continue

        if bool(new_mask.any().item()):
            obs.valid_mask = new_mask

    def _suggest_near_fix_thresholds(self, mid: str, wl: float, wu: float) -> tuple[float, float]:
        """
        Returns (near1, near2) in minutes, dynamically per machine & window.
        near1 > near2, and near1 ~ 0.5*median_gap, near2 ~ 0.3*median_gap.
        Clamps: [5, 120] for near1, [2, near1] for near2.
        """
        try:
            # save starts of slots from machine at [wl, wu)
            sids = self.g.machine_slots.get(mid, [])
            starts = [self.g.slots[s].start for s in sids
                    if (s in self.g.slots and wl <= self.g.slots[s].start < wu)]
            starts = sorted(set(float(t) for t in starts))
            if len(starts) < 2:
                
                return (min(60.0, max(15.0, 0.5 * self.horizon_stride)),
                        min(30.0, max(5.0, 0.3 * self.horizon_stride)))

            gaps = [b - a for a, b in zip(starts, starts[1:]) if (b - a) > 1e-6]
            if not gaps:
                return (min(60.0, max(15.0, 0.5 * self.horizon_stride)),
                        min(30.0, max(5.0, 0.3 * self.horizon_stride)))

            gaps.sort()
            # median gap
            med = gaps[len(gaps)//2]
            near1 = max(5.0, min(120.0, 0.7 * med))
            near2 = max(2.0, min(near1, 0.4 * med))
            return (float(near1), float(near2))
        except Exception:
            
            return (float(getattr(self, "near_fix_minutes", 45.0)),
                    max(5.0, min(30.0, 0.6 * float(getattr(self, "near_fix_minutes", 45.0)))))