# FJSP_Spanish_Pilot/rl/env_fjsp.py

from __future__ import annotations
from typing import Tuple, Any, Optional, Dict, List
import math
import random
import bisect

from FJSP_Spanish_Pilot.environment.nodes import Time, OpStatus, Part
from FJSP_Spanish_Pilot.environment.calendar_slots import SlotRefresher
from FJSP_Spanish_Pilot.environment.masks import MaskBuilder
from FJSP_Spanish_Pilot.graph.obs_builder import ObservationBuilder, ObsPack
from FJSP_Spanish_Pilot.environment.action_applier import ActionApplier
from FJSP_Spanish_Pilot.environment.dynamicGraph import DynamicGraph
from FJSP_Spanish_Pilot.data.io_json import load_from_json, InstanceSource
from FJSP_Spanish_Pilot.utils.logging_utils import fmt_ts, Verbose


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

    def maybe_inject(self, g: DynamicGraph, now: Time, verbose: bool = False) -> int:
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
        horizon_minutes: int = 30*24*60,      # 30 days
        max_episode_minutes: Optional[int] = 10*24*60,
        horizon_step_minutes: float = 240, 
        invalid_action_penalty: float = -1.0, 
        noop_penalty: float = - 0.5, 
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
            "op2mach": {},   
            "op2slot": set(), 
            "op2mach_meta": {},   # op_id -> {"mach_id": str, "wl": float, "wu": float}
            "op2slot_meta": {},   # op_id -> {"slot_id": str, "wl": float, "wu": float}
        }
        self.near_fix_minutes = int(near_fix_minutes)

        self.invalid_action_penalty = float(invalid_action_penalty)
        self.noop_penalty = float(noop_penalty)
        self.back_to_back_bonus = float(back_to_back_bonus)
        self.idle_penalty_per_min = float(idle_penalty_per_min)

        self._log_first_write_done = False

        if self.g is None and self.instance_source is None:
            raise ValueError("FJSPEnv: Provide either an initial graph 'g' or an InstanceSource.")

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
    
    def get_active_soft_fixes(self) -> dict[str, str]:
        """Active soft-fixes for current window - op2mach."""
        return dict(self.fixed_constraints["op2mach"])

    def get_active_hard_fixes_set(self) -> set[tuple[str, str]]:
        """Active hard-fixes for current window - op2slot."""
        return set(self.fixed_constraints["op2slot"])

    def _maybe_roll_horizon(self) -> bool:
        """Roll the window forward in strides until it catches up with `now`."""
        rolled = False
        # horizon_T = wl (κάτω όριο), το παράθυρο είναι [wl, wl + horizon_minutes]
        while self.now >= self.horizon_T + self.horizon_stride - 1e-9:
            old_wl = self.horizon_T
            old_wu = old_wl + self.horizon_minutes

            # προχώρα ένα stride
            self.horizon_T += self.horizon_stride

            new_wl = self.horizon_T
            new_wu = new_wl + self.horizon_minutes

            # ενημέρωσε fixes / ενεργοποίησε-λήξε constraints για το νέο window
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
        wl, wu = self._next_window_bounds() if for_next_window else self._current_window()

        # meta
        self.fixed_constraints["op2mach_meta"][op_id] = {
            "mach_id": mach_id, "wl": float(wl), "wu": float(wu)
        }

        # Activating now if wants current window 
        if not for_next_window:
            self.fixed_constraints["op2mach"][op_id] = mach_id

        self._log_jsonl({
            "type": "fix", "mode": "soft", "scope": "op2mach",
            "op": op_id, "machine": mach_id,
            "target_window": [float(wl), float(wu)]
        })


    def register_fix_op2slot(self, op_id: str, slot_id: str, for_next_window: bool = True):
        wl, wu = self._next_window_bounds() if for_next_window else self._current_window()

        # meta
        self.fixed_constraints["op2slot_meta"][op_id] = {
            "slot_id": slot_id, "wl": float(wl), "wu": float(wu)
        }

          # Activating now if wants current window 
        if not for_next_window:
            self.fixed_constraints["op2slot"].add((op_id, slot_id))

        self._log_jsonl({
            "type": "fix", "mode": "hard", "scope": "op2slot",
            "op": op_id, "slot": slot_id,
            "target_window": [float(wl), float(wu)]
        })

    
    def _clear_obsolete_fixes(self):
        """clear fixed constraints when window finish"""
        done_ops = {oid for oid, o in self.g.operations.items() if o.status == OpStatus.DONE}
        
        self.fixed_constraints["op2slot"] = {
            (oid, sid) for (oid, sid) in self.fixed_constraints["op2slot"] if oid not in done_ops
        }
        
        for oid in list(self.fixed_constraints["op2mach"].keys()):
            if oid in done_ops:
                del self.fixed_constraints["op2mach"][oid]
    
    def _on_window_roll(self, new_wl: float, new_wu: float):
        """
        Called every time the window rolls.
        - Expire whatever expired (wu <= new_wl).
        - Activate whatever exactly targets (new_wl, new_wu).
        """

        # 1) Expire active legacy based on meta
        # op2mach
        to_del_mach = []
        for op_id, meta in list(self.fixed_constraints["op2mach_meta"].items()):
            if meta["wu"] <= new_wl + 1e-6:
                # expired
                to_del_mach.append(op_id)
                
                self.fixed_constraints["op2mach"].pop(op_id, None)
        for op_id in to_del_mach:
            self.fixed_constraints["op2mach_meta"].pop(op_id, None)

        # op2slot
        to_del_slot = []
        for op_id, meta in list(self.fixed_constraints["op2slot_meta"].items()):
            if meta["wu"] <= new_wl + 1e-6:
                to_del_slot.append(op_id)
                
                self.fixed_constraints["op2slot"] = {
                    t for t in self.fixed_constraints["op2slot"] if t[0] != op_id
                } if isinstance(self.fixed_constraints["op2slot"], set) else set()
        for op_id in to_del_slot:
            self.fixed_constraints["op2slot_meta"].pop(op_id, None)

        # 2) Enable those targeting the new window
       
        self.fixed_constraints["op2mach"].clear()
        self.fixed_constraints["op2slot"].clear()

        for op_id, meta in self.fixed_constraints["op2mach_meta"].items():
            if abs(meta["wl"] - new_wl) <= 1e-6 and abs(meta["wu"] - new_wu) <= 1e-6:
                self.fixed_constraints["op2mach"][op_id] = meta["mach_id"]

        for op_id, meta in self.fixed_constraints["op2slot_meta"].items():
            if abs(meta["wl"] - new_wl) <= 1e-6 and abs(meta["wu"] - new_wu) <= 1e-6:
                self.fixed_constraints["op2slot"].add((op_id, meta["slot_id"]))



    # -------------------------
    # RL API
    # -------------------------
    def reset(self) -> ObsPack:
        
        self._load_new_instance_if_needed()

        # 1) continuous-time
        
        if not getattr(self, "_first_reset_done", False):
            self.now = self.now0
            self._first_reset_done = True
       

        self.episode_start_now = self.now
        self._done = False
        self.horizon_T = float(self.now)

        # counters / ids
        self.episode_id = getattr(self, "episode_id", 0) + 1
        self.stats_epoch = {"arrivals": 0, "assignments": 0, "noops": 0}

        # 2) reset request generator at current time
        if self.request_gen is not None and hasattr(self.request_gen, "reset"):
            self.request_gen.reset(self.now, self.g)

        
        added = 0
        if self.request_gen is not None and hasattr(self.request_gen, "maybe_inject"):
            added = self.request_gen.maybe_inject(self.g, self.now, verbose=self.v.enabled) or 0
            if added:
                self.stats_epoch["arrivals"] += added
                wl, wu = self._current_window()
                self.v.print(
                    f"[EP{self.episode_id:04d} | {fmt_ts(self.g.t0, self.now)+ {added} + "requests arrived at reset"} | now={self.now:.1f}m] "
                    f"RESET → window=[{wl:.1f},{wu:.1f})"
                )

        
        self.refresher.refresh_all(self.now)

        
        wl, wu = self._current_window()

        
        self._log_jsonl({
            "type": "episode_start",
            "episode_id": int(self.episode_id),
            "now_min": float(self.now),
            "now_iso": fmt_ts(self.g.t0, self.now),
            "window": [float(wl), float(wu)],
            "counters": self.stats_epoch.copy()
        })
        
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
        if any(o.status == OpStatus.WAITING for o in self.g.operations.values()):
            return False
        # If operation runs there is work
        if any(o.status == OpStatus.RUNNING for o in self.g.operations.values()):
            return False
        # If slot begins in next 4 hours 
        next_slot = self._next_slot_start()
        if next_slot is not None and next_slot - self.now <= 240:
            return False
        # Compare arrivals vs horizon 
        t_next_req = self._next_request_release()
        if t_next_req is None:
            return True
        return (t_next_req - self.now) > self.horizon_minutes


    def step(self, action_id: int, prev_obs: ObsPack):
        # --- NOOP
        if action_id == self.NOOP_ID:
            t_target = self._smart_advance_target()
            before = self.now
            self._advance_time(t_target)

            self.stats_epoch["noops"] += 1
            self.v.print(
                f"[{fmt_ts(self.g.t0, before)} → {fmt_ts(self.g.t0, self.now)}] NOOP advance",
                f"(next_slot={fmt_ts(self.g.t0, self._next_slot_start()) if self._next_slot_start() else '–'},",
                f"next_waiting={fmt_ts(self.g.t0, self._next_waiting_earliest()) if self._next_waiting_earliest() else '–'})"
            )

            # arrivals → refresh
            added = 0
            if self.request_gen is not None and hasattr(self.request_gen, "maybe_inject"):
                added = self.request_gen.maybe_inject(self.g, self.now)
                if added:
                    self.stats_epoch["arrivals"] += added
                    self.v.print(f"[{fmt_ts(self.g.t0, self.now)}] +{added} requests arrived")
            
            wl, wu = self._current_window()
            self.refresher.refresh_all(self.now)
            self._done = self._episode_time_exceeded() or self._no_more_work_soon()

            # after refresh, maybe roll
            self._maybe_roll_horizon()
            wl, wu = self._current_window()

            self.v.print(
                f"[EP{self.episode_id:04d}] NOOP: {fmt_ts(self.g.t0, before)} → {fmt_ts(self.g.t0, self.now)} "
                f"(Δ={self.now - before:.1f}m) | window=[{wl:.1f},{wu:.1f})"
            )

            next_obs = self.obs_builder.build(
                self.g, self.now,
                window=(wl, wu),
                fixed_constraints=self.fixed_constraints,
                transition_matrix=self.transition_matrix
            )
            info = {"noop": True, "now": self.now, "window": (wl, wu)}

            self._log_jsonl({
                "type": "noop",
                "episode_id": int(self.episode_id),
                "from_min": float(before),
                "from_iso": fmt_ts(self.g.t0, before),
                "to_min": float(self.now),
                "to_iso": fmt_ts(self.g.t0, self.now),
                "arrivals": int(added),
                "window": [float(wl), float(wu)]
            })

            return next_obs, float(self.noop_penalty), self._done, info



        # --- action (op,slot)
        i, j = prev_obs.action_ids[action_id].tolist()
        op_id   = prev_obs.op_ids[i]
        slot_id = prev_obs.slot_ids[j]

        decision_time = self.now

        # save machine_id before apply 
        if slot_id not in self.g.slots:
            
            
            self.v.print(f"[{fmt_ts(self.g.t0, self.now)}] REJECT op={op_id} on slot={slot_id}: slot_missing")
            self._log_jsonl({"type": "reject", "now": self.now, "op_id": op_id, "slot": slot_id, "reason": "slot_missing"})
            self.refresher.refresh_all(self.now)
            self._done = self._episode_time_exceeded() or self._no_more_work_soon()
            next_obs = self.obs_builder.build(self.g, self.now, transition_matrix=self.transition_matrix)
            info = {"rejected": True, "reject_reason": "slot_missing", "now": self.now}
            return next_obs, float(self.invalid_action_penalty), self._done, info


        m_id_pre = self.g.slots[slot_id].machine_id  # safe copy
        prov_pre = self.g.machines[m_id_pre].provider_id

        o = self.g.operations[op_id]

    
        dur, (start, end), extras = self.applier.apply(
            self.g, self.refresher, op_id, slot_id,
            earliest_start=self.now,
            transition_matrix=self.transition_matrix
        )
        reason = extras.get("reason", "ok")
        extra_customer   = float(extras.get("extra_customer", 0.0))
        extra_transition = float(extras.get("extra_transition", 0.0))

        # Faillure assignment , give penalty, op is WAITING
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

            wl, wu = self._current_window()
            self.refresher.refresh_all(self.now)
            self._done = self._episode_time_exceeded() or self._no_more_work_soon()
            self._maybe_roll_horizon()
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

       

        
        #  Heuristic fixing for next window 
        next_wl, next_wu = self._next_window_bounds()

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
            "start_min": float(start), "start_iso": fmt_ts(self.g.t0, start),
            "end_min": float(end), "end_iso": fmt_ts(self.g.t0, end),
            "dur_min": float(dur),
            "extra_customer_min": extra_customer,
            "extra_transition_min": extra_transition,
            "idle_before_min": float(idle_gap),
            "window": [float(env_wl), float(env_wu)]
        })

        # hard-fix (op _> slot) if op is near - time execution the start imediately 
        if (start - decision_time) <= self.near_fix_minutes + 1e-6:
            self.register_fix_op2slot(op_id, slot_id, for_next_window=True)
        else:
            # soft-fix (op->machine) if strats at nest windows
            
            if start >= next_wl:
                self.register_fix_op2mach(op_id, m_id_pre, for_next_window=True)


        reward = -float(dur)
        if idle_gap <= 1e-6:
            reward += self.back_to_back_bonus
        else:
            reward -= self.idle_penalty_per_min * idle_gap
       

        self._advance_time(end)

        self._log_jsonl({
            "type": "time_advance",
            "episode_id": int(self.episode_id),
            "from_min": float(decision_time),
            "from_iso": fmt_ts(self.g.t0, decision_time),
            "to_min": float(self.now),
            "to_iso": fmt_ts(self.g.t0, self.now),
            "reason": "booking_end"
        })

        # arrivals → refresh
        if self.request_gen is not None and hasattr(self.request_gen, "maybe_inject"):
            _ = self.request_gen.maybe_inject(self.g, self.now)

        self._clear_obsolete_fixes()
        self.refresher.refresh_all(self.now)

        # terminate?
        self._done = self._episode_time_exceeded() or self._no_more_work_soon()

        try:
            old_wl, old_wu = self._current_window()
            old_window = (float(old_wl), float(old_wu))
        except Exception:
            old_window = None

        # rolling of windows if needed
        self._maybe_roll_horizon()
        wl, wu = self._current_window()
        new_window = (float(wl), float(wu))

        next_obs = self.obs_builder.build(
            self.g, self.now,
            window=(wl, wu),
            fixed_constraints=self.fixed_constraints,
            transition_matrix=self.transition_matrix
        )

        info = {
            "assigned": (op_id, slot_id),
            "interval": (start, end),
            "now": self.now,
        }
        # ενημέρωσε μόνο αν άλλαξε το window
        if (old_window is not None) and (new_window != old_window):
            info["window"] = new_window

        return next_obs, reward, self._done, info



    
    def noop_step(self, prev_obs: ObsPack, penalty: float = None):
        pen = self.noop_penalty if penalty is None else float(penalty)
        before = self.now

        t_target = self._smart_advance_target()
        self._advance_time(t_target)

        # arrivals → refresh
        added = 0
        if self.request_gen is not None and hasattr(self.request_gen, "maybe_inject"):
            added = self.request_gen.maybe_inject(self.g, self.now)
            if added:
                self.stats_epoch["arrivals"] += added
                self.v.print(f"[{fmt_ts(self.g.t0, self.now)}] +{added} requests arrived")

        
        self._clear_obsolete_fixes()

        self.refresher.refresh_all(self.now)
        self._done = self._episode_time_exceeded() or self._no_more_work_soon()

        
        try:
            old_wl, old_wu = self._current_window()
            old_window = (float(old_wl), float(old_wu))
        except Exception:
            old_window = None

        # rolling of window if needed 
        self._maybe_roll_horizon()

        wl, wu = self._current_window()
        new_window = (float(wl), float(wu))

        next_obs = self.obs_builder.build(
            self.g, self.now,
            window=(wl, wu),
            fixed_constraints=self.fixed_constraints,
            transition_matrix=self.transition_matrix
        )

        self._log_jsonl({
            "type": "noop",
            "episode_id": self.episode_id,
            "from_min": float(before),
            "from_iso": fmt_ts(self.g.t0, before),
            "to_min": float(self.now),
            "to_iso": fmt_ts(self.g.t0, self.now),
            "arrivals": added,
            "window": [float(wl), float(wu)]
        })

        self.stats_epoch["noops"] += 1

        info = {"noop": True, "now": self.now, "arrivals": added}
        if (old_window is not None) and (new_window != old_window):
            info["window"] = new_window  

        return next_obs, float(pen), self._done, info



