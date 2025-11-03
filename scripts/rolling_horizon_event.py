from dataclasses import dataclass
from FJSP_Spanish_Pilot.environment.action_applier import ActionApplier
from FJSP_Spanish_Pilot.environment.nodes import Time
from FJSP_Spanish_Pilot.environment.dynamicGraph import DynamicGraph
from FJSP_Spanish_Pilot.graph.graphBuilder import GraphBuilder
from masks import MaskBuilder
from typing import  List
from enum import Enum

class EventType(str, Enum):
    ARRIVAL="arrival"; FINISH="finish"; WINDOW_CHANGE="window_change"

@dataclass
class Event:
    t: Time
    etype: EventType
    payload: dict

class EventLoop:
    def __init__(self, graph: DynamicGraph, builder: GraphBuilder, mask_builder: MaskBuilder, policy):
        self.g = graph
        self.gb = builder
        self.mb = mask_builder
        self.policy = policy  # Actor-Critic policy 

    def step_until(self, horizon_end: Time, events: List[Event]):
        now: Time = self.current_time()
        while now < horizon_end:
            # 1) process events at 'now'
            for ev in [e for e in events if e.t <= now]:
                self._handle_event(ev)
                events.remove(ev)

            # 2) refresh slots (or per-machine) & build graph
            self.g.refresh_all_slots(now)
            data = self.gb.build_heterodata(self.g, now)

            # 3) build masks
            ops, slots, prec_m, elig_m, timefit_m = self.mb.build_masks(self.g, now)
            mask_tensor = self._to_tensor(ops, slots, prec_m, elig_m, timefit_m)

            # 4) select action(s) within short horizon (e.g., choose a few (op,slot))
            action = self.policy.select_action(data, mask_tensor)

            if action is None:
                # go to next time or wait the next event
                now = self._advance_time(now)
                continue

            oid, sid = action
            self._apply(oid, sid)
            # 5) advance time minimally (e.g. start time action or next mini event)
            now = self._advance_time(now)

    def _handle_event(self, ev: Event):
        if ev.etype == EventType.ARRIVAL:
            # payload: {part: Part}
            self.g.add_part_and_ops(ev.payload['part'])
        elif ev.etype == EventType.FINISH:
            # update operation.status="done", unlock successors
            pass
        elif ev.etype == EventType.WINDOW_CHANGE:
            # update machine.windows and  refresh
            pass

    def _apply(self, oid, sid):
        ActionApplier().apply(self.g, oid, sid)

    def _advance_time(self, now: Time) -> Time:
       
        return now + 1.0

    def current_time(self) -> Time:
       
        return 0.0

    def _to_tensor(self, ops, slots, prec_m, elig_m, timefit_m):
       
        pass
