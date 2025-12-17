from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from enum import Enum


Time = float  # minutes from t0

class OpStatus(str, Enum):
    WAITING = "waiting"
    SCHEDULED = "scheduled"
    RUNNING = "running"
    DONE = "done"

@dataclass
class Provider:
    pid: str  # e.g., "Techniker"
    # we will add locality vectors/attributes later if needed

@dataclass
class Machine:
    mid: str              # "Techniker_Machine_1"
    provider_id: str      # "Techniker"
    capabilities: Dict[str, float]  # {"Milling": 9.0, "Turning": 9.0, ...}
    windows: List[Tuple[Time, Time]]  # list of (l,u) in minutes from t0

@dataclass
class Slot:
    sid: str
    machine_id: str
    start: Time
    end: Time
    @property
    def length(self) -> Time:
        return max(0.0, self.end - self.start)

@dataclass
class Part:
    pid: str              # e.g., "R4#P0"
    request_id: str       # "R4"
    sequence: List[str]   # e.g., ["Milling", "Drilling", "Turning"]
    N: int = 1
    due_min: Optional[Time] = None
    due_max: Optional[Time] = None
    priority: float = 1.0

@dataclass
class Operation:
    oid: str              # "R4#P0#O0"
    part_id: str          # "R4#P0"
    step_idx: int         # 0,1,2...
    op_type: str          # e.g., "Milling"
    status: OpStatus = OpStatus.WAITING
    earliest_start: Time = 0.0
    assigned_machine: Optional[str] = None
    assigned_interval: Optional[Tuple[Time, Time]] = None