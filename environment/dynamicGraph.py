from typing import Dict, List, Optional
from datetime import datetime
from FJSP_Spanish_Pilot.environment.nodes import Part,Provider,Operation,Machine,Slot
class DynamicGraph:
    """
    Central, dynamic state: providers, machines, parts, operations, slots.
    """
    def __init__(self) -> None:
        self.providers: Dict[str, Provider] = {}
        self.machines: Dict[str, Machine] = {}
        self.parts: Dict[str, Part] = {}
        self.operations: Dict[str, Operation] = {}
        self.part_ops: Dict[str, List[str]] = {}   # part -> [op ids]
        self.slots: Dict[str, Slot] = {}           # global slot registry
        self.machine_slots: Dict[str, List[str]] = {}  # mid -> [sid]

        self.t0: Optional[datetime] = None
        self.transition: Dict[str, Dict[str, float]] = {}

    def add_provider(self, p: Provider) -> None:
        self.providers[p.pid] = p

    def add_machine(self, m: Machine) -> None:
        self.machines[m.mid] = m

    def add_part_and_ops(self, part: Part) -> None:
        self.parts[part.pid] = part
        oids: List[str] = []
        for i, ot in enumerate(part.sequence):
            oid = f"{part.pid}#O{i}"
            self.operations[oid] = Operation(
                oid=oid, part_id=part.pid, step_idx=i, op_type=ot
            )
            oids.append(oid)
        self.part_ops[part.pid] = oids