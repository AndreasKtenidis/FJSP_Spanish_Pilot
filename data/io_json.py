# data/io_json.py

import json, math
from pathlib import Path
import random
from datetime import datetime
from typing import Dict, List, Tuple
from FJSP_Spanish_Pilot.environment.nodes import Provider, Machine, Part, Time
from FJSP_Spanish_Pilot.environment.dynamicGraph import DynamicGraph

# --- service name normalization/canonicalization ---
CANON = {
    
    "cnc milling": "milling",
    "mill": "milling",
    "turn": "turning",
    "lathe turning": "turning",
    "tap": "threading",
}

def norm(s: str) -> str:
    return s.strip().lower().replace("-", " ").replace("_", " ")

def canon(s: str) -> str:
    s = norm(s)
    return CANON.get(s, s)

# ---------- time utils ----------
  

MAX_HORIZON_MIN = 30 * 24 * 60  # 30 days

def to_minutes(dt_or_inf, t0: datetime) -> float:
    import math
    if isinstance(dt_or_inf, (int, float)):
        if math.isinf(dt_or_inf):
            return math.inf
        return float(dt_or_inf)  # if we have already minutes
    if isinstance(dt_or_inf, str):
        if dt_or_inf.lower() in ("inf", "infinity"):
            return math.inf
        dt = datetime.fromisoformat(dt_or_inf.replace("Z",""))
        return (dt - t0).total_seconds() / 60.0
    # fallback
    return math.inf

def normalize_windows(raw_windows, t0: datetime) -> List[Tuple[float, float]]:
    out = []
    for l, u in raw_windows:
        lmin = to_minutes(l, t0)
        umin = to_minutes(u, t0)
        
        if math.isinf(umin):
            umin = MAX_HORIZON_MIN
        out.append((lmin, umin))
    out.sort(key=lambda x: x[0])
    return out



def list_json_files(folder: str) -> list[str]:
    p = Path(folder)
    return [str(f) for f in p.glob("*.json")]



# ---------- main loaders ----------
def load_from_json(path: str, t0: str) -> DynamicGraph:
    """
    
    t0: ISO baseline, e.g. "2024-12-01 00:00"
    """
    with open(path, "r", encoding="utf-8") as f:
        js = json.load(f)

    base = datetime.fromisoformat(t0)
    g = DynamicGraph()

    # 1) Providers & Machines
    seen_providers: Dict[str, Provider] = {}
    for m in js["machines"]:
        provider_name = m["Company"]
        if provider_name not in seen_providers:
            p = Provider(pid=provider_name)
            g.add_provider(p)
            seen_providers[provider_name] = p

        # capabilities: merge primary + secondary 
        caps: Dict[str, float] = {}

        prim_svc = m.get("Primary Service") or []
        prim_pt  = m.get("Primary Processing Time", None)
        if isinstance(prim_svc, list) and prim_pt is not None:
            for svc in prim_svc:
                caps[canon(str(svc))] = float(prim_pt)

        sec_svc = m.get("Secondary Service") or []
        sec_pt  = m.get("Secondary Processing Time", None)
        if isinstance(sec_svc, list) and sec_pt is not None:
            for svc in sec_svc:
                caps[canon(str(svc))] = float(sec_pt)

        raw_windows = m.get("Available Time Windows", [])
        windows = normalize_windows(raw_windows, base)

        mach = Machine(
            mid=m["Machine"],
            provider_id=provider_name,
            capabilities=caps,
            windows=windows
        )
        g.add_machine(mach)

    # 2) Requests -> Parts -> Operations sequence
    #    For each request, create N parts with identical sequence from "Manufacturing Services".
    for r in js["requests"]:
        req_id = f'R{r["RequestID"]}'
        seq = [canon(str(s)) for s in r["Manufacturing Services"]]

        N = int(r["ProductRequirements"]["Parts"])
        #  due windows:
        due_raw = r.get("DeliveryDate", None)
        due_min = due_max = None
        if due_raw and isinstance(due_raw, list) and len(due_raw) == 2:
            # treat as dates (00:00)
            due_min = (datetime.fromisoformat(due_raw[0]) - base).total_seconds()/60.0
            due_max = (datetime.fromisoformat(due_raw[1]) - base).total_seconds()/60.0

        for i in range(N):
            part_id = f"{req_id}#P{i}"
            part = Part(pid=part_id, request_id=req_id, sequence=seq, N=1,
                        due_min=due_min, due_max=due_max, priority=1.0)
            g.add_part_and_ops(part)

    all_caps = set()
    for M in g.machines.values():
        all_caps |= set(M.capabilities.keys())

    missing = set()
    for op in g.operations.values():
        if op.op_type not in all_caps:
            missing.add(op.op_type)

    if missing:
        print(f"[WARN] No machine declares capability for services: {sorted(missing)}")

    return g

class InstanceSource:
    """
    Gives path JSON every time we needs(e.g.per reset()).
    Strategy: 'random' (default), 'round_robin'
    """
    def __init__(self, folder: str, strategy: str = "random"):
        self.files = list_json_files(folder)
        assert len(self.files) > 0, f"No JSON found in {folder}"
        self.strategy = strategy
        self._rr_i = 0

    def next_path(self) -> str:
        if self.strategy == "round_robin":
            path = self.files[self._rr_i % len(self.files)]
            self._rr_i += 1
            return path
        return random.choice(self.files)
