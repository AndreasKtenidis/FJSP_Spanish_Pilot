# data/factory_loader.py
from dataclasses import dataclass
from typing import Dict, List, Tuple
from datetime import datetime, timedelta
import math, json
from FJSP_Spanish_Pilot.environment.nodes import Provider, Machine
from FJSP_Spanish_Pilot.environment.dynamicGraph import DynamicGraph

# All letters become lower
def canon(s: str) -> str:
    return str(s).strip().lower()

@dataclass
class FactoryLoader:
    path: str
    horizon_days: int = 30
    default_transition: int = 0  # minutes if matrxi doesn't exists

    def load(self) -> Tuple[DynamicGraph, Dict[str, Dict[str, float]], datetime]:
        with open(self.path, "r", encoding="utf-8") as f:
            js = json.load(f)

        # t0 = date στο JSON (baseline)
        t0 = datetime.fromisoformat(js["date"])
        clamp_to = t0 + timedelta(days=self.horizon_days)

        g = DynamicGraph()
        g.t0 = t0  

        # --- Providers & Machines ---
        seen_provs: Dict[str, Provider] = {}
        for m in js["machines"]:
            prov = str(m["Company"])
            if prov not in seen_provs:
                seen_provs[prov] = Provider(pid=prov)
                g.add_provider(seen_provs[prov])

            # capabilities (primary/secondary merged)
            caps: Dict[str, float] = {}
            prim = (m.get("Primary Service") or [])
            prim_pt = m.get("Primary Processing Time")
            if isinstance(prim, list) and prim_pt is not None:
                for s in prim:
                    caps[canon(s)] = float(prim_pt)
            sec = (m.get("Secondary Service") or [])
            sec_pt = m.get("Secondary Processing Time")
            if isinstance(sec, list) and sec_pt is not None:
                for s in sec:
                    caps[canon(s)] = float(sec_pt)

            # windows in min from t0, to infinity
            wins = []
            for l, u in m.get("Available Time Windows", []):
                ldt = datetime.fromisoformat(str(l))

                # u could be "Infinity" (string) or float('inf')
                if (isinstance(u, str) and u.strip().lower() == "infinity") or (
                    isinstance(u, (int, float)) and not math.isfinite(float(u))
                ):
                    udt = clamp_to
                else:
                    udt = datetime.fromisoformat(str(u))
                    if udt > clamp_to:
                        udt = clamp_to

                wins.append((
                    (ldt - t0).total_seconds() / 60.0,
                    (udt - t0).total_seconds() / 60.0
                ))

            g.add_machine(Machine(
                mid=str(m["Machine"]),
                provider_id=prov,
                capabilities=caps,
                windows=wins
            ))

        # --- Transition matrix ---
        trans = js.get("transition_minutes", None)
        if trans is None:
            provs = list(seen_provs.keys())
            trans = {
                p: {q: (0.0 if p == q else float(self.default_transition)) for q in provs}
                for p in provs
            }
        else:
            trans = {p: {q: float(v) for q, v in row.items()} for p, row in trans.items()}

        return g, trans, t0
