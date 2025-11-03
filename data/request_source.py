# FJSP_Spanish_Pilot/data/request_source.py  
from dataclasses import dataclass
from typing import List
from datetime import datetime
import json
from FJSP_Spanish_Pilot.environment.request_gen import RequestGenerator

def canon(s:str)->str: return str(s).strip().lower()

@dataclass
class RequestSource:
    paths: List[str]
    t0: datetime

    def build_generator(self) -> RequestGenerator:
        events = []
        for p in self.paths:
            with open(p,"r",encoding="utf-8") as f: js = json.load(f)
            for r in js.get("requests", []):
                rel = datetime.fromisoformat(r["RequestDate"])
                release = (rel - self.t0).total_seconds()/60.0
                due_min = due_max = None
                if "DeliveryDate" in r and len(r["DeliveryDate"])==2:
                    due_min = (datetime.fromisoformat(r["DeliveryDate"][0]) - self.t0).total_seconds()/60.0
                    due_max = (datetime.fromisoformat(r["DeliveryDate"][1]) - self.t0).total_seconds()/60.0
                seq = [canon(s) for s in r["Manufacturing Services"]]
                N = int(r["ProductRequirements"]["Parts"])
                multipliers = r["ProductRequirements"].get("Processing Times", None)

                #  per-request customer->provider travel minutes
                cust_tt_raw = r.get("TransportationTime", {}) or {}
                customer_tt = {k: float(v) for k, v in cust_tt_raw.items() if v is not None and str(k).strip()}

                events.append({
                    "release": release,
                    "sequence": seq,
                    "N": N,
                    "due_min": due_min,
                    "due_max": due_max,
                    "multipliers": multipliers,   
                    "customer_tt": customer_tt,   
                })
        events.sort(key=lambda e: e["release"])
        return RequestGenerator(events=events, t0=self.t0)
