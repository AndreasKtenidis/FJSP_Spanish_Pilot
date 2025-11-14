# FJSP_Spanish_Pilot/environment/calendar_slots.py  
from typing import List, Tuple, Dict
import bisect

from FJSP_Spanish_Pilot.environment.nodes import Time, Slot, Machine
from FJSP_Spanish_Pilot.environment.dynamicGraph import DynamicGraph

EPS = 1e-6  

class Calendar:
    def __init__(self, windows: List[Tuple[Time, Time]]):
        self.windows = sorted(windows, key=lambda w: w[0])
        # lists for search
        self.starts: List[Time] = []
        self.ends: List[Time] = []

    def _no_overlap_with_windows(self, start: Time, end: Time) -> bool:
        
        for wl, wu in self.windows:
            if start >= wl - EPS and end <= wu + EPS:
                return True
        return False

    def is_free(self, start: Time, end: Time) -> bool:
        
        if end <= start + EPS:
            return False

        
        if not self._no_overlap_with_windows(start, end):
            return False

        i = bisect.bisect_left(self.starts, start)
        
        if i - 1 >= 0 and self.ends[i - 1] > start + EPS:
            return False
        
        if i < len(self.starts) and self.starts[i] < end - EPS:
            return False
        return True

    def next_available_from(self, earliest: Time, duration: Time) -> Time:
        
        if duration <= 0:
            return earliest
        s = float(earliest)
        d = float(duration)

       
        for wl, wu in self.windows:
            if wu <= s + EPS:
                continue
            s = max(s, wl)
            while s + d <= wu + EPS:
                i = bisect.bisect_left(self.starts, s)
               
                if i - 1 >= 0 and self.ends[i - 1] > s + EPS:
                    s = self.ends[i - 1]
                    continue
                e = s + d
                if i < len(self.starts) and self.starts[i] < e - EPS:
                    s = self.ends[i]
                    continue
                return s
            
            s = wu
    
        return float("inf")

    def add_booking(self, start: Time, end: Time):
        
        start = float(start); end = float(end)
        if end <= start + EPS:
            raise ValueError(f"Bad interval: start>=end ({start}, {end})")
        if not self.is_free(start, end):
            raise RuntimeError(f"Overlap booking [{start},{end})")

        i = bisect.bisect_left(self.starts, start)
        self.starts.insert(i, start)
        self.ends.insert(i, end)

    def free_gaps(self, now: Time) -> List[Tuple[Time, Time]]:
        
        gaps: List[Tuple[Time, Time]] = []
        cursor = None
        
        for wl, wu in self.windows:
            l = max(wl, now)
            r = wu
            if l >= r:
                continue
            cursor = l
            
            i = bisect.bisect_left(self.starts, l)
          
            if i - 1 >= 0 and self.ends[i - 1] > cursor + EPS:
                cursor = self.ends[i - 1]
            while i < len(self.starts) and self.starts[i] < r - EPS:
                if self.starts[i] > cursor + EPS:
                    gaps.append((cursor, self.starts[i]))
                cursor = max(cursor, self.ends[i])
                if cursor >= r - EPS:
                    break
                i += 1
            if cursor < r - EPS:
                gaps.append((cursor, r))
        return gaps


class SlotManager:
    def __init__(self, machine: Machine):
        self.machine = machine
        self.calendar = Calendar(machine.windows)
        self.slots: Dict[str, Slot] = {}
        self._serial = 0
        
    @staticmethod
    def _quantize_min_to_ms(x: float) -> int:
        return int(round(x * 1000))

    def _make_slot_id(self,mid: str, l: float, u: float) -> str:
        return f"{mid}#{self._quantize_min_to_ms(l)}_{self._quantize_min_to_ms(u)}"

    def is_free(self, start: Time, end: Time) -> bool:
        return self.calendar.is_free(start, end)

    def next_available_from(self, earliest: Time, duration: Time) -> Time:
        return self.calendar.next_available_from(earliest, duration)

    def refresh_slots(self, now: Time) -> List[Slot]:
        self.slots.clear()
        gaps = self.calendar.free_gaps(now)
        out: List[Slot] = []
        seen: set[str] = set()

        for (l, u) in gaps:
            base_sid = self._make_slot_id(self.machine.mid, l, u)
            sid = base_sid
            while sid in seen or sid in self.slots:
                sid = f"{base_sid}__{self._serial}"
                self._serial += 1

            s = Slot(sid=sid, machine_id=self.machine.mid, start=l, end=u)
            self.slots[sid] = s
            out.append(s)
            seen.add(sid)

        return out

    def book(self, start: Time, end: Time):
        self.calendar.add_booking(start, end)


class SlotRefresher:
    """
    Keeps a SlotManager per machine and updates graph.slots & graph.machine_slots.
    """
    def __init__(self, graph: DynamicGraph):
        self.graph = graph
        self.managers: Dict[str, SlotManager] = { mid: SlotManager(m) for mid, m in graph.machines.items() }

    def ensure_manager(self, mid: str):
        if mid not in self.managers:
            self.managers[mid] = SlotManager(self.graph.machines[mid])

    def refresh_all(self, now: Time):
        self.graph.slots.clear()
        self.graph.machine_slots.clear()
        for mid, m in self.graph.machines.items():
            self.ensure_manager(mid)
            slots = self.managers[mid].refresh_slots(now)
            self.graph.machine_slots[mid] = [s.sid for s in slots]
            for s in slots:
                self.graph.slots[s.sid] = s


    def book_and_refresh_machine(self, mid: str, start: Time, end: Time):
        self.ensure_manager(mid)
        mgr = self.managers[mid]

        # pro-book guard 
        if not mgr.is_free(start, end):
            raise ValueError(f"book_and_refresh_machine: interval not free for {mid} [{start},{end})")

        mgr.book(start, end)

        #  post-book sanity 
        if mgr.is_free(start, end):
            raise RuntimeError(f"post-book: interval still reported free for {mid} [{start},{end})")

        slots = mgr.refresh_slots(end)

        self.graph.machine_slots[mid] = [s.sid for s in slots]

        # replace only this machine's slots
        to_drop = [sid for sid, s in list(self.graph.slots.items()) if s.machine_id == mid]
        for sid in to_drop:
            self.graph.slots.pop(sid, None)
        for s in slots:
            self.graph.slots[s.sid] = s
