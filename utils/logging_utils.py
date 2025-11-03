# utils/logging_utils.py

from __future__ import annotations
from datetime import datetime, timedelta
import math

def fmt_ts(t0: datetime, minutes: float) -> str:
    """
    Converts 'minutes since t0' to string.
    - If there is a fraction of a minute then prints seconds(YYYY-mm-dd HH:MM:SS)
    - Otherwise only minutes (YYYY-mm-dd HH:MM)
    - If it fails, it falls back to 'Xm' with one decimal place.
    """
    try:
        m = float(minutes)
        if math.isnan(m) or math.isinf(m):
            return f"{m}m"

       
        mins = int(math.floor(m))
        secs = int(round((m - mins) * 60.0))
        if secs == 60:
            mins += 1
            secs = 0

        dt = t0 + timedelta(minutes=mins, seconds=secs)

        # If interval has (secs > 0) or  < 1 λεπτό, calculate seconds
        if secs > 0 or abs(m) < 1.0:
            return dt.strftime("%Y-%m-%d %H:%M:%S")
        else:
            return dt.strftime("%Y-%m-%d %H:%M")
    except Exception:
        try:
            return f"{float(minutes):.1f}m"
        except Exception:
            return str(minutes)

class Verbose:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
    def print(self, *args, **kwargs):
        if self.enabled:
            print(*args, **kwargs)

