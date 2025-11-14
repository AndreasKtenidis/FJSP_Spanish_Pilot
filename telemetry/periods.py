# telemetry/periods.py
from __future__ import annotations
from datetime import datetime, timedelta
from typing import Iterator, Literal, Tuple

Period = Literal["weekly", "monthly", "yearly"]

def _to_dt(t0_iso: str, minutes_from_t0: float) -> datetime:
    """
    Converts minutes from t0 to datetime (naive, same timezone/naivety as t0_iso).
    t0_iso: ISO string (e.g. '2025-01-01T00:00:00')
    """
    t0 = datetime.fromisoformat(t0_iso)
    return t0 + timedelta(minutes=float(minutes_from_t0))

def _week_key(dt: datetime) -> str:
    iso_year, iso_week, _ = dt.isocalendar()
    return f"{iso_year}-W{iso_week:02d}"

def _month_key(dt: datetime) -> str:
    return f"{dt.year:04d}-{dt.month:02d}"

def _year_key(dt: datetime) -> str:
    return f"{dt.year:04d}"


def isoformat(dt: datetime) -> str:
    """
     ISO formatter without microseconds for stable keys / logs.
    """
    if not isinstance(dt, datetime):
        raise TypeError(f"isoformat() expects datetime, got {type(dt)}")
    return dt.replace(microsecond=0).isoformat()

def period_key_from_minutes(
    t0_iso: str,
    minutes_from_t0: float,
    period: Period
) -> str:
    """
    Returns period key for weekly/monthly/yearly based on minutes from t0.
    """
    dt = _to_dt(t0_iso, minutes_from_t0)
    if period == "weekly":
        return _week_key(dt)
    elif period == "monthly":
        return _month_key(dt)
    elif period == "yearly":
        return _year_key(dt)
    else:
        raise ValueError(f"Unknown period: {period}")

def _month_end(dt: datetime) -> datetime:
    if dt.month == 12:
        return dt.replace(year=dt.year + 1, month=1, day=1, hour=0, minute=0, second=0, microsecond=0)
    return dt.replace(month=dt.month + 1, day=1, hour=0, minute=0, second=0, microsecond=0)

def _year_end(dt: datetime) -> datetime:
    return dt.replace(year=dt.year + 1, month=1, day=1, hour=0, minute=0, second=0, microsecond=0)

def iter_period_bounds(
    t0_iso: str,
    sim_days: int,
    period: Period
) -> Iterator[Tuple[str, datetime, datetime]]:
    """
    Generates (key, start_dt, end_dt) for the entire horizon.
    - weekly: ISO weeks (Monday 00:00 → next Monday 00:00)
    - monthly: (1st of the month 00:00 → 1st of the next 00:00)
    - yearly: (1/1 00:00 → 1/1 of the next 00:00)
    """
    t0 = datetime.fromisoformat(t0_iso)
    horizon_end = t0 + timedelta(days=int(sim_days))

    if period == "weekly":
        # Alignment to the ISO week start (Monday 00:00) containing t0
        # isoweekday: Mon=1 ... Sun=7
        delta_days = t0.isoweekday() - 1
        week_start = t0 - timedelta(days=delta_days,
                                    hours=t0.hour, minutes=t0.minute, seconds=t0.second, microseconds=t0.microsecond)
        while week_start < horizon_end:
            week_end = week_start + timedelta(days=7)
            key = _week_key(week_start)
            yield key, week_start, min(week_end, horizon_end)
            week_start = week_end

    elif period == "monthly":
        # Alignment to the 1st day of the month 00:00
        month_start = t0.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        while month_start < horizon_end:
            month_end = _month_end(month_start)
            key = _month_key(month_start)
            yield key, month_start, min(month_end, horizon_end)
            month_start = month_end

    elif period == "yearly":
        # Alignment at 1/1 00:00
        year_start = t0.replace(month=1, day=1, hour=0, minute=0, second=0, microsecond=0)
        while year_start < horizon_end:
            year_end = _year_end(year_start)
            key = _year_key(year_start)
            yield key, year_start, min(year_end, horizon_end)
            year_start = year_end
    else:
        raise ValueError(f"Unknown period: {period}")
