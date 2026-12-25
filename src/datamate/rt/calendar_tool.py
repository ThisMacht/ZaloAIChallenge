"""Solar-lunar calendar engine and relative period resolver (rulebook.md §2).

Reads split-provided calendar.csv (date, weekday, lunar_day, lunar_month, lunar_year, lunar_leap, holiday)
and resolves exact date windows, dynamic 17/18-day Tết & pre-Tết comparison periods, MTD comparisons,
weekday counts (including zero-order days), and morning/afternoon shifts.
"""

from __future__ import annotations

import calendar as pycal
import csv
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
import re
import unicodedata


@dataclass(frozen=True)
class CalendarDay:
    solar_date: date
    iso_weekday: int  # 1 = Monday .. 7 = Sunday
    lunar_day: int
    lunar_month: int
    lunar_year: int
    lunar_leap: bool
    holiday: str


@dataclass(frozen=True)
class DateWindow:
    start: date
    end: date
    label: str = ""

    @property
    def days(self) -> int:
        return (self.end - self.start).days + 1

    @property
    def start_iso(self) -> str:
        return self.start.isoformat()

    @property
    def end_iso(self) -> str:
        return self.end.isoformat()

    def contains(self, d: date) -> bool:
        return self.start <= d <= self.end


def _coerce_date(d: date | datetime | str) -> date:
    if isinstance(d, datetime):
        return d.date()
    if isinstance(d, date):
        return d
    if isinstance(d, str):
        return date.fromisoformat(d.strip()[:10])
    raise TypeError(f"Cannot coerce {d!r} to date")


def vn_weekday_to_iso(label: str | int) -> int:
    """Convert Vietnamese weekday name/number to ISO weekday (1=Mon .. 7=Sun).

    Examples:
      'Thứ Hai', 'thứ 2', 'T2', 2 -> 1 (Monday)
      'Thứ Bảy', 'thứ 7', 'T7', 7 -> 6 (Saturday)
      'Chủ nhật', 'CN' -> 7 (Sunday)
    """
    if isinstance(label, int):
        if 2 <= label <= 7:
            return label - 1
        if label == 8:  # occasional VN shorthand for Sunday
            return 7
        raise ValueError(f"Ambiguous integer weekday {label}; pass Vietnamese string or use iso_weekday 1..7")

    s = unicodedata.normalize("NFC", label).strip().lower()
    s = re.sub(r"\s+", " ", s)
    mapping = {
        "thứ hai": 1,
        "thu hai": 1,
        "thứ 2": 1,
        "thu 2": 1,
        "t2": 1,
        "monday": 1,
        "thứ ba": 2,
        "thu ba": 2,
        "thứ 3": 2,
        "thu 3": 2,
        "t3": 2,
        "tuesday": 2,
        "thứ tư": 3,
        "thu tu": 3,
        "thứ 4": 3,
        "thu 4": 3,
        "t4": 3,
        "wednesday": 3,
        "thứ năm": 4,
        "thu nam": 4,
        "thứ 5": 4,
        "thu 5": 4,
        "t5": 4,
        "thursday": 4,
        "thứ sáu": 5,
        "thu sau": 5,
        "thứ 6": 5,
        "thu 6": 5,
        "t6": 5,
        "friday": 5,
        "thứ bảy": 6,
        "thu bay": 6,
        "thứ bẩy": 6,
        "thứ 7": 6,
        "thu 7": 6,
        "t7": 6,
        "saturday": 6,
        "chủ nhật": 7,
        "chu nhat": 7,
        "chúa nhật": 7,
        "cn": 7,
        "sunday": 7,
    }
    if s in mapping:
        return mapping[s]
    raise ValueError(f"Unrecognized Vietnamese weekday: {label!r}")


def count_weekday_in_window(start: date | str, end: date | str, iso_weekday: int) -> int:
    """Count total occurrences of iso_weekday (1=Mon..7=Sun) in [start, end] inclusive.

    """
    if not (1 <= iso_weekday <= 7):
        raise ValueError(f"iso_weekday must be in 1..7, got {iso_weekday}")
    s = _coerce_date(start)
    e = _coerce_date(end)
    if e < s:
        return 0
    offset = (iso_weekday - s.isoweekday()) % 7
    first = s + timedelta(days=offset)
    if first > e:
        return 0
    return ((e - first).days // 7) + 1


def classify_shift(val: datetime | time | str | None) -> str | None:
    """Rulebook §2 shift classification by creation timestamp:
    - morning ('ca_sang'): 06:00 <= t <= 13:59:59 (`hour in 6..13`)
    - afternoon ('ca_chieu'): 14:00 <= t <= 21:59:59 (`hour in 14..21`)
    - 'other' if valid time outside [06:00, 21:59], or None if no time component.
    """
    if val is None:
        return None
    hr: int | None = None
    if isinstance(val, datetime):
        hr = val.hour
    elif isinstance(val, time):
        hr = val.hour
    elif isinstance(val, str):
        m = re.search(r"(?:^|\s|T)(\d{1,2}):(\d{2})(?::(\d{2}))?", val.strip())
        if m:
            hr = int(m.group(1))
    if hr is None:
        return None
    if 6 <= hr <= 13:
        return "ca_sang"
    if 14 <= hr <= 21:
        return "ca_chieu"
    return "other"


class SolarLunarCalendar:
    """In-memory lookup over calendar.csv with rulebook §2 window helpers."""

    def __init__(self, days: list[CalendarDay]) -> None:
        self.days = sorted(days, key=lambda x: x.solar_date)
        self.by_solar: dict[date, CalendarDay] = {d.solar_date: d for d in self.days}

    @classmethod
    def from_csv(cls, path: str | Path) -> SolarLunarCalendar:
        rows: list[CalendarDay] = []
        with Path(path).open("r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for r in reader:
                rows.append(
                    CalendarDay(
                        solar_date=date.fromisoformat(r["date"].strip()),
                        iso_weekday=int(r["weekday"]),
                        lunar_day=int(r["lunar_day"]),
                        lunar_month=int(r["lunar_month"]),
                        lunar_year=int(r["lunar_year"]),
                        lunar_leap=r["lunar_leap"].strip().lower() == "true",
                        holiday=(r.get("holiday") or "").strip(),
                    )
                )
        return cls(rows)

    def solar_to_lunar(self, d: date | str) -> CalendarDay | None:
        return self.by_solar.get(_coerce_date(d))

    def lunar_to_solar(
        self,
        lunar_year: int,
        lunar_month: int,
        lunar_day: int,
        lunar_leap: bool | None = False,
    ) -> list[date]:
        out: list[date] = []
        for cd in self.days:
            if cd.lunar_year == lunar_year and cd.lunar_month == lunar_month and cd.lunar_day == lunar_day:
                if lunar_leap is None or cd.lunar_leap == lunar_leap:
                    out.append(cd.solar_date)
        return out

    def tet_window(self, year: int) -> DateWindow:
        """Rulebook §2: Tết năm Y = from solar date of 23 tháng Chạp (lunar year Y-1)
        through solar date of mùng 10 tháng Giêng (lunar year Y), inclusive.
        """
        end_candidates = self.lunar_to_solar(year, 1, 10, lunar_leap=False)
        if not end_candidates:
            raise ValueError(f"Mùng 10 tháng Giêng năm {year} not found in calendar.csv")
        tet_end = end_candidates[0]

        start_candidates = [
            d for d in self.lunar_to_solar(year - 1, 12, 23, lunar_leap=None) if d < tet_end
        ]
        if not start_candidates:
            raise ValueError(f"23 tháng Chạp năm {year - 1} not found in calendar.csv")
        tet_start = max(start_candidates)
        return DateWindow(start=tet_start, end=tet_end, label=f"tet_{year}")

    def tet_and_pre_tet(self, year: int) -> tuple[DateWindow, DateWindow]:
        """Return (tet_window, pre_tet_window) where pre_tet has exact same day count (17 or 18 days)
        immediately preceding 23 tháng Chạp.
        """
        tet = self.tet_window(year)
        n = tet.days
        pre = DateWindow(
            start=tet.start - timedelta(days=n),
            end=tet.start - timedelta(days=1),
            label=f"pre_tet_{year}_{n}d",
        )
        return tet, pre


# Stateless relative period functions (rulebook §2)
def window_today(as_of: date | str) -> DateWindow:
    d = _coerce_date(as_of)
    return DateWindow(d, d, "today")


def window_yesterday(as_of: date | str) -> DateWindow:
    d = _coerce_date(as_of) - timedelta(days=1)
    return DateWindow(d, d, "yesterday")


def window_last_n_days(as_of: date | str, n: int) -> DateWindow:
    """Rulebook §2: N ngày gần nhất = N consecutive days including today [as_of - (n-1), as_of]."""
    if n <= 0:
        raise ValueError(f"n must be >= 1, got {n}")
    d = _coerce_date(as_of)
    return DateWindow(d - timedelta(days=n - 1), d, f"last_{n}_days")


def window_this_week(as_of: date | str) -> DateWindow:
    """Monday of week containing as_of through as_of."""
    d = _coerce_date(as_of)
    mon = d - timedelta(days=d.isoweekday() - 1)
    return DateWindow(mon, d, "this_week")


def window_last_week(as_of: date | str) -> DateWindow:
    """Full previous Monday..Sunday week."""
    d = _coerce_date(as_of)
    this_mon = d - timedelta(days=d.isoweekday() - 1)
    return DateWindow(this_mon - timedelta(days=7), this_mon - timedelta(days=1), "last_week")


def window_full_month(year: int, month: int) -> DateWindow:
    last_day = pycal.monthrange(year, month)[1]
    return DateWindow(date(year, month, 1), date(year, month, last_day), f"{year:04d}-{month:02d}")


def window_this_month_and_prev_mtd(as_of: date | str) -> tuple[DateWindow, DateWindow]:
    """Compare month-to-date with the same number of days in the prior month, capped at month end."""
    d = _coerce_date(as_of)
    curr = DateWindow(date(d.year, d.month, 1), d, "this_month_mtd")
    prev_year, prev_month = (d.year - 1, 12) if d.month == 1 else (d.year, d.month - 1)
    prev_last = pycal.monthrange(prev_year, prev_month)[1]
    prev_end_day = min(d.day, prev_last)
    prev = DateWindow(date(prev_year, prev_month, 1), date(prev_year, prev_month, prev_end_day), "prev_month_mtd")
    return curr, prev


def window_year_to_date(as_of: date | str) -> DateWindow:
    d = _coerce_date(as_of)
    return DateWindow(date(d.year, 1, 1), d, "ytd")


def window_quarter(year: int, quarter: int) -> DateWindow:
    if quarter not in (1, 2, 3, 4):
        raise ValueError(f"quarter must be 1..4, got {quarter}")
    start_m = 3 * (quarter - 1) + 1
    end_m = start_m + 2
    end_d = pycal.monthrange(year, end_m)[1]
    return DateWindow(date(year, start_m, 1), date(year, end_m, end_d), f"{year}Q{quarter}")


def resolve_yearless_month(as_of: date | str, month: int) -> DateWindow:
    """Resolve a month to its most recent occurrence."""
    d = _coerce_date(as_of)
    yr = d.year if month <= d.month else d.year - 1
    win = window_full_month(yr, month)
    if win.end > d and win.start <= d:
        return DateWindow(win.start, d, f"{yr:04d}-{month:02d}_upto_asof")
    return win


def resolve_yearless_quarter(as_of: date | str, quarter: int) -> DateWindow:
    d = _coerce_date(as_of)
    start_m = 3 * (quarter - 1) + 1
    yr = d.year if date(d.year, start_m, 1) <= d else d.year - 1
    win = window_quarter(yr, quarter)
    if win.end > d and win.start <= d:
        return DateWindow(win.start, d, f"{yr}Q{quarter}_upto_asof")
    return win
