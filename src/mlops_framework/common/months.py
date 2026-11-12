"""Calendar-month value type ("YYYY-MM") used for batches, windows and storage paths."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Self

import pandas as pd

_MONTH_RE = re.compile(r"^(\d{4})-(\d{2})$")


@dataclass(frozen=True, order=True, slots=True)
class Month:
    """A calendar month. Ordered, hashable and formatted as ``YYYY-MM``."""

    year: int
    month: int

    def __post_init__(self) -> None:
        if not 1 <= self.month <= 12:
            raise ValueError(f"month must be in 1..12, got {self.month}")
        if not 1 <= self.year <= 9999:
            raise ValueError(f"year must be in 1..9999, got {self.year}")

    @classmethod
    def parse(cls, value: str | Month) -> Self:
        """Parse ``"YYYY-MM"`` (a ``Month`` is returned unchanged)."""
        if isinstance(value, Month):
            return cls(value.year, value.month)
        match = _MONTH_RE.match(str(value).strip())
        if match is None:
            raise ValueError(f"invalid month {value!r}; expected 'YYYY-MM'")
        return cls(int(match.group(1)), int(match.group(2)))

    @classmethod
    def from_timestamp(cls, ts: pd.Timestamp | str) -> Self:
        """The month that contains ``ts``."""
        ts = pd.Timestamp(ts)
        return cls(ts.year, ts.month)

    def __str__(self) -> str:
        return f"{self.year:04d}-{self.month:02d}"

    @property
    def index(self) -> int:
        """Months since year 0, so that differences are plain integers."""
        return self.year * 12 + (self.month - 1)

    def shift(self, n: int) -> Month:
        """The month ``n`` months later (``n`` may be negative)."""
        idx = self.index + n
        return Month(idx // 12, idx % 12 + 1)

    def __add__(self, n: int) -> Month:
        if not isinstance(n, int):
            return NotImplemented
        return self.shift(n)

    def __sub__(self, other: int | Month) -> Month | int:
        """``month - n`` shifts back; ``month - month`` is the difference in months."""
        if isinstance(other, Month):
            return self.index - other.index
        if isinstance(other, int):
            return self.shift(-other)
        return NotImplemented

    @property
    def start(self) -> pd.Timestamp:
        """First instant of the month (naive)."""
        return pd.Timestamp(year=self.year, month=self.month, day=1)

    @property
    def end(self) -> pd.Timestamp:
        """First instant of the next month (exclusive upper bound, naive)."""
        return self.shift(1).start

    def bounds(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        """``[start, end)`` timestamp bounds of the month."""
        return self.start, self.end


def month_range(start: str | Month, end: str | Month) -> list[Month]:
    """All months from ``start`` to ``end`` inclusive (empty if ``end < start``)."""
    first, last = Month.parse(start), Month.parse(end)
    return [first.shift(i) for i in range(last.index - first.index + 1)]


def training_window(target: str | Month, length: int) -> list[Month]:
    """The ``length`` months before ``target``, oldest first (``t-length .. t-1``)."""
    if length < 1:
        raise ValueError(f"window length must be >= 1, got {length}")
    t = Month.parse(target)
    return [t.shift(-k) for k in range(length, 0, -1)]
