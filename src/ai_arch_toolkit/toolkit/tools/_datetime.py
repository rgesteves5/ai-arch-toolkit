"""Date & time tools — current time, arithmetic, and timezone conversion."""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta
from typing import Annotated
from zoneinfo import ZoneInfo, available_timezones

from ai_arch_toolkit.core import Range, tool
from ai_arch_toolkit.core._tools._result import ToolFailure

_DATE_FORMATS = ("%Y-%m-%d %H:%M", "%Y-%m-%d")
# The calendar's span, years 1 to 9999: no shift longer than it lands on a date.
_SPAN = datetime.max - datetime.min
_DAYS = _SPAN.days
_HOURS = _SPAN // timedelta(hours=1)
_MINUTES = _SPAN // timedelta(minutes=1)
# The year directives, and the escaped percent that must not start one.
_YEAR_DIRECTIVES = re.compile(r"%[YG%]")


@tool(capability="compute")
def datetime_now(tz: str = "UTC") -> str:
    """Get the current date and time in a given timezone.

    Args:
        tz: IANA timezone name, e.g. "America/New_York", "Asia/Tokyo", "Europe/London".
            Defaults to UTC.

    Raises:
        ToolFailure: validation_error when the timezone is unknown.
    """
    if tz.upper() == "UTC":
        zone = UTC
    else:
        matches = [t for t in available_timezones() if t.lower() == tz.lower()]
        if not matches:
            msg = f"unknown timezone {tz!r}; use an IANA name such as 'America/New_York'."
            raise ToolFailure("validation_error", msg)
        zone = ZoneInfo(matches[0])

    now = datetime.now(zone)
    return _strftime(now, "%Y-%m-%d %H:%M:%S %Z (%A)")


@tool(capability="compute")
def timezone_convert(time_str: str, from_tz: str, to_tz: str) -> str:
    """Convert a time from one timezone to another.

    Args:
        time_str: Time in "HH:MM" or "YYYY-MM-DD HH:MM" format. One the clocks showed twice, the
            day they went back, gives both answers.
        from_tz: Source IANA timezone, e.g. "America/New_York".
        to_tz: Target IANA timezone, e.g. "Asia/Tokyo".

    Raises:
        ToolFailure: validation_error when a timezone or the time is invalid, the clocks went
            forward over that time, or the result falls outside the calendar (years 1-9999).
    """
    from_zone = _zone("from_tz", from_tz)
    to_zone = _zone("to_tz", to_tz)

    try:
        if " " in time_str:
            dt = datetime.strptime(time_str, "%Y-%m-%d %H:%M")
        else:
            today = datetime.now(from_zone).date()
            t = datetime.strptime(time_str, "%H:%M").time()
            dt = datetime.combine(today, t)
    except ValueError as e:
        msg = f"invalid time {time_str!r}; use 'HH:MM' or 'YYYY-MM-DD HH:MM'."
        raise ToolFailure("validation_error", msg) from e

    try:
        moments = _moments(dt, from_zone, from_tz)
        answers = [
            f"{_strftime(moment, _STAMP)} → {_strftime(moment.astimezone(to_zone), _STAMP)}"
            for moment in moments
        ]
    except OverflowError as e:
        raise _out_of_range(e) from e
    if len(answers) == 1:
        return answers[0]
    first, second = answers
    return f"{first}\n{second}\n(the clocks went back that day: that time happened twice)"


_STAMP = "%Y-%m-%d %H:%M %Z"


def _moments(dt: datetime, zone: ZoneInfo, name: str) -> list[datetime]:
    """The moments a clock in ``zone`` showed ``dt``: one, or two on the day it went back.

    Raises:
        ToolFailure: validation_error for a time the clock jumped over.
    """
    earlier, later = dt.replace(tzinfo=zone, fold=0), dt.replace(tzinfo=zone, fold=1)
    if earlier.utcoffset() == later.utcoffset():
        return [earlier]
    # In a jump forward the two folds stand on its two sides, and neither reads back as ``dt``.
    if earlier.astimezone(UTC).astimezone(zone).replace(tzinfo=None) != dt:
        after = earlier.astimezone(UTC).astimezone(zone)
        raise ToolFailure(
            "validation_error",
            f"{_strftime(dt, '%Y-%m-%d %H:%M')} did not exist in {name}: the clocks went forward "
            f"over it; the time meant may be {_strftime(after, _STAMP)}",
        )
    return [earlier, later]


@tool(capability="compute")
def date_add(
    date_str: str,
    days: Annotated[int, Range(-_DAYS, _DAYS)] = 0,
    hours: Annotated[int, Range(-_HOURS, _HOURS)] = 0,
    minutes: Annotated[int, Range(-_MINUTES, _MINUTES)] = 0,
) -> str:
    """Add days, hours, and minutes to a date/time string.

    Args:
        date_str: Date/time in "YYYY-MM-DD" or "YYYY-MM-DD HH:MM" format.
        days: Number of days to add (negative to subtract).
        hours: Number of hours to add.
        minutes: Number of minutes to add.

    Raises:
        ToolFailure: validation_error when the date is malformed or the result falls outside
            the calendar (years 1-9999).
    """
    dt, input_format = _parse_datetime(date_str)

    try:
        result = dt + timedelta(days=days, hours=hours, minutes=minutes)
    except OverflowError as e:
        raise _out_of_range(e) from e
    return _format_datetime(result, input_format, force_datetime=hours != 0 or minutes != 0)


@tool(capability="compute")
def date_diff(start: str, end: str, unit: str = "seconds") -> str:
    """Calculate the difference between two date/time strings.

    Args:
        start: Start date/time in "YYYY-MM-DD" or "YYYY-MM-DD HH:MM" format.
        end: End date/time in "YYYY-MM-DD" or "YYYY-MM-DD HH:MM" format.
        unit: Output unit: "seconds", "minutes", "hours", or "days".

    Raises:
        ToolFailure: validation_error when a date is malformed or the unit is unknown.
    """
    start_dt, _ = _parse_datetime(start, "start")
    end_dt, _ = _parse_datetime(end, "end")

    seconds = (end_dt - start_dt).total_seconds()
    scales = {
        "seconds": 1,
        "minutes": 60,
        "hours": 3600,
        "days": 86400,
    }
    if unit not in scales:
        msg = f"invalid unit {unit!r}; use 'seconds', 'minutes', 'hours', or 'days'."
        raise ToolFailure("validation_error", msg)

    value = seconds / scales[unit]
    value_str = str(int(value)) if value == int(value) else f"{value:.4f}".rstrip("0").rstrip(".")
    return f"{start} → {end} = {value_str} {unit}"


@tool(capability="compute")
def date_format(date_str: str, format_out: str) -> str:
    """Format a date/time string using strftime syntax.

    Args:
        date_str: Date/time in "YYYY-MM-DD" or "YYYY-MM-DD HH:MM" format.
        format_out: strftime output format, e.g. "%d/%m/%Y" or "%A, %b %d".

    Raises:
        ToolFailure: validation_error when the date is malformed.
    """
    dt, _ = _parse_datetime(date_str)
    return _strftime(dt, format_out)


def _zone(name: str, value: str) -> ZoneInfo:
    """The IANA timezone ``value``; raises when there is none by that name."""
    try:
        return ZoneInfo(value)
    except (KeyError, ValueError) as e:
        msg = f"invalid {name} {value!r}; use an IANA name such as 'America/New_York'."
        raise ToolFailure("validation_error", msg) from e


def _out_of_range(error: OverflowError) -> ToolFailure:
    msg = (
        f"the result falls outside the calendar (years 1-9999): {error}; use a smaller shift or a "
        "date further from the calendar's ends."
    )
    return ToolFailure("validation_error", msg)


def _parse_datetime(value: str, which: str = "") -> tuple[datetime, str]:
    """Parse supported date/time formats and return the datetime plus matching format.

    Raises:
        ToolFailure: validation_error when ``value`` matches no supported format.
    """
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(value, fmt), fmt
        except ValueError:
            continue
    label = f"{which} date/time" if which else "date/time"
    msg = f"invalid {label} {value!r}; use 'YYYY-MM-DD' or 'YYYY-MM-DD HH:MM'."
    raise ToolFailure("validation_error", msg)


def _format_datetime(dt: datetime, input_format: str, force_datetime: bool = False) -> str:
    """Format a datetime while preserving date-only inputs when possible."""
    if input_format == "%Y-%m-%d" and not force_datetime and dt.time() == datetime.min.time():
        return _strftime(dt, "%Y-%m-%d")
    return _strftime(dt, "%Y-%m-%d %H:%M")


def _strftime(dt: datetime, fmt: str) -> str:
    """``dt.strftime(fmt)`` with ``%Y`` and ``%G`` written as four digits on every platform.

    Python 3.13 hands both to the C library, and glibc writes year 1 as ``1`` where macOS writes
    ``0001``; Python 3.14 pads them everywhere (gh-120713), as this does.
    """

    def padded(directive: re.Match[str]) -> str:
        match directive.group():
            case "%Y":
                return f"{dt.year:04d}"
            case "%G":
                return f"{dt.isocalendar().year:04d}"
            case _:
                return "%%"

    return dt.strftime(_YEAR_DIRECTIVES.sub(padded, fmt))
