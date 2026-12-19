"""One XNYS session calendar for universe selection, research and datasets."""

import exchange_calendars as xcals
import polars as pl


def session_schedule(start, end):
    calendar = xcals.get_calendar("XNYS", start=str(start), end=str(end))
    return [
        {
            "session_date": stamp.date(),
            "open": row["open"].to_pydatetime(),
            "close": row["close"].to_pydatetime(),
        }
        for stamp, row in calendar.schedule.iterrows()
        if start <= stamp.date() < end
    ]


def session_dates(start, end):
    return pl.DataFrame(
        {
            "date": pl.Series(
                [row["session_date"] for row in session_schedule(start, end)],
                dtype=pl.Date,
            )
        }
    )
