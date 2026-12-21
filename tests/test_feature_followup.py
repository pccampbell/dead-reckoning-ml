"""Conditional targets, group-specific versions and UTC calendar compatibility."""

import warnings
from datetime import UTC, date, datetime

import exchange_calendars as xcals
import numpy as np
import polars as pl

from dead_reckoning.data.calendar import session_schedule
from dead_reckoning.datasets.assembly import assemble_frames, target_definitions
from dead_reckoning.features.definitions import GROUP_VERSIONS


def test_conditional_expiration_return_is_a_target_and_retains_non_expiration_nulls():
    candidate = pl.DataFrame(
        {
            "symbol": ["A", "B", "C", "D"],
            "decision_timestamp_utc": [datetime(2019, 1, 2, 15, tzinfo=UTC)] * 4,
        }
    )
    features = candidate.with_columns(pl.lit(0.01).alias("ret_5m"))
    labels = candidate.with_columns(
        pl.Series("outcome", ["EXPIRE", "TP_FIRST", "SL_FIRST", None]),
        pl.Series("label_valid", [True, True, True, False]),
        pl.Series("expiration_return", [0.002, None, None, None]),
        pl.Series("missing_minutes", [0, 0, 0, 60]),
    )
    result, roles = assemble_frames(
        candidate, {"intraday": features}, {"primary": labels}, ["ret_5m"]
    )
    assert "label_primary__expiration_return" in roles["targets"]
    assert "label_primary__expiration_return" not in roles["diagnostics"]
    assert "label_primary__missing_minutes" in roles["diagnostics"]
    assert result["label_primary__expiration_return"].to_list() == [0.002, None, None, None]
    metadata = target_definitions("primary", {"definition": {"kind": "triple_barrier"}})
    assert metadata["label_primary__expiration_return"]["type"] == "conditional_regression"
    assert "EXPIRE" in metadata["label_primary__expiration_return"]["valid_when"]


def test_activity_version_changes_independently():
    assert GROUP_VERSIONS["activity"] == 2
    assert all(v == 1 for k, v in GROUP_VERSIONS.items() if k != "activity")


def test_calendar_timezone_deprecation_preserves_utc_nanoseconds_and_dst():
    # Catch only for inspection here; the application/test suite does not suppress warnings.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        calendar = xcals.get_calendar("XNYS", start="2020-03-06", end="2020-11-30")
    for name in ("open", "close"):
        expected = (
            calendar.schedule[name]
            .dt.tz_convert(None)
            .to_numpy(dtype="datetime64[ns]")
            .astype(np.int64)
        )
        np.testing.assert_array_equal(getattr(calendar, f"{name}s_nanos"), expected)
    assert all(
        "Series.values returning an ndarray that drops timezone information" in str(w.message)
        for w in caught
    )
    rows = {s["session_date"]: s for s in session_schedule(date(2020, 3, 6), date(2020, 11, 30))}
    assert rows[date(2020, 3, 6)]["open"].hour == 14
    assert rows[date(2020, 3, 9)]["open"].hour == 13
    assert rows[date(2020, 11, 2)]["open"].hour == 14
    assert rows[date(2020, 11, 27)]["close"].hour == 18  # 13:00 New York early close.
