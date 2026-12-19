"""Existing prior-day research support, using the shared corrected universe ranking.

This preserves prior volatility and bucketing used by saved exploratory studies;
it does not introduce or generate a model feature group.
"""

import logging

import polars as pl

from dead_reckoning.data.universe.liquidity import prior_liquidity_sql

log = logging.getLogger(__name__)


def prior_daily_features(db, paths, sessions, staleness=7, size=500):
    """Rank the full daily population without requiring a bar on the decision date.

    Last 20 observed dollar volumes and last 20 log close returns strictly before
    each session. At most seven calendar days since the last prior daily bar.
    Current-day prices, existence, returns, and volatility never gate eligibility.
    """
    log.info("Research: deriving prior daily features from %s files", len(paths))
    db.execute(
        """
        CREATE TEMP TABLE daily_features AS
        WITH daily AS (
            SELECT symbol, CAST(timezone('America/New_York', timestamp) AS DATE) AS date,
                   close, close * volume AS dv
            FROM read_parquet($paths, hive_partitioning=false)
            WHERE timestamp < $end_boundary
            QUALIFY row_number() OVER (PARTITION BY symbol, timestamp ORDER BY close, volume) = 1
        ), returns AS (
            SELECT *, CASE WHEN close > 0 AND isfinite(close) THEN
                ln(close / nullif(lag(close) OVER (PARTITION BY symbol ORDER BY date), 0))
                END AS log_return
            FROM daily WHERE close > 0 AND isfinite(close) AND dv >= 0 AND isfinite(dv)
        )
        SELECT symbol, date, median(dv) OVER w AS prior_dollar_volume,
               count(*) OVER w AS observations,
               stddev_samp(log_return) OVER w AS prior_volatility,
               count(log_return) OVER w AS return_observations
        FROM returns WINDOW w AS (
            PARTITION BY symbol ORDER BY date ROWS BETWEEN 19 PRECEDING AND CURRENT ROW
        )
    """,
        {
            "paths": paths,
            "end_boundary": sessions["close"].max(),
        },
    )
    db.register("trading_sessions", sessions.select("date").to_arrow())
    ranks = (
        db.sql(
            prior_liquidity_sql(20, 20, staleness),
            params={
                "paths": paths,
                "end_boundary": sessions["close"].max(),
            },
        )
        .filter(f"liquidity_rank <= {int(size)}")
        .pl()
    )
    db.register("selected_prior_ranks", ranks.to_arrow())
    frame = db.sql("""
        SELECT r.date, r.symbol, r.feature_date,
               r.trailing_median_dollar_volume AS prior_dollar_volume,
               f.prior_volatility, f.observations, f.return_observations, r.liquidity_rank
        FROM selected_prior_ranks r ASOF LEFT JOIN daily_features f
            ON r.symbol=f.symbol AND r.date>f.date
        ORDER BY r.date, r.liquidity_rank
    """).pl()
    db.execute("""
        CREATE OR REPLACE TEMP TABLE daily_support_quality AS
        SELECT count(*) AS supporting_daily_observations, count(DISTINCT symbol) AS daily_symbols,
               min(date)::VARCHAR AS first_daily_date, max(date)::VARCHAR AS last_daily_date
        FROM daily_features
    """)
    db.execute("DROP TABLE daily_features")
    if frame.is_empty():
        raise ValueError("No eligible prior-history universe; daily data is unavailable")
    # Daily cross-sectional terciles, using only prior features; unknown gets its own bucket.
    frame = (
        frame.with_columns(
            pl.col("prior_volatility").rank("ordinal").over("date").alias("vol_rank"),
            pl.len().over("date").alias("universe_count"),
        )
        .with_columns(
            pl.when(pl.col("return_observations") < 20)
            .then(pl.lit("unknown"))
            .when(pl.col("vol_rank") <= pl.col("universe_count") / 3)
            .then(pl.lit("low"))
            .when(pl.col("vol_rank") <= 2 * pl.col("universe_count") / 3)
            .then(pl.lit("mid"))
            .otherwise(pl.lit("high"))
            .alias("volatility_bucket"),
            pl.when(pl.col("liquidity_rank") <= pl.col("universe_count") / 3)
            .then(pl.lit("top"))
            .when(pl.col("liquidity_rank") <= 2 * pl.col("universe_count") / 3)
            .then(pl.lit("mid"))
            .otherwise(pl.lit("lower"))
            .alias("liquidity_bucket"),
        )
        .drop("vol_rank")
    )
    assert frame.filter(pl.col("feature_date") >= pl.col("date")).is_empty()
    return frame
