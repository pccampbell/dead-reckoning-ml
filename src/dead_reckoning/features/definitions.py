"""Explicit model-feature catalogue; every entry is independent of label policy."""

GROUP_VERSIONS = {"intraday": 1, "activity": 2, "daily": 1, "market": 1, "quality": 1}
CATALOG = {}


def add(
    group,
    name,
    formula,
    inputs,
    lookback,
    rationale,
    missing="null if required inputs are unavailable",
):
    CATALOG[name] = {
        "group": group,
        "formula": formula,
        "inputs": inputs,
        "lookback": lookback,
        "rationale": rationale,
        "missing": missing,
        "availability": "minute timestamp < decision; daily session < decision session",
        "units": "fractions/ratios; _log=log1p; temporal fields=minutes or weekday (Mon=0)",
    }


for w in (1, 5, 15, 30, 60):
    add(
        "intraday",
        f"ret_{w}m",
        f"P(c)/P(c-{w})-1",
        "minute open,close",
        f"{w} elapsed minutes",
        "Directional continuation and reversal",
        "exact endpoints required; never compress gaps",
    )
for name, formula in {
    "ret_session": "P(c)/session_open-1",
    "acceleration_5_15": "ret_5m-ret_15m/3",
    "reversal_1_5": "ret_1m-ret_5m/5",
    "ret15_vol_normalized": "ret_15m/(rv_60m*sqrt(15/60))",
    "signed_jump_15m": "signed largest absolute one-minute log return / (daily_vol_20d/sqrt(390))",
}.items():
    add(
        "intraday",
        name,
        formula,
        "minute OHLC; prior daily closes for jump",
        "up to 60m; 21 prior sessions for jump",
        "Magnitude, acceleration and direction in volatility units",
    )
for w in (5, 15, 30, 60):
    add(
        "intraday",
        f"rv_{w}m",
        f"sqrt(sum(last {w} one-minute log returns squared))",
        "minute open,close",
        f"{w}m plus exact preceding endpoint",
        "Expected movement magnitude",
        "all one-minute returns required",
    )
for w in (15, 60):
    for name, formula in {
        f"range_{w}m": "(max(high)-min(low))/P(c)",
        f"vwap_deviation_{w}m": "P(c)/(sum(bar_vwap*volume)/sum(volume))-1",
        f"sma_deviation_{w}m": "P(c)/mean(close)-1",
    }.items():
        add(
            "intraday",
            name,
            formula,
            "minute OHLC,volume,vwap",
            f"{w} elapsed minutes",
            "Price location, mean reversion and movement scale",
            "complete window; positive denominator",
        )
for name, formula in {
    "range_position_15m": "(P(c)-min(low))/(max(high)-min(low)) over 15m",
    "atr_15m": "mean(max(high-low,abs(high-prev_close),abs(low-prev_close)))/P(c) over 15m",
    "volatility_ratio_5_60": "rv_5m/rv_60m*sqrt(60/5)",
}.items():
    add(
        "intraday",
        name,
        formula,
        "minute OHLC",
        "up to 60 elapsed minutes",
        "Range position and volatility expansion",
    )
for name, formula in {
    "rv_session": "sqrt(sum(observed adjacent one-minute log returns squared))",
    "range_session": "(observed session high-observed session low)/P(c)",
    "distance_session_high": "P(c)/observed session high-1",
    "distance_session_low": "P(c)/observed session low-1",
    "vwap_deviation_session": "P(c)/(sum(observed bar_vwap*volume)/sum(observed volume))-1",
    "range_position_session": "(P(c)-session low)/(session high-session low), observed bars",
}.items():
    add(
        "intraday",
        name,
        formula,
        "minute OHLC,vwap,volume",
        "session open to decision",
        "Session regime and price location",
        "require configured session coverage, currently 90%; current close required for "
        "price ratios",
    )
for name, formula in {
    "overnight_gap": "session_open/previous_daily_close-1",
    "distance_previous_high": "P(c)/previous_daily_high-1",
    "distance_previous_low": "P(c)/previous_daily_low-1",
    "opening_range_position": "(P(c)-opening_15m_low)/(opening_15m_high-opening_15m_low)",
    "opening_range_breakout": "(max(P(c)-opening_15m_high,0)+min(P(c)-opening_15m_low,0))/P(c)",
}.items():
    add(
        "intraday",
        name,
        formula,
        "minute OHLC; prior daily OHLC",
        "prior session or completed opening 15m",
        "Overnight repricing and prior/opening support levels",
        "opening range requires c>=15 and all 15 bars; cross-session distances null on "
        "suspected discontinuity",
    )
for field in ("volume", "dollar_volume", "trades"):
    for w in (5, 30):
        add(
            "activity",
            f"{field}_{w}m_log",
            f"log1p(sum({field} over {w}m)); dollar_volume=bar_vwap*volume",
            "minute volume,vwap,trade_count",
            f"{w} elapsed minutes",
            "Trading activity and capacity",
            "complete window; nonnegative fields",
        )
for name, formula in {
    "relative_volume_5_30": "volume_5m/(volume_30m/6)",
    "relative_volume_tod_5m": "volume_5m/mean(prior same-elapsed-boundary volume_5m)",
    "relative_volume_tod_30m": "volume_30m/mean(prior same-elapsed-boundary volume_30m)",
    "average_trade_size_15m_log": "log1p(volume_15m/trade_count_15m)",
    "trade_intensity_ratio_5_30": "trade_count_5m/(trade_count_30m/6)",
    "illiquidity_15m": "abs(ret_15m)/(sum(bar_vwap*volume) over 15m / 1e6)",
    "relative_volatility_tod_15m": "rv_15m/mean(prior same-elapsed-boundary rv_15m)",
}.items():
    add(
        "activity",
        name,
        formula,
        "minute OHLC,volume,vwap,trade_count",
        "up to 30m; TOD uses configurable 20 strictly prior sessions",
        "Unusual participation, intensity and price movement per million dollars",
        "complete current windows; positive denominator; TOD requires at least configured "
        "5 valid reference sessions",
    )
for w in (5, 30):
    add(
        "activity",
        f"relative_dollar_volume_tod_{w}m",
        f"sum(bar_vwap*volume over {w}m)/mean(prior same-elapsed-boundary dollar volume)",
        "minute volume,vwap with valid OHLC",
        f"{w} elapsed minutes; prior reference sessions",
        "Unusual traded notional relative to typical activity at the same time of day",
        "complete current/reference windows; positive historical mean; configured minimum "
        "reference sessions; no synthetic VWAP or missing-bar imputation",
    )
for w in (1, 5, 20):
    add(
        "daily",
        f"prior_ret_{w}d",
        f"prior_close/prior_close_{w}_sessions_earlier-1",
        "daily close,open",
        f"{w + 1} strictly prior scheduled sessions",
        "Prior trend",
        "complete scheduled close path; no flagged discontinuity",
    )
for w in (5, 20):
    add(
        "daily",
        f"daily_vol_{w}d",
        f"sample std(log(close/previous_close)) over {w} prior returns",
        "daily close,open",
        f"{w + 1} strictly prior sessions",
        "Historical movement scale",
        "all daily return pairs; no flagged discontinuity",
    )
for name, formula in {
    "daily_range_20d": "mean((high-low)/close) over prior 20 sessions",
    "prior_dollar_volume_log": "log1p(previous_daily_close*previous_daily_volume)",
    "liquidity_rank_percentile": "(candidate prior liquidity rank-1)/(eligible universe count-1)",
    "prior_price_deviation_20d": "previous_close/mean(prior 20 closes)-1",
    "prior_volume_ratio_20d": "previous_volume/mean(prior 20 volumes)",
    "prior_daily_open_gap": "previous_daily_open/preceding_daily_close-1",
    "prior_daily_open_close_ret": "previous_daily_close/previous_daily_open-1",
}.items():
    add(
        "daily",
        name,
        formula,
        "strictly prior daily OHLCV; candidate prior rank",
        "up to 21 prior sessions",
        "Historical price, liquidity and overnight versus daily-session behavior",
        "strict scheduled history; raw overnight/regular jumps exceeding threshold null; "
        "daily sessions follow provider conventions",
    )
for name, formula in {
    "spy_ret_5m": "SPY ret_5m",
    "spy_ret_30m": "SPY ret_30m",
    "spy_rv_30m": "SPY rv_30m",
    "relative_ret_5m": "security ret_5m-SPY ret_5m",
    "relative_ret_30m": "security ret_30m-SPY ret_30m",
    "xs_ret15_percentile": "average-tie percentile rank of ret_15m",
    "xs_rv15_percentile": "average-tie percentile rank of rv_15m",
    "xs_rvol5_percentile": "average-tie percentile rank of relative_volume_tod_5m",
    "universe_ret15_mean": "mean(valid eligible ret_15m)",
    "universe_ret15_dispersion": "population std(valid eligible ret_15m)",
    "universe_positive_fraction": "fraction(valid eligible ret_15m>0)",
}.items():
    add(
        "market",
        name,
        formula,
        "observed security/SPY bars; point-in-time candidate membership",
        "up to 30 elapsed minutes; historical reference for relative volume",
        "Market regime, relative strength and breadth",
        "SPY null if unavailable; cross-sectional statistic requires >=2 values and "
        "configured >=80% eligible coverage; no label filters",
    )
for name, formula in {
    "minutes_since_open": "decision minus scheduled open, minutes",
    "minutes_until_close": "scheduled close minus decision, minutes",
    "weekday": "New York session weekday, Monday=0",
    "minute_coverage_60m": "valid OHLC bars / min(60,elapsed minutes)",
    "minutes_since_last_bar": "decision boundary minus last genuine completed-bar end",
    "history_session_fraction": "prior sessions with valid bars / reference_sessions",
    "suspected_discontinuity": "abs(current opening gap)>configured 25% threshold",
    "cross_section_coverage": "valid eligible ret_15m count / all eligible count",
    "tod_reference_fraction": "valid prior same-boundary volume_5m windows / reference_sessions",
}.items():
    add(
        "quality",
        name,
        formula,
        "calendar and strictly historical observations",
        "session and reference sessions",
        "Seasonality and confidence in available historical context",
        "no past bar => age null; no elapsed window => coverage null; no genuine opening "
        "price or prior close => discontinuity null",
    )


def group_columns(group):
    return [name for name, definition in CATALOG.items() if definition["group"] == group]
