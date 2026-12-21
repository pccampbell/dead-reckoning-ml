# Feature generation and dataset assembly

The current January 2019 development bundle is pinned in `configs/features_v2.yaml`.
It references `foundation_2019_v2`, `foundation_original_60m_v2` and
`foundation_fixed_v2` explicitly. The configuration lists all 81 model features
individually. Benchmark artifacts and earlier builds are never selected implicitly.

The follow-up adds only `relative_dollar_volume_tod_5m` and `_30m` in activity
semantic version 2. Assembly semantic version 2 explicitly registers conditional
expiration return as a target. The other four feature groups retain version 1 and
their existing artifacts. The previous 79-feature selection remains in
`configs/features_v1.yaml` for reading; use the recorded original implementation
to reproduce its definitions. Current builds require new IDs for changed definitions.

## Independent stages

Reusable NumPy calculations live in `features/`, independently of historical
extraction and artifact orchestration. `datasets/features.py` generates separately
versioned `datasets/features/<id>/` artifacts with daily partitions.
`datasets/assembly.py` joins existing artifacts into `datasets/assembled/<id>/`.
Every candidate key, invalid target and null feature remains present.

`data/history.py` reads bounded regular sessions. Lookbacks request today's
symbols on prior days regardless of prior universe membership. Absent request
coverage means unavailable history; declared files that are missing or use
unexpected conventions fail explicitly. No downloads or synthetic bars are used.

Dependencies track candidate checksums, current bars, minute reference sessions
and prior daily history as applicable to each group. Assembly validates definitions,
source relationships, current request records/file identities, label dependencies,
unique keys, exact coverage and one-to-one joins. Raw file size/mtime fingerprints
conservatively invalidate dependent sessions when a monthly source file changes.
Raw sources must remain immutable during a build.

`max_batch_rows` bounds extraction; `features.max_symbols` bounds the monthly symbol
union; `reference_sessions` bounds retained history (default 20, maximum 60).
References retain float32 summaries, rather than all historical raw bars.
DuckDB's memory budget is separate from total process memory.

## Availability, units and missing data

At boundary c, P(c) is bar c-1's close. P(0) is the genuine session-opening print,
usable only at later decisions. The opening decision never uses the opening bar,
its open or the assumed execution price. Bar timestamps must be strictly before
the decision. Daily history contains exact scheduled sessions strictly before
today: 21 prior sessions are required for a 20-session return or daily volatility.

Endpoint returns require exact prices and may cross missing interior bars.
Rolling volatility, ATR, ranges, activity, moving averages and VWAP require
complete windows. Missing bars never shorten an elapsed-time window.
Session-to-date ranges/VWAP use observed bars only, with >=90% applicable coverage;
session volatility additionally requires >=90% adjacent one-minute returns.
Zero denominators yield null. The first completed one-minute return is close/open.

Returns/distances/ranges are fractions. Intraday volatility is sqrt(sum(log return
squared)), without annualization; daily volatility is sample standard deviation.
Activity totals and average trade size use natural log1p. Illiquidity measures
absolute fractional movement per million dollars traded, not spreads/order flow.

Time-of-day references use the identical elapsed-session window across 20 prior
sessions and require at least five complete reference windows. Early closes
contribute only intervals they actually contain. Quality columns expose coverage.
Relative dollar volume uses sum(genuine bar VWAP × share volume) in both current
and historical windows, divided by the mean historical sum. Missing VWAP makes
the affected dollar window unavailable; share-volume features keep their own inputs.
Cross-sectional ranks use average ties on [0,1], today's eligible candidates,
>=2 observations and >=80% feature-specific coverage. Universe aggregates apply
the same threshold. No eligibility filter depends on future label validity.

SPY supplies benchmark context from stored bars independently of universe
eligibility. QQQ is stored but omitted to avoid redundant variants. Missing SPY
windows yield null benchmark/relative returns.

Raw prices are unadjusted. Absolute daily close-to-close or opening gaps >25%
mask affected multi-session daily returns/volatility. A current opening gap >25%
masks overnight/prior-level comparisons and sets a quality flag. This heuristic
does not reliably identify corporate actions or correct split prices; genuine
news jumps can also be flagged. Daily-bar open/close and opening-gap features
follow stored provider conventions and are named explicitly, without asserting
pure RTH coverage. Current session returns use genuine regular-session minutes.
Authoritative adjustments, pure prior-RTH decomposition, quotes, spreads and order
flow require further source conventions/data work and are not fabricated.

## CLI and pinned bundle

```powershell
# Only activity v2 is built; the other four selected v1 groups are reused.
dead-reckoning --config configs/features_v2.yaml dataset features

# Rebuild one group for a selected interval.
dead-reckoning --config configs/features_v2.yaml dataset features --group activity --start 2019-01-31 --end 2019-02-01 --rebuild

# Join existing artifacts; candidates/labels are not regenerated.
dead-reckoning --config configs/features_v2.yaml dataset assemble

# [selected] marks IDs pinned by this configuration.
dead-reckoning --config configs/features_v2.yaml dataset status
```

Change `assembly.label_ids`, `assembly.feature_ids` and the explicit
`assembly.feature_columns` allowlist to select different existing components;
use a new assembled ID for different semantics. Assembly performs no feature
computation. Use `--candidate-id` to explicitly select another candidate source.

Assembled metadata defines `column_roles`: identifiers, features, targets and
diagnostics. Targets include barrier outcome/realized return, conditional expiration
return and fixed returns. Metadata `target_definitions` specifies target type and
validity conditions. `label_primary__expiration_return` is a conditional regression
target, usable only on valid EXPIRE outcomes; TP/SL exits and invalid labels remain
null, never zero. This target registration does not change any label values.
All other label fields (validity, future missing-minute statistics, entry/exit
prices and holding times) remain diagnostics. Consumers must select
`column_roles.features`, never all numeric columns. Null handling, chronological
splits, model fitting and backtesting remain subsequent work.

## Follow-up coverage and warnings

`python -m dead_reckoning.research.feature_coverage` audits the existing January
assembly without generating features or labels. It reports valid-primary-label
observations by elapsed time and prior liquidity rank, attributing nulls to session
warm-up, current inputs, historical inputs, cohort thresholds or other undefined
values/discontinuity masks. Cross-sectional eligibility always uses the full
candidate population before label filtering. `python scripts/validate_feature_followup.py`
checks original-artifact preservation, exact old-column equivalence and independent
raw-bar dollar-volume calculations, and writes the concise report under
`research/feature_followup/january_2019_v2/` in the data root.

The original 272 test warnings all concern exchange-calendars using a pandas UTC
conversion deprecated for pandas 4. The explicit `pandas<4` bound prevents that
unsupported upgrade. UTC nanosecond, DST and early-close regression tests verify
current behavior; the warning remains visible until the upstream conversion is fixed.

## Feature catalogue

Machine-readable definitions live in `features/definitions.py` and are recorded
in feature artifact metadata. All entries obey the availability/units above.

| Feature | Group | Rationale | Formula | Inputs | Lookback | Missing-data behavior |
|---|---|---|---|---|---|---|
| `ret_1m` | intraday | Directional continuation and reversal | P(c)/P(c-1)-1 | minute open,close | 1 elapsed minutes | exact endpoints required; never compress gaps |
| `ret_5m` | intraday | Directional continuation and reversal | P(c)/P(c-5)-1 | minute open,close | 5 elapsed minutes | exact endpoints required; never compress gaps |
| `ret_15m` | intraday | Directional continuation and reversal | P(c)/P(c-15)-1 | minute open,close | 15 elapsed minutes | exact endpoints required; never compress gaps |
| `ret_30m` | intraday | Directional continuation and reversal | P(c)/P(c-30)-1 | minute open,close | 30 elapsed minutes | exact endpoints required; never compress gaps |
| `ret_60m` | intraday | Directional continuation and reversal | P(c)/P(c-60)-1 | minute open,close | 60 elapsed minutes | exact endpoints required; never compress gaps |
| `ret_session` | intraday | Magnitude, acceleration and direction in volatility units | P(c)/session_open-1 | minute OHLC; prior daily closes for jump | up to 60m; 21 prior sessions for jump | null if required inputs are unavailable |
| `acceleration_5_15` | intraday | Magnitude, acceleration and direction in volatility units | ret_5m-ret_15m/3 | minute OHLC; prior daily closes for jump | up to 60m; 21 prior sessions for jump | null if required inputs are unavailable |
| `reversal_1_5` | intraday | Magnitude, acceleration and direction in volatility units | ret_1m-ret_5m/5 | minute OHLC; prior daily closes for jump | up to 60m; 21 prior sessions for jump | null if required inputs are unavailable |
| `ret15_vol_normalized` | intraday | Magnitude, acceleration and direction in volatility units | ret_15m/(rv_60m*sqrt(15/60)) | minute OHLC; prior daily closes for jump | up to 60m; 21 prior sessions for jump | null if required inputs are unavailable |
| `signed_jump_15m` | intraday | Magnitude, acceleration and direction in volatility units | signed largest absolute one-minute log return / (daily_vol_20d/sqrt(390)) | minute OHLC; prior daily closes for jump | up to 60m; 21 prior sessions for jump | null if required inputs are unavailable |
| `rv_5m` | intraday | Expected movement magnitude | sqrt(sum(last 5 one-minute log returns squared)) | minute open,close | 5m plus exact preceding endpoint | all one-minute returns required |
| `rv_15m` | intraday | Expected movement magnitude | sqrt(sum(last 15 one-minute log returns squared)) | minute open,close | 15m plus exact preceding endpoint | all one-minute returns required |
| `rv_30m` | intraday | Expected movement magnitude | sqrt(sum(last 30 one-minute log returns squared)) | minute open,close | 30m plus exact preceding endpoint | all one-minute returns required |
| `rv_60m` | intraday | Expected movement magnitude | sqrt(sum(last 60 one-minute log returns squared)) | minute open,close | 60m plus exact preceding endpoint | all one-minute returns required |
| `range_15m` | intraday | Price location, mean reversion and movement scale | (max(high)-min(low))/P(c) | minute OHLC,volume,vwap | 15 elapsed minutes | complete window; positive denominator |
| `vwap_deviation_15m` | intraday | Price location, mean reversion and movement scale | P(c)/(sum(bar_vwap*volume)/sum(volume))-1 | minute OHLC,volume,vwap | 15 elapsed minutes | complete window; positive denominator |
| `sma_deviation_15m` | intraday | Price location, mean reversion and movement scale | P(c)/mean(close)-1 | minute OHLC,volume,vwap | 15 elapsed minutes | complete window; positive denominator |
| `range_60m` | intraday | Price location, mean reversion and movement scale | (max(high)-min(low))/P(c) | minute OHLC,volume,vwap | 60 elapsed minutes | complete window; positive denominator |
| `vwap_deviation_60m` | intraday | Price location, mean reversion and movement scale | P(c)/(sum(bar_vwap*volume)/sum(volume))-1 | minute OHLC,volume,vwap | 60 elapsed minutes | complete window; positive denominator |
| `sma_deviation_60m` | intraday | Price location, mean reversion and movement scale | P(c)/mean(close)-1 | minute OHLC,volume,vwap | 60 elapsed minutes | complete window; positive denominator |
| `range_position_15m` | intraday | Range position and volatility expansion | (P(c)-min(low))/(max(high)-min(low)) over 15m | minute OHLC | up to 60 elapsed minutes | null if required inputs are unavailable |
| `atr_15m` | intraday | Range position and volatility expansion | mean(max(high-low,abs(high-prev_close),abs(low-prev_close)))/P(c) over 15m | minute OHLC | up to 60 elapsed minutes | null if required inputs are unavailable |
| `volatility_ratio_5_60` | intraday | Range position and volatility expansion | rv_5m/rv_60m*sqrt(60/5) | minute OHLC | up to 60 elapsed minutes | null if required inputs are unavailable |
| `rv_session` | intraday | Session regime and price location | sqrt(sum(observed adjacent one-minute log returns squared)) | minute OHLC,vwap,volume | session open to decision | require configured session coverage, currently 90%; current close required for price ratios |
| `range_session` | intraday | Session regime and price location | (observed session high-observed session low)/P(c) | minute OHLC,vwap,volume | session open to decision | require configured session coverage, currently 90%; current close required for price ratios |
| `distance_session_high` | intraday | Session regime and price location | P(c)/observed session high-1 | minute OHLC,vwap,volume | session open to decision | require configured session coverage, currently 90%; current close required for price ratios |
| `distance_session_low` | intraday | Session regime and price location | P(c)/observed session low-1 | minute OHLC,vwap,volume | session open to decision | require configured session coverage, currently 90%; current close required for price ratios |
| `vwap_deviation_session` | intraday | Session regime and price location | P(c)/(sum(observed bar_vwap*volume)/sum(observed volume))-1 | minute OHLC,vwap,volume | session open to decision | require configured session coverage, currently 90%; current close required for price ratios |
| `range_position_session` | intraday | Session regime and price location | (P(c)-session low)/(session high-session low), observed bars | minute OHLC,vwap,volume | session open to decision | require configured session coverage, currently 90%; current close required for price ratios |
| `overnight_gap` | intraday | Overnight repricing and prior/opening support levels | session_open/previous_daily_close-1 | minute OHLC; prior daily OHLC | prior session or completed opening 15m | opening range requires c>=15 and all 15 bars; cross-session distances null on suspected discontinuity |
| `distance_previous_high` | intraday | Overnight repricing and prior/opening support levels | P(c)/previous_daily_high-1 | minute OHLC; prior daily OHLC | prior session or completed opening 15m | opening range requires c>=15 and all 15 bars; cross-session distances null on suspected discontinuity |
| `distance_previous_low` | intraday | Overnight repricing and prior/opening support levels | P(c)/previous_daily_low-1 | minute OHLC; prior daily OHLC | prior session or completed opening 15m | opening range requires c>=15 and all 15 bars; cross-session distances null on suspected discontinuity |
| `opening_range_position` | intraday | Overnight repricing and prior/opening support levels | (P(c)-opening_15m_low)/(opening_15m_high-opening_15m_low) | minute OHLC; prior daily OHLC | prior session or completed opening 15m | opening range requires c>=15 and all 15 bars; cross-session distances null on suspected discontinuity |
| `opening_range_breakout` | intraday | Overnight repricing and prior/opening support levels | (max(P(c)-opening_15m_high,0)+min(P(c)-opening_15m_low,0))/P(c) | minute OHLC; prior daily OHLC | prior session or completed opening 15m | opening range requires c>=15 and all 15 bars; cross-session distances null on suspected discontinuity |
| `volume_5m_log` | activity | Trading activity and capacity | log1p(sum(volume over 5m)); dollar_volume=bar_vwap*volume | minute volume,vwap,trade_count | 5 elapsed minutes | complete window; nonnegative fields |
| `volume_30m_log` | activity | Trading activity and capacity | log1p(sum(volume over 30m)); dollar_volume=bar_vwap*volume | minute volume,vwap,trade_count | 30 elapsed minutes | complete window; nonnegative fields |
| `dollar_volume_5m_log` | activity | Trading activity and capacity | log1p(sum(dollar_volume over 5m)); dollar_volume=bar_vwap*volume | minute volume,vwap,trade_count | 5 elapsed minutes | complete window; nonnegative fields |
| `dollar_volume_30m_log` | activity | Trading activity and capacity | log1p(sum(dollar_volume over 30m)); dollar_volume=bar_vwap*volume | minute volume,vwap,trade_count | 30 elapsed minutes | complete window; nonnegative fields |
| `trades_5m_log` | activity | Trading activity and capacity | log1p(sum(trades over 5m)); dollar_volume=bar_vwap*volume | minute volume,vwap,trade_count | 5 elapsed minutes | complete window; nonnegative fields |
| `trades_30m_log` | activity | Trading activity and capacity | log1p(sum(trades over 30m)); dollar_volume=bar_vwap*volume | minute volume,vwap,trade_count | 30 elapsed minutes | complete window; nonnegative fields |
| `relative_volume_5_30` | activity | Unusual participation, intensity and price movement per million dollars | volume_5m/(volume_30m/6) | minute OHLC,volume,vwap,trade_count | up to 30m; TOD uses configurable 20 strictly prior sessions | complete current windows; positive denominator; TOD requires at least configured 5 valid reference sessions |
| `relative_volume_tod_5m` | activity | Unusual participation, intensity and price movement per million dollars | volume_5m/mean(prior same-elapsed-boundary volume_5m) | minute OHLC,volume,vwap,trade_count | up to 30m; TOD uses configurable 20 strictly prior sessions | complete current windows; positive denominator; TOD requires at least configured 5 valid reference sessions |
| `relative_volume_tod_30m` | activity | Unusual participation, intensity and price movement per million dollars | volume_30m/mean(prior same-elapsed-boundary volume_30m) | minute OHLC,volume,vwap,trade_count | up to 30m; TOD uses configurable 20 strictly prior sessions | complete current windows; positive denominator; TOD requires at least configured 5 valid reference sessions |
| `average_trade_size_15m_log` | activity | Unusual participation, intensity and price movement per million dollars | log1p(volume_15m/trade_count_15m) | minute OHLC,volume,vwap,trade_count | up to 30m; TOD uses configurable 20 strictly prior sessions | complete current windows; positive denominator; TOD requires at least configured 5 valid reference sessions |
| `trade_intensity_ratio_5_30` | activity | Unusual participation, intensity and price movement per million dollars | trade_count_5m/(trade_count_30m/6) | minute OHLC,volume,vwap,trade_count | up to 30m; TOD uses configurable 20 strictly prior sessions | complete current windows; positive denominator; TOD requires at least configured 5 valid reference sessions |
| `illiquidity_15m` | activity | Unusual participation, intensity and price movement per million dollars | abs(ret_15m)/(sum(bar_vwap*volume) over 15m / 1e6) | minute OHLC,volume,vwap,trade_count | up to 30m; TOD uses configurable 20 strictly prior sessions | complete current windows; positive denominator; TOD requires at least configured 5 valid reference sessions |
| `relative_volatility_tod_15m` | activity | Unusual participation, intensity and price movement per million dollars | rv_15m/mean(prior same-elapsed-boundary rv_15m) | minute OHLC,volume,vwap,trade_count | up to 30m; TOD uses configurable 20 strictly prior sessions | complete current windows; positive denominator; TOD requires at least configured 5 valid reference sessions |
| `relative_dollar_volume_tod_5m` | activity | Unusual dollar participation at this time of day | sum(volume*VWAP,5m)/mean(prior same-time 5m sums) | genuine minute volume,VWAP | 5m; 20 prior sessions | complete current/reference windows; at least 5 references; positive historical mean |
| `relative_dollar_volume_tod_30m` | activity | Unusual dollar participation at this time of day | sum(volume*VWAP,30m)/mean(prior same-time 30m sums) | genuine minute volume,VWAP | 30m; 20 prior sessions | complete current/reference windows; at least 5 references; positive historical mean |
| `prior_ret_1d` | daily | Prior trend | prior_close/prior_close_1_sessions_earlier-1 | daily close,open | 2 strictly prior scheduled sessions | complete scheduled close path; no flagged discontinuity |
| `prior_ret_5d` | daily | Prior trend | prior_close/prior_close_5_sessions_earlier-1 | daily close,open | 6 strictly prior scheduled sessions | complete scheduled close path; no flagged discontinuity |
| `prior_ret_20d` | daily | Prior trend | prior_close/prior_close_20_sessions_earlier-1 | daily close,open | 21 strictly prior scheduled sessions | complete scheduled close path; no flagged discontinuity |
| `daily_vol_5d` | daily | Historical movement scale | sample std(log(close/previous_close)) over 5 prior returns | daily close,open | 6 strictly prior sessions | all daily return pairs; no flagged discontinuity |
| `daily_vol_20d` | daily | Historical movement scale | sample std(log(close/previous_close)) over 20 prior returns | daily close,open | 21 strictly prior sessions | all daily return pairs; no flagged discontinuity |
| `daily_range_20d` | daily | Historical price, liquidity and overnight versus daily-session behavior | mean((high-low)/close) over prior 20 sessions | strictly prior daily OHLCV; candidate prior rank | up to 21 prior sessions | strict scheduled history; raw overnight/regular jumps exceeding threshold null; daily sessions follow provider conventions |
| `prior_dollar_volume_log` | daily | Historical price, liquidity and overnight versus daily-session behavior | log1p(previous_daily_close*previous_daily_volume) | strictly prior daily OHLCV; candidate prior rank | up to 21 prior sessions | strict scheduled history; raw overnight/regular jumps exceeding threshold null; daily sessions follow provider conventions |
| `liquidity_rank_percentile` | daily | Historical price, liquidity and overnight versus daily-session behavior | (candidate prior liquidity rank-1)/(eligible universe count-1) | strictly prior daily OHLCV; candidate prior rank | up to 21 prior sessions | strict scheduled history; raw overnight/regular jumps exceeding threshold null; daily sessions follow provider conventions |
| `prior_price_deviation_20d` | daily | Historical price, liquidity and overnight versus daily-session behavior | previous_close/mean(prior 20 closes)-1 | strictly prior daily OHLCV; candidate prior rank | up to 21 prior sessions | strict scheduled history; raw overnight/regular jumps exceeding threshold null; daily sessions follow provider conventions |
| `prior_volume_ratio_20d` | daily | Historical price, liquidity and overnight versus daily-session behavior | previous_volume/mean(prior 20 volumes) | strictly prior daily OHLCV; candidate prior rank | up to 21 prior sessions | strict scheduled history; raw overnight/regular jumps exceeding threshold null; daily sessions follow provider conventions |
| `prior_daily_open_gap` | daily | Historical price, liquidity and overnight versus daily-session behavior | previous_daily_open/preceding_daily_close-1 | strictly prior daily OHLCV; candidate prior rank | up to 21 prior sessions | strict scheduled history; raw overnight/regular jumps exceeding threshold null; daily sessions follow provider conventions |
| `prior_daily_open_close_ret` | daily | Historical price, liquidity and overnight versus daily-session behavior | previous_daily_close/previous_daily_open-1 | strictly prior daily OHLCV; candidate prior rank | up to 21 prior sessions | strict scheduled history; raw overnight/regular jumps exceeding threshold null; daily sessions follow provider conventions |
| `spy_ret_5m` | market | Market regime, relative strength and breadth | SPY ret_5m | observed security/SPY bars; point-in-time candidate membership | up to 30 elapsed minutes; historical reference for relative volume | SPY null if unavailable; cross-sectional statistic requires >=2 values and configured >=80% eligible coverage; no label filters |
| `spy_ret_30m` | market | Market regime, relative strength and breadth | SPY ret_30m | observed security/SPY bars; point-in-time candidate membership | up to 30 elapsed minutes; historical reference for relative volume | SPY null if unavailable; cross-sectional statistic requires >=2 values and configured >=80% eligible coverage; no label filters |
| `spy_rv_30m` | market | Market regime, relative strength and breadth | SPY rv_30m | observed security/SPY bars; point-in-time candidate membership | up to 30 elapsed minutes; historical reference for relative volume | SPY null if unavailable; cross-sectional statistic requires >=2 values and configured >=80% eligible coverage; no label filters |
| `relative_ret_5m` | market | Market regime, relative strength and breadth | security ret_5m-SPY ret_5m | observed security/SPY bars; point-in-time candidate membership | up to 30 elapsed minutes; historical reference for relative volume | SPY null if unavailable; cross-sectional statistic requires >=2 values and configured >=80% eligible coverage; no label filters |
| `relative_ret_30m` | market | Market regime, relative strength and breadth | security ret_30m-SPY ret_30m | observed security/SPY bars; point-in-time candidate membership | up to 30 elapsed minutes; historical reference for relative volume | SPY null if unavailable; cross-sectional statistic requires >=2 values and configured >=80% eligible coverage; no label filters |
| `xs_ret15_percentile` | market | Market regime, relative strength and breadth | average-tie percentile rank of ret_15m | observed security/SPY bars; point-in-time candidate membership | up to 30 elapsed minutes; historical reference for relative volume | SPY null if unavailable; cross-sectional statistic requires >=2 values and configured >=80% eligible coverage; no label filters |
| `xs_rv15_percentile` | market | Market regime, relative strength and breadth | average-tie percentile rank of rv_15m | observed security/SPY bars; point-in-time candidate membership | up to 30 elapsed minutes; historical reference for relative volume | SPY null if unavailable; cross-sectional statistic requires >=2 values and configured >=80% eligible coverage; no label filters |
| `xs_rvol5_percentile` | market | Market regime, relative strength and breadth | average-tie percentile rank of relative_volume_tod_5m | observed security/SPY bars; point-in-time candidate membership | up to 30 elapsed minutes; historical reference for relative volume | SPY null if unavailable; cross-sectional statistic requires >=2 values and configured >=80% eligible coverage; no label filters |
| `universe_ret15_mean` | market | Market regime, relative strength and breadth | mean(valid eligible ret_15m) | observed security/SPY bars; point-in-time candidate membership | up to 30 elapsed minutes; historical reference for relative volume | SPY null if unavailable; cross-sectional statistic requires >=2 values and configured >=80% eligible coverage; no label filters |
| `universe_ret15_dispersion` | market | Market regime, relative strength and breadth | population std(valid eligible ret_15m) | observed security/SPY bars; point-in-time candidate membership | up to 30 elapsed minutes; historical reference for relative volume | SPY null if unavailable; cross-sectional statistic requires >=2 values and configured >=80% eligible coverage; no label filters |
| `universe_positive_fraction` | market | Market regime, relative strength and breadth | fraction(valid eligible ret_15m>0) | observed security/SPY bars; point-in-time candidate membership | up to 30 elapsed minutes; historical reference for relative volume | SPY null if unavailable; cross-sectional statistic requires >=2 values and configured >=80% eligible coverage; no label filters |
| `minutes_since_open` | quality | Seasonality and confidence in available historical context | decision minus scheduled open, minutes | calendar and strictly historical observations | session and reference sessions | no past bar => age null; no elapsed window => coverage null; no genuine opening price or prior close => discontinuity null |
| `minutes_until_close` | quality | Seasonality and confidence in available historical context | scheduled close minus decision, minutes | calendar and strictly historical observations | session and reference sessions | no past bar => age null; no elapsed window => coverage null; no genuine opening price or prior close => discontinuity null |
| `weekday` | quality | Seasonality and confidence in available historical context | New York session weekday, Monday=0 | calendar and strictly historical observations | session and reference sessions | no past bar => age null; no elapsed window => coverage null; no genuine opening price or prior close => discontinuity null |
| `minute_coverage_60m` | quality | Seasonality and confidence in available historical context | valid OHLC bars / min(60,elapsed minutes) | calendar and strictly historical observations | session and reference sessions | no past bar => age null; no elapsed window => coverage null; no genuine opening price or prior close => discontinuity null |
| `minutes_since_last_bar` | quality | Seasonality and confidence in available historical context | decision boundary minus last genuine completed-bar end | calendar and strictly historical observations | session and reference sessions | no past bar => age null; no elapsed window => coverage null; no genuine opening price or prior close => discontinuity null |
| `history_session_fraction` | quality | Seasonality and confidence in available historical context | prior sessions with valid bars / reference_sessions | calendar and strictly historical observations | session and reference sessions | no past bar => age null; no elapsed window => coverage null; no genuine opening price or prior close => discontinuity null |
| `suspected_discontinuity` | quality | Seasonality and confidence in available historical context | abs(current opening gap)>configured 25% threshold | calendar and strictly historical observations | session and reference sessions | no past bar => age null; no elapsed window => coverage null; no genuine opening price or prior close => discontinuity null |
| `cross_section_coverage` | quality | Seasonality and confidence in available historical context | valid eligible ret_15m count / all eligible count | calendar and strictly historical observations | session and reference sessions | no past bar => age null; no elapsed window => coverage null; no genuine opening price or prior close => discontinuity null |
| `tod_reference_fraction` | quality | Seasonality and confidence in available historical context | valid prior same-boundary volume_5m windows / reference_sessions | calendar and strictly historical observations | session and reference sessions | no past bar => age null; no elapsed window => coverage null; no genuine opening price or prior close => discontinuity null |
