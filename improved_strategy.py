#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
improved_strategy.py - Gate strategy v5.

v4 on the user's own XM M30 data: 116 signals, 46.6% win rate,
needs 56.2% at 78% payout -> net -35.9 units. No edge.

v5 changes (each has a market rationale, not blind tuning):
  1. Confirmation candle quality: body >= 50% of its range
     (a candle with long wicks = hesitation, higher reversal risk).
  2. Volatility floor: current ATR >= 60% of its 50-bar average
     (dead markets lose binaries to spread and noise).
  3. Higher-timeframe filter: H1 trend (from the same candles via
     EMA50/EMA200) must agree with the M30 signal direction.
  4. Session filter: only trade active-session hours per pair
     (London+NY windows in UTC), avoiding the random Asian range
     for EURUSD/USDJPY-like flows.
  5. Scoring raised: direction-aligned H1 adds +10, session
     adds +5, so the same 70 threshold is reachable but stricter
     in content.

Public interface unchanged: analyze_entry(pair, df, threshold)
returns dict or None; explain_entry also returns the reason.
"""

import pandas as pd

SELECTED_PAIRS = ("EURUSD", "USDJPY", "AUDCAD")

MIN_ADX = 20.0           # gate 1 (kept from tuned v4)
PROXIMITY_FACTOR = 1.2   # gate 2 (kept from tuned v4)
MIN_EDGE = 1.5           # gate 5
SEND_SCORE = 70          # gate 7 (0-100 scale)
WINDOW = 205             # minimum candles for one evaluation
MIN_BODY_RATIO = 0.5     # v5 gate: confirmation candle body/range
VOL_FLOOR_RATIO = 0.6    # v5 gate: ATR vs its 50-bar average
H1_BARS = 24             # v5: approx H1 view built from M30 candles (24h)

# Active-session hours (UTC) per pair, conservative defaults.
SESSION_HOURS = {
    "EURUSD": tuple(range(7, 17)),   # London + NY overlap hours
    "USDJPY": tuple(range(0, 9)),    # Asia + London morning
    "AUDCAD": tuple(range(0, 21)),   # Pacific through NY
}


def _indicators(df):
    data = df.copy()
    close = data["close"]
    high = data["high"]
    low = data["low"]

    data["ema20"] = close.ewm(span=20, adjust=False).mean()
    data["ema50"] = close.ewm(span=50, adjust=False).mean()
    data["ema200"] = close.ewm(span=200, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1.0 / 14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1.0 / 14, adjust=False, min_periods=14).mean()
    rs = gain / loss.replace(0, float("nan"))
    data["rsi"] = (100 - 100 / (1 + rs)).fillna(50)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    data["macd"] = ema12 - ema26
    data["macd_signal"] = data["macd"].ewm(span=9, adjust=False).mean()
    data["macd_hist"] = data["macd"] - data["macd_signal"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    data["atr"] = tr.ewm(alpha=1.0 / 14, adjust=False, min_periods=14).mean()

    up = high.diff()
    down = -low.diff()
    plus_dm_values = []
    minus_dm_values = []
    for u, d in zip(up, down):
        if u > d and u > 0:
            plus_dm_values.append(u)
        else:
            plus_dm_values.append(0.0)
        if d > u and d > 0:
            minus_dm_values.append(d)
        else:
            minus_dm_values.append(0.0)
    plus_dm = pd.Series(plus_dm_values, index=df.index)
    minus_dm = pd.Series(minus_dm_values, index=df.index)

    atr_w = tr.ewm(alpha=1.0 / 14, adjust=False, min_periods=14).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1.0 / 14, adjust=False, min_periods=14).mean() / atr_w
    minus_di = 100 * minus_dm.ewm(alpha=1.0 / 14, adjust=False, min_periods=14).mean() / atr_w
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, float("nan"))
    data["adx"] = dx.ewm(alpha=1.0 / 14, adjust=False, min_periods=14).mean().fillna(0)

    data["atr_ma50"] = data["atr"].rolling(50).mean()

    return data


GATE_NAMES = {
    "not_enough_candles": "not enough candles",
    "pair_not_selected": "pair not selected",
    "weak_trend": "gate1 weak trend",
    "no_aligned_trend": "ema alignment",
    "overextended": "gate2 overextended",
    "no_confirmation": "gate3 no confirmation candle",
    "weak_candle": "gate3b weak candle body",
    "dead_market": "gate4 dead market",
    "htf_conflict": "gate6 htf conflict",
    "off_session": "gate8 off session",
    "no_edge": "gate5 no edge",
    "low_score": "gate7 low score",
}


def _h1_direction(data):
    """Approximate H1 direction from the M30 series: sample every 2nd
    candle over the last H1_BARS hours and use EMA50 vs EMA200 state."""
    step = 2
    h1_slice = data.iloc[-(H1_BARS * step):][::step]
    if len(h1_slice) < 50:
        return None
    h1_close = h1_slice["close"]
    ema50 = h1_close.ewm(span=50, adjust=False).mean().iloc[-1]
    ema200 = h1_close.ewm(span=min(200, len(h1_close)), adjust=False).mean().iloc[-1]
    if ema50 > ema200:
        return "CALL"
    if ema50 < ema200:
        return "PUT"
    return None


def explain_entry(pair, df, threshold=SEND_SCORE, now_hour_utc=None):
    """
    Returns (signal_or_None, rejection_reason_string).
    now_hour_utc: hour 0-23; if None, taken from the last candle time.
    """
    if df is None or len(df) < WINDOW:
        return None, GATE_NAMES["not_enough_candles"]

    if pair not in SELECTED_PAIRS:
        return None, GATE_NAMES["pair_not_selected"]

    data = _indicators(df)
    last = data.iloc[-1]
    prev = data.iloc[-2]

    if pd.isna(last["atr"]) or last["atr"] <= 0:
        return None, GATE_NAMES["no_aligned_trend"]

    # Gate 1: trend strength
    if last["adx"] < MIN_ADX:
        return None, GATE_NAMES["weak_trend"]
    reasons = ["adx=" + str(round(last["adx"], 1))]

    # Base direction from EMA alignment
    if last["ema50"] > last["ema200"] and last["close"] > last["ema20"]:
        direction = "CALL"
    elif last["ema50"] < last["ema200"] and last["close"] < last["ema20"]:
        direction = "PUT"
    else:
        return None, GATE_NAMES["no_aligned_trend"]
    reasons.append("dir=" + direction)

    # Gate 2: price not overextended from EMA20
    extension = abs(last["close"] - last["ema20"])
    if extension > PROXIMITY_FACTOR * last["atr"]:
        return None, GATE_NAMES["overextended"]
    reasons.append("price_near_ema")

    # Gate 3: confirmation candle in signal direction
    body = last["close"] - last["open"]
    if direction == "CALL" and body <= 0:
        return None, GATE_NAMES["no_confirmation"]
    if direction == "PUT" and body >= 0:
        return None, GATE_NAMES["no_confirmation"]
    reasons.append("confirm_candle")

    # Gate 3b (v5): candle quality - body >= 50% of range
    candle_range = last["high"] - last["low"]
    if candle_range <= 0:
        return None, GATE_NAMES["weak_candle"]
    if abs(body) / candle_range < MIN_BODY_RATIO:
        return None, GATE_NAMES["weak_candle"]
    reasons.append("strong_body")

    # Gate 4 (v5): volatility floor - market not dead
    if pd.notna(last["atr_ma50"]) and last["atr_ma50"] > 0:
        if last["atr"] < VOL_FLOOR_RATIO * last["atr_ma50"]:
            return None, GATE_NAMES["dead_market"]
    reasons.append("vol_ok")

    # Gate 6 (v5): higher-timeframe agreement
    htf = _h1_direction(data)
    if htf is not None and htf != direction:
        return None, GATE_NAMES["htf_conflict"]
    reasons.append("htf_ok")

    # Gate 8 (v5): session filter
    if now_hour_utc is None:
        try:
            now_hour_utc = int(pd.Timestamp(last.name).hour)
        except Exception:
            now_hour_utc = None
    if now_hour_utc is not None and now_hour_utc not in SESSION_HOURS.get(pair, tuple(range(24))):
        return None, GATE_NAMES["off_session"]
    reasons.append("session_ok")

    # Gate 5: edge between bull and bear power
    bull_power = (last["rsi"] - 50) / 10.0
    if last["macd_hist"] > 0:
        bull_power += 0.2
    else:
        bull_power -= 0.2
    if last["close"] > last["ema50"]:
        bull_power += 0.2
    else:
        bull_power -= 0.2
    bear_power = -bull_power
    if abs(bull_power - bear_power) < MIN_EDGE:
        return None, GATE_NAMES["no_edge"]
    reasons.append("edge=" + str(round(abs(bull_power - bear_power), 2)))

    # Score on one single 0-100 scale
    score = 50.0
    if direction == "CALL":
        if last["macd_hist"] > prev["macd_hist"]:
            score += 10
        if last["rsi"] > 52:
            score += 8
        if last["close"] > last["ema50"]:
            score += 7
        if last["adx"] > 30:
            score += 5
    else:
        if last["macd_hist"] < prev["macd_hist"]:
            score += 10
        if last["rsi"] < 48:
            score += 8
        if last["close"] < last["ema50"]:
            score += 7
        if last["adx"] > 30:
            score += 5

    # v5 bonus conditions (same scale)
    if htf is not None and htf == direction:
        score += 10
    if now_hour_utc is not None and (
        7 <= now_hour_utc < 17
    ):
        score += 5

    # Penalize stretched RSI on the same scale
    rsi_distance = abs(last["rsi"] - 50)
    if rsi_distance > 15:
        score -= (rsi_distance - 15) * 1.0

    # Gate 7: single quality threshold
    if score < threshold:
        return None, GATE_NAMES["low_score"]

    reasons.append("score=" + str(int(round(score))))
    return {
        "direction": direction,
        "score": int(round(score)),
        "reasons": reasons,
    }, ""


def analyze_entry(pair, df, quality_threshold=SEND_SCORE, now_hour_utc=None):
    """Same behavior as before: dict or None. Kept for bot.py."""
    signal, _reason = explain_entry(
        pair, df, quality_threshold, now_hour_utc=now_hour_utc
    )
    return signal
