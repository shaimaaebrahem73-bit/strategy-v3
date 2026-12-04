#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""alliance_strategy.py - "Alliance" v1: four mandatory layers.

L1 Trend: SuperTrend(10,3) + EMA 20>50>200 + ADX>=20 with DI.
L2 Value: AVWAP of day low/high (fallback day VWAP), ATR band
   0.6x..3.0x of ATR-MA50, distance from EMA200 <= 3 ATR.
L3 Confirmation scoring, threshold 70/100:
   close vs EMA20 (20) + MACD vs signal (20) + RSI band (15)
   + strong body & two same-color closes (20)
   + tick volume/delta proxy (15) + 20-bar breakout (10).
L4 Safety: closed candle only, London/NY sessions (Asia for USDJPY).
Regime tag: strong_trend ADX>=25, weak 20-25, range <20 (no trade).
Expiry optimization is done by the backtester, not fixed here.
"""

import pandas as pd
import numpy as np

SCORE_THRESHOLD = 70
MIN_BODY_RATIO = 0.5
ATR_FLOOR = 0.6
ATR_CEILING = 3.0
EMA200_MAX_DISTANCE_ATR = 3.0
ADX_MIN = 20.0
VOL_MA = 20
SESSION_HOURS = tuple(list(range(7, 21)) + list(range(0, 9)))
MIN_WINDOW = 210


def _atr(df, n=14):
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(),
                    (low - prev_close).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def _supertrend(df, period=10, multiplier=3.0):
    hl2 = (df["high"] + df["low"]) / 2.0
    atr = _atr(df, period)
    upper = (hl2 + multiplier * atr).values
    lower = (hl2 - multiplier * atr).values
    close = df["close"].values
    n = len(df)
    st = np.full(n, np.nan)
    direction = np.zeros(n)
    up_band = np.array(upper, dtype=float)
    dn_band = np.array(lower, dtype=float)
    for i in range(1, n):
        ci = close[i]
        up_i = upper[i] if ci > up_band[i - 1] else min(upper[i], up_band[i - 1])
        dn_i = lower[i] if ci < dn_band[i - 1] else max(lower[i], dn_band[i - 1])
        up_band[i] = up_i
        dn_band[i] = dn_i
        if direction[i - 1] == 0:
            direction[i] = 1.0
            st[i] = dn_i
        elif direction[i - 1] == 1.0:
            direction[i] = -1.0 if ci < dn_band[i - 1] else 1.0
            st[i] = dn_i if direction[i] == 1.0 else up_i
        else:
            direction[i] = 1.0 if ci > up_band[i - 1] else -1.0
            st[i] = dn_i if direction[i] == 1.0 else up_i
    return pd.Series(st, index=df.index), pd.Series(direction, index=df.index)


def build_indicators(df):
    data = df.copy()
    close, high, low = data["close"], data["high"], data["low"]

    data["ema20"] = close.ewm(span=20, adjust=False).mean()
    data["ema50"] = close.ewm(span=50, adjust=False).mean()
    data["ema200"] = close.ewm(span=200, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = gain / loss.replace(0, np.nan)
    data["rsi"] = (100 - 100 / (1 + rs)).fillna(50)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    data["macd"] = ema12 - ema26
    data["macd_signal"] = data["macd"].ewm(span=9, adjust=False).mean()

    data["atr"] = _atr(data, 14)
    data["atr_ma50"] = data["atr"].rolling(50).mean()

    up = high.diff()
    down = -low.diff()
    plus_dm = up.where((up > down) & (up > 0), 0.0)
    minus_dm = down.where((down > up) & (down > 0), 0.0)
    plus_di = 100 * plus_dm.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / data["atr"]
    minus_di = 100 * minus_dm.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / data["atr"]
    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    data["adx"] = dx.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean().fillna(0)
    data["plus_di"] = plus_di
    data["minus_di"] = minus_di

    st, direction = _supertrend(data, 10, 3.0)
    data["supertrend_dir"] = direction

    day = data["datetime"].dt.date if "datetime" in data.columns else data.index
    data["_day"] = day
    tp = (high + low + close) / 3.0
    vol = data["volume"] if "volume" in data.columns else pd.Series(1.0, index=data.index)
    vvv = vol.groupby(data["_day"]).cumsum().replace(0, np.nan)
    data["vwap_day"] = (tp * vol).groupby(data["_day"]).cumsum() / vvv

    is_low_bar = data["low"] == data.groupby("_day")["low"].transform("min")
    is_high_bar = data["high"] == data.groupby("_day")["high"].transform("max")
    gid_low = is_low_bar.cumsum()
    gid_high = is_high_bar.cumsum()
    tpv = tp * vol
    data["avwap_low"] = (tpv.groupby(gid_low).cumsum()
                         / vol.groupby(gid_low).cumsum().replace(0, np.nan))
    data["avwap_high"] = (tpv.groupby(gid_high).cumsum()
                          / vol.groupby(gid_high).cumsum().replace(0, np.nan))

    if "volume" in data.columns:
        data["vol_ma20"] = data["volume"].rolling(VOL_MA).mean()
        data["tick_delta"] = np.sign(close - close.shift(1)) * data["volume"]
    else:
        data["vol_ma20"] = np.nan
        data["tick_delta"] = np.nan

    data["hh20"] = high.rolling(20).max().shift(1)
    data["ll20"] = low.rolling(20).min().shift(1)
    return data


def regime_of(last):
    if last["adx"] >= 25:
        return "strong_trend"
    if last["adx"] >= 20:
        return "weak_trend"
    return "range"


def check_signal(pair, data, i, hour_utc):
    last = data.iloc[i]
    prev = data.iloc[i - 1]

    st_dir = last["supertrend_dir"]
    if st_dir == 1.0:
        direction = "CALL"
    elif st_dir == -1.0:
        direction = "PUT"
    else:
        return None, "L1 supertrend undefined"

    if direction == "CALL":
        if not (last["ema20"] > last["ema50"] > last["ema200"]):
            return None, "L1 ema order"
        if not (last["adx"] >= ADX_MIN and last["plus_di"] > last["minus_di"]):
            return None, "L1 adx/di"
    else:
        if not (last["ema20"] < last["ema50"] < last["ema200"]):
            return None, "L1 ema order"
        if not (last["adx"] >= ADX_MIN and last["minus_di"] > last["plus_di"]):
            return None, "L1 adx/di"

    anchor = last["avwap_low"] if direction == "CALL" else last["avwap_high"]
    if pd.isna(anchor):
        anchor = last["vwap_day"]
    if pd.isna(anchor) or abs(last["close"] - anchor) > 2.0 * last["atr"]:
        return None, "L2 not at value zone"

    atr_mean = last["atr_ma50"]
    if pd.isna(atr_mean) or atr_mean <= 0:
        return None, "L2 atr undefined"
    if not (ATR_FLOOR * atr_mean <= last["atr"] <= ATR_CEILING * atr_mean):
        return None, "L2 volatility band"
    if abs(last["close"] - last["ema200"]) > EMA200_MAX_DISTANCE_ATR * last["atr"]:
        return None, "L2 too far from ema200"

    score = 0
    body = last["close"] - last["open"]
    rng = last["high"] - last["low"]
    if direction == "CALL" and last["close"] > last["ema20"]:
        score += 20
    if direction == "PUT" and last["close"] < last["ema20"]:
        score += 20
    if direction == "CALL" and last["macd"] > last["macd_signal"]:
        score += 20
    if direction == "PUT" and last["macd"] < last["macd_signal"]:
        score += 20
    if direction == "CALL" and 45 <= last["rsi"] <= 70:
        score += 15
    if direction == "PUT" and 30 <= last["rsi"] <= 55:
        score += 15
    strong_body = rng > 0 and abs(body) / rng >= MIN_BODY_RATIO
    if direction == "CALL":
        two_closes = last["close"] > last["open"] and prev["close"] > prev["open"]
    else:
        two_closes = last["close"] < last["open"] and prev["close"] < prev["open"]
    if strong_body and two_closes:
        score += 20
    if pd.notna(last["vol_ma20"]) and last["vol_ma20"] > 0:
        vol_ok = last["volume"] > last["vol_ma20"]
        delta_ok = (last["tick_delta"] > 0) if direction == "CALL" else (last["tick_delta"] < 0)
        if vol_ok and delta_ok:
            score += 15
    if direction == "CALL" and last["close"] > last["hh20"]:
        score += 10
    if direction == "PUT" and last["close"] < last["ll20"]:
        score += 10
    if score < SCORE_THRESHOLD:
        return None, "L3 score " + str(score)

    if hour_utc is not None and hour_utc not in SESSION_HOURS:
        return None, "L4 off session"

    return {"direction": direction, "score": score,
            "regime": regime_of(last)}, ""


def analyze_entry(pair, df, threshold=SCORE_THRESHOLD):
    if df is None or len(df) < MIN_WINDOW:
        return None
    data = build_indicators(df.reset_index(drop=True))
    if len(data) < MIN_WINDOW:
        return None
    hour_utc = int(data["datetime"].iloc[-1].hour) if "datetime" in data.columns else None
    signal, _reason = check_signal(pair, data, len(data) - 1, hour_utc)
    return signal
